"""Flight session: owns the simulation and runs the controller loop.

High-level commands (``fly_to``, ``land``) run the fixed-rate control loop
to completion inside a single call. Physics only advances inside these
calls, so agent think-time never enters the control loop.
"""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum

import mujoco
import numpy as np

from drone_agent.controller import ControllerConfig, ControlOutput, FlightController, Setpoint
from drone_agent.mixer import Mixer
from drone_agent.sim import (
    ACTION_KEYS,
    ROBOT_NAME,
    actuator_ids,
    body_id,
    body_inertia,
    create_sim,
    wrench_matrix,
)
from drone_agent.state import DroneState


class FlightStatus(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    COLLISION = "collision"
    CONTROL_ERROR = "control_error"
    OUT_OF_BOUNDS = "out_of_bounds"
    REJECTED = "rejected"


# Outcomes that block further commands until reset().
FAULT_STATUSES = {FlightStatus.COLLISION, FlightStatus.CONTROL_ERROR, FlightStatus.OUT_OF_BOUNDS}


@dataclass(frozen=True)
class FlightConfig:
    substeps: int = 2  # physics steps per control step (0.002 s * 2 -> 250 Hz)
    # Safety envelope (world frame, metres). Ground plane is 10 m x 10 m.
    xy_limit: float = 4.5
    z_limit: float = 4.0
    abort_tilt_deg: float = 60.0
    hard_contact_speed: float = 0.5  # m/s; ground contact faster than this is a crash
    # Accepted fly_to targets: inside the envelope with margin.
    target_xy_limit: float = 4.0
    target_z_min: float = 0.2
    target_z_max: float = 3.5
    max_move_m: float = 8.0  # max straight-line distance per fly_to
    # Arrival criteria for fly_to.
    pos_tol: float = 0.1  # m
    vel_tol: float = 0.15  # m/s
    yaw_tol_deg: float = 5.0
    # Yaw reference slews at this rate so the attitude error stays small
    # (the SO(3) error vanishes at 180 deg and large yaw steps saturate the mixer).
    yaw_rate_deg_s: float = 45.0
    settle_s: float = 0.5
    fly_timeout_s: float = 20.0
    # Landing.
    land_speed: float = 0.3  # m/s
    touchdown_s: float = 0.3  # contact + low speed held this long before motor cut
    motor_off_s: float = 0.5
    land_timeout_s: float = 30.0
    controller: ControllerConfig = field(default_factory=ControllerConfig)


@dataclass(frozen=True)
class FlightResult:
    status: FlightStatus
    message: str
    final_state: DroneState
    sim_elapsed_s: float = 0.0
    control_steps: int = 0
    max_tilt_deg: float = 0.0
    saturated_steps: int = 0

    @property
    def ok(self) -> bool:
        return self.status is FlightStatus.SUCCESS

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "message": self.message,
            "final_state": self.final_state.to_dict(),
            "sim_elapsed_s": round(self.sim_elapsed_s, 3),
            "control_steps": self.control_steps,
            "max_tilt_deg": round(self.max_tilt_deg, 2),
            "saturated_steps": self.saturated_steps,
        }


StepCallback = Callable[[DroneState, Setpoint, ControlOutput], None]


def _command(method):
    """Run a command exclusively; reject (not queue) if another is running."""

    @functools.wraps(method)
    def wrapper(self: FlightSession, *args, **kwargs) -> FlightResult:
        if not self._lock.acquire(blocking=False):
            return FlightResult(FlightStatus.REJECTED, "another command is running", self.state())
        try:
            if self._fault:
                return FlightResult(FlightStatus.REJECTED, f"reset required: {self._fault}", self.state())
            result = method(self, *args, **kwargs)
            if result.status in FAULT_STATUSES:
                self._fault = result.message
            return result
        finally:
            self._lock.release()

    return wrapper


def _wrap(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _check_timeout(timeout_s: float | None, default: float) -> float | str:
    if timeout_s is None:
        return default
    try:
        t = float(timeout_s)
    except (TypeError, ValueError):
        return "timeout_s must be a number"
    if not math.isfinite(t) or t <= 0:
        return "timeout_s must be a positive finite number"
    return t


class FlightSession:
    """Single drone in a Strands Robots MuJoCo simulation.

    Thread-safe: commands are serialized; a command issued while another is
    running is rejected instead of queued. After a collision, control error
    or bounds violation the session must be reset before flying again.
    """

    def __init__(self, config: FlightConfig | None = None, on_step: StepCallback | None = None):
        self.cfg = config or FlightConfig()
        self.on_step = on_step
        self.robot = create_sim()
        m, d = self.robot.mj_model, self.robot.mj_data
        self._m, self._d = m, d
        self._bid = body_id(m)
        self._root = m.body_rootid[self._bid]
        self._ground_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        lo, hi = m.actuator_ctrlrange[actuator_ids(m)].T
        mixer = Mixer(wrench_matrix(m, d), float(lo.max()), float(hi.min()))
        self.dt = m.opt.timestep * self.cfg.substeps
        self.controller = FlightController(
            mixer, float(m.body_subtreemass[self._bid]), body_inertia(m), self.dt, self.cfg.controller
        )
        self._lock = threading.Lock()
        self._fault: str | None = None
        self.reset()

    # ------------------------------------------------------------------ API

    def close(self) -> None:
        self.robot.cleanup()

    def state(self) -> DroneState:
        # The engine lock (held by send_action around each mj_step) gives a
        # consistent snapshot even while a command runs on another thread.
        with self.robot._lock:
            return DroneState.from_mujoco(self._d)

    def on_ground(self) -> bool:
        """True if the drone is touching the ground plane."""
        with self.robot._lock:
            return self._contacts()[0]

    @property
    def fault(self) -> str | None:
        """Reason the session is blocked until reset, or None."""
        return self._fault

    def reset(self, start_xy: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0) -> DroneState:
        """Place the drone at rest on the ground at ``start_xy`` with ``yaw``. Blocks if a command is running."""
        with self._lock:
            res = self.robot.reset()
            if res.get("status") != "success":
                raise RuntimeError(f"robot.reset failed: {res}")
            d = self._d
            d.qpos[0:3] = [start_xy[0], start_xy[1], 0.0]
            d.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            d.qvel[:] = 0.0
            d.ctrl[:] = 0.0
            mujoco.mj_forward(self._m, d)
            self.controller.reset()
            self._fault = None
            return self.state()

    def validate_target(self, target) -> str | None:
        """Return a reason string if ``target`` is not an acceptable fly_to goal."""
        c = self.cfg
        try:
            t = np.asarray(target, dtype=float)
        except (TypeError, ValueError):
            return "target must be 3 finite numbers [x, y, z]"
        if t.shape != (3,) or not np.all(np.isfinite(t)):
            return "target must be 3 finite numbers [x, y, z]"
        if abs(t[0]) > c.target_xy_limit or abs(t[1]) > c.target_xy_limit:
            return f"x and y must be within +/-{c.target_xy_limit} m"
        if not c.target_z_min <= t[2] <= c.target_z_max:
            return f"z must be within [{c.target_z_min}, {c.target_z_max}] m"
        dist = float(np.linalg.norm(t - self.state().pos))
        if dist > c.max_move_m:
            return f"move distance {dist:.2f} m exceeds {c.max_move_m} m"
        return None

    @_command
    def fly_to(self, target, yaw: float = 0.0, timeout_s: float | None = None) -> FlightResult:
        """Fly to ``target`` (world, m) with heading ``yaw`` (rad) and hold until settled.

        Invalid targets are rejected without moving.
        """
        if (err := self.validate_target(target)) is not None:
            return FlightResult(FlightStatus.REJECTED, err, self.state())
        timeout = _check_timeout(timeout_s, self.cfg.fly_timeout_s)
        if isinstance(timeout, str):
            return FlightResult(FlightStatus.REJECTED, timeout, self.state())
        try:
            yaw = float(yaw)
        except (TypeError, ValueError):
            return FlightResult(FlightStatus.REJECTED, "yaw must be a number", self.state())
        if not math.isfinite(yaw):
            return FlightResult(FlightStatus.REJECTED, "yaw must be finite", self.state())
        yaw = _wrap(yaw)
        sp = Setpoint(np.asarray(target, dtype=float), yaw)
        tol, vtol, ytol = self.cfg.pos_tol, self.cfg.vel_tol, np.radians(self.cfg.yaw_tol_deg)

        def arrived(s: DroneState, ground: bool) -> bool:
            yaw_err = abs(_wrap(s.rpy[2] - yaw))
            return np.linalg.norm(s.pos - sp.pos) < tol and np.linalg.norm(s.vel) < vtol and yaw_err < ytol

        return self._run(sp, arrived, self.cfg.settle_s, timeout, "reached target")

    @_command
    def land(self, timeout_s: float | None = None) -> FlightResult:
        """Descend vertically at the current x, y; cut motors after touchdown."""
        timeout = _check_timeout(timeout_s, self.cfg.land_timeout_s)
        if isinstance(timeout, str):
            return FlightResult(FlightStatus.REJECTED, timeout, self.state())
        s0 = self.state()
        # Aim below the ground so the descent continues until contact.
        sp = Setpoint(np.array([s0.pos[0], s0.pos[1], -0.2]), float(s0.rpy[2]), v_max_down=self.cfg.land_speed)

        def touched_down(s: DroneState, ground: bool) -> bool:
            return ground and abs(s.vel[2]) < 0.1 and s.pos[2] < 0.05

        r = self._run(sp, touched_down, self.cfg.touchdown_s, timeout, "touched down")
        self.controller.reset()  # landing deliberately winds the integrator toward the ground
        if not r.ok:
            return r
        n = round(self.cfg.motor_off_s / self.dt)
        for _ in range(n):
            self._send(np.zeros(4))
        s = self.state()
        status, msg = FlightStatus.SUCCESS, "landed, motors off"
        if s.tilt > np.radians(10) or s.pos[2] > 0.05:
            status, msg = FlightStatus.CONTROL_ERROR, "unstable after motor cut"
        return FlightResult(
            status, msg, s, r.sim_elapsed_s + n * self.dt, r.control_steps + n, r.max_tilt_deg, r.saturated_steps
        )

    # ------------------------------------------------------------ internals
    # Callers must hold self._lock.

    def _run(
        self,
        sp: Setpoint,
        done: Callable[[DroneState, bool], bool],
        hold_s: float,
        timeout_s: float,
        ok_msg: str,
    ) -> FlightResult:
        s = self.state()
        ground, _ = self._contacts()
        t0 = s.time
        held = 0.0
        steps = sat = 0
        max_tilt = s.tilt

        yaw_ref = float(s.rpy[2])
        max_dyaw = np.radians(self.cfg.yaw_rate_deg_s) * self.dt

        def result(status: FlightStatus, msg: str) -> FlightResult:
            return FlightResult(status, msg, s, s.time - t0, steps, float(np.degrees(max_tilt)), sat)

        while s.time - t0 < timeout_s:
            yaw_ref += float(np.clip(_wrap(sp.yaw - yaw_ref), -max_dyaw, max_dyaw))
            out = self.controller.update(s, replace(sp, yaw=yaw_ref), on_ground=ground)
            self._send(out.mix.thrusts)
            s = self.state()
            ground, other = self._contacts()
            steps += 1
            sat += out.mix.saturated
            tilt = s.tilt
            max_tilt = max(max_tilt, tilt)
            if self.on_step:
                self.on_step(s, sp, out)
            if (fault := self._check(s, tilt, ground, other)) is not None:
                return result(*fault)
            held = held + self.dt if done(s, ground) else 0.0
            if held >= hold_s:
                return result(FlightStatus.SUCCESS, ok_msg)
        return result(FlightStatus.TIMEOUT, f"not done within {timeout_s} s")

    def _send(self, thrusts: np.ndarray) -> None:
        res = self.robot.send_action(
            dict(zip(ACTION_KEYS, map(float, thrusts))), robot_name=ROBOT_NAME, n_substeps=self.cfg.substeps
        )
        if res.get("status") != "success":
            raise RuntimeError(f"send_action failed: {res}")

    def _contacts(self) -> tuple[bool, int | None]:
        """(drone touches ground, id of first non-ground geom the drone touches or None)."""
        d, m = self._d, self._m
        ground, other = False, None
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            mine1 = m.body_rootid[m.geom_bodyid[g1]] == self._root
            mine2 = m.body_rootid[m.geom_bodyid[g2]] == self._root
            if mine1 == mine2:
                continue  # neither is the drone, or a self-contact
            g = g2 if mine1 else g1
            if g == self._ground_gid:
                ground = True
            elif other is None:
                other = g
        return ground, other

    def _check(self, s: DroneState, tilt: float, ground: bool, other: int | None) -> tuple[FlightStatus, str] | None:
        c = self.cfg
        if not s.is_finite():
            return FlightStatus.CONTROL_ERROR, "non-finite state"
        if tilt > np.radians(c.abort_tilt_deg):
            return FlightStatus.CONTROL_ERROR, f"tilt {np.degrees(tilt):.1f} deg exceeds {c.abort_tilt_deg} deg"
        if abs(s.pos[0]) > c.xy_limit or abs(s.pos[1]) > c.xy_limit or s.pos[2] > c.z_limit:
            return FlightStatus.OUT_OF_BOUNDS, f"position {np.round(s.pos, 2).tolist()} outside safety envelope"
        if other is not None:
            name = mujoco.mj_id2name(self._m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}"
            return FlightStatus.COLLISION, f"contact with {name}"
        if ground and (speed := float(np.linalg.norm(s.vel))) > c.hard_contact_speed:
            return FlightStatus.COLLISION, f"hard ground contact at {speed:.2f} m/s"
        return None

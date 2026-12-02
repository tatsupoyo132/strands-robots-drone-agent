"""Flight session: owns the simulation and runs the flight controller policy.

High-level commands (``fly_to``, ``land``) set the policy's setpoint and run
it with Strands Robots ``run_policy`` (unpaced, fixed control rate) until a
per-step supervisor (``stop_when``) reports arrival or a fault, or the step
budget (timeout) runs out. Physics only advances inside these calls, so
agent think-time never enters the control loop.
"""

from __future__ import annotations

import bisect
import functools
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import mujoco
import numpy as np

from drone_agent.avoidance import AvoidancePlanner, AvoidanceStep
from drone_agent.controller import ControllerConfig, ControlOutput, FlightController, Setpoint
from drone_agent.geometry import wrap_angle
from drone_agent.mapping import OccupancyMap
from drone_agent.mixer import Mixer
from drone_agent.policy import FlightControllerPolicy
from drone_agent.sim import (
    ACTION_KEYS,
    ROBOT_NAME,
    body_id,
    body_inertia,
    create_sim,
    wrench_matrix,
)
from drone_agent.safety import NO_CLEARANCE, Clearance, ClearanceMonitor, closer
from drone_agent.sensors import ObstacleScan, RaycastSensor
from drone_agent.state import DroneState


class FlightStatus(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    COLLISION = "collision"
    CONTROL_ERROR = "control_error"
    OUT_OF_BOUNDS = "out_of_bounds"
    REJECTED = "rejected"
    # The onboard avoidance could not get closer to the target; the drone
    # hovers where it stopped. Not a fault: the next command is accepted.
    OBSTACLE_STOP = "obstacle_stop"


# Outcomes that block further commands until reset().
FAULT_STATUSES = {FlightStatus.COLLISION, FlightStatus.CONTROL_ERROR, FlightStatus.OUT_OF_BOUNDS}


@dataclass(frozen=True)
class FlightConfig:
    substeps: int = 2  # physics steps per control step (0.002 s * 2 -> 250 Hz)
    # Safety envelope (world frame, metres). Ground drawn 30 m x 30 m (see
    # FlightSession.ground_half_size); a MuJoCo plane collides without bounds.
    xy_limit: float = 12.5
    z_limit: float = 9.0
    abort_tilt_deg: float = 60.0
    hard_contact_speed: float = 0.5  # m/s; ground contact faster than this is a crash
    # Accepted fly_to targets: inside the envelope with margin.
    target_xy_limit: float = 12.0
    target_z_min: float = 0.2
    target_z_max: float = 8.0
    # Arrival criteria for fly_to.
    pos_tol: float = 0.1  # m
    vel_tol: float = 0.15  # m/s
    yaw_tol_deg: float = 5.0
    # Yaw reference slews at this rate so the attitude error stays small
    # (the SO(3) error vanishes at 180 deg and large yaw steps saturate the mixer).
    yaw_rate_deg_s: float = 45.0
    settle_s: float = 0.5
    # fly_to time limit, from the time the move should take at the speed
    # limits (see FlightSession.expected_move_s):
    #   timeout = timeout_factor * expected + timeout_margin_s  (+ hold time)
    move_overhead_s: float = 1.5  # acceleration, deceleration and settling
    timeout_factor: float = 2.0
    timeout_margin_s: float = 5.0
    max_hold_s: float = 30.0  # longest hold after arriving
    # Obstacle sensor -> 3D map, while physics runs (design.md §2.4). A scan plus
    # map update costs about 70-80 ms of wall time.
    scan_hz: float = 5.0
    # Obstacle avoidance gives up (obstacle_stop, design.md §3.1) when, while
    # detouring, the closest the drone has come to the target improved by
    # less than stuck_min_gain_m over the last stuck_window_s.
    stuck_window_s: float = 5.0
    stuck_min_gain_m: float = 0.5
    stop_settle_timeout_s: float = 5.0  # braking to a hover after obstacle_stop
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
    # Obstacle avoidance decisions during the command: counts per mode
    # ("direct", "detour", "blocked"). For logs; not part of to_dict().
    avoidance: dict = field(default_factory=dict)
    # obstacle_stop only: {"reason": "no_progress", "remaining_m": distance to the target}.
    stuck: dict | None = None
    # Closest true approach to an obstacle during the command (checks the
    # avoidance; true values, so not part of to_dict()).
    clearance: Clearance = NO_CLEARANCE

    @property
    def ok(self) -> bool:
        return self.status is FlightStatus.SUCCESS

    def to_dict(self) -> dict:
        """What the decision maker gets back (design.md §4). Control internals are in internal_dict()."""
        return {
            "status": self.status.value,
            "message": self.message,
            "final_state": self.final_state.to_dict(),
            "sim_elapsed_s": round(self.sim_elapsed_s, 3),
            **({"stuck": self.stuck} if self.stuck is not None else {}),
        }

    def internal_dict(self) -> dict:
        """Kept for the log only: control internals, avoidance decisions, true closest approach."""
        return {
            "control_steps": self.control_steps,
            "max_tilt_deg": round(self.max_tilt_deg, 2),
            "saturated_steps": self.saturated_steps,
            "avoidance": dict(self.avoidance),
            "clearance": self.clearance.to_dict(),
        }


StepCallback = Callable[[DroneState, Setpoint, ControlOutput], None]  # (state after step, commanded setpoint, control output)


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


class _Supervisor:
    """``stop_when`` hook for ``run_policy``: fault detection, arrival check and logging.

    PolicyRunner evaluates it after every applied action (and once before the
    first one, which is ignored). Returning True ends the rollout; exceptions
    are kept and re-raised by the session because PolicyRunner swallows them.
    """

    def __init__(
        self,
        session: FlightSession,
        sp: Setpoint,
        done: Callable[[DroneState, bool], bool],
        hold_s: float,
        ok_msg: str,
        s0: DroneState,
        avoid_goal: np.ndarray | None = None,
    ):
        self.session = session
        self.sp = sp  # setpoint currently handed to the controller (moved by the avoidance)
        self.avoid_goal = avoid_goal  # final goal while avoiding, None when not avoiding
        self.avoidance: dict[str, int] = {}
        self.last_step: AvoidanceStep | None = None
        # Progress towards the goal while avoiding: (sim time, closest distance so far).
        self.progress: list[tuple[float, float]] = []
        self.stuck: dict | None = None
        self.clearance = NO_CLEARANCE
        self.done = done
        self.hold_s = hold_s
        self.ok_msg = ok_msg
        self.state = s0
        self.seen = session.policy.steps
        self.steps = 0
        self.saturated = 0
        self.max_tilt = s0.tilt
        self.held = 0.0
        self.outcome: tuple[FlightStatus, str] | None = None
        self.error: BaseException | None = None

    def __call__(self, _sim) -> bool:
        sess = self.session
        policy = sess.policy
        if policy.steps == self.seen:
            return False  # no new action since the last evaluation (pre-run check)
        self.seen = policy.steps
        if policy.error is not None:
            return True  # re-raised by FlightSession._run_policy
        try:
            s = self.state = DroneState.from_mujoco(sess._d)
            if s.time >= sess._next_scan_t:
                sess._scan()
                if self.avoid_goal is not None:
                    self.steer(s.pos, s.time)
                    if self.stuck is not None:
                        c = sess.cfg
                        self.outcome = (
                            FlightStatus.OBSTACLE_STOP,
                            f"stopped: no progress towards the target for {c.stuck_window_s:g} s (avoiding obstacles)",
                        )
                        return True
            ground, other = sess._contacts()
            sess._ground = ground
            self.steps += 1
            out = policy.last_output
            if out is None:
                self.outcome = (FlightStatus.CONTROL_ERROR, "no control output during flight")
                return True
            self.saturated += out.mix.saturated
            c = sess.clearance_monitor.measure(s.pos, s.time)
            if c.distance_m < self.clearance.distance_m:
                self.clearance = c
            tilt = s.tilt
            self.max_tilt = max(self.max_tilt, tilt)
            if sess.on_step:
                sess.on_step(s, self.sp, out)
            if sess.recorder is not None:
                sess.recorder.on_step(s.time, s.pos, s.vel, float(s.rpy[2]))
            if (fault := sess._check(s, tilt, ground, other)) is not None:
                self.outcome = fault
                return True
            self.held = self.held + sess.dt if self.done(s, ground) else 0.0
            if self.held >= self.hold_s:
                self.outcome = (FlightStatus.SUCCESS, self.ok_msg)
                return True
            return False
        except BaseException as e:
            self.error = e
            return True

    def steer(self, pos: np.ndarray, t: float) -> None:
        """Re-plan with the latest map, move the controller's position setpoint, and check progress.

        Sets ``self.stuck`` when the drone is detouring and the closest it has
        come to the goal improved by less than ``stuck_min_gain_m`` over the
        last ``stuck_window_s`` (design.md §3.1). While the way to the goal is
        free ("direct") the controller flies straight at it, so slow final
        approach, turning in place and holding never count as stuck.
        """
        sess, c = self.session, self.session.cfg
        step = sess.avoider.plan(sess.map, pos, self.avoid_goal)
        sess.policy.set_position(step.setpoint)
        self.sp = replace(self.sp, pos=step.setpoint)
        self.avoidance[step.mode] = self.avoidance.get(step.mode, 0) + 1
        self.last_step = step

        dist = float(np.linalg.norm(self.avoid_goal - pos))
        best = min(dist, self.progress[-1][1]) if self.progress else dist
        self.progress.append((t, best))
        t0 = self.progress[0][0]
        if step.mode == "direct" or t - t0 < c.stuck_window_s:
            return
        # Closest distance as of stuck_window_s ago (the last record at or before then).
        times = [p[0] for p in self.progress]
        k = bisect.bisect_right(times, t - c.stuck_window_s) - 1
        if self.progress[k][1] - best < c.stuck_min_gain_m:
            self.stuck = {"reason": "no_progress", "remaining_m": round(dist, 2)}


class FlightSession:
    """Single drone in a Strands Robots MuJoCo simulation.

    Thread-safe: commands are serialized; a command issued while another is
    running is rejected instead of queued. After a collision, control error
    or bounds violation the session must be reset before flying again.
    """

    def __init__(
        self,
        config: FlightConfig | None = None,
        on_step: StepCallback | None = None,
        viewer: bool = False,
        realtime: bool | None = None,
        objects: Sequence[Mapping[str, Any]] = (),
        ground_half_size: float | None = 15.0,
    ):
        """
        Args:
            objects: static scene objects added before the yaw gear patch
                (see :func:`drone_agent.sim.create_sim`).
            ground_half_size: drawn half-size of the ground plane [m] (default
                15 m: 30 m x 30 m, matching the flight area); set before the
                viewer opens (see :func:`drone_agent.sim.create_sim`). ``None``
                keeps the model's own size (5 m).
            viewer: open the interactive MuJoCo viewer (needs a display;
                on WSL2 this uses WSLg). The camera follows the drone.
            realtime: pace the control loop to wall-clock time so motion is
                watchable. Defaults to ``viewer``. Physics results are the
                same either way; only wall-clock duration changes.
        """
        self.cfg = config or FlightConfig()
        self.on_step = on_step
        self.realtime = viewer if realtime is None else realtime
        # Build the whole scene before reading mj_model: add_object recompiles
        # the model, so references taken earlier would go stale.
        self.robot = create_sim(objects=objects, ground_half_size=ground_half_size)
        m, d = self.robot.mj_model, self.robot.mj_data
        self._m, self._d = m, d
        self._bid = body_id(m)
        self._root = m.body_rootid[self._bid]
        self._ground_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        # The policy emits thrusts in ACTION_KEYS order (= wrench_matrix columns),
        # so the robot's action keys must match it exactly; fail fast otherwise.
        keys = tuple(self.robot.robot_action_keys(ROBOT_NAME))
        if keys != ACTION_KEYS:
            raise RuntimeError(f"expected action keys {ACTION_KEYS}, robot has {keys}")
        ranges = self.robot.actuator_ranges(ROBOT_NAME)
        f_min = max(ranges[k][0] for k in ACTION_KEYS)
        f_max = min(ranges[k][1] for k in ACTION_KEYS)
        mixer = Mixer(wrench_matrix(m, d), float(f_min), float(f_max))
        self.dt = m.opt.timestep * self.cfg.substeps
        self.controller = FlightController(
            mixer, float(m.body_subtreemass[self._bid]), body_inertia(m), self.dt, self.cfg.controller
        )
        self.policy = FlightControllerPolicy(
            self.controller,
            self.dt,
            np.radians(self.cfg.yaw_rate_deg_s),
            # Ground contact as last computed by the supervisor (after the
            # previous step), so contacts are scanned once per step.
            ground_contact=lambda: self._ground,
            clock=lambda: float(self._d.time),
        )
        self._ground = False
        # Optional video of the flight (recording.FlightRecorder): called at every control step.
        self.recorder = None
        # Onboard sensing and 3D map (design.md §2.4): scanned at cfg.scan_hz
        # while a flight command runs, and once on reset.
        self.sensor = RaycastSensor()
        self.map = OccupancyMap()
        self.last_scan: ObstacleScan | None = None
        self._next_scan_t = -np.inf
        self.scan_wall_s = 0.0  # total wall time spent scanning and mapping
        # Onboard obstacle avoidance (design.md §3.1): steers fly_to at each map update.
        self.avoider = AvoidancePlanner()
        # True clearance to obstacles, recorded to check the avoidance (safety.py).
        mujoco.mj_forward(m, d)  # geom poses of the freshly built scene
        self.clearance_monitor = ClearanceMonitor(m, d, self._root)
        self.trial_clearance = NO_CLEARANCE  # closest approach since the last reset()
        self._lock = threading.Lock()
        self._fault: str | None = None
        self._viewer_threads: list[threading.Thread] = []
        if viewer:
            self._open_viewer()
        self.reset()

    # ------------------------------------------------------------------ API

    def close(self) -> None:
        self.robot.close_viewer()
        # close_viewer() only signals the viewer thread; cleanup() while it is
        # still tearing down GLFW segfaults, so wait for the thread to finish.
        for t in self._viewer_threads:
            t.join(timeout=5)
        self.robot.cleanup()

    def state(self) -> DroneState:
        # get_robot_state() reads the base pose and velocities in one engine
        # critical section, so they stay consistent even while a command runs
        # on another thread. Its json carries no sim time, so time is read
        # separately and may lag by one physics step in that concurrent case.
        res = self.robot.get_robot_state(ROBOT_NAME)
        if res.get("status") != "success":
            raise RuntimeError(f"get_robot_state failed: {res.get('content')}")
        payload = next(b["json"] for b in res["content"] if "json" in b)
        return DroneState.from_robot_state(payload["base"], float(self._d.time))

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
            self.policy.cut_motors()
            self._fault = None
            self.trial_clearance = NO_CLEARANCE
            self.map.reset()
            self.scan_wall_s = 0.0
            self._scan()  # what the drone sees on the pad before any command
            self._sync_viewer()  # show the teleported pose before the next step
            return self.state()

    def _scan(self) -> ObstacleScan:
        """Measure with the obstacle sensor from the drone's position and update the map.

        The sensor is placed at the true body position (B-2, the position
        estimate error, is on hold: design.md §2.4).
        """
        t0 = time.perf_counter()
        scan = self.sensor.scan(self._m, self._d, self._d.qpos[0:3].copy(), self._bid)
        self.map.update(scan)
        self.last_scan = scan
        self._next_scan_t = float(self._d.time) + 1.0 / self.cfg.scan_hz
        self.scan_wall_s += time.perf_counter() - t0
        return scan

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
        return None

    def expected_move_s(self, target, yaw: float) -> float:
        """Time a move to ``target`` / ``yaw`` should take at the controller's speed limits.

        The slowest of horizontal travel, climb or descent, and yaw slew,
        plus ``move_overhead_s`` for accelerating, decelerating and settling.
        """
        c, cc = self.cfg, self.cfg.controller
        s = self.state()
        d = np.asarray(target, dtype=float) - s.pos
        horizontal = float(np.linalg.norm(d[:2])) / cc.v_max_xy
        vertical = d[2] / cc.v_max_up if d[2] > 0 else -d[2] / cc.v_max_down
        turn = abs(math.degrees(wrap_angle(yaw - s.rpy[2]))) / c.yaw_rate_deg_s
        return max(horizontal, vertical, turn) + c.move_overhead_s

    def move_timeout_s(self, target, yaw: float) -> float:
        """fly_to time limit for reaching ``target`` (the hold time is added separately)."""
        return self.cfg.timeout_factor * self.expected_move_s(target, yaw) + self.cfg.timeout_margin_s

    @_command
    def fly_to(
        self, target, yaw: float | None = None, hold_s: float = 0.0, timeout_s: float | None = None
    ) -> FlightResult:
        """Fly to ``target`` (world, m), turning to ``yaw`` (rad) on the way, and settle.

        Args:
            yaw: heading to turn to while moving; ``None`` keeps the current one.
            hold_s: after settling, stay at the target with that heading this long.
            timeout_s: time limit for reaching the target; ``None`` derives it
                from the move (``move_timeout_s``). The hold is not counted in it.

        Invalid inputs are rejected without moving.
        """
        if (err := self.validate_target(target)) is not None:
            return FlightResult(FlightStatus.REJECTED, err, self.state())
        if yaw is None:
            yaw = float(self.state().rpy[2])
        try:
            yaw = float(yaw)
            hold = float(hold_s)
        except (TypeError, ValueError):
            return FlightResult(FlightStatus.REJECTED, "yaw and hold_s must be numbers", self.state())
        if not math.isfinite(yaw):
            return FlightResult(FlightStatus.REJECTED, "yaw must be finite", self.state())
        if not (math.isfinite(hold) and 0.0 <= hold <= self.cfg.max_hold_s):
            return FlightResult(FlightStatus.REJECTED, f"hold_s must be within [0, {self.cfg.max_hold_s}] s", self.state())
        yaw = wrap_angle(yaw)
        timeout = _check_timeout(timeout_s, self.move_timeout_s(target, yaw))
        if isinstance(timeout, str):
            return FlightResult(FlightStatus.REJECTED, timeout, self.state())
        sp = Setpoint(np.asarray(target, dtype=float), yaw)
        tol, vtol, ytol = self.cfg.pos_tol, self.cfg.vel_tol, np.radians(self.cfg.yaw_tol_deg)

        def arrived(s: DroneState, ground: bool) -> bool:
            yaw_err = abs(wrap_angle(s.rpy[2] - yaw))
            return np.linalg.norm(s.pos - sp.pos) < tol and np.linalg.norm(s.vel) < vtol and yaw_err < ytol

        r = self._run(sp, arrived, self.cfg.settle_s, timeout, f"reached target (time limit {timeout:.1f} s)", avoid=True)
        if r.status is FlightStatus.OBSTACLE_STOP:
            return self._brake_after_stop(r, sp.pos)
        if not r.ok or hold <= 0.0:
            return r
        # Hold: keep tracking the same setpoint; faults are still checked every step.
        h = self._run(sp, lambda s, ground: True, hold, hold + 1.0, f"reached target and held {hold:g} s", avoid=True)
        return FlightResult(
            h.status,
            h.message,
            h.final_state,
            r.sim_elapsed_s + h.sim_elapsed_s,
            r.control_steps + h.control_steps,
            max(r.max_tilt_deg, h.max_tilt_deg),
            r.saturated_steps + h.saturated_steps,
            {k: r.avoidance.get(k, 0) + h.avoidance.get(k, 0) for k in {*r.avoidance, *h.avoidance}},
            clearance=closer(r.clearance, h.clearance),
        )

    def _brake_after_stop(self, r: FlightResult, target: np.ndarray) -> FlightResult:
        """After obstacle_stop: hold the stop position and current heading until the drone is still.

        ``stuck.remaining_m`` is updated to where the drone came to rest.
        """
        s = r.final_state
        vtol = self.cfg.vel_tol
        b = self._run(
            Setpoint(s.pos.copy(), float(s.rpy[2])),
            lambda st, ground: float(np.linalg.norm(st.vel)) < vtol,
            self.cfg.settle_s,
            self.cfg.stop_settle_timeout_s,
            "hovering",
        )
        if b.status in FAULT_STATUSES:  # e.g. drifted into something while braking
            return b
        msg = r.message if b.ok else f"{r.message}; still moving after {self.cfg.stop_settle_timeout_s:g} s of braking"
        return FlightResult(
            FlightStatus.OBSTACLE_STOP,
            msg,
            b.final_state,
            r.sim_elapsed_s + b.sim_elapsed_s,
            r.control_steps + b.control_steps,
            max(r.max_tilt_deg, b.max_tilt_deg),
            r.saturated_steps + b.saturated_steps,
            r.avoidance,
            {**(r.stuck or {}), "remaining_m": round(float(np.linalg.norm(target - b.final_state.pos)), 2)},
            closer(r.clearance, b.clearance),
        )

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
        self.policy.cut_motors()
        if n > 0:
            self._run_policy(n, stop_when=None, instruction="motors off")
        s = self.state()
        status, msg = FlightStatus.SUCCESS, "landed, motors off"
        if s.tilt > np.radians(10) or s.pos[2] > 0.05:
            status, msg = FlightStatus.CONTROL_ERROR, "unstable after motor cut"
        return FlightResult(
            status,
            msg,
            s,
            r.sim_elapsed_s + n * self.dt,
            r.control_steps + n,
            r.max_tilt_deg,
            r.saturated_steps,
            clearance=r.clearance,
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
        avoid: bool = False,
    ) -> FlightResult:
        """Track ``sp`` with the policy until ``done`` holds for ``hold_s``, a fault, or timeout.

        With ``avoid``, ``sp.pos`` is the final goal and the obstacle avoidance
        moves the controller's position setpoint at every map update
        (``done`` still sees the drone against the goal).
        """
        s0 = self.state()
        self._ground = self._contacts()[0]
        self.policy.track(sp, current_yaw=float(s0.rpy[2]))
        sup = _Supervisor(self, sp, done, hold_s, ok_msg, s0, avoid_goal=sp.pos.copy() if avoid else None)
        if avoid:
            self.avoider.reset()
            sup.steer(s0.pos, s0.time)  # with the map as it is now, before the first step
        n_steps = max(1, math.ceil(timeout_s / self.dt - 1e-9))
        self._run_policy(n_steps, stop_when=sup, instruction=ok_msg)
        if sup.error is not None:
            raise sup.error
        self.trial_clearance = closer(self.trial_clearance, sup.clearance)
        status, msg = sup.outcome or (FlightStatus.TIMEOUT, f"not done within {timeout_s} s")
        s = sup.state
        return FlightResult(
            status,
            msg,
            s,
            s.time - s0.time,
            sup.steps,
            float(np.degrees(sup.max_tilt)),
            sup.saturated,
            sup.avoidance,
            sup.stuck if status is FlightStatus.OBSTACLE_STOP else None,
            sup.clearance,
        )

    def _check_model(self) -> None:
        """Refuse to fly on a model recompiled after this session was created.

        A recompile (e.g. ``add_object`` after construction) replaces
        ``robot.mj_model``, leaving this session's references stale, and
        reverts the yaw gear patch, leaving yaw uncontrollable without any
        other error. Scene objects must be passed to the constructor instead.
        """
        if self.robot.mj_model is not self._m:
            raise RuntimeError("the MuJoCo model was recompiled after FlightSession was created; "
                               "pass scene objects to FlightSession(objects=...) instead")

    def _run_policy(self, n_steps: int, stop_when: Callable | None, instruction: str) -> dict:
        """Run the flight controller policy through Strands Robots for at most ``n_steps`` control steps."""
        self._check_model()
        res = self.robot.run_policy(
            robot_name=ROBOT_NAME,
            policy_object=self.policy,
            instruction=instruction,
            n_steps=n_steps,
            control_frequency=round(1.0 / self.dt, 9),
            control_substeps=self.cfg.substeps,
            action_horizon=1,
            # Unpaced unless watching: sim time is decoupled from wall time.
            fast_mode=not self.realtime,
            stop_when=stop_when,
        )
        if (e := self.policy.take_error()) is not None:
            raise e
        if res.get("status") != "success":
            raise RuntimeError(f"run_policy failed: {res.get('content')}")
        return res

    def _open_viewer(self) -> None:
        before = set(threading.enumerate())
        res = self.robot.open_viewer()
        self._viewer_threads = [t for t in threading.enumerate() if t not in before]
        if res.get("status") != "success":
            raise RuntimeError(f"open_viewer failed (is a display available?): {res.get('content')}")
        # The engine syncs the viewer on every send_action; additionally make
        # the camera track the drone. _viewer_handle is the engine's
        # mujoco.viewer handle (no public accessor in strands-robots 0.5.3).
        handle = getattr(self.robot, "_viewer_handle", None)
        if handle is not None:
            with handle.lock():
                handle.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                handle.cam.trackbodyid = self._bid
                handle.cam.distance = 4.0
                handle.cam.elevation = -20.0
                handle.cam.azimuth = 135.0

    def _sync_viewer(self) -> None:
        handle = getattr(self.robot, "_viewer_handle", None)
        if handle is not None:
            handle.sync()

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

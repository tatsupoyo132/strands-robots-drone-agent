"""Deterministic flight controller for the Skydio X2.

Cascade:
    position P  -> velocity setpoint (speed-limited)
    velocity PI -> acceleration command (tilt / climb limited)
    acceleration + yaw -> desired attitude R_d and collective thrust T
    geometric attitude PD on SO(3) -> body torque tau
    mixer -> rotor thrusts

The controller holds no reference to the simulator; it maps a DroneState
and a setpoint to rotor thrusts, so it can be unit-tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drone_agent.mixer import Mixer, MixerOutput
from drone_agent.state import DroneState

G = 9.81


def _vec(*v: float):
    return field(default_factory=lambda: np.array(v, dtype=float))


@dataclass(frozen=True, eq=False)
class ControllerConfig:
    # Position loop: v_sp = kp_pos * (p_ref - p), then speed limits.
    kp_pos: np.ndarray = _vec(1.2, 1.2, 1.5)
    v_max_xy: float = 1.0  # m/s
    v_max_up: float = 0.8  # m/s
    v_max_down: float = 0.5  # m/s
    # Velocity loop: a = kp_vel * e_v + ki_vel * integral(e_v).
    kp_vel: np.ndarray = _vec(3.0, 3.0, 4.0)
    ki_vel: np.ndarray = _vec(0.5, 0.5, 1.0)
    i_limit: float = 2.0  # m/s^2, per-axis clamp on the integral contribution
    # Acceleration limits.
    max_tilt_deg: float = 25.0
    a_max_up: float = 4.0  # m/s^2
    a_max_down: float = 4.0  # m/s^2
    # Attitude loop natural frequency [rad/s] and damping ratio per body axis.
    att_wn: np.ndarray = _vec(12.0, 12.0, 4.0)
    att_zeta: float = 0.9


@dataclass(frozen=True)
class Setpoint:
    pos: np.ndarray  # world [m]
    yaw: float = 0.0  # rad
    v_max_down: float | None = None  # optional override (e.g. slow landing)


@dataclass(frozen=True)
class ControlOutput:
    mix: MixerOutput
    thrust_cmd: float  # requested collective thrust [N]
    torque_cmd: np.ndarray  # requested body torque [Nm]
    acc_cmd: np.ndarray  # world acceleration command [m/s^2]
    vel_sp: np.ndarray  # world velocity setpoint [m/s]


def _vee(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


class FlightController:
    def __init__(self, mixer: Mixer, mass: float, inertia: np.ndarray, dt: float, config: ControllerConfig | None = None):
        self.mixer = mixer
        self.mass = mass
        self.J = inertia
        self.dt = dt
        self.cfg = config or ControllerConfig()
        wn = self.cfg.att_wn
        self._kR = wn**2
        self._kW = 2 * self.cfg.att_zeta * wn
        self._tan_tilt = np.tan(np.radians(self.cfg.max_tilt_deg))
        self._i_vel = np.zeros(3)
        self._last_saturated = False

    def reset(self) -> None:
        self._i_vel[:] = 0.0
        self._last_saturated = False

    def limit_velocity(self, v: np.ndarray, sp: Setpoint) -> np.ndarray:
        """Clamp a world velocity setpoint to the horizontal / climb / descent limits."""
        c = self.cfg
        v = np.array(v, dtype=float)
        n_xy = np.linalg.norm(v[:2])
        if n_xy > c.v_max_xy:
            v[:2] *= c.v_max_xy / n_xy
        v_down = c.v_max_down if sp.v_max_down is None else sp.v_max_down
        v[2] = np.clip(v[2], -v_down, c.v_max_up)
        return v

    def velocity_setpoint(self, s: DroneState, sp: Setpoint) -> np.ndarray:
        """Position P loop: velocity toward ``sp.pos`` with speed limits (a straight line)."""
        return self.limit_velocity(self.cfg.kp_pos * (sp.pos - s.pos), sp)

    def update(
        self, s: DroneState, sp: Setpoint, on_ground: bool = False, vel_sp: np.ndarray | None = None
    ) -> ControlOutput:
        """Compute rotor thrusts.

        Args:
            on_ground: the drone is touching the ground. Together with mixer
                saturation on the previous step, this freezes the velocity
                integrator (anti-windup).
            vel_sp: velocity setpoint that replaces the position loop output
                (e.g. after obstacle avoidance). Speed limits still apply.
        """
        c = self.cfg

        # Position -> velocity setpoint with speed limits.
        v_sp = self.velocity_setpoint(s, sp) if vel_sp is None else self.limit_velocity(vel_sp, sp)

        # Velocity -> acceleration (PI with clamped integral).
        e_v = v_sp - s.vel
        if not (on_ground or self._last_saturated):
            self._i_vel = np.clip(self._i_vel + c.ki_vel * e_v * self.dt, -c.i_limit, c.i_limit)
        a = c.kp_vel * e_v + self._i_vel
        a[2] = np.clip(a[2], -c.a_max_down, c.a_max_up)
        a_xy_max = (G + a[2]) * self._tan_tilt  # keeps tilt <= max_tilt
        n_xy = np.linalg.norm(a[:2])
        if n_xy > a_xy_max:
            a[:2] *= a_xy_max / n_xy

        # Acceleration + yaw -> desired attitude and collective thrust.
        F = self.mass * (a + np.array([0.0, 0.0, G]))
        b3d = F / np.linalg.norm(F)
        b1c = np.array([np.cos(sp.yaw), np.sin(sp.yaw), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])
        R = s.rotation
        T = float(F @ R[:, 2])

        # Geometric attitude PD (Lee et al. 2010), gains scaled by inertia.
        e_R = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        w = s.ang_vel
        tau = self.J @ (-self._kR * e_R - self._kW * w) + np.cross(w, self.J @ w)

        mix = self.mixer.mix(max(T, 0.0), tau)
        self._last_saturated = mix.saturated
        return ControlOutput(mix, T, tau, a, v_sp)

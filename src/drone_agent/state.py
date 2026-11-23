"""Typed drone state read from MuJoCo.

Conventions (all SI units):
    world frame : MuJoCo world, z up, origin on the ground plane
    pos         : body origin in world frame [m] (z = 0 when resting on ground)
    quat        : body orientation, [w, x, y, z], body -> world
    vel         : linear velocity of the body origin, world frame [m/s]
    ang_vel     : angular velocity, body frame [rad/s]
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


@dataclass(frozen=True)
class DroneState:
    time: float
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    ang_vel: np.ndarray

    @classmethod
    def from_mujoco(cls, data: mujoco.MjData) -> DroneState:
        # Free joint layout: qpos = [pos(3), quat(4)], qvel = [lin vel world(3), ang vel body(3)]
        return cls(
            time=float(data.time),
            pos=data.qpos[0:3].copy(),
            quat=data.qpos[3:7].copy(),
            vel=data.qvel[0:3].copy(),
            ang_vel=data.qvel[3:6].copy(),
        )

    @classmethod
    def from_observation(cls, obs: dict, time: float) -> DroneState:
        """From a Strands Robots observation (``robot.get_observation``).

        ``base_lin_vel`` is world frame and ``base_ang_vel`` body frame (the
        free-joint qvel), matching :meth:`from_mujoco`.
        """
        return cls(
            time=float(time),
            pos=np.asarray(obs["base_pos"], dtype=float),
            quat=np.asarray(obs["base_quat"], dtype=float),
            vel=np.asarray(obs["base_lin_vel"], dtype=float),
            ang_vel=np.asarray(obs["base_ang_vel"], dtype=float),
        )

    @classmethod
    def from_robot_state(cls, base: dict, time: float) -> DroneState:
        """From the ``base`` entry of ``robot.get_robot_state()``'s json payload.

        ``linear_velocity`` is world frame and ``angular_velocity`` body frame
        (the free-joint qvel), matching :meth:`from_mujoco`.
        """
        return cls(
            time=float(time),
            pos=np.asarray(base["position"], dtype=float),
            quat=np.asarray(base["quaternion"], dtype=float),
            vel=np.asarray(base["linear_velocity"], dtype=float),
            ang_vel=np.asarray(base["angular_velocity"], dtype=float),
        )

    @property
    def rotation(self) -> np.ndarray:
        """3x3 rotation matrix, body -> world."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.quat)
        return R.reshape(3, 3)

    @property
    def rpy(self) -> np.ndarray:
        """[roll, pitch, yaw] in radians (ZYX convention)."""
        w, x, y, z = self.quat
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array([roll, pitch, yaw])

    @property
    def tilt(self) -> float:
        """Angle between body z axis and world z axis [rad]."""
        return float(np.arccos(np.clip(self.rotation[2, 2], -1.0, 1.0)))

    def is_finite(self) -> bool:
        return bool(np.all(np.isfinite(np.concatenate([self.pos, self.quat, self.vel, self.ang_vel]))))

    def to_dict(self, digits: int = 3) -> dict:
        """Compact structured summary for logs and the agent."""
        r = lambda v: [round(float(x), digits) for x in v]  # noqa: E731
        return {
            "time_s": round(self.time, digits),
            "position_m": r(self.pos),
            "velocity_mps": r(self.vel),
            "rpy_deg": r(np.degrees(self.rpy)),
            "ang_vel_radps": r(self.ang_vel),
        }

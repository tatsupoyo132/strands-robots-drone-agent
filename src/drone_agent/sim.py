"""Skydio X2 simulation loading and model corrections.

Always obtain the simulation through :func:`create_sim` so the yaw gear
correction is applied before any physics step.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from strands_robots import Robot

ROBOT_NAME = "skydio_x2"
BODY_NAME = f"{ROBOT_NAME}/x2"
ACTION_KEYS = ("thrust1", "thrust2", "thrust3", "thrust4")  # send_action() keys
ACTUATOR_NAMES = tuple(f"{ROBOT_NAME}/{k}" for k in ACTION_KEYS)  # MuJoCo names

# Yaw reaction-torque coefficient per newton of thrust (|gear[5]| in x2.xml).
YAW_GEAR = 0.0201

# Corrected yaw signs: diagonal rotor pairs (1,3) and (2,4) share a sign.
# Menagerie x2.xml uses (-, +, +, -), which equals the roll pattern and
# makes the thrust -> [T, tau_x, tau_y, tau_z] map rank 3.
YAW_SIGNS = np.array([-1.0, 1.0, -1.0, 1.0])


@dataclass(frozen=True)
class Obstacle:
    """Static obstacle added with ``Robot.add_object``.

    ``size`` is the full extent in metres (Strands Robots convention, not
    MuJoCo half-sizes): box [x, y, z]; cylinder [diameter, 0, height].
    ``position`` is the centre of the object.
    """

    name: str
    shape: str
    position: tuple[float, float, float]
    size: tuple[float, float, float]
    color: tuple[float, float, float, float] = (0.6, 0.6, 0.65, 1.0)

    def to_dict(self) -> dict:
        return {"name": self.name, "shape": self.shape, "position": list(self.position), "size": list(self.size)}


def create_sim(fix_gear: bool = True, obstacles: Sequence[Obstacle] = ()) -> Robot:
    """Create the Skydio X2 simulation via Strands Robots.

    Args:
        fix_gear: Apply :func:`fix_yaw_gear`. Only ``scripts/inspect_model.py``
            passes ``False`` to show the uncorrected model.
        obstacles: static objects to add to the scene.

    ``add_object`` recompiles the model (new ``mj_model``) and drops the gear
    patch, so all objects are added first and the patch is applied last.
    The patch lives on the ``MjModel`` and survives ``robot.reset()``.
    """
    robot = Robot(name=ROBOT_NAME, mode="sim")
    for ob in obstacles:
        res = robot.add_object(
            ob.name, shape=ob.shape, position=list(ob.position), size=list(ob.size), color=list(ob.color), is_static=True
        )
        if res.get("status") != "success":
            raise RuntimeError(f"add_object({ob.name}) failed: {res.get('content')}")
    if fix_gear:
        fix_yaw_gear(robot.mj_model)
    return robot


def actuator_ids(model: mujoco.MjModel) -> np.ndarray:
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES]
    if min(ids) < 0:
        raise RuntimeError(f"actuators not found: {ACTUATOR_NAMES}")
    return np.array(ids)


def body_id(model: mujoco.MjModel) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BODY_NAME)
    if bid < 0:
        raise RuntimeError(f"body not found: {BODY_NAME}")
    return bid


def fix_yaw_gear(model: mujoco.MjModel) -> None:
    """Patch actuator yaw gear in place so yaw is controllable independently of roll."""
    for sign, aid in zip(YAW_SIGNS, actuator_ids(model)):
        model.actuator_gear[aid, 5] = sign * YAW_GEAR


def wrench_matrix(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """4x4 map from rotor thrusts [f1..f4] to body-frame [T, tau_x, tau_y, tau_z].

    Computed from the model's site positions and gear relative to the body
    CoM, so it reflects whatever gear is currently set.
    """
    mujoco.mj_forward(model, data)
    bid = body_id(model)
    R = data.xmat[bid].reshape(3, 3)
    com = data.xipos[bid]
    A = np.zeros((4, 4))
    for col, aid in enumerate(actuator_ids(model)):
        sid = model.actuator_trnid[aid, 0]
        gear = model.actuator_gear[aid]
        r_body = R.T @ (data.site_xpos[sid] - com)
        s_R = R.T @ data.site_xmat[sid].reshape(3, 3)  # site frame -> body frame
        force = s_R @ gear[:3]
        torque = s_R @ gear[3:] + np.cross(r_body, force)
        A[:, col] = [force[2], *torque]
    return A


def body_inertia(model: mujoco.MjModel) -> np.ndarray:
    """3x3 inertia tensor about the CoM, expressed in the body frame.

    ``model.body_inertia`` is diagonal in the principal frame (``body_iquat``),
    whose axes are permuted relative to the X2 body axes.
    """
    bid = body_id(model)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body_iquat[bid])
    R = R.reshape(3, 3)
    return R @ np.diag(model.body_inertia[bid]) @ R.T


def hover_thrust(model: mujoco.MjModel) -> float:
    """Total thrust [N] that balances gravity."""
    return float(model.body_subtreemass[body_id(model)] * -model.opt.gravity[2])

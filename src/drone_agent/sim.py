"""Skydio X2 simulation loading and model corrections.

Always obtain the simulation through :func:`create_sim` so the yaw gear
correction is applied before any physics step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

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


def create_sim(
    fix_gear: bool = True,
    objects: Sequence[Mapping[str, Any]] = (),
    ground_half_size: float | None = None,
) -> Robot:
    """Create the Skydio X2 simulation via Strands Robots.

    Args:
        fix_gear: Apply :func:`fix_yaw_gear`. Only ``scripts/inspect_model.py``
            passes ``False`` to show the uncorrected model.
        objects: Static scene objects, each a dict of ``robot.add_object``
            keyword arguments (``name``, ``shape``, ``position``, ``size`` …).
        ground_half_size: Drawn half-size [m] of the ground plane (default
            model: 5). A MuJoCo plane collides without bounds; its size only
            affects drawing. Set here, before any viewer opens: a viewer
            opened earlier keeps drawing the old size.

    ``add_object`` recompiles the model, which replaces ``robot.mj_model`` and
    reverts the yaw gear patch. So every object is added first and the patch
    is applied last, then checked. The patch lives on the ``MjModel`` and
    survives ``robot.reset()``, but not a later ``add_object``.
    """
    robot = Robot(name=ROBOT_NAME, mode="sim")
    for obj in objects:
        res = robot.add_object(**{"is_static": True, **obj})
        if res.get("status") != "success":
            raise RuntimeError(f"add_object({obj.get('name')!r}) failed: {res.get('content')}")
    if ground_half_size is not None:
        m = robot.mj_model
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        if gid < 0:
            raise RuntimeError("geom 'ground' not found")
        m.geom_size[gid, :2] = ground_half_size
    if fix_gear:
        fix_yaw_gear(robot.mj_model)
        check_yaw_controllable(robot.mj_model)
    return robot


def check_yaw_controllable(model: mujoco.MjModel) -> None:
    """Raise unless thrust -> [T, tau_x, tau_y, tau_z] is full rank (yaw gear patched)."""
    A = wrench_matrix(model, mujoco.MjData(model))
    rank = np.linalg.matrix_rank(A)
    if rank < 4:
        raise RuntimeError(f"wrench matrix rank {rank} < 4: yaw gear correction is missing")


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

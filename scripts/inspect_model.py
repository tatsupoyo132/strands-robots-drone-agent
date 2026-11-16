"""Inspect the Skydio X2 model as loaded by Strands Robots.

Prints mass properties, timestep, actuators, ground presence, and the
thrust -> wrench matrix before/after the yaw gear correction.

Usage: python scripts/inspect_model.py
"""

import mujoco
import numpy as np

from drone_agent.sim import BODY_NAME, actuator_ids, body_inertia, create_sim, fix_yaw_gear, wrench_matrix

np.set_printoptions(precision=4, suppress=True)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    robot = create_sim(fix_gear=False)
    try:
        m, d = robot.mj_model, robot.mj_data
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, BODY_NAME)
        g = -m.opt.gravity[2]
        mass = m.body_subtreemass[bid]

        section("Simulation")
        print("timestep [s]:", m.opt.timestep)
        print("gravity:", m.opt.gravity, " density:", m.opt.density, " viscosity:", m.opt.viscosity)
        print("nq, nv, nu, nsensor:", m.nq, m.nv, m.nu, m.nsensor)
        print("initial qpos:", d.qpos, " ctrl:", d.ctrl)
        print("keyframes:", m.nkey)

        section("Mass properties")
        print("mass [kg]:", mass)
        print("inertia, principal frame [kg m^2]:", m.body_inertia[bid], " iquat:", m.body_iquat[bid])
        print("inertia tensor, body frame [kg m^2]:\n", body_inertia(m))
        mujoco.mj_forward(m, d)
        print("CoM offset from body origin (world):", d.xipos[bid] - d.xpos[bid])

        section("Actuators")
        for aid in actuator_ids(m):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            site = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, m.actuator_trnid[aid, 0])
            print(f"{name:22s} site={site:22s} ctrlrange={m.actuator_ctrlrange[aid]} gear={m.actuator_gear[aid]}")
        hover = mass * g / 4
        fmax = m.actuator_ctrlrange[actuator_ids(m), 1]
        print(f"hover thrust per rotor [N]: {hover:.6f}")
        print(f"thrust-to-weight: {fmax.sum() / (mass * g):.3f}")

        section("World geoms (ground check)")
        world_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] == 0]
        for i in world_geoms:
            print(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i), "type", m.geom_type[i], "size", m.geom_size[i])
        if not world_geoms:
            print("NO world geoms: there is no ground plane")

        for label, patch in (("original gear", False), ("corrected gear", True)):
            if patch:
                fix_yaw_gear(m)
            A = wrench_matrix(m, d)
            section(f"Wrench matrix [T, tx, ty, tz] x [f1..f4] ({label})")
            print(A)
            print("rank:", np.linalg.matrix_rank(A), " cond:", f"{np.linalg.cond(A):.3g}")
    finally:
        robot.cleanup()


if __name__ == "__main__":
    main()

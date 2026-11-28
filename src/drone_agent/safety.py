"""True clearance to obstacles, for checking the onboard avoidance (design.md §3.1, §3.7).

The distance from the drone's centre (body origin) to the nearest obstacle
surface, from the simulator's true geometry. It is recorded, not used for
control and not shown to the decision maker: it checks that the avoidance
keeps its clearance (0.75 m) and tells which object came closest.

Obstacles are every geom of the scene except the drone and the ground plane:
boxes, cylinders and spheres (the shapes ``add_object`` creates for M3 / M4).
The scene is static, so their poses are read once.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Clearance:
    """The closest approach over some stretch of flight."""

    distance_m: float  # inf if there are no obstacles
    object: str  # body name of the nearest obstacle ("" if none)
    time_s: float  # sim time of the closest approach
    position: tuple[float, float, float]  # true drone position then

    def to_dict(self) -> dict:
        return {
            "min_clearance_m": None if not np.isfinite(self.distance_m) else round(self.distance_m, 3),
            "object": self.object,
            "time_s": round(self.time_s, 3),
            "position": [round(v, 3) for v in self.position],
        }


NO_CLEARANCE = Clearance(np.inf, "", 0.0, (0.0, 0.0, 0.0))


def closer(a: Clearance, b: Clearance) -> Clearance:
    return a if a.distance_m <= b.distance_m else b


class ClearanceMonitor:
    """Distance from a point to the nearest obstacle surface (true geometry)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, drone_root: int):
        names, kinds, centres, rots, sizes = [], [], [], [], []
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            if b == 0 or model.body_rootid[b] == drone_root:  # the ground (world body) / the drone
                continue
            t = int(model.geom_type[g])
            if t not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE):
                raise ValueError(f"obstacle geom {g} has an unsupported shape (type {t}) for the clearance check")
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}")
            kinds.append(t)
            centres.append(data.geom_xpos[g].copy())
            rots.append(data.geom_xmat[g].reshape(3, 3).copy())
            sizes.append(model.geom_size[g].copy())
        self.names = names
        self._kind = np.array(kinds, dtype=int)
        self._c = np.array(centres).reshape(-1, 3)
        self._R = np.array(rots).reshape(-1, 3, 3)
        self._size = np.array(sizes).reshape(-1, 3)

    def distances(self, p) -> np.ndarray:
        """Distance from ``p`` to every obstacle surface (0 inside)."""
        q = np.einsum("nji,nj->ni", self._R, np.asarray(p, dtype=float) - self._c)  # p in each geom's frame
        s = self._size
        box = np.linalg.norm(np.maximum(np.abs(q) - s, 0.0), axis=1)
        radial = np.maximum(np.hypot(q[:, 0], q[:, 1]) - s[:, 0], 0.0)
        axial = np.maximum(np.abs(q[:, 2]) - s[:, 1], 0.0)
        cyl = np.hypot(radial, axial)
        sph = np.maximum(np.linalg.norm(q, axis=1) - s[:, 0], 0.0)
        return np.where(
            self._kind == mujoco.mjtGeom.mjGEOM_BOX,
            box,
            np.where(self._kind == mujoco.mjtGeom.mjGEOM_CYLINDER, cyl, sph),
        )

    def measure(self, p, t: float) -> Clearance:
        if not self.names:
            return Clearance(np.inf, "", float(t), tuple(map(float, p)))
        d = self.distances(p)
        i = int(np.argmin(d))
        return Clearance(float(d[i]), self.names[i], float(t), tuple(map(float, p)))

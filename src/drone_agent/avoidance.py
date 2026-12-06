"""Onboard obstacle avoidance (design.md §3.1, issue #13).

Part 1 (stage 7-1) -- free distance per direction. Like the polar histogram
of a 3D vector-field-histogram planner (PX4-Avoidance's 3DVFH*), or the
probes of ArduPilot's BendyRuler, the space around the drone is split into
directions (bearing x elevation). For each direction ``FreeSpaceEstimator``
answers: how far can the drone fly straight that way while keeping at least
``clearance_m`` from every occupied voxel?

    free distance = 0         blocked right away
    free distance = look-ahead nothing in the way within the look-ahead radius

Rules:
    * Occupied voxels are cubes; the distance is to the cube's nearest face,
      so the voxel size never makes an obstacle look farther than it is.
    * Unknown voxels count as free (design.md §3.1): the sensor range (20 m)
      is far beyond the look-ahead, so nearby space is almost always seen.
    * The ground, the height limit and the geofence are walls too: points
      below the floor height, above the target height limit or outside the
      target area are not free.
    * If the drone is already closer than ``clearance_m`` to something (or
      below the floor height), a point only has to be no closer than where
      the drone is now, so it can still move away or along the obstacle.

Part 2 (stage 7-2) -- choosing where to go. ``AvoidancePlanner`` turns the
free distances into a position setpoint for the flight controller, every
time the map is updated (5 Hz):
    * direct  -- the straight line to the goal is free: aim at the goal.
    * detour  -- otherwise aim ``step_m`` ahead in the free direction that
                 is closest to the goal direction, preferring the previous
                 choice a little so the drone does not swing left / right.
    * blocked -- no direction is free: hold the current position (the drone
                 gets no closer, so FlightSession stops with ``obstacle_stop``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from drone_agent.geometry import unit_vector
from drone_agent.mapping import OCCUPIED, OccupancyMap

DRONE_RADIUS_M = 0.35  # centre to propeller tip, about (the drone is about 0.7 m across; design.md §3.1)
AVOID_CLEARANCE_M = 0.75  # X10 "Standard (Narrow Spaces): 39cm" tip clearance + DRONE_RADIUS_M
LOOKAHEAD_M = 4.0
SAMPLE_STEP_M = 0.125  # half a voxel
MIN_Z_M = 0.5  # never descend below this while avoiding (landing is not avoided)
BEARING_STEP_DEG = 5.0
ELEVATION_STEP_DEG = 10.0
MAX_ELEVATION_DEG = 80.0  # plus straight up / down
NEAREST_K = 8  # occupied voxels checked per sample point (nearest centres)
DETOUR_STEP_M = 1.5  # how far ahead the temporary setpoint is placed on a detour
PREVIOUS_WEIGHT = 0.3  # weight of the angle to the previous direction in the choice


@dataclass(frozen=True)
class FreeSpace:
    """Free distance for every direction around one position (world frame)."""

    origin: np.ndarray  # (3,)
    bearings_deg: np.ndarray  # (n_b,) 0 = +x, counter-clockwise
    elevations_deg: np.ndarray  # (n_e,) positive upwards, excluding +-90
    free_m: np.ndarray  # (n_e, n_b) free distance per bearing x elevation
    up_m: float  # straight up
    down_m: float  # straight down
    origin_clearance_m: float  # to the nearest occupied voxel; inf if none within ~1 m
    # All grid directions in one list (n_e * n_b, then up, down) and their
    # free distances, for choosing a direction.
    directions: np.ndarray  # (n, 3) unit vectors
    free_all: np.ndarray  # (n,)
    # Free distances along the extra directions passed to compute() (exact, not snapped to the grid).
    extra_m: np.ndarray  # (n_extra,)

    def free_along(self, direction) -> float:
        """Free distance of the grid direction closest to ``direction``."""
        u = np.asarray(direction, dtype=float)
        u = u / np.linalg.norm(u)
        e = np.degrees(np.arcsin(np.clip(u[2], -1, 1)))
        if e > MAX_ELEVATION_DEG + ELEVATION_STEP_DEG / 2:
            return self.up_m
        if e < -MAX_ELEVATION_DEG - ELEVATION_STEP_DEG / 2:
            return self.down_m
        b = np.degrees(np.arctan2(u[1], u[0])) % 360
        bi = int(np.round(b / BEARING_STEP_DEG)) % len(self.bearings_deg)
        ei = int(np.argmin(np.abs(self.elevations_deg - e)))
        return float(self.free_m[ei, bi])


class FreeSpaceEstimator:
    """Computes ``FreeSpace`` from the 3D occupancy map."""

    def __init__(
        self,
        clearance_m: float = AVOID_CLEARANCE_M,
        lookahead_m: float = LOOKAHEAD_M,
        min_z_m: float = MIN_Z_M,
        max_z_m: float = 8.0,  # FlightConfig.target_z_max
        xy_limit_m: float = 12.0,  # FlightConfig.target_xy_limit
    ):
        self.clearance = clearance_m
        self.lookahead = lookahead_m
        self.min_z, self.max_z, self.xy_limit = min_z_m, max_z_m, xy_limit_m
        self.bearings = np.arange(0.0, 360.0, BEARING_STEP_DEG)
        self.elevations = np.arange(-MAX_ELEVATION_DEG, MAX_ELEVATION_DEG + 1e-9, ELEVATION_STEP_DEG)
        B, E = np.meshgrid(self.bearings, self.elevations, indexing="xy")
        dirs = unit_vector(B.ravel(), E.ravel())
        self._dirs = np.vstack([dirs, [[0, 0, 1.0]], [[0, 0, -1.0]]])  # grid, then up, down
        self._dist = np.arange(1, int(round(lookahead_m / SAMPLE_STEP_M)) + 1) * SAMPLE_STEP_M

    def clearance_at(self, points: np.ndarray, cubes_lo: np.ndarray, tree: cKDTree | None, half: float) -> np.ndarray:
        """Distance from each point to the nearest occupied cube.

        Only exact up to about the clearance: inf when no cube is within
        clearance + half a voxel diagonal (that is all ``compute`` needs).
        """
        if tree is None:
            return np.full(len(points), np.inf)
        k = min(NEAREST_K, tree.n)
        # A cube whose face is within the clearance has its centre within
        # clearance + half its diagonal; farther ones need no exact check.
        bound = self.clearance + half * np.sqrt(3) + 1e-6
        _, idx = tree.query(points, k=k, distance_upper_bound=bound)
        idx = idx.reshape(len(points), k)
        out = np.full(len(points), np.inf)
        near = idx[:, 0] < tree.n  # at least one cube centre within the bound
        if near.any():
            ii = idx[near]
            valid = ii < tree.n
            lo = cubes_lo[np.where(valid, ii, 0)]  # (n, k, 3)
            p = points[near][:, None, :]
            gap = np.maximum(np.maximum(lo - p, p - (lo + 2 * half)), 0.0)
            d = np.where(valid, np.linalg.norm(gap, axis=2), np.inf)
            out[near] = d.min(axis=1)
        return out

    def compute(self, grid_map: OccupancyMap, origin, extra_dirs=(), floor_z: float | None = None) -> FreeSpace:
        """Free distance along every grid direction and along ``extra_dirs``.

        Args:
            extra_dirs: more directions (any length; normalised here), e.g.
                the exact direction to the goal.
            floor_z: lowest free height; default ``min_z_m``. (Lower it for a
                goal below ``min_z_m``.)
        """
        o = np.asarray(origin, dtype=float)
        v = grid_map.voxel
        # Occupied cubes that can matter: within look-ahead + clearance (+ a voxel).
        reach = self.lookahead + self.clearance + v
        lo_i = np.maximum(np.floor((o - reach - grid_map.lo) / v).astype(int), 0)
        hi_i = np.minimum(np.ceil((o + reach - grid_map.lo) / v).astype(int), np.array(grid_map.shape))
        sub = grid_map.grid[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]]
        ijk = np.argwhere(sub == OCCUPIED) + lo_i
        cubes_lo = grid_map.lo + ijk * v
        tree = cKDTree(cubes_lo + v / 2) if len(ijk) else None

        c0 = float(self.clearance_at(o[None], cubes_lo, tree, v / 2)[0])
        need_c = min(self.clearance, c0)  # already too close: just do not get closer
        floor = min(self.min_z if floor_z is None else floor_z, o[2])

        extra = np.asarray(extra_dirs, dtype=float).reshape(-1, 3)
        if len(extra):
            extra = extra / np.linalg.norm(extra, axis=1, keepdims=True)
        dirs = np.vstack([self._dirs, extra])
        pts = o + dirs[:, None, :] * self._dist[None, :, None]  # (n_dir, n_s, 3)
        flat = pts.reshape(-1, 3)
        ok = self.clearance_at(flat, cubes_lo, tree, v / 2) >= need_c
        ok &= flat[:, 2] >= floor
        ok &= flat[:, 2] <= max(self.max_z, o[2])
        ok &= np.all(np.abs(flat[:, :2]) <= np.maximum(self.xy_limit, np.abs(o[:2])), axis=1)
        ok = ok.reshape(pts.shape[:2])
        # Free distance: up to the first sample that is not free.
        n_free = np.where(ok.all(axis=1), ok.shape[1], np.argmin(ok, axis=1))
        free = np.where(n_free > 0, self._dist[np.maximum(n_free - 1, 0)], 0.0)
        n_grid = len(self.elevations) * len(self.bearings)
        n_all = len(self._dirs)
        return FreeSpace(
            origin=o.copy(),
            bearings_deg=self.bearings,
            elevations_deg=self.elevations,
            free_m=free[:n_grid].reshape(len(self.elevations), len(self.bearings)),
            up_m=float(free[n_grid]),
            down_m=float(free[n_grid + 1]),
            origin_clearance_m=c0,
            directions=self._dirs,
            free_all=free[:n_all],
            extra_m=free[n_all:],
        )


@dataclass(frozen=True)
class AvoidanceStep:
    """What the avoidance decided at one map update."""

    mode: str  # "direct" | "detour" | "blocked"
    setpoint: np.ndarray  # position to hand to the flight controller
    direction: np.ndarray | None  # unit direction flown (None when blocked)
    goal_free_m: float  # free distance along the exact goal direction
    needed_m: float  # free distance a direction needed to be usable


def _floor_to_step(d: float) -> float:
    """Round down to the sample grid, so 'free up to d' compares with sampled distances."""
    return float(np.floor(d / SAMPLE_STEP_M + 1e-9) * SAMPLE_STEP_M)


class AvoidancePlanner:
    """Picks the position setpoint on the way to a goal (design.md §3.1).

    Keeps the previously flown direction between calls; call ``reset`` at
    the start of every command.
    """

    def __init__(
        self,
        estimator: FreeSpaceEstimator | None = None,
        step_m: float = DETOUR_STEP_M,
        previous_weight: float = PREVIOUS_WEIGHT,
    ):
        self.estimator = estimator or FreeSpaceEstimator()
        self.step = step_m
        self.previous_weight = previous_weight
        self._previous: np.ndarray | None = None
        self.last_free: FreeSpace | None = None

    def reset(self) -> None:
        self._previous = None
        self.last_free = None

    def plan(self, grid_map: OccupancyMap, pos, goal) -> AvoidanceStep:
        pos = np.asarray(pos, dtype=float)
        goal = np.asarray(goal, dtype=float)
        to_goal = goal - pos
        dist = float(np.linalg.norm(to_goal))
        if dist < SAMPLE_STEP_M:  # at the goal: nothing to check on the way
            return AvoidanceStep("direct", goal.copy(), None, 0.0, 0.0)
        u = to_goal / dist
        # A goal below MIN_Z_M lowers the floor to its height, or it could never be reached.
        floor = min(self.estimator.min_z, goal[2])
        fs = self.last_free = self.estimator.compute(grid_map, pos, extra_dirs=[u], floor_z=floor)
        goal_free = float(fs.extra_m[0])

        # direct: the line to the goal (or its first look-ahead metres) is free.
        need_direct = _floor_to_step(min(dist, self.estimator.lookahead))
        if goal_free >= need_direct:
            self._previous = u
            return AvoidanceStep("direct", goal.copy(), u, goal_free, need_direct)

        # detour: the usable direction closest to the goal direction.
        need = _floor_to_step(min(self.step, dist))
        usable = fs.free_all >= need
        if not usable.any():
            return AvoidanceStep("blocked", pos.copy(), None, goal_free, need)
        dirs = fs.directions[usable]
        cost = np.arccos(np.clip(dirs @ u, -1.0, 1.0))
        if self._previous is not None:
            cost = cost + self.previous_weight * np.arccos(np.clip(dirs @ self._previous, -1.0, 1.0))
        d = dirs[int(np.argmin(cost))]
        self._previous = d
        return AvoidanceStep("detour", pos + d * need, d, goal_free, need)

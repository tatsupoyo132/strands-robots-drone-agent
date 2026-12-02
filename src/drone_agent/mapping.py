"""3D occupancy map built from the obstacle sensor (design.md §2.4, issue #27).

Skydio's drones keep a 3D world model built from their navigation cameras.
Here the flight area is split into cubic voxels, each one of

    UNKNOWN  not seen yet
    FREE     seen, nothing there (a sensor ray passed through it)
    OCCUPIED an obstacle is there (a sensor ray ended on an obstacle in it)

Everything starts UNKNOWN. Each ``ObstacleScan`` marks the voxels along every
ray FREE and the voxel at an obstacle hit OCCUPIED.

Update rule: once OCCUPIED, a voxel is never set back to FREE. The scene is
static (no moving obstacles, design.md §0), and allowing later rays to clear
occupied voxels punches holes in surfaces: a ray grazing a wall passes
through the voxel holding an earlier hit point. Measured on M3 / M4, letting
the latest scan overwrite lost 23-32 % of the occupied voxels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drone_agent.sensors import RAY_OBSTACLE, ObstacleScan

UNKNOWN, FREE, OCCUPIED = 0, 1, 2

VOXEL_M = 0.25
HIT_NUDGE_M = 1e-3  # obstacle hits are moved this far into the obstacle (see update)
# The flight area up to the abort bounds (FlightConfig: |x|, |y| <= 12.5 m, z <= 9.0 m).
MAP_LO = (-12.5, -12.5, 0.0)
MAP_HI = (12.5, 12.5, 9.0)


class OccupancyMap:
    """Voxel grid of UNKNOWN / FREE / OCCUPIED over the flight area."""

    def __init__(self, voxel_m: float = VOXEL_M, lo=MAP_LO, hi=MAP_HI):
        self.voxel = float(voxel_m)
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        self.shape = tuple(int(round(n)) for n in (self.hi - self.lo) / self.voxel)
        self.grid = np.zeros(self.shape, dtype=np.int8)  # all UNKNOWN
        self._flat = self.grid.reshape(-1)  # a view: writes go to grid
        self._dims = np.array(self.shape)
        self.scans = 0

    def reset(self) -> None:
        self.grid[...] = UNKNOWN
        self.scans = 0

    # ------------------------------------------------------------ indexing

    def _flat_index(self, points: np.ndarray) -> np.ndarray:
        """Flat voxel indices of the points inside the map (points outside are dropped)."""
        ijk = np.floor((points - self.lo) / self.voxel).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < self._dims), axis=1)
        ijk = ijk[inside]
        return (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]

    def state_at(self, points) -> np.ndarray:
        """State of the voxel holding each point; points outside the map are UNKNOWN."""
        p = np.atleast_2d(np.asarray(points, dtype=float))
        ijk = np.floor((p - self.lo) / self.voxel).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < self._dims), axis=1)
        out = np.full(len(p), UNKNOWN, dtype=np.int8)
        i = ijk[inside]
        out[inside] = self.grid[i[:, 0], i[:, 1], i[:, 2]]
        return out

    def voxel_centers(self, state: int) -> np.ndarray:
        """World coordinates of the centres of all voxels in ``state``."""
        ijk = np.argwhere(self.grid == state)
        return self.lo + (ijk + 0.5) * self.voxel

    def counts(self) -> dict[str, int]:
        return {
            "unknown": int(np.count_nonzero(self.grid == UNKNOWN)),
            "free": int(np.count_nonzero(self.grid == FREE)),
            "occupied": int(np.count_nonzero(self.grid == OCCUPIED)),
        }

    # -------------------------------------------------------------- update

    def update(self, scan: ObstacleScan) -> None:
        """Mark the voxels along every ray FREE and the voxels at obstacle hits OCCUPIED.

        Rays are sampled every half voxel from the origin up to (not
        including) the end point, so no voxel on the way is skipped. Only the
        part of each ray inside the map is sampled.
        """
        o = np.asarray(scan.ray_origin, dtype=float)
        v = scan.ray_ends - o
        length = np.linalg.norm(v, axis=1)
        keep = length > 1e-9
        u = v[keep] / length[keep, None]
        length = np.minimum(length[keep], self._length_inside(o, u))
        step = self.voxel / 2
        n = np.maximum(np.ceil(length / step - 1e-9).astype(np.int64), 0)
        total = int(n.sum())
        if total:
            # All sample points of all rays in one flat array (no padding).
            ray = np.repeat(np.arange(len(u)), n)
            start = np.repeat(np.cumsum(n) - n, n)
            k = np.arange(total) - start
            pts = o + u[ray] * (k * step)[:, None]
            idx = self._flat_index(pts)
            idx = idx[self._flat[idx] != OCCUPIED]  # never clear an occupied voxel
            self._flat[idx] = FREE
        # A hit lies on the obstacle's surface. Push it 1 mm into the obstacle,
        # against the surface normal: a surface exactly on a voxel boundary
        # (walls at x = -4.0, jambs at y = +-1.0, ...) would otherwise mark the
        # voxel on the free side, making the obstacle look a voxel closer.
        # Pushing along the ray instead (as before, issue #39) also moves the
        # point sideways; near an edge of an opening that crosses the edge and
        # marks the free voxel beside it. Without a normal (a scan made
        # without one) the push falls back to the ray direction.
        is_hit = scan.ray_kind[keep] == RAY_OBSTACLE
        push = u[is_hit]
        if len(scan.ray_normals) == len(scan.ray_kind):
            n = scan.ray_normals[keep][is_hit]
            has = np.linalg.norm(n, axis=1) > 0.5
            push = np.where(has[:, None], -n, push)
        hits = scan.ray_ends[keep][is_hit] + push * HIT_NUDGE_M
        if len(hits):
            self._flat[self._flat_index(hits)] = OCCUPIED
        self.scans += 1

    def _length_inside(self, o: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Distance along each unit direction from ``o`` to where it leaves the map box."""
        with np.errstate(divide="ignore", invalid="ignore"):
            t_hi = np.where(u > 0, (self.hi - o) / u, np.inf)
            t_lo = np.where(u < 0, (self.lo - o) / u, np.inf)
        return np.minimum(t_hi, t_lo).min(axis=1).clip(min=0.0)

    # ------------------------------------------------------------- viewing

    def slice_image(self, z: float, path: Path | str, scale: int = 6) -> Path:
        """Save the horizontal slice at height ``z`` as a PNG (x to the right, y up).

        Colours: unknown grey, free white, occupied black.
        """
        from PIL import Image

        k = int(np.clip(np.floor((z - self.lo[2]) / self.voxel), 0, self.shape[2] - 1))
        s = self.grid[:, :, k]  # [x, y]
        rgb = np.empty(s.shape + (3,), dtype=np.uint8)
        rgb[s == UNKNOWN] = (160, 160, 160)
        rgb[s == FREE] = (255, 255, 255)
        rgb[s == OCCUPIED] = (0, 0, 0)
        img = np.flipud(np.transpose(rgb, (1, 0, 2)))  # rows = y (top = +y), cols = x
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST).save(path)
        return path

    def save(self, path: Path | str) -> Path:
        """Save the grid and its geometry as a compressed .npz (for logs)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, grid=self.grid, voxel=self.voxel, lo=self.lo, hi=self.hi, scans=self.scans)
        return path

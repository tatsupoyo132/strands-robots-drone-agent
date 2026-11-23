"""Ray-cast obstacle distance sensor (design doc §2.4, method R).

Rays are cast from the drone's centre of mass with ``mj_multiRay``. The
drone's own body and the ground plane are excluded, so only obstacles are
reported (altitude above ground is not part of this sensor).

Ray directions are fixed in the world frame (azimuth 0 = +x, counter-
clockwise positive), so the result does not depend on the heading:

    horizontal band : every ``az_step_deg`` x elevations ``band_elev_deg``
    upper / lower   : elevations +/-45 and +/-70 every 10 deg, plus straight up / down

Readings are summarised per horizontal sector (min distance in each
``sector_deg`` wedge of the band) and per hemisphere (above / below), which
is the form the avoidance layer and the planner consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class SensorConfig:
    max_range_m: float = 20.0  # Skydio X10 "Obstacle sensing range: 20 meters"
    az_step_deg: float = 2.0
    band_elev_deg: tuple[float, ...] = (-20.0, 0.0, 20.0)
    sector_deg: float = 10.0


def _unit(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    return np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def ray_directions(cfg: SensorConfig) -> tuple[np.ndarray, np.ndarray]:
    """(unit ray directions [n, 3], region per ray: 0 band, 1 upper, -1 lower)."""
    az = np.radians(np.arange(0.0, 360.0, cfg.az_step_deg))
    dirs, region = [], []
    for el in cfg.band_elev_deg:
        dirs.append(_unit(az, np.full_like(az, np.radians(el))))
        region.append(np.zeros(len(az), dtype=int))
    az10 = np.radians(np.arange(0.0, 360.0, 10.0))
    for sign in (1, -1):
        for el in (45.0, 70.0):
            dirs.append(_unit(az10, np.full_like(az10, np.radians(sign * el))))
            region.append(np.full(len(az10), sign))
        dirs.append(np.array([[0.0, 0.0, float(sign)]]))
        region.append(np.array([sign]))
    return np.vstack(dirs), np.concatenate(region)


@dataclass(frozen=True)
class ObstacleScan:
    """One sensor reading. Distances are from the drone CoM to the obstacle surface [m]."""

    origin: np.ndarray  # ray origin (world) [m]
    dirs: np.ndarray  # [n, 3] unit ray directions (world)
    dist: np.ndarray  # [n] hit distance, inf = nothing within range
    geom: np.ndarray  # [n] hit geom id, -1 = none
    region: np.ndarray  # [n] 0 band, 1 upper, -1 lower
    sector_deg: float

    @property
    def hit(self) -> np.ndarray:
        return np.isfinite(self.dist)

    def nearest(self) -> tuple[float, np.ndarray | None, int]:
        """(distance, unit direction, geom id) of the closest hit; (inf, None, -1) if none."""
        if not self.hit.any():
            return float("inf"), None, -1
        i = int(np.argmin(self.dist))
        return float(self.dist[i]), self.dirs[i], int(self.geom[i])

    def sectors(self) -> np.ndarray:
        """Min distance per horizontal sector (index k covers azimuth [k*w, (k+1)*w) deg)."""
        n = round(360.0 / self.sector_deg)
        out = np.full(n, np.inf)
        band = self.region == 0
        az = np.degrees(np.arctan2(self.dirs[band, 1], self.dirs[band, 0])) % 360.0
        k = np.minimum((az // self.sector_deg).astype(int), n - 1)
        np.minimum.at(out, k, self.dist[band])
        return out

    def above(self) -> float:
        return float(self.dist[self.region == 1].min())

    def below(self) -> float:
        return float(self.dist[self.region == -1].min())

    def to_dict(self) -> dict:
        def r(v: float) -> float | None:
            return round(float(v), 2) if np.isfinite(v) else None

        return {
            "sector_deg": self.sector_deg,
            "horizontal_m": [r(v) for v in self.sectors()],
            "above_m": r(self.above()),
            "below_m": r(self.below()),
        }


class ObstacleSensor:
    """Casts the ray fan against the current MuJoCo scene.

    The caller must keep ``model`` / ``data`` consistent (hold the engine lock
    or call from inside the control loop).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        exclude_body: int,
        ignore_geoms: tuple[int, ...] = (),
        config: SensorConfig | None = None,
    ):
        self.m, self.d = model, data
        self.cfg = config or SensorConfig()
        self.exclude_body = int(exclude_body)
        self.ignore = np.array(sorted(ignore_geoms), dtype=np.int32)
        self.dirs, self.region = ray_directions(self.cfg)
        n = len(self.dirs)
        self._vec = np.ascontiguousarray(self.dirs.reshape(-1))
        self._gid = np.zeros(n, dtype=np.int32)
        self._dist = np.zeros(n, dtype=np.float64)

    @property
    def n_rays(self) -> int:
        return len(self.dirs)

    def scan(self, origin: np.ndarray) -> ObstacleScan:
        pnt = np.asarray(origin, dtype=np.float64).copy()
        mujoco.mj_multiRay(
            self.m, self.d, pnt, self._vec, None, 1, self.exclude_body,
            self._gid, self._dist, None, self.n_rays, self.cfg.max_range_m,
        )  # fmt: skip
        dist = self._dist.copy()
        gid = self._gid.copy()
        miss = (gid < 0) | (dist < 0) | (dist > self.cfg.max_range_m) | np.isin(gid, self.ignore)
        dist[miss] = np.inf
        gid[miss] = -1
        return ObstacleScan(pnt, self.dirs, dist, gid, self.region, self.cfg.sector_deg)

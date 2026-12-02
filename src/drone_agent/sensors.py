"""Obstacle distance sensing (design.md §2.4).

Skydio X10's navigation cameras (six, top and bottom, 200 deg each) see in
every direction and its published obstacle sensing range is 20 m; inside,
the drone keeps a 3D world model and avoids obstacles on its own.

Here a sensor measurement feeds two onboard functions (design.md §2.4):
    * the 3D map (#27): every ray's start and end point and whether the end
      is an obstacle, so voxels along the ray become "free" and the voxel
      at an obstacle hit becomes "occupied";
    * obstacle avoidance (#13): the nearest obstacle per direction, binned
      by bearing AND elevation like the polar histogram of a 3D
      vector-field-histogram planner (e.g. PX4-Avoidance's 3DVFH+); a
      horizontal-only ring (MAVLink OBSTACLE_DISTANCE) would hide openings
      above or below the drone.
Nothing here is sent to the decision maker directly.

``RaycastSensor`` (method R) casts rays with ``mj_multiRay`` and so models
the camera pipeline's OUTPUT, idealised: no stereo error, no blind spots.
A depth-image sensor (method D, issue #20) can be added later by returning
the same ``ObstacleScan``.

Directions are in the world frame: bearing 0 deg = +x, counter-clockwise
positive (the same convention as yaw); elevation positive upwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import mujoco
import numpy as np

from drone_agent.geometry import unit_vector

SENSING_RANGE_M = 20.0  # "Obstacle sensing range: 20 meters" (X10)
SECTOR_DEG = 10  # bearing sectors of +-5 deg around 0, 10, ..., 350
N_SECTORS = 360 // SECTOR_DEG

# Ray end kinds (ObstacleScan.ray_kind)
RAY_NO_HIT = 0  # nothing within range: the end is the range limit, the whole ray is free
RAY_OBSTACLE = 1  # hit an obstacle: free up to the end, occupied at the end
RAY_GROUND = 2  # hit the ground plane: free up to the end (the ground is not mapped)

# Elevation bands (name, lower, upper) in degrees, symmetric about the
# horizontal: "level" holds the rays with |e| < 10; the others hold those
# with lower <= |e| < upper on their side. Beyond +-50 deg the cones straight
# up / down are reported as single values.
BANDS = (
    ("down_40", -50.0, -30.0),
    ("down_20", -30.0, -10.0),
    ("level", -10.0, 10.0),
    ("up_20", 10.0, 30.0),
    ("up_40", 30.0, 50.0),
)
BAND_ELEVATIONS = np.arange(-45.0, 46.0, 5.0)  # rays every 5 deg in elevation
CONE_ELEVATIONS = (55.0, 65.0, 75.0, 85.0)  # cone rays every 10 deg in bearing, plus +-90


@dataclass(frozen=True)
class ObstacleScan:
    """One sensor measurement (world frame). Not sent to the decision maker directly."""

    # For avoidance: band name -> ((sector centre bearing [deg], nearest
    # distance [m]), ...) for the sectors with an obstacle within range;
    # empty sectors are left out.
    bands: dict[str, tuple[tuple[int, float], ...]]
    up_m: float | None  # nearest obstacle in the cone above +50 deg, None if none
    down_m: float | None  # nearest obstacle in the cone below -50 deg (ground excluded)
    height_above_ground_m: float  # distance down to the ground
    # For the 3D map: every ray, from ray_origin to ray_ends[i]; ray_kind[i]
    # says what the end is (RAY_NO_HIT / RAY_OBSTACLE / RAY_GROUND).
    ray_origin: np.ndarray = field(default_factory=lambda: np.zeros(3), compare=False, repr=False)
    ray_ends: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), compare=False, repr=False)
    ray_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8), compare=False, repr=False)
    # Unit normal of the surface at each ray end, pointing out of the obstacle
    # (towards the sensor); zero for RAY_NO_HIT. The map pushes hits along it.
    ray_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), compare=False, repr=False)
    # For logs and tests: the body name behind each band sector reading.
    bodies: dict[str, dict[int, str]] = field(default_factory=dict, compare=False, repr=False)

    @property
    def hit_points(self) -> np.ndarray:
        """End points of the rays that hit an obstacle (occupied)."""
        return self.ray_ends[self.ray_kind == RAY_OBSTACLE]

    def to_dict(self) -> dict:
        """Compact summary of the avoidance bins (for logs)."""
        return {
            "bands": {
                name: [{"bearing_deg": b, "distance_m": round(d, 2)} for b, d in sectors]
                for name, sectors in self.bands.items()
            },
            "up_m": None if self.up_m is None else round(self.up_m, 2),
            "down_m": None if self.down_m is None else round(self.down_m, 2),
            "height_above_ground_m": round(self.height_above_ground_m, 2),
        }


class ObstacleSensor(Protocol):
    def scan(self, model: mujoco.MjModel, data: mujoco.MjData, origin: np.ndarray, exclude_body: int) -> ObstacleScan: ...


class RaycastSensor:
    """Method R: rays cast from the drone; nearest hit per (band, sector).

    Rays:
        bands: bearing every 1 deg, offset by 0.5 deg so that each 10 deg
               sector holds 10 rays placed symmetrically about its centre
               (sector 0 deg: 355.5 ... 4.5 deg), x elevation every 5 deg
               from -45 to +45 deg (6840 rays)
        cones: elevation +-55, 65, 75, 85 deg every 10 deg in bearing, plus
               straight up / down (145 rays each)
    The ground is the unbounded plane z = 0. It is ignored by the bands and
    cones; the height above ground is reported separately, and rays ending
    on the ground are kept (as RAY_GROUND) for the map's free space.
    """

    def __init__(self, range_m: float = SENSING_RANGE_M):
        self.range_m = range_m
        az = np.arange(360) + 0.5
        A, E = np.meshgrid(az, BAND_ELEVATIONS, indexing="xy")
        A, E = A.ravel(), E.ravel()
        self._band_dirs = unit_vector(A, E)
        self._band_sector = (((A + SECTOR_DEG / 2) // SECTOR_DEG) % N_SECTORS).astype(int)
        self._band_index = np.full(A.shape, -1)
        for i, (_, lo, hi) in enumerate(BANDS):
            if lo < 0 < hi:  # level: |e| < hi
                sel = np.abs(E) < hi
            elif lo >= 0:  # above: lo <= e < hi
                sel = (E >= lo) & (E < hi)
            else:  # below, mirrored: -hi < e <= -lo  (e.g. -30 < e <= -10)
                sel = (E > lo) & (E <= hi)
            self._band_index[sel] = i
        cone_az = np.arange(0.0, 360.0, 10.0)
        ca, ce = np.meshgrid(cone_az, CONE_ELEVATIONS, indexing="xy")
        up = unit_vector(ca.ravel(), ce.ravel())
        self._up_dirs = np.vstack([up, [[0.0, 0.0, 1.0]]])
        self._down_dirs = self._up_dirs * np.array([1.0, 1.0, -1.0])
        self._ground_gid: dict[int, int] = {}  # per model, by id()

    def _cast(self, m, d, origin, dirs, exclude_body, gid_ground) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cast ``dirs`` from ``origin``; returns (geom id, distance, surface normal), -1 for no hit within range.

        MuJoCo only intersects a ray with a plane inside the plane's drawn
        size, while for collisions the plane is unbounded. So the ground is
        treated here as the unbounded plane z = 0: a downward ray that reaches
        it before anything else hits the ground, wherever that is.
        """
        n = len(dirs)
        geomid = np.full(n, -1, dtype=np.int32)
        dist = np.full(n, -1.0)
        normal = np.zeros(3 * n)
        mujoco.mj_multiRay(
            m, d, np.asarray(origin, dtype=float), dirs.reshape(-1).copy(), None, 1, exclude_body,
            geomid, dist, normal, n, self.range_m,
        )
        normal = normal.reshape(n, 3)
        vz = dirs[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ground = np.where(vz < 0, -origin[2] / vz, np.inf)
        nothing_closer = (geomid < 0) | (geomid == gid_ground) | (dist > t_ground)
        ground = (t_ground <= self.range_m) & nothing_closer
        geomid[ground] = gid_ground
        dist[ground] = t_ground[ground]
        normal[ground] = (0.0, 0.0, 1.0)
        return geomid, dist, normal

    def scan(self, model: mujoco.MjModel, data: mujoco.MjData, origin: np.ndarray, exclude_body: int) -> ObstacleScan:
        origin = np.asarray(origin, dtype=float)
        gid_ground = self._ground_gid.setdefault(id(model), mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground"))

        def valid(geomid, dist):
            # a hit within range on something other than the ground
            return (geomid >= 0) & (geomid != gid_ground) & (dist >= 0) & (dist <= self.range_m)

        def body_name(gi) -> str:
            return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gi]) or ""

        ends, kinds, normals = [], [], []

        def record(dirs, geomid, dist, normal) -> None:
            """Ray end points and kinds for the map."""
            hit = (geomid >= 0) & (dist >= 0) & (dist <= self.range_m)
            length = np.where(hit, dist, self.range_m)
            ends.append(origin + dirs * length[:, None])
            kind = np.full(len(dirs), RAY_NO_HIT, dtype=np.int8)
            kind[hit & (geomid != gid_ground)] = RAY_OBSTACLE
            kind[hit & (geomid == gid_ground)] = RAY_GROUND
            kinds.append(kind)
            normals.append(np.where(hit[:, None], normal, 0.0))

        g, dist, nrm = self._cast(model, data, origin, self._band_dirs, exclude_body, gid_ground)
        record(self._band_dirs, g, dist, nrm)
        ok = valid(g, dist)
        bands: dict[str, tuple[tuple[int, float], ...]] = {}
        bodies: dict[str, dict[int, str]] = {}
        for bi, (name, _, _) in enumerate(BANDS):
            sel = ok & (self._band_index == bi)
            nearest: dict[int, tuple[float, int]] = {}
            for sector, gi, di in zip(self._band_sector[sel], g[sel], dist[sel]):
                if sector not in nearest or di < nearest[sector][0]:
                    nearest[int(sector)] = (float(di), int(gi))
            bands[name] = tuple((s * SECTOR_DEG, nearest[s][0]) for s in sorted(nearest))
            bodies[name] = {s * SECTOR_DEG: body_name(nearest[s][1]) for s in sorted(nearest)}

        def cone(dirs) -> float | None:
            gg, dd, nn = self._cast(model, data, origin, dirs, exclude_body, gid_ground)
            record(dirs, gg, dd, nn)
            okk = valid(gg, dd)
            return float(dd[okk].min()) if okk.any() else None

        up_m, down_m = cone(self._up_dirs), cone(self._down_dirs)
        return ObstacleScan(
            bands=bands,
            up_m=up_m,
            down_m=down_m,
            # The ground is the plane z = 0, so the distance down to it is the height.
            height_above_ground_m=float(origin[2]),
            ray_origin=origin.copy(),
            ray_ends=np.vstack(ends),
            ray_kind=np.concatenate(kinds),
            ray_normals=np.vstack(normals),
            bodies=bodies,
        )

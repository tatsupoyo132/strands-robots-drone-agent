"""Obstacle list from the 3D map, for the decision maker (design.md §4, issue #28).

The occupancy map (mapping.py) is turned into a list of axis-aligned boxes in
world coordinates -- the same coordinates as ``move_to`` -- so a route can be
planned around what the sensors have seen so far.

Rules (fixed and conservative: what was seen is never dropped or shrunk):
    1. Gaps narrower than the drone can fly through are filled: on each x, y
       and z line, a run of empty voxels between two occupied ones is filled
       when it is shorter than ``PASSABLE_GAP_M`` (the avoidance keeps 0.75 m
       on both sides: 1.5 m in all). Otherwise such a gap would look like a
       way through to the decision maker. It also joins the stripes of far
       walls (the sensor's rays are 5 deg apart in elevation: about 0.9 m at
       10 m). Voxels are 0.25 m, so the true gap is up to 0.5 m wider than
       the empty run (each wall surface lies somewhere inside its voxel): an
       empty run of 1.25 m is 1.25-1.75 m in truth and is filled, one of
       1.5 m may be 2.0 m and passable, so it is kept.
    2. Groups whose footprint (seen from above) fits within ``SMALL_FOOTPRINT_M``
       become ONE box around them. No shape is guessed: a box around what was
       seen is never smaller than the object's seen part (a circle would be,
       or would have to be larger than the box to contain the voxels).
    3. Larger groups are covered exactly by boxes (greedy along x, then y,
       then z), so walls become slabs and openings stay open.
    4. Each of those boxes is then grown down and up as long as its whole
       footprint stays occupied (boxes may overlap), and a box inside another
       is dropped (2026-12-06). Without this one wall was split by height where its
       shape changes (corners, windows) -- the north wall of M7 into z 0-1,
       1-3.5 and 3.5-9 -- and the decision maker read a box alone as "free
       below / above it". Still only occupied voxels are inside a box.
    5. Given ``z_max`` (the flight ceiling), every box is cut there, boxes
       wholly above it are dropped, and a box then inside another is dropped
       (2026-12-06). Above the ceiling the decision maker cannot fly, and
       there the wall tops are seen unevenly, which left narrow full-height
       boxes beside the wall's main box that were read as pillars with gaps
       between them. Cutting the boxes, not the voxels, keeps everything
       below the ceiling as it was (rule 1 still fills with what was seen
       above it).

Every occupied voxel (below ``z_max``) ends up inside some box (``covers_all`` checks it).
Only what has been seen is listed: unseen parts of an object, and objects
not seen at all, are not in the list.

Known limit: a pillar standing closer than PASSABLE_GAP_M to a wall joins the wall's
group, and its staircase-shaped voxels are then split into many small boxes
(up to about 170 boxes, 3,000 tokens in M4 hard). Kept as is for now; to be
revisited if the decision maker misreads it in the pilot run (#19).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from drone_agent.avoidance import AVOID_CLEARANCE_M
from drone_agent.mapping import OCCUPIED, OccupancyMap

PASSABLE_GAP_M = 2 * AVOID_CLEARANCE_M  # 1.5 m: narrower gaps cannot be flown through
SMALL_FOOTPRINT_M = 1.5


@dataclass(frozen=True)
class ObstacleBox:
    lo: tuple[float, float, float]  # world [m]
    hi: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {"min": [round(v, 2) for v in self.lo], "max": [round(v, 2) for v in self.hi]}


def fill_gaps(occ: np.ndarray, n: int) -> np.ndarray:
    """Fill runs of up to ``n`` empty cells lying between two occupied cells on an x, y or z line."""
    out = occ.copy()
    for axis in range(3):
        o = np.moveaxis(occ, axis, 2)
        f = np.moveaxis(out, axis, 2)  # a view: writes go to out
        size = o.shape[2]
        for g in range(1, n + 1):
            both = o[:, :, : size - g - 1] & o[:, :, g + 1 :]
            for k in range(1, g + 1):
                f[:, :, k : size - g - 1 + k] |= both
    return out


def greedy_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Cover ``mask`` exactly with boxes (i0, j0, k0, i1, j1, k1), half-open, grown along x, then y, then z."""
    left = mask.copy()
    nx, ny, nz = left.shape
    boxes = []
    for i, j, k in zip(*np.nonzero(left)):
        if not left[i, j, k]:
            continue
        i1 = i + 1
        while i1 < nx and left[i1, j, k]:
            i1 += 1
        j1 = j + 1
        while j1 < ny and left[i:i1, j1, k].all():
            j1 += 1
        k1 = k + 1
        while k1 < nz and left[i:i1, j:j1, k1].all():
            k1 += 1
        left[i:i1, j:j1, k:k1] = False
        boxes.append((int(i), int(j), int(k), i1, j1, k1))
    return boxes


def grow_vertically(mask: np.ndarray, boxes: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """Rule 4: grow each box down and up while its footprint stays occupied in ``mask``,
    then drop boxes that lie inside another (half-open index boxes, as greedy_boxes)."""
    nz = mask.shape[2]
    grown = set()
    for i0, j0, k0, i1, j1, k1 in boxes:
        while k0 > 0 and mask[i0:i1, j0:j1, k0 - 1].all():
            k0 -= 1
        while k1 < nz and mask[i0:i1, j0:j1, k1].all():
            k1 += 1
        grown.add((i0, j0, k0, i1, j1, k1))

    return drop_contained(grown)


def drop_contained(boxes) -> list[tuple[int, ...]]:
    """The boxes (half-open index boxes) that do not lie inside another one, sorted, without duplicates."""
    boxes = set(boxes)

    def inside(a, b) -> bool:
        return a != b and all(b[n] <= a[n] for n in range(3)) and all(a[n] <= b[n] for n in range(3, 6))

    return [a for a in sorted(boxes) if not any(inside(a, b) for b in boxes)]


def cut_at(boxes, k_max: int) -> list[tuple[int, ...]]:
    """Rule 5: cut the boxes at voxel layer ``k_max`` (drop those wholly above), then drop boxes inside another."""
    return drop_contained((i0, j0, k0, i1, j1, min(k1, k_max)) for i0, j0, k0, i1, j1, k1 in boxes if k0 < k_max)


def obstacle_boxes(grid_map: OccupancyMap, z_max: float | None = None) -> list[ObstacleBox]:
    """The obstacles seen so far, as boxes (rules in the module docstring); cut at ``z_max`` if given (rule 5)."""
    v = grid_map.voxel
    # Empty runs of n voxels with n * v < PASSABLE_GAP_M (n <= 5 for 0.25 m voxels).
    occ = fill_gaps(grid_map.grid == OCCUPIED, int(np.ceil(PASSABLE_GAP_M / v - 1e-9)) - 1)
    footprint, _ = ndimage.label(occ.any(axis=2), structure=np.ones((3, 3)))
    index_boxes: list[tuple[int, ...]] = []
    large = np.zeros_like(occ)
    for label, sl in enumerate(ndimage.find_objects(footprint), start=1):
        if sl is None:
            continue
        in_group = footprint[sl] == label
        if max(s.stop - s.start for s in sl) * v <= SMALL_FOOTPRINT_M:
            ks = np.nonzero(occ[sl][in_group].any(axis=0))[0]
            index_boxes.append((sl[0].start, sl[1].start, int(ks.min()), sl[0].stop, sl[1].stop, int(ks.max()) + 1))
        else:
            large[sl] |= occ[sl] & in_group[:, :, None]
    index_boxes += grow_vertically(large, greedy_boxes(large))
    lo = grid_map.lo
    if z_max is not None:
        index_boxes = cut_at(index_boxes, int(round((z_max - lo[2]) / v)))

    return [
        ObstacleBox(
            tuple(float(lo[a] + b[a] * v) for a in range(3)),
            tuple(float(lo[a] + b[a + 3] * v) for a in range(3)),
        )
        for b in sorted(index_boxes)
    ]


def covers_all(grid_map: OccupancyMap, boxes: list[ObstacleBox], z_max: float | None = None) -> bool:
    """True if every occupied voxel of the map (below ``z_max``, if given) lies inside some box (nothing seen was dropped)."""
    centres = grid_map.voxel_centers(OCCUPIED)
    if z_max is not None:
        centres = centres[centres[:, 2] < z_max]
    inside = np.zeros(len(centres), dtype=bool)
    for b in boxes:
        inside |= np.all((centres >= b.lo) & (centres <= b.hi), axis=1)
    return bool(inside.all())

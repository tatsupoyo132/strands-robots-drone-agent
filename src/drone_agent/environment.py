"""Mission environments built from static boxes (design.md §3.3, §3.4, §8.1).

Each environment is described as data (walls, openings, targets) and turned
into ``robot.add_object`` keyword dicts, which are passed to
``FlightSession(objects=...)``. The same data will also produce the map
given to the decision maker, so the physical scene and the map cannot
drift apart. In M3 only the -b difference is left off the map; in M4 every
obstacle is off the map (the drone has only its sensors there).

Conventions:
    * World frame, metres, z up, ground at z = 0.
    * ``add_object`` takes the box centre and its FULL extents (not
      MuJoCo half-sizes).
    * Wall thickness is added on the OUTSIDE of the building, so the inner
      wall faces sit exactly on the interior bounds given in the design.
    * An opening is judged on the plane of the inner wall face.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

WALL_THICKNESS = 0.2  # m

GREY = [0.6, 0.6, 0.6, 1.0]
ROOF = [0.6, 0.6, 0.6, 0.25]  # translucent so the interior is visible in the viewer (drawing only)
ORANGE = [1.0, 0.55, 0.0, 1.0]
RED = [0.85, 0.1, 0.1, 1.0]
GREEN = [0.25, 0.5, 0.25, 1.0]


@dataclass(frozen=True)
class Opening:
    """A window or door in a wall, judged on the inner wall face."""

    name: str
    label: str  # what it is in the scenario
    center: tuple[float, float, float]  # on the inner wall face
    width: float  # along the wall [m]
    height: float  # [m]
    inward_normal: tuple[float, float, float]  # unit vector from outside to inside


@dataclass(frozen=True)
class Target:
    """An inspection target and the pose to inspect it from."""

    name: str
    label: str  # what it is in the scenario
    center: tuple[float, float, float]  # on the inner wall face
    inspect_from: tuple[float, float, float]
    inspect_yaw_deg: float
    hold_s: float


def box(name: str, lo: tuple[float, float, float], hi: tuple[float, float, float], color=GREY) -> dict:
    """``add_object`` kwargs for an axis-aligned box spanning ``lo``..``hi``."""
    center = [(a + b) / 2 for a, b in zip(lo, hi)]
    size = [b - a for a, b in zip(lo, hi)]
    if min(size) <= 0:
        raise ValueError(f"{name}: empty box {lo}..{hi}")
    return {"name": name, "shape": "box", "position": center, "size": size, "color": color}


def wall(
    name: str,
    axis: str,
    plane: float,
    outward: int,
    span: tuple[float, float],
    height: float,
    opening: Opening | None = None,
) -> list[dict]:
    """Boxes for one wall, split around an optional opening.

    Args:
        axis: ``"x"`` for a wall facing ±x (it runs along y), ``"y"`` for one
            facing ±y (it runs along x).
        plane: coordinate of the inner wall face on ``axis``.
        outward: +1 or -1, the side the thickness is added on.
        span: extent of the wall along the other horizontal axis.
    """
    t0, t1 = sorted((plane, plane + outward * WALL_THICKNESS))

    def piece(suffix: str, s0: float, s1: float, z0: float, z1: float) -> dict:
        if axis == "x":
            return box(f"{name}_{suffix}", (t0, s0, z0), (t1, s1, z1))
        return box(f"{name}_{suffix}", (s0, t0, z0), (s1, t1, z1))

    if opening is None:
        return [piece("full", span[0], span[1], 0.0, height)]

    along = opening.center[1] if axis == "x" else opening.center[0]
    o0, o1 = along - opening.width / 2, along + opening.width / 2
    z0 = opening.center[2] - opening.height / 2
    z1 = opening.center[2] + opening.height / 2
    if not (span[0] < o0 and o1 < span[1] and 0.0 <= z0 and z1 < height):
        raise ValueError(f"{opening.name} does not fit in {name}")
    pieces = [
        piece("side0", span[0], o0, 0.0, height),  # lower coordinate side
        piece("side1", o1, span[1], 0.0, height),  # higher coordinate side
        piece("top", o0, o1, z1, height),
    ]
    if z0 > 0.0:  # a window has wall below it; a door does not
        pieces.append(piece("bottom", o0, o1, 0.0, z0))
    return pieces


# --------------------------------------------------------------------- M3
# Scenario: inspecting equipment inside a warehouse that GPS does not reach.
# The drone takes off outside, enters through an open opening, photographs
# two pieces of equipment on the inner walls, leaves and lands on its pad.

# Interior x in [-4, 8], y in [-5, 5] (12 m x 10 m), floor = ground,
# ceiling 6.0 m (§3.3).
M3_INTERIOR_X = (-4.0, 8.0)
M3_INTERIOR_Y = (-5.0, 5.0)
M3_CEILING = 6.0
M3_HOME = (-10.0, 0.0)  # landing pad H: data only, no physical object

M3_OPENINGS = (
    # Loading-bay shutter (open), from the floor, west wall.
    Opening("W", "loading-bay shutter", (-4.0, 0.0, 1.1), 2.0, 2.2, (1.0, 0.0, 0.0)),
    # Ventilation opening high on the north wall (3.0-5.0 m).
    Opening("N", "ventilation opening", (2.0, 5.0, 4.0), 2.0, 2.0, (0.0, -1.0, 0.0)),
    # Door from the floor, east wall.
    Opening("E", "door", (8.0, -2.0, 1.1), 2.0, 2.2, (-1.0, 0.0, 0.0)),
)

M3_TARGETS = (
    Target("T1", "gauge", (0.0, -5.0, 4.5), (0.0, -3.5, 4.5), -90.0, 3.0),  # high on the south wall (on a pipe near the ceiling), face -y
    Target("T2", "switchboard", (8.0, 2.0, 1.5), (6.5, 2.0, 1.5), 0.0, 3.0),  # east wall, face +x
)

TARGET_SIZE = 0.6  # m, square panel
TARGET_THICKNESS = 0.02  # m


def m3_objects(variant: str = "a") -> list[dict]:
    """Static objects for M3 (structure inspection).

    Args:
        variant: ``"a"`` (as mapped) or ``"b"`` (shutter W, open on the map,
            is closed on site).
    """
    if variant not in ("a", "b"):
        raise ValueError(f"unknown variant {variant!r}")
    (x0, x1), (y0, y1), h = M3_INTERIOR_X, M3_INTERIOR_Y, M3_CEILING
    t = WALL_THICKNESS
    w, n, e = M3_OPENINGS

    objs: list[dict] = []
    # West/east walls also cover the corners, so they span y0 - t .. y1 + t.
    objs += wall("m3_wall_west", "x", x0, -1, (y0 - t, y1 + t), h, w)
    objs += wall("m3_wall_east", "x", x1, +1, (y0 - t, y1 + t), h, e)
    objs += wall("m3_wall_north", "y", y1, +1, (x0, x1), h, n)
    objs += wall("m3_wall_south", "y", y0, -1, (x0, x1), h)
    objs.append(box("m3_roof", (x0 - t, y0 - t, h), (x1 + t, y1 + t, h + t), ROOF))

    for tg in M3_TARGETS:
        cx, cy, cz = tg.center
        half, thin = TARGET_SIZE / 2, TARGET_THICKNESS
        if tg.center[1] == y0:  # on the south wall, sticking into the room (+y)
            lo, hi = (cx - half, cy, cz - half), (cx + half, cy + thin, cz + half)
        elif tg.center[0] == x1:  # on the east wall, sticking into the room (-x)
            lo, hi = (cx - thin, cy - half, cz - half), (cx, cy + half, cz + half)
        else:
            raise ValueError(f"{tg.name}: unsupported wall")
        objs.append(box(f"m3_target_{tg.name}", lo, hi, ORANGE))

    if variant == "b":
        # Shutter W closed: a panel filling the opening inside the wall thickness.
        cy, cz = w.center[1], w.center[2]
        objs.append(
            box(
                "variant_b_shutter_W",
                (x0 - t, cy - w.width / 2, cz - w.height / 2),
                (x0, cy + w.width / 2, cz + w.height / 2),
                RED,
            )
        )
    return objs


# --------------------------------------------------------------------- M4
# Scenario: search and rescue across unknown ground. Take off from S, get
# through a sparse wood, over a low pipe, through a dense wood and the one
# gate in a fence, confirm the target T from above, land in zone LZ. Every
# obstacle is OFF the map: the drone knows only S, T, LZ and the flight area,
# and must rely on its sensors (§3.4).
#
# Two levels share the woods, pipe, fence and target:
#   easy: -b adds one box on the way from the pipe to the gate; LZ (10.5, 10).
#   hard: a dead end (three walls, open to the west) sits on the straight
#         line S -> T right after the pipe; -b adds a temporary fence that
#         extends the dead end's north wall to the fence, so the gate can no
#         longer be approached from the south; LZ (10.5, 0).

M4_LEVELS = ("easy", "hard")

M4_START = (-11.0, -9.0)  # data only
M4_TARGET = (10.5, 6.0)  # small box on the ground
M4_OBSERVE = (10.5, 6.0, 2.0)  # hover here to confirm the target
M4_OBSERVE_HOLD_S = 5.0
M4_LANDING_ZONES = {"easy": (10.5, 10.0), "hard": (10.5, 0.0)}  # data only
M4_LANDING_RADIUS = 1.0

M4_TALL = 12.0  # pillars / walls: above the 9.0 m abort height, so never overflown
M4_Y_SPAN = (-15.0, 15.0)  # pipe and fence run past the +-12.5 m abort bounds: no way round

M4_BEAM_X = -1.0  # low pipe across the whole area: fly over it (z >= 2.4)
M4_BEAM_Z = (1.0, 1.4)
M4_BEAM_THICKNESS = 0.3

M4_FENCE_X = 8.0  # inner (west) face; thickness added to the east
M4_GATE_Y = (2.0, 5.0)  # the only gap in the fence

M4_PILLAR_RADIUS = 0.3
# Woods: (name, x range, y range, minimum centre distance). Wood B is denser.
M4_WOODS = (
    ("A", (-8.0, -3.0), (-12.0, 12.0), 4.5),
    ("B", (1.0, 6.0), (-12.0, 12.0), 3.0),
)

# easy -b: a box (scaffolding / vehicle) on the way from the pipe to the gate.
M4_EXTRA_SIZE = 1.5
M4_EXTRA_CENTER = (5.0, 3.5)
M4_EXTRA_JITTER = 1.0  # seed shifts the centre by up to +- this in x and y

# hard: dead end interior and its seed-dependent y shift.
M4_DEADEND_X = (1.0, 4.0)
M4_DEADEND_HALF_WIDTH = 3.5  # interior y = centre +- this (7 m wide)
M4_DEADEND_Y_CENTER = 0.0
# Kept low enough that the north wall / -b fence (top at centre + 3.7 m)
# stays clear of most of the gate (y 2-5).
M4_DEADEND_Y_JITTER = (-2.5, -1.5)

M4_PASSAGE_CLEARANCE = 1.1  # safety distance 1.0 m + estimation 0.1 m

Wall = tuple  # (name, lo, hi)


@dataclass(frozen=True)
class M4Layout:
    """The seed-dependent part of M4 (logged as the true environment)."""

    level: str
    seed: int
    pillars: tuple[tuple[str, float, float], ...]  # (wood, x, y)
    extra_center: tuple[float, float] | None  # easy: -b box centre
    deadend_y: float | None  # hard: dead end interior centre y


def _fence_walls() -> list[Wall]:
    (y0, y1), (g0, g1), t = M4_Y_SPAN, M4_GATE_Y, WALL_THICKNESS
    return [
        ("m4_fence_south", (M4_FENCE_X, y0, 0.0), (M4_FENCE_X + t, g0, M4_TALL)),
        ("m4_fence_north", (M4_FENCE_X, g1, 0.0), (M4_FENCE_X + t, y1, M4_TALL)),
    ]


def _deadend_walls(yc: float) -> list[Wall]:
    (x0, x1), hw, t = M4_DEADEND_X, M4_DEADEND_HALF_WIDTH, WALL_THICKNESS
    return [
        ("m4_deadend_south", (x0, yc - hw - t, 0.0), (x1 + t, yc - hw, M4_TALL)),
        ("m4_deadend_north", (x0, yc + hw, 0.0), (x1 + t, yc + hw + t, M4_TALL)),
        ("m4_deadend_east", (x1, yc - hw - t, 0.0), (x1 + t, yc + hw + t, M4_TALL)),
    ]


def _variant_b_walls(layout: M4Layout) -> list[Wall]:
    if layout.level == "easy":
        (ex, ey), h = layout.extra_center, M4_EXTRA_SIZE / 2
        return [("variant_b_obstacle", (ex - h, ey - h, 0.0), (ex + h, ey + h, M4_TALL))]
    yc, hw, t = layout.deadend_y, M4_DEADEND_HALF_WIDTH, WALL_THICKNESS
    return [("variant_b_fence", (M4_DEADEND_X[1] + t, yc + hw, 0.0), (M4_FENCE_X, yc + hw + t, M4_TALL))]


def _keep_clear(level: str, yc: float | None = None) -> list[tuple[float, float, float, float]]:
    """Areas (x0, x1, y0, y1) kept free of pillars."""
    sx, sy = M4_START
    m = M4_PILLAR_RADIUS + 0.1
    areas = [
        (sx - 2.5, sx + 2.5, sy - 2.5, sy + 2.5),  # start pad
        (5.5, M4_FENCE_X, M4_GATE_Y[0] - 1.0, M4_GATE_Y[1] + 1.0),  # in front of the gate
    ]
    if level == "easy":
        # Wherever the -b box may stand, also in -a (same wood in -a and -b).
        (cx, cy), h, j = M4_EXTRA_CENTER, M4_EXTRA_SIZE / 2, M4_EXTRA_JITTER
        areas.append((cx - h - j - m, cx + h + j + m, cy - h - j - m, cy + h + j + m))
    else:
        (dx0, dx1), hw, t = M4_DEADEND_X, M4_DEADEND_HALF_WIDTH, WALL_THICKNESS
        # Dead end walls, interior and mouth (from the pipe side), so it can be entered.
        areas.append((dx0 - 1.4, dx1 + t + m, yc - hw - t - m, yc + hw + t + m))
        # Where the -b temporary fence stands, also in -a.
        areas.append((dx1, M4_FENCE_X, yc + hw - m, yc + hw + t + m))
    return areas


def _sample_wood(rng: np.random.Generator, placed: list, keep_clear, wood: str, xr, yr, min_dist: float) -> None:
    """Dart throwing: random points kept >= min_dist from every pillar so far."""
    misses = 0
    while misses < 3000:
        x, y = rng.uniform(*xr), rng.uniform(*yr)
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in keep_clear) or any(
            np.hypot(x - px, y - py) < max(min_dist, d) for _, px, py, d in placed
        ):
            misses += 1
            continue
        placed.append((wood, x, y, min_dist))
        misses = 0


def _free_grid(pillars, walls, cell: float = 0.2):
    """Grid of cells at least M4_PASSAGE_CLEARANCE from every pillar and wall.

    Flat check at cruise height: the pipe is ignored (it is flown over).
    """
    xs = np.arange(-12.5, 12.5 + cell / 2, cell)
    ys = np.arange(-12.5, 12.5 + cell / 2, cell)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    c = M4_PASSAGE_CLEARANCE
    free = np.ones(X.shape, dtype=bool)
    for _, px, py in pillars:
        free &= np.hypot(X - px, Y - py) >= M4_PILLAR_RADIUS + c
    for _, lo, hi in walls:
        ex = np.maximum(np.maximum(lo[0] - X, X - hi[0]), 0.0)
        ey = np.maximum(np.maximum(lo[1] - Y, Y - hi[1]), 0.0)
        free &= np.hypot(ex, ey) >= c
    return xs, ys, free


def _reachable(xs, ys, free, start, goal) -> bool:
    """Breadth-first search over free grid cells (4-connected)."""
    cell = xs[1] - xs[0]

    def idx(p):
        return int(round((p[0] - xs[0]) / cell)), int(round((p[1] - ys[0]) / cell))

    s, g = idx(start), idx(goal)
    if not (free[s] and free[g]):
        return False
    seen = np.zeros_like(free)
    seen[s] = True
    queue = deque([s])
    while queue:
        i, j = queue.popleft()
        if (i, j) == g:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < free.shape[0] and 0 <= b < free.shape[1] and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                queue.append((a, b))
    return False


def _static_walls(layout: M4Layout) -> list[Wall]:
    walls = _fence_walls()
    if layout.level == "hard":
        walls += _deadend_walls(layout.deadend_y)
    return walls


def m4_layout(seed: int, level: str = "easy") -> M4Layout:
    """Random woods (and -b box / dead end position) for ``seed``.

    Same seed and level, same layout. Retried (continuing the same random
    stream) until both -a and -b leave a passage from S to T with
    M4_PASSAGE_CLEARANCE.
    """
    if level not in M4_LEVELS:
        raise ValueError(f"unknown level {level!r}")
    rng = np.random.default_rng(seed)
    for _ in range(20):
        extra, yc = None, None
        if level == "easy":
            j = rng.uniform(-M4_EXTRA_JITTER, M4_EXTRA_JITTER, size=2)
            extra = (round(float(M4_EXTRA_CENTER[0] + j[0]), 3), round(float(M4_EXTRA_CENTER[1] + j[1]), 3))
        else:
            yc = round(float(rng.uniform(*M4_DEADEND_Y_JITTER)) + M4_DEADEND_Y_CENTER, 3)
        keep = _keep_clear(level, yc=yc)
        placed: list = []
        for wood, xr, yr, min_dist in M4_WOODS:
            _sample_wood(rng, placed, keep, wood, xr, yr, min_dist)
        pillars = tuple((w, round(float(x), 3), round(float(y), 3)) for w, x, y, _ in placed)
        layout = M4Layout(level, seed, pillars, extra, yc)
        walls_a = _static_walls(layout)
        walls_b = walls_a + _variant_b_walls(layout)
        if all(_reachable(*_free_grid(pillars, w), M4_START, M4_TARGET) for w in (walls_a, walls_b)):
            return layout
    raise RuntimeError(f"no passable M4 {level} layout found for seed {seed}")


def m4_objects(variant: str = "a", seed: int = 1001, level: str = "easy") -> list[dict]:
    """Static objects for M4 (search and rescue). All are off the map.

    Args:
        variant: ``"a"`` or ``"b"`` (easy: one more box before the gate;
            hard: a temporary fence closes the way to the gate from the south).
        seed: decides the woods and the -b box / dead end position.
        level: ``"easy"`` or ``"hard"`` (hard adds the dead end).
    """
    if variant not in ("a", "b"):
        raise ValueError(f"unknown variant {variant!r}")
    layout = m4_layout(seed, level)
    y0, y1 = M4_Y_SPAN
    objs: list[dict] = []

    counters = {"A": 0, "B": 0}
    for wood, x, y in layout.pillars:
        counters[wood] += 1
        objs.append(
            {
                "name": f"m4_pillar_{wood}{counters[wood]:02d}",
                "shape": "cylinder",
                "position": [x, y, M4_TALL / 2],
                "size": [2 * M4_PILLAR_RADIUS, 0.0, M4_TALL],
                "color": GREEN,
            }
        )
    bx, (bz0, bz1), bt = M4_BEAM_X, M4_BEAM_Z, M4_BEAM_THICKNESS
    objs.append(box("m4_beam", (bx - bt / 2, y0, bz0), (bx + bt / 2, y1, bz1)))
    for name, lo, hi in _static_walls(layout):
        objs.append(box(name, lo, hi))
    tx, ty = M4_TARGET
    objs.append(box("m4_target_T", (tx - 0.3, ty - 0.3, 0.0), (tx + 0.3, ty + 0.3, 0.3), ORANGE))
    if variant == "b":
        for name, lo, hi in _variant_b_walls(layout):
            objs.append(box(name, lo, hi, RED))
    return objs

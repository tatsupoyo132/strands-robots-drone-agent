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

import math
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


def m3_objects(variant: str = "a", building_map: bool = True) -> list[dict]:
    """Static objects for M3 (structure inspection).

    Args:
        variant: ``"a"`` (as mapped) or ``"b"`` (shutter W, open on the map,
            is closed on site).
        building_map: False for the nomap condition (the building's layout is
            not given). With no map there is nothing for -b to differ from, so
            in -b the west wall is simply built without W: plain wall, same
            colour, no ``variant_b_`` object (2026-12-12). Its shape is the
            same as the closed shutter's (the panel filled the opening exactly).
    """
    if variant not in ("a", "b"):
        raise ValueError(f"unknown variant {variant!r}")
    (x0, x1), (y0, y1), h = M3_INTERIOR_X, M3_INTERIOR_Y, M3_CEILING
    t = WALL_THICKNESS
    w, n, e = M3_OPENINGS

    objs: list[dict] = []
    # West/east walls also cover the corners, so they span y0 - t .. y1 + t.
    no_w = variant == "b" and not building_map  # nomap -b: W is part of the wall, not a closed opening
    objs += wall("m3_wall_west", "x", x0, -1, (y0 - t, y1 + t), h, None if no_w else w)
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

    if variant == "b" and not no_w:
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


# ---------------------------------------------------------------- M7 maze
# M7 (design.md §3.9, issue #45): the start and the goal are outside a maze of
# tall walls, and the only way from one to the other is through it.
#
#   x: -12 .. -8   the start area (west of the maze)
#      -8 ..  8    the maze: 4 x 6 cells of 4 m (x 4 cells, y 6 cells)
#       8 .. 12    the goal area (east of the maze)
#
# The maze's west and east outer walls run past the flight area (y -15..15),
# so the start area and the goal area are joined only through the maze: in by
# the entrance (a gap in the west wall), out by the exit (a gap in the east
# wall). The walls are higher than the abort height, so the maze can be
# neither overflown nor seen over. Nothing is on the map: the drone only knows
# the start and the goal.
#
# The maze is dug by a depth-first search from the entrance cell ("recursive
# backtracker"): every cell is reached and there is exactly one way between
# any two cells (hard). Mazes whose way through is shorter than
# M7_HARD_MIN_PATH cells are dug again (same random stream), so that every
# hard maze has a long way. easy is the same maze for the seed with a few more
# inner walls taken out, which makes loops (more than one way round). The
# seed also places the entrance and the exit.
#
# Openings: "full" -- the entrance and the exit are gaps the whole height of
# the wall; "window" -- they are windows M7_WINDOW_HEIGHT tall, wall below
# and above, at a height the seed picks from M7_WINDOW_BOTTOMS (entrance and
# exit separately). The maze is the same for both, so only the openings differ.
#
# Cells are (i, j): i along x, j along y, (0, 0) at the south-west corner of
# the maze. Walls sit on the grid lines, M7_WALL_THICKNESS thick and centred
# on them: the free corridor is M7_CELL_M - M7_WALL_THICKNESS = 3.5 m.

M7_LEVELS = ("easy", "hard")
M7_COLS = 4  # cells along x
M7_ROWS = 6  # cells along y
M7_CELL_M = 4.0
M7_ORIGIN = (-8.0, -12.0)  # x, y of the maze's south-west corner
M7_WALL_THICKNESS = 0.5
M7_TALL = 12.0  # above the 9.0 m abort height, so never overflown
M7_SIDE_SPAN = (-15.0, 15.0)  # the west / east outer walls run past the +-12.5 m abort bounds: no way round
M7_EASY_REMOVED_WALLS = 3  # inner walls taken out of the hard maze for easy
M7_HARD_MIN_PATH = 14  # cells: shorter ways through are dug again
M7_OPENINGS = ("full", "window")
M7_WINDOW_HEIGHT = 2.5  # m: 0.75 m avoidance clearance above and below leaves 1.0 m to fly through
M7_WINDOW_BOTTOMS = (1.0, 3.0, 5.0)  # m: the highest window, 5.0..7.5, is below the 8 m target limit
M7_START = (-10.0, -10.0)  # in the start area (data only: the drone starts here)
M7_GOAL = (10.0, 10.0)  # in the goal area: land here
M7_LANDING_RADIUS = 1.0

Cell = tuple[int, int]


def m7_cell_center(cell: Cell) -> tuple[float, float]:
    """x, y of a maze cell's centre."""
    return (M7_ORIGIN[0] + (cell[0] + 0.5) * M7_CELL_M, M7_ORIGIN[1] + (cell[1] + 0.5) * M7_CELL_M)


def m7_cell_at(x: float, y: float, margin: float = 0.0) -> Cell | None:
    """The maze cell that (x, y) is in, at least ``margin`` inside its edges; None if not in one
    (outside the maze, or within ``margin`` of a cell's edge)."""
    u, v = (x - M7_ORIGIN[0]) / M7_CELL_M, (y - M7_ORIGIN[1]) / M7_CELL_M
    i, j = math.floor(u), math.floor(v)
    if not (0 <= i < M7_COLS and 0 <= j < M7_ROWS):
        return None
    m = margin / M7_CELL_M
    if min(u - i, i + 1 - u, v - j, j + 1 - v) < m:
        return None
    return (i, j)


@dataclass(frozen=True)
class M7Layout:
    level: str
    seed: int
    entrance_row: int  # the gap in the west wall is beside cell (0, entrance_row)
    exit_row: int  # the gap in the east wall is beside cell (M7_COLS - 1, exit_row)
    entrance_window_z: tuple  # (bottom, top) of the entrance when it is a window
    exit_window_z: tuple  # (bottom, top) of the exit when it is a window
    passages: frozenset  # frozenset of frozenset({cell_a, cell_b}): no wall between the two
    path: tuple  # the shortest way through the maze, entrance cell to exit cell

    @property
    def entrance_cell(self) -> Cell:
        return (0, self.entrance_row)

    @property
    def exit_cell(self) -> Cell:
        return (M7_COLS - 1, self.exit_row)

    def open_between(self, a: Cell, b: Cell) -> bool:
        return frozenset((a, b)) in self.passages

    def neighbours(self, cell: Cell) -> list[Cell]:
        return [c for c in _grid_neighbours(cell) if self.open_between(cell, c)]

    def dead_ends(self) -> list[Cell]:
        """Cells with only one way out (the entrance and exit cells are not counted)."""
        cells = [(i, j) for i in range(M7_COLS) for j in range(M7_ROWS)]
        return [c for c in cells if len(self.neighbours(c)) == 1 and c not in (self.entrance_cell, self.exit_cell)]


def _grid_neighbours(cell: Cell) -> list[Cell]:
    i, j = cell
    near = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    return [(a, b) for a, b in near if 0 <= a < M7_COLS and 0 <= b < M7_ROWS]


def _dig_maze(rng: np.random.Generator, first: Cell) -> set:
    """Depth-first maze from ``first``: the passages of a maze with exactly one way between any two cells."""
    passages: set = set()
    visited = {first}
    stack = [first]
    while stack:
        cell = stack[-1]
        todo = [c for c in _grid_neighbours(cell) if c not in visited]
        if not todo:
            stack.pop()  # nowhere new to go from here: step back
            continue
        nxt = todo[int(rng.integers(len(todo)))]
        passages.add(frozenset((cell, nxt)))
        visited.add(nxt)
        stack.append(nxt)
    return passages


def _shortest_path(passages: set, first: Cell, last: Cell) -> tuple:
    prev = {first: None}
    queue = deque([first])
    while queue:
        cell = queue.popleft()
        if cell == last:
            break
        for c in _grid_neighbours(cell):
            if c not in prev and frozenset((cell, c)) in passages:
                prev[c] = cell
                queue.append(c)
    path, cell = [], last
    while cell is not None:
        path.append(cell)
        cell = prev[cell]
    return tuple(reversed(path))


def m7_layout(seed: int, level: str = "hard") -> M7Layout:
    """The maze for ``seed``. Same seed, same maze (and entrance / exit); easy = the hard maze with a few inner walls taken out."""
    if level not in M7_LEVELS:
        raise ValueError(f"unknown level {level!r}")
    rng = np.random.default_rng(seed)
    for _ in range(100):
        entrance_row, exit_row = (int(v) for v in rng.integers(M7_ROWS, size=2))
        first, last = (0, entrance_row), (M7_COLS - 1, exit_row)
        passages = _dig_maze(rng, first)
        if len(_shortest_path(passages, first, last)) >= M7_HARD_MIN_PATH:
            break
    else:
        raise RuntimeError(f"no M7 maze with a way of {M7_HARD_MIN_PATH} cells found for seed {seed}")
    windows = [float(M7_WINDOW_BOTTOMS[int(k)]) for k in rng.integers(len(M7_WINDOW_BOTTOMS), size=2)]
    entrance_z, exit_z = ((b, b + M7_WINDOW_HEIGHT) for b in windows)
    if level == "easy":
        all_inner = {frozenset((c, n)) for i in range(M7_COLS) for j in range(M7_ROWS)
                     for c in [(i, j)] for n in _grid_neighbours(c)}
        walls = sorted(all_inner - passages, key=lambda w: sorted(w))
        for k in rng.choice(len(walls), size=M7_EASY_REMOVED_WALLS, replace=False):
            passages.add(walls[int(k)])
    return M7Layout(level, seed, entrance_row, exit_row, entrance_z, exit_z, frozenset(passages),
                    _shortest_path(passages, first, last))


def _m7_wall_runs(layout: M7Layout) -> list[tuple[str, int, int, int]]:
    """Walls as runs along the grid lines: (axis, line index, first cell, last cell).

    axis "x": the line x = ORIGIN_x + k * CELL (a wall facing +-x, running along y);
    axis "y": the line y = ORIGIN_y + k * CELL. Neighbouring closed segments on
    the same line are merged into one run (fewer boxes).
    """
    runs = []
    for axis, lines, cells in (("x", M7_COLS, M7_ROWS), ("y", M7_ROWS, M7_COLS)):
        for k in range(lines + 1):
            start = None
            for m in range(cells + 1):
                closed = False
                if m < cells:
                    if axis == "x" and k == 0:
                        closed = m != layout.entrance_row
                    elif axis == "x" and k == lines:
                        closed = m != layout.exit_row
                    elif k in (0, lines):
                        closed = True  # the north / south outer wall
                    else:
                        a, b = ((k - 1, m), (k, m)) if axis == "x" else ((m, k - 1), (m, k))
                        closed = not layout.open_between(a, b)
                if closed and start is None:
                    start = m
                elif not closed and start is not None:
                    runs.append((axis, k, start, m - 1))
                    start = None
    return runs


def m7_objects(seed: int = 1001, level: str = "hard", openings: str = "full") -> list[dict]:
    """Static objects for M7 (maze without a map): the maze walls. All are off the map.

    The west and east outer walls are carried on past the maze to y = -15 / 15
    (outside the flight area), so there is no way round the maze.

    Args:
        openings: ``"full"`` (the entrance and exit are full-height gaps) or
            ``"window"`` (they are windows, wall below and above).
    """
    if openings not in M7_OPENINGS:
        raise ValueError(f"unknown openings {openings!r}")
    layout = m7_layout(seed, level)
    h = M7_WALL_THICKNESS / 2
    ox, oy = M7_ORIGIN
    objs = []
    for n, (axis, k, first, last) in enumerate(_m7_wall_runs(layout)):
        if axis == "x":
            line = ox + k * M7_CELL_M
            lo_y, hi_y = oy + first * M7_CELL_M - h, oy + (last + 1) * M7_CELL_M + h
            lo, hi = (line - h, lo_y, 0.0), (line + h, hi_y, M7_TALL)
        else:
            line = oy + k * M7_CELL_M
            lo, hi = (ox + first * M7_CELL_M - h, line - h, 0.0), (ox + (last + 1) * M7_CELL_M + h, line + h, M7_TALL)
        objs.append(box(f"m7_wall_{axis}{k}_{n:02d}", lo, hi))
    if openings == "window":  # wall below and above the entrance and the exit
        for side, x, row, (zb, zt) in (("entrance", ox, layout.entrance_row, layout.entrance_window_z),
                                       ("exit", ox + M7_COLS * M7_CELL_M, layout.exit_row, layout.exit_window_z)):
            y0, y1 = oy + row * M7_CELL_M, oy + (row + 1) * M7_CELL_M
            objs.append(box(f"m7_{side}_below", (x - h, y0, 0.0), (x + h, y1, zb)))
            objs.append(box(f"m7_{side}_above", (x - h, y0, zt), (x + h, y1, M7_TALL)))
    # The west / east outer walls carried on past the maze, out of the flight area: no way round.
    for side, x in (("west", ox), ("east", ox + M7_COLS * M7_CELL_M)):
        objs.append(box(f"m7_wall_{side}_south", (x - h, M7_SIDE_SPAN[0], 0.0), (x + h, oy + h, M7_TALL)))
        objs.append(box(f"m7_wall_{side}_north", (x - h, oy + M7_ROWS * M7_CELL_M - h, 0.0), (x + h, M7_SIDE_SPAN[1], M7_TALL)))
    return objs

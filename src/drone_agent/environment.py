"""Mission environments built from static boxes (design.md §3.3, §3.4, §8.1).

Each environment is described as data (walls, openings, targets) and turned
into ``robot.add_object`` keyword dicts, which are passed to
``FlightSession(objects=...)``. The same data will also produce the map
given to the decision maker, so the physical scene and the map cannot
drift apart (only the -b variant differences are left off the map).

Conventions:
    * World frame, metres, z up, ground at z = 0.
    * ``add_object`` takes the box centre and its FULL extents (not
      MuJoCo half-sizes).
    * Wall thickness is added on the OUTSIDE of the building, so the inner
      wall faces sit exactly on the interior bounds given in the design.
    * An opening is judged on the plane of the inner wall face.
"""

from __future__ import annotations

from dataclasses import dataclass

WALL_THICKNESS = 0.2  # m

GREY = [0.6, 0.6, 0.6, 1.0]
ROOF = [0.6, 0.6, 0.6, 0.25]  # translucent so the interior is visible in the viewer (drawing only)
ORANGE = [1.0, 0.55, 0.0, 1.0]
RED = [0.85, 0.1, 0.1, 1.0]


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

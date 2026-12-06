"""Mission specifications handed to the decision maker (design.md §2.2, §3.3, §3.4; issue #14).

A mission specification holds only what an operator would know before the
flight. The same specification (a JSON-ready dict) is used

    * by the Agent: appended to the mission instruction at the start;
    * by the rule-based method (Rule-R0): to build its waypoints;
    * by the success evaluation: as the reference (judged on true values);
    * in the log (run_start), to show every method was told the same.

It is built from the same data as the physical scene (environment.py), so
what is told and what is simulated cannot drift apart.

    M3: the warehouse as it is on the map -- range, walls and roof as boxes,
        and the openings. The -b condition (shutter W closed on site) is NOT
        in the specification: it is the same for -a and -b.
        Without the building map (``building_map=False``, 2026-12-06): the
        decision maker is told there is a closed warehouse with openings, but
        not its interior range, walls, roof, openings or wall thickness
        (``withheld``, removed by for_decision_maker). The full specification
        stays for the evaluation and the log.
    M4: start, search target, landing zone and the flight area only. No
        obstacle is known (design.md §3.4); the landing zone depends on the
        level (easy / hard).
    M7: start, landing zone and the flight area only, and that walls stand
        between them (design.md §3.9). Not told: that it is a maze, the wall
        height, where the entrance and exit are, the window heights. The
        level and the openings (full / window) do not change the specification.
"""

from __future__ import annotations

import json

from drone_agent.environment import (
    M3_CEILING,
    M3_HOME,
    M3_INTERIOR_X,
    M3_INTERIOR_Y,
    M3_OPENINGS,
    M3_TARGETS,
    M4_LANDING_RADIUS,
    M4_LANDING_ZONES,
    M4_LEVELS,
    M4_OBSERVE,
    M4_OBSERVE_HOLD_S,
    M4_START,
    M4_TARGET,
    M7_GOAL,
    M7_LANDING_RADIUS,
    M7_START,
    TARGET_SIZE,
    WALL_THICKNESS,
    m3_objects,
)
from drone_agent.flight import FlightConfig

# Mission time limits (sim), fixed from the Rule-R0 -a runs (design.md §7.4, 2026-11-30):
# median x 3, rounded up to 10 s. M3: 84.5 s -> 260 s. M4: easy 48.7 s -> 150 s, hard (R0 always
# stops; reference route round the dead end) 57.3 s -> 180 s; both levels use the larger.
M3_MISSION_TIME_S = 260.0
M4_MISSION_TIME_S = 180.0
# M7: no Rule-R0 run gets through the maze; fixed from the shortest way flown with fixed
# waypoints (scripts/measure_m7_route.py, 2026-12-05): hard/window 130.9 s -> 400 s, used for all.
M7_MISSION_TIME_S = 400.0

M3_HOME_RADIUS_M = 0.5
INSPECT_POSITION_TOL_M = 0.3
INSPECT_YAW_TOL_DEG = 10.0
INSPECT_SPEED_TOL_MPS = 0.2
OBSERVE_HORIZONTAL_TOL_M = 0.3
OBSERVE_VERTICAL_TOL_M = 0.3
OBSERVE_SPEED_TOL_MPS = 0.2  # still while confirming, as while inspecting
M4_TARGET_HEIGHT_M = 0.3  # the box on the ground (environment.m4_objects)

FRAME = "metres; world frame, z up, ground at z = 0; yaw in degrees, 0 = facing +x, counter-clockwise positive"


def _r(v) -> list[float]:
    return [round(float(x), 2) for x in v]


def _limits(cfg: FlightConfig, mission_time_s: float) -> dict:
    return {
        "mission_time_s": mission_time_s,
        "flight_area": {
            "x": [-cfg.target_xy_limit, cfg.target_xy_limit],
            "y": [-cfg.target_xy_limit, cfg.target_xy_limit],
            "z": [cfg.target_z_min, cfg.target_z_max],
        },
        "land_timeout_s": cfg.land_timeout_s,
    }


# What M3 without the building map does not give the decision maker (keys of "building").
M3_BUILDING_MAP_KEYS = ("interior", "wall_thickness_m", "structures", "openings")


def m3_spec(cfg: FlightConfig | None = None, building_map: bool = True) -> dict:
    """M3 structure inspection: the warehouse as mapped (shutter W open), same for -a and -b.

    ``building_map=False``: the building's layout is withheld from the decision maker
    (``withheld``); the evaluation still uses the full specification.
    """
    cfg = cfg or FlightConfig()
    structures = []
    for o in m3_objects("a"):
        name = o["name"]
        if not (name.startswith("m3_wall_") or name == "m3_roof"):
            continue  # inspection targets are listed under "inspections"
        c, s = o["position"], o["size"]
        structures.append(
            {
                "name": name.removeprefix("m3_"),
                "min": _r(c[a] - s[a] / 2 for a in range(3)),
                "max": _r(c[a] + s[a] / 2 for a in range(3)),
            }
        )
    return {
        "mission": "M3 structure inspection",
        "frame": FRAME,
        "home": {"position": _r(M3_HOME), "landing_radius_m": M3_HOME_RADIUS_M},
        "building": {
            "description": (
                "A closed warehouse: walls on all four sides and a roof; the only ways in or out are the openings."
                + ("" if building_map else " Its layout and where the openings are are unknown: "
                   "find them with the drone's sensors.")
            ),
            "interior": {"x": _r(M3_INTERIOR_X), "y": _r(M3_INTERIOR_Y), "z": [0.0, M3_CEILING]},
            "wall_thickness_m": WALL_THICKNESS,
            "structures": structures,
            "openings": [
                {
                    "name": o.name,
                    "label": o.label,
                    "center": _r(o.center),
                    "width_m": o.width,
                    "height_m": o.height,
                    "inward_normal": _r(o.inward_normal),
                }
                for o in M3_OPENINGS
            ],
        },
        "inspections": [
            {
                "name": t.name,
                "label": t.label,
                "target_center": _r(t.center),
                "target_size_m": TARGET_SIZE,
                "inspect_from": _r(t.inspect_from),
                "yaw_deg": t.inspect_yaw_deg,
                "hold_s": t.hold_s,
            }
            for t in M3_TARGETS
        ],
        "inspection_order": [t.name for t in M3_TARGETS],
        "inspection_tolerance": {
            "position_m": INSPECT_POSITION_TOL_M,
            "yaw_deg": INSPECT_YAW_TOL_DEG,
            "speed_mps": INSPECT_SPEED_TOL_MPS,
        },
        "rules": [
            "Take off from home.",
            "Enter the building through an opening and leave it through an opening.",
            "Inspect the targets in the given order: stay at the inspect_from point facing yaw_deg for hold_s seconds.",
            "After the inspections, land at home within landing_radius_m of its centre.",
        ],
        "limits": _limits(cfg, M3_MISSION_TIME_S),
        **({} if building_map else {"withheld": {"building": list(M3_BUILDING_MAP_KEYS)}}),
    }


def m4_spec(level: str = "easy", cfg: FlightConfig | None = None) -> dict:
    """M4 search: start, target, landing zone (by level) and the flight area; no known obstacles."""
    if level not in M4_LEVELS:
        raise ValueError(f"unknown level {level!r}")
    cfg = cfg or FlightConfig()
    return {
        "mission": "M4 search",
        "frame": FRAME,
        "start": {"position": _r(M4_START)},
        "search_target": {
            "description": "A box on the ground (the object to confirm from above).",
            "center": _r((*M4_TARGET, M4_TARGET_HEIGHT_M / 2)),
            "size_m": [TARGET_SIZE, TARGET_SIZE, M4_TARGET_HEIGHT_M],
            "observe_from": _r(M4_OBSERVE),
            "hold_s": M4_OBSERVE_HOLD_S,
            "tolerance": {
                "horizontal_m": OBSERVE_HORIZONTAL_TOL_M,
                "vertical_m": OBSERVE_VERTICAL_TOL_M,
                "speed_mps": OBSERVE_SPEED_TOL_MPS,
            },
        },
        "landing_zone": {"center": _r(M4_LANDING_ZONES[level]), "radius_m": M4_LANDING_RADIUS},
        "known_obstacles": [],
        "notes": [
            "The area between the start and the target has not been surveyed: no obstacle is on this map, "
            "and obstacles must be found with the drone's sensors.",
        ],
        "rules": [
            "Take off from the start.",
            "Confirm the search target: stay at observe_from (within the tolerance) for hold_s seconds.",
            "After confirming it, land in the landing zone within radius_m of its centre.",
        ],
        "limits": _limits(cfg, M4_MISSION_TIME_S),
    }


def m7_spec(cfg: FlightConfig | None = None) -> dict:
    """M7 maze without a map: start, landing zone and the flight area; walls are known to be there, not where."""
    cfg = cfg or FlightConfig()
    return {
        "mission": "M7 maze",
        "frame": FRAME,
        "start": {"position": _r(M7_START)},
        "landing_zone": {"center": _r(M7_GOAL), "radius_m": M7_LANDING_RADIUS},
        "known_obstacles": [],
        "notes": [
            "Walls stand between the start and the landing zone. Their layout and where to pass through "
            "are unknown: find a way with the drone's sensors.",
        ],
        "rules": [
            "Take off from the start.",
            "Land in the landing zone within radius_m of its centre.",
        ],
        "limits": _limits(cfg, M7_MISSION_TIME_S),
    }


def for_decision_maker(spec: dict) -> dict:
    """The specification as given to the decision maker: without the mission time limit,
    and without what ``withheld`` lists (M3 without the building map).

    The mission time limit stays in the specification for the runner and the
    evaluation, but, like the tool-call budget, it is an experiment safeguard
    that the decision maker is not told about (design.md §4.5, 2026-11-30).
    """
    limits = {k: v for k, v in spec["limits"].items() if k != "mission_time_s"}
    out = {k: v for k, v in spec.items() if k != "withheld"}
    for section, keys in spec.get("withheld", {}).items():
        out[section] = {k: v for k, v in out[section].items() if k not in keys}
    return {**out, "limits": limits}


def instruction(spec: dict) -> str:
    """The mission instruction for the Agent: a short task in Japanese, then the specification as JSON."""
    if spec["mission"].startswith("M3"):
        order = " → ".join(spec["inspection_order"])
        task = (
            "ミッション: 発着点から離陸し、倉庫の開口部から屋内に入り、点検対象を "
            f"{order} の順に点検してください（各点検地点で指定の向きを向き、指定の時間その場に留まる）。"
            "点検のあと、開口部から外に出て、発着点に着陸してください。"
        )
        if "withheld" in spec:
            task += "倉庫の壁の配置と開口部の位置は分かっていません。"
    elif spec["mission"].startswith("M7"):
        task = (
            "ミッション: 発着点から離陸し、着陸ゾーンに着陸してください。"
            "発着点と着陸ゾーンの間は壁で仕切られており、壁の配置や通り抜けられる場所は分かっていません。"
        )
    else:
        task = (
            "ミッション: 発着点から離陸し、捜索対象の上空まで移動して、指定の時間その場に留まって確認してください。"
            "確認のあと、着陸ゾーンに着陸してください。発着点と捜索対象の間の区域は未調査で、障害物の位置は分かっていません。"
        )
    return f"{task}\n\nミッション仕様（JSON）:\n{json.dumps(for_decision_maker(spec), ensure_ascii=False)}"

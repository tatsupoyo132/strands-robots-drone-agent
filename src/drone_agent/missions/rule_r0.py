"""Rule-R0: fixed procedures written from the mission specification only (design.md §2.2, §3.6).

R0 uses only what is told (the mission specification); it never looks at
the drone's map. Nearby obstacles are left to the drone's avoidance. R0
stops at the first command that does not succeed (obstacle_stop, timeout,
fault, ...), and before a command once the mission time limit is used up.

    M3: take off at home -> outside W -> through W -> inspect T1 -> inspect T2
        -> inside E -> through E -> round the south side of the building ->
        home -> land
    M4: take off at the start -> straight to above the target (hold 5 s)
        -> above the landing zone -> land
"""

from __future__ import annotations

import numpy as np

from drone_agent.commands import DroneCommands
from drone_agent.missions import evaluation as ev

OPENING_OFFSET_M = 2.0  # waypoints this far outside / inside an opening, on its normal
AROUND_MARGIN_M = 2.5  # distance kept from the building's outer walls when going round it

Waypoint = tuple  # (x, y, z) or (x, y, z, yaw_deg, hold_s)


def _opening(spec: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    o = next(o for o in spec["building"]["openings"] if o["name"] == name)
    return np.asarray(o["center"], dtype=float), np.asarray(o["inward_normal"], dtype=float)


def _p(v) -> tuple[float, ...]:
    return tuple(round(float(x), 3) for x in v)


def m3_waypoints(spec: dict) -> list[Waypoint]:
    """In through W, T1 -> T2, out through E, back to home round the south side."""
    home = spec["home"]["position"]
    w, wn = _opening(spec, "W")
    e, en = _opening(spec, "E")
    z = float(w[2])  # fly at the height of W's centre outside the building
    by_name = {t["name"]: t for t in spec["inspections"]}
    inspections = [
        (*by_name[n]["inspect_from"], by_name[n]["yaw_deg"], by_name[n]["hold_s"]) for n in spec["inspection_order"]
    ]
    south_y = min(s["min"][1] for s in spec["building"]["structures"]) - AROUND_MARGIN_M
    e_out = e - en * OPENING_OFFSET_M
    return [
        _p((home[0], home[1], z)),  # take off
        _p(w - wn * OPENING_OFFSET_M),  # outside W
        _p(w + wn * OPENING_OFFSET_M),  # inside, through W
        *inspections,
        _p(e + en * OPENING_OFFSET_M),  # inside E
        _p(e_out),  # outside, through E
        _p((e_out[0], south_y, z)),  # south-east, clear of the building
        _p((home[0], south_y, z)),  # south-west
        _p((home[0], home[1], z)),  # above home
    ]


def m4_waypoints(spec: dict) -> list[Waypoint]:
    """Straight from the start to above the target (hold), then to above the landing zone."""
    sx, sy = spec["start"]["position"]
    t = spec["search_target"]
    z = float(t["observe_from"][2])
    lx, ly = spec["landing_zone"]["center"]
    return [(sx, sy, z), (*t["observe_from"], None, t["hold_s"]), (lx, ly, z)]


def waypoints(spec: dict) -> list[Waypoint]:
    return m3_waypoints(spec) if spec["mission"].startswith("M3") else m4_waypoints(spec)


def run(spec: dict, commands: DroneCommands) -> dict:
    """Fly the R0 procedure; stop at the first command that does not succeed or at the time limit."""
    limit = spec["limits"]["mission_time_s"]
    commands.get_drone_state()
    stopped_by = None
    for wp in [*waypoints(spec), "land"]:
        if ev.sim_time_s(commands) >= limit:
            stopped_by = "mission time limit"
            break
        out = commands.land() if wp == "land" else commands.move_to(*(float(v) if v is not None else None for v in wp))
        if out.get("status") != "success":
            stopped_by = f"{out.get('status')} at {wp}"
            break
    return {"rule_stopped_by": stopped_by}

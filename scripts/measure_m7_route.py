"""Fly M7's shortest way with fixed waypoints, to check the maze can be flown and to set its time limit (#45 ③).

No Bedrock calls. For each condition (level x openings x seed) the drone
flies the way an operator who already knew the maze would: take off at the
start, to the outside of the entrance, through it, along the shortest way
through the maze (one waypoint per turn: straight runs of cells are flown in
one move), out through the exit, to above the goal, land. With windows it
enters at the entrance window's middle height and changes to the exit
window's middle height in the exit cell.

This is a yardstick (the maze known from the start), not a method to
compare: the mission time limit is set from it (design.md §3.9).

    python scripts/measure_m7_route.py --seeds 1001-1005
    python scripts/measure_m7_route.py --levels hard --openings window --seeds 1004 --viewer
"""

from __future__ import annotations

import argparse
import math
import statistics as st
import sys

from drone_agent.environment import (
    M7_GOAL,
    M7_LANDING_RADIUS,
    M7_LEVELS,
    M7_OPENINGS,
    M7_START,
    m7_cell_center,
    m7_layout,
    m7_objects,
)
from drone_agent.flight import FlightSession

CRUISE_Z = 2.0  # m, height flown with full-height openings


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    return seeds


def route(seed: int, level: str, openings: str) -> list[tuple[float, float, float]]:
    """Waypoints from take-off to above the goal (the landing is separate)."""
    lay = m7_layout(seed, level)
    z_in = sum(lay.entrance_window_z) / 2 if openings == "window" else CRUISE_Z
    z_out = sum(lay.exit_window_z) / 2 if openings == "window" else CRUISE_Z
    cells = list(lay.path)
    # keep only the turns (and both ends) of the way through the maze
    turns = [cells[0]]
    for prev, cur, nxt in zip(cells, cells[1:], cells[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            turns.append(cur)
    turns.append(cells[-1])
    _, y_in = m7_cell_center(lay.entrance_cell)
    x_out, y_out = m7_cell_center(lay.exit_cell)
    wps = [(M7_START[0], M7_START[1], z_in),  # take off
           (M7_START[0], y_in, z_in)]  # outside the entrance
    for c in turns[:-1]:
        wps.append((*m7_cell_center(c), z_in))
    wps.append((x_out, y_out, z_out))  # the exit cell, at the exit's height
    wps.append((M7_GOAL[0], y_out, z_out))  # outside the exit
    wps.append((M7_GOAL[0], M7_GOAL[1], z_out))  # above the goal
    return wps


def fly(seed: int, level: str, openings: str, viewer: bool) -> dict:
    session = FlightSession(viewer=viewer, objects=m7_objects(seed, level, openings))
    try:
        session.reset(M7_START)
        t0 = session.state().time
        results = []
        for wp in route(seed, level, openings):
            r = session.fly_to(wp)
            results.append(("move_to", wp, r))
            if r.status.value != "success":
                break
        else:
            results.append(("land", None, session.land()))
        end = session.state()
        landed = results[-1][0] == "land" and results[-1][2].status.value == "success"
        err = math.dist(end.pos[:2], M7_GOAL)
        clear = session.trial_clearance
        stops = [f"{name} {wp} -> {r.status.value}" for name, wp, r in results if r.status.value != "success"]
        return {
            "ok": landed and err <= M7_LANDING_RADIUS,
            "time_s": end.time - t0,
            "commands": 1 + len(results),  # get_drone_state + the flight commands
            "landing_error_m": err,
            "min_clearance_m": clear.distance_m,
            "closest": clear.object,
            "stops": stops,
        }
    finally:
        session.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--levels", default=",".join(M7_LEVELS))
    ap.add_argument("--openings", default=",".join(M7_OPENINGS))
    ap.add_argument("--seeds", type=parse_seeds, default=parse_seeds("1001-1005"))
    ap.add_argument("--viewer", action="store_true")
    args = ap.parse_args()

    rows = []
    for level in args.levels.split(","):
        for openings in args.openings.split(","):
            for seed in args.seeds:
                lay = m7_layout(seed, level)
                r = fly(seed, level, openings, args.viewer)
                rows.append((level, openings, seed, r))
                print(f"{level:4s} {openings:6s} {seed}  way {len(lay.path):2d} cells  "
                      f"{'OK ' if r['ok'] else 'NG '} {r['time_s']:6.1f} s  {r['commands']:2d} commands  "
                      f"land err {r['landing_error_m']:.2f} m  closest {r['min_clearance_m']:.2f} m ({r['closest']})"
                      + (f"  STOP: {r['stops']}" if r["stops"] else ""), flush=True)

    print("\nper condition (successful flights): median [min-max] mission time, x3 rounded up to 10 s")
    for level in args.levels.split(","):
        for openings in args.openings.split(","):
            ok = [r["time_s"] for lv, op, _, r in rows if (lv, op) == (level, openings) and r["ok"]]
            n = sum((lv, op) == (level, openings) for lv, op, _, _ in rows)
            if ok:
                med = st.median(ok)
                print(f"  {level:4s} {openings:6s} {len(ok)}/{n}  {med:6.1f} s [{min(ok):.1f}-{max(ok):.1f}]"
                      f"  -> x3 = {math.ceil(med * 3 / 10) * 10:.0f} s")
            else:
                print(f"  {level:4s} {openings:6s} 0/{n}")
    clear = [r["min_clearance_m"] for *_, r in rows]
    print(f"closest approach over all flights: {min(clear):.2f} m")
    return 0 if all(r["ok"] for *_, r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

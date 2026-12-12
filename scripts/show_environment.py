"""Open the MuJoCo viewer on a mission environment to check the layout by eye.

The drone is placed on the mission's start pad and nothing flies.
No Bedrock calls.

Usage: python scripts/show_environment.py [--mission M3|M4|M7] [--level easy|hard] [--variant a|b] [--seed 1001]
       [--openings full|window]
"""

from __future__ import annotations

import argparse
import sys

from drone_agent.environment import (
    M3_HOME,
    M4_LANDING_ZONES,
    M4_START,
    M7_GOAL,
    M7_START,
    m3_objects,
    m4_layout,
    m4_objects,
    m7_layout,
    m7_objects,
)
from drone_agent.flight import FlightSession


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", choices=("M3", "M4", "M7"), default="M3")
    ap.add_argument("--variant", choices=("a", "b"), default="a")
    ap.add_argument("--level", choices=("easy", "hard"), default="easy",
                    help="M4: hard adds the dead end; M7: hard = one way only, easy = some loops")
    ap.add_argument("--seed", type=int, default=1001, help="M4: the woods and the -b obstacle / dead end; M7: the maze")
    ap.add_argument("--openings", choices=("full", "window"), default="full",
                    help="M7 only: the entrance and exit as full-height gaps or as windows")
    ap.add_argument("--no-map", action="store_true",
                    help="M3: the nomap condition (in -b, W is a plain wall instead of a closed shutter)")
    args = ap.parse_args()

    if args.mission == "M3":
        objects, start = m3_objects(args.variant, building_map=not args.no_map), M3_HOME
        title = f"M3-{args.variant}" + ("-nomap" if args.no_map else "")
    elif args.mission == "M7":
        objects, start = m7_objects(args.seed, args.level, args.openings), M7_START
        layout = m7_layout(args.seed, args.level)
        title = (
            f"M7 {args.level} {args.openings} seed {args.seed} (way through {len(layout.path)} cells, "
            f"{len(layout.dead_ends())} dead ends, entrance row {layout.entrance_row}, exit row {layout.exit_row}, "
            f"goal {M7_GOAL})"
        )
        if args.openings == "window":
            title += f"; windows: entrance z {layout.entrance_window_z}, exit z {layout.exit_window_z}"
    else:
        objects, start = m4_objects(args.variant, args.seed, args.level), M4_START
        layout = m4_layout(args.seed, args.level)
        woods = {w: sum(p[0] == w for p in layout.pillars) for w in ("A", "B")}
        title = (
            f"M4 {args.level}-{args.variant} seed {args.seed} "
            f"(wood A {woods['A']} pillars, wood B {woods['B']} pillars, LZ {M4_LANDING_ZONES[args.level]})"
        )

    # FlightSession draws the ground 30 m x 30 m by default (before the viewer opens).
    session = FlightSession(viewer=True, objects=objects)
    try:
        session.reset(start)
        print(f"{title}: {len(objects)} objects, drone on start pad {start}")
        for o in objects:
            print(f"  {o['name']}")
        if sys.stdin.isatty():
            input("\nPress Enter to close the viewer...")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

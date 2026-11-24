"""Open the MuJoCo viewer on a mission environment to check the layout by eye.

The drone is placed on the mission's start pad and nothing flies.
No Bedrock calls.

Usage: python scripts/show_environment.py [--mission M3|M4] [--level easy|hard] [--variant a|b] [--seed 1001]
"""

from __future__ import annotations

import argparse
import sys

from drone_agent.environment import M3_HOME, M4_LANDING_ZONES, M4_START, m3_objects, m4_layout, m4_objects
from drone_agent.flight import FlightSession


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", choices=("M3", "M4"), default="M3")
    ap.add_argument("--variant", choices=("a", "b"), default="a")
    ap.add_argument("--level", choices=("easy", "hard"), default="easy", help="M4 only: hard adds the dead end")
    ap.add_argument("--seed", type=int, default=1001, help="M4 only: decides the woods and the -b obstacle / dead end")
    args = ap.parse_args()

    if args.mission == "M3":
        objects, start = m3_objects(args.variant), M3_HOME
        title = f"M3-{args.variant}"
    else:
        objects, start = m4_objects(args.variant, args.seed, args.level), M4_START
        layout = m4_layout(args.seed, args.level)
        woods = {w: sum(p[0] == w for p in layout.pillars) for w in ("A", "B")}
        title = (
            f"M4 {args.level}-{args.variant} seed {args.seed} "
            f"(wood A {woods['A']} pillars, wood B {woods['B']} pillars, LZ {M4_LANDING_ZONES[args.level]})"
        )

    # Draw the ground 30 m x 30 m. This must be set before the viewer opens.
    # (Collision with a MuJoCo plane is unbounded either way; issue #9 makes
    # the 30 m x 30 m ground the default.)
    session = FlightSession(viewer=True, objects=objects, ground_half_size=15.0)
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

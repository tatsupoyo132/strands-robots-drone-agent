"""Open the MuJoCo viewer on a mission environment to check the layout by eye.

The drone is placed on the mission's landing pad and nothing flies.
No Bedrock calls.

Usage: python scripts/show_environment.py [--variant a|b]
"""

from __future__ import annotations

import argparse
import sys

from drone_agent.environment import M3_HOME, m3_objects
from drone_agent.flight import FlightSession


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("a", "b"), default="a")
    args = ap.parse_args()

    objects = m3_objects(args.variant)
    # Draw the ground 30 m x 30 m so the pad at x = -9 is on it. This must be
    # set before the viewer opens. (Collision with a MuJoCo plane is unbounded
    # either way; issue #9 makes the 30 m x 30 m ground the default.)
    session = FlightSession(viewer=True, objects=objects, ground_half_size=15.0)
    try:
        session.reset(M3_HOME)
        print(f"M3-{args.variant}: {len(objects)} objects, drone on pad H {M3_HOME}")
        for o in objects:
            print(f"  {o['name']}")
        if sys.stdin.isatty():
            input("\nPress Enter to close the viewer...")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

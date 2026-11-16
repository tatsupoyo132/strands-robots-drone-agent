"""Flight Controller standalone test (no agent).

Runs the MVP mission N times from the same reset state:
    take off to (0, 0, 1) -> fly to TARGET -> land
and checks every phase succeeds and the final hover error is within tolerance.

Usage: python scripts/test_controller.py [--trials 3]
Exit code 0 only if all trials pass.
"""

import argparse
import sys
import time

import numpy as np

from drone_agent.flight import FlightSession

TAKEOFF = (0.0, 0.0, 1.0)
TARGET = (2.0, 1.0, 1.5)


def run_trial(session: FlightSession) -> tuple[bool, list[str]]:
    session.reset()
    lines = []
    ok = True
    for name, call in (
        ("takeoff", lambda: session.fly_to(TAKEOFF)),
        ("fly_to", lambda: session.fly_to(TARGET)),
        ("land", session.land),
    ):
        r = call()
        s = r.final_state
        err = ""
        if name != "land":
            goal = TAKEOFF if name == "takeoff" else TARGET
            err = f" err={np.linalg.norm(s.pos - np.array(goal)):.3f}m"
        lines.append(
            f"  {name:8s} {r.status.value:13s} t={r.sim_elapsed_s:5.2f}s pos={np.round(s.pos, 3).tolist()}"
            f"{err} max_tilt={r.max_tilt_deg:4.1f}deg sat={r.saturated_steps} ({r.message})"
        )
        if not r.ok:
            ok = False
            break
    return ok, lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    session = FlightSession()
    try:
        print(f"control dt={session.dt}s  takeoff={TAKEOFF}  target={TARGET}")
        passed = 0
        for i in range(1, args.trials + 1):
            t = time.perf_counter()
            ok, lines = run_trial(session)
            passed += ok
            print(f"\nTrial {i}: {'PASS' if ok else 'FAIL'} (wall {time.perf_counter() - t:.2f}s)")
            print("\n".join(lines))
        print(f"\nRESULT: {passed}/{args.trials} passed")
        return 0 if passed == args.trials else 1
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())

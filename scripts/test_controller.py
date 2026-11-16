"""Flight Controller standalone test (fixed-rule baseline, no agent).

Runs the goal-point mission N times from the same reset state using a fixed
command sequence through the same DroneCommands the agent uses:
    get_drone_state -> move_to(takeoff) -> move_to(target) -> land

Each trial writes logs/<run_id>.jsonl.

Usage: python scripts/test_controller.py [--trials 3]
Exit code 0 only if all trials pass.
"""

import argparse
import sys

from drone_agent.flight import FlightSession
from drone_agent.harness import run_trial
from drone_agent.mission import GoalMission
from drone_agent.report import format_trial


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    mission = GoalMission()
    session = FlightSession()
    passed = 0
    try:
        print(f"mission={mission.to_dict()}  control_dt={session.dt}s")
        for i in range(1, args.trials + 1):
            evaluation, commands, log_path = run_trial(
                session, mission, "rule", lambda cmds, _log: mission.rule_plan(cmds), trial=i
            )
            passed += evaluation["success"]
            print(format_trial(i, evaluation, commands, log_path))
    finally:
        session.close()
    print(f"\nRESULT: {passed}/{args.trials} passed")
    return 0 if passed == args.trials else 1


if __name__ == "__main__":
    sys.exit(main())

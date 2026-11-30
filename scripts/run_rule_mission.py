"""Run the rule-based method on M3 / M4 (design.md §3.6). No Bedrock calls.

Usage:
    python scripts/run_rule_mission.py --mission M3 --variant a
    python scripts/run_rule_mission.py --mission M4 --level hard --variant b --seed 1001
    python scripts/run_rule_mission.py --all [--seeds 1001,1002]   # the six conditions

Prints, per trial: the end reason, each check, time, tool calls and the log path.
Exit code 0 if the run finished (whatever the mission outcomes).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from drone_agent.missions import rule_r0
from drone_agent.missions.runner import ALL_CONDITIONS, Condition, run_trial

METHODS = {"R0": rule_r0.run}


def print_result(cond: Condition, method: str, r: dict, path) -> None:
    m = r["metrics"]
    print(f"\n[{method} {cond.name}] {r['reason']}  sim {m['sim_time_s']:.1f} s  calls {m['tool_calls']}"
          f"  obstacle_stop {m['obstacle_stops']}  closest {m['min_clearance']['min_clearance_m']} m"
          f" ({m['min_clearance']['object']})")
    for name, ok in r["checks"].items():
        print(f"   {'✓' if ok else '✗'} {name}")
    if m.get("rule_stopped_by"):
        print(f"   stopped by: {m['rule_stopped_by']}")
    print(f"   log: {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="R0", choices=sorted(METHODS))
    ap.add_argument("--mission", choices=("M3", "M4"))
    ap.add_argument("--variant", default="a", choices=("a", "b"))
    ap.add_argument("--level", default="easy", choices=("easy", "hard"))
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--all", action="store_true", help="the six conditions")
    ap.add_argument("--seeds", default="1001", help="comma-separated M4 seeds for --all")
    ap.add_argument("--viewer", action="store_true")
    args = ap.parse_args()

    if args.all:
        seeds = [int(s) for s in args.seeds.split(",")]
        conds = [c for c in ALL_CONDITIONS if c.mission == "M3"]
        conds += [Condition("M4", c.variant, c.level, s) for s in seeds for c in ALL_CONDITIONS if c.mission == "M4"]
    elif args.mission:
        conds = [Condition(args.mission, args.variant, args.level, args.seed)]
    else:
        ap.error("give --mission or --all")

    batch_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{args.method}"
    summary = []
    for cond in conds:
        r, path = run_trial(cond, args.method, METHODS[args.method], viewer=args.viewer, batch_id=batch_id)
        print_result(cond, args.method, r, path)
        summary.append((cond, r))

    print(f"\nSummary (batch {batch_id})")
    for cond, r in summary:
        m = r["metrics"]
        print(f"  {args.method} {cond.name:20s} {r['reason']:15s} sim {m['sim_time_s']:6.1f} s  calls {m['tool_calls']:2d}"
              f"  obstacle_stop {m['obstacle_stops']}  closest {m['min_clearance']['min_clearance_m']} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())

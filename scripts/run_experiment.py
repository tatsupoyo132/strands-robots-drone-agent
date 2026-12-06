"""Run a batch of M3 / M4 / M7 trials (design.md §7; issue #17).

One invocation is one batch: every trial's log goes to logs/<batch_id>/,
and logs/<batch_id>/batch.json lists the arguments and the trials.

Usage:
    python scripts/run_experiment.py --conditions all --method R0 --seeds 1001-1010
    python scripts/run_experiment.py --mission M3 --variant b --method R0 --seeds 1001-1005
    python scripts/run_experiment.py --mission M4 --level hard --variant b --method R0 --seeds 1001,1003
    python scripts/run_experiment.py --mission M7 --level hard --openings window --method agent --seeds 1001 --yes
    python scripts/run_experiment.py --mission M3 --variant b --no-map --method agent --seeds 1001 --yes

Methods: R0 (Rule-R0, no Bedrock) and agent (a Strands Agent on Bedrock). For
the agent, --model picks the model: a short name (nova-lite = default,
claude-opus, claude-sonnet, claude-haiku; see agent_method.MODELS) or any
Bedrock model / inference profile id. Temperature 0 is sent to the models
that accept it; the newer Claude models reject it and run with their own
defaults (agent_method.sends_temperature). The agent
method calls Bedrock for every trial, so it runs only with --yes, after the
number of trials is shown (design.md §7.7: try it with few trials first).

    python scripts/run_experiment.py --mission M3 --variant b --method agent --seeds 1001 --yes
    python scripts/run_experiment.py --mission M3 --method agent --model claude-opus --seeds 1001 --yes

Rule-R0 on M3 runs once (the first seed only): M3's scene does not change
with the seed and R0 is a fixed procedure in a deterministic simulation, so
every seed would give the same result. Summaries pair that one R0 result
with every seed of the Agent. (Once the position estimate error is in, #7,
the seed matters for M3 too and this shortcut has to go.)

M7 (the maze, design.md §3.9) is for the agent only: Rule-R0 flies the
specification's map and a maze is not on it. --conditions m7 runs its four
conditions (easy / hard x full / window). --no-map runs M3 without the
building map (walls, roof, openings not given; design.md §3.3), also for the
agent only. The tool-call budget is 100 for M7 and M3 --no-map, 60 for the
others (runner.tool_call_limit).

--record chase | chase+overview saves a video of each flight next to its log
(logs/<batch_id>/<run_id>.mp4; drone_agent.recording).

Before running, the script warns if the working tree has uncommitted changes
(those runs are excluded from the reported results, design.md §7.1). A trial
that ends in a harness error is run again once with the same seed; the rerun
records which run it repeats (``retry_of``). No Bedrock calls for R0.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from drone_agent.agent_method import DEFAULT_MODEL, MODELS, AgentMethod
from drone_agent.logger import DEFAULT_LOG_DIR
from drone_agent.missions import rule_r0
from drone_agent.missions.runner import ALL_CONDITIONS, M7_CONDITIONS, Condition, run_trial, tool_call_limit
from drone_agent.recording import MODES

METHODS = ("R0", "agent")
HARNESS_RETRIES = 1
# (method, mission) pairs whose result is the same for every seed: run once.
SEED_INDEPENDENT = {("R0", "M3")}


def parse_seeds(text: str) -> list[int]:
    """'1001-1005' -> [1001..1005]; '1001,1003' -> [1001, 1003]; mixtures allowed."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            seeds += list(range(a, b + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return bool(out.stdout.strip())


def conditions(args) -> list[Condition]:
    if args.conditions == "all":
        base = ALL_CONDITIONS
    elif args.conditions == "m7":
        base = M7_CONDITIONS
    else:
        if not args.mission:
            raise SystemExit("give --mission (or --conditions all / m7)")
        if args.mission == "M7":
            base = (Condition("M7", level=args.level, openings=args.openings),)
        elif args.mission == "M3":
            base = (Condition("M3", args.variant, building_map=not args.no_map),)
        else:
            base = (Condition(args.mission, args.variant, args.level),)
    if args.no_map and args.mission != "M3":
        raise SystemExit("--no-map is for --mission M3 only")
    if args.method == "R0" and any(c.mission == "M7" for c in base):
        raise SystemExit("M7 is for --method agent only: Rule-R0 cannot get through a maze that is not on its map")
    if args.method == "R0" and any(not c.building_map for c in base):
        raise SystemExit("--no-map is for --method agent only: Rule-R0 builds its route from the building map")
    out = []
    for c in base:
        seeds = args.seeds[:1] if (args.method, c.mission) in SEED_INDEPENDENT else args.seeds
        if len(seeds) < len(args.seeds):
            print(f"note: {args.method} on {c.mission}-{c.variant} runs once (seed {seeds[0]}): "
                  f"the scene does not change with the seed and the result would be the same for every seed")
        out += [dataclasses.replace(c, seed=s) for s in seeds]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="R0", choices=METHODS)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="model for --method agent: " + ", ".join(f"{k} ({v})" for k, v in MODELS.items())
                    + "; or any Bedrock model id")
    ap.add_argument("--yes", action="store_true", help="confirm Bedrock calls for --method agent")
    ap.add_argument("--conditions", choices=("all", "m7"),
                    help="all: the six M3 / M4 conditions of design.md §7.3; m7: the four M7 conditions (§3.9)")
    ap.add_argument("--mission", choices=("M3", "M4", "M7"))
    ap.add_argument("--level", default="easy", choices=("easy", "hard"))
    ap.add_argument("--variant", default="a", choices=("a", "b"), help="M3 / M4")
    ap.add_argument("--openings", default="full", choices=("full", "window"), help="M7: the entrance and exit")
    ap.add_argument("--no-map", action="store_true",
                    help="M3: do not give the building map (walls, roof, openings) to the decision maker")
    ap.add_argument("--seeds", type=parse_seeds, default=parse_seeds("1001"), help="e.g. 1001-1005 or 1001,1003")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--record", choices=MODES,
                    help="save a video of each flight next to its log: chase (camera behind the drone) "
                         "or chase+overview (plus a top-down view in the bottom-right corner)")
    args = ap.parse_args()

    conds = conditions(args)
    model_id = None
    if args.method == "agent":
        execute = AgentMethod(model_id=args.model)
        model_id = execute.model_id
        temp = "model default" if execute.temperature is None else execute.temperature
        print(f"agent method: {len(conds)} trials on Bedrock with {model_id} (temperature {temp}; "
              f"each trial is a full agent conversation)")
        if not args.yes:
            print("not started: add --yes to run (Bedrock calls cost money)")
            return 1
    else:
        execute = rule_r0.run
    dirty = git_dirty()
    if dirty:
        print("WARNING: the working tree has uncommitted changes (git.dirty = true).")
        print("         These runs are for trying things out and are left out of the reported results (design.md §7.1).")

    batch_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{args.method}"
    batch_dir = DEFAULT_LOG_DIR / batch_id
    print(f"batch {batch_id}: {len(conds)} trials ({args.method}), logs in {batch_dir}")

    trials = []
    for k, cond in enumerate(conds, 1):
        r, path = run_trial(cond, args.method, execute, max_calls=tool_call_limit(cond),
                            viewer=args.viewer, batch_id=batch_id, record=args.record)
        attempts = [path.name]
        for _ in range(HARNESS_RETRIES):
            if r["reason"] != "harness_error":
                break
            print(f"  [{k}/{len(conds)}] {cond.name}: harness_error ({r.get('error')}); running again")
            r, path = run_trial(cond, args.method, execute, max_calls=tool_call_limit(cond),
                                viewer=args.viewer, batch_id=batch_id, extra_meta={"retry_of": attempts[-1]},
                                record=args.record)
            attempts.append(path.name)
        m = r["metrics"]
        print(f"  [{k}/{len(conds)}] {cond.name:20s} {r['reason']:15s} sim {m['sim_time_s']:6.1f} s  "
              f"calls {m['tool_calls']:2d}  obstacle_stop {m['obstacle_stops']}  replans {m.get('replans', 0)}")
        trials.append({"condition": cond.name, "seed": cond.seed, "reason": r["reason"], "logs": attempts})

    manifest = {
        "batch_id": batch_id,
        "method": args.method,
        "model": model_id,
        "argv": sys.argv[1:],
        "git_dirty": dirty,
        "started": batch_id.split("_")[0],
        "trials": trials,
    }
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "batch.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))

    ok = sum(t["reason"] == "success" for t in trials)
    errors = sum(t["reason"] == "harness_error" for t in trials)
    print(f"\nbatch {batch_id}: {ok}/{len(trials)} success, {errors} harness errors -> {batch_dir / 'batch.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

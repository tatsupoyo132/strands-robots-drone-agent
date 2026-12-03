"""One trial in time order: what the Agent wrote, each command, its result and where the drone really was.

    python scripts/show_timeline.py logs/<batch_id>/<run_id>.jsonl [--width 300]

The ``agent`` record holds the conversation in order (``messages``); an
assistant message is a list of ``text`` (what the Agent wrote) and
``toolUse`` (a call). The n-th ``toolUse`` is the ``tool_call`` record with
index n: the tools run one at a time (SequentialToolExecutor), and calls
refused by the budget or after the mission ended are logged too, so the
order matches. For each call it prints the input, the status the Agent got,
the true position at the end, and for an obstacle_stop the nearest true
object and whether it is the -b difference.

The Agent keeps only its latest 40 messages (Strands' default
SlidingWindowConversationManager), and the log holds the messages as they
were at the end: in a long trial (M3-b) the first calls' text is gone. The
remaining toolUse are matched from the end, and the earlier calls are shown
without text.

A Rule-R0 log has no ``agent`` record: only the calls are printed.
The Agent's text is for understanding the trial; it is never used to judge
it (a self-report, design.md §6.4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def describe(r: dict) -> str:
    i = r["input"]
    if r["name"] == "move_to":
        args = f"({i['x']}, {i['y']}, {i['z']})"
        if i.get("yaw_deg") is not None:
            args += f" yaw {i['yaw_deg']}"
        if i.get("hold_s"):
            args += f" hold {i['hold_s']}"
    else:
        args = "()"
    pos = [round(v, 2) for v in r["true_state_end"]["position_m"]]
    return (f"#{r['index']:2d} t={r['sim_time_end']:6.1f}s {r['name']} {args} -> {r['output'].get('status')}"
            f"  at {pos}")


def stop_note(e: dict) -> str:
    near = e["nearby"][0] if e.get("nearby") else {}
    return (f"     STOP ({e.get('reason')}): nearest {near.get('object')} {near.get('distance_m')} m,"
            f" -b difference: {e.get('is_variant_difference')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--width", type=int, default=300, help="cut the Agent's text after this many characters (0 = no cut)")
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.log.open()]
    start = recs[0]
    calls = {r["index"]: r for r in recs if r["type"] == "tool_call"}
    stops = {e["command"]: e for e in recs if e["type"] == "event" and e.get("kind") == "obstacle_stop"}
    agent = next((r for r in recs if r["type"] == "agent"), None)
    end = next((r for r in recs if r["type"] == "run_end"), {})

    print(f"{start['condition']['name']}  {start['method']}  {start.get('model', '')}  commit {start['git']['commit'][:7]}")

    def show_call(n: int) -> None:
        r = calls.get(n)
        if r is None:
            print(f"#{n:2d} (no tool_call record)")
            return
        print(describe(r))
        if n in stops:
            print(stop_note(stops[n]))

    if agent is None:
        for n in sorted(calls):
            show_call(n)
    else:
        # Strands keeps only the latest messages (SlidingWindowConversationManager,
        # 40 by default), so a long trial's first messages are gone: the remaining
        # toolUse are the LAST calls. Count from the end.
        n_use = sum("toolUse" in c for m in agent["messages"] if m["role"] == "assistant" for c in m["content"])
        n = len(calls) - n_use
        if n > 0:
            print(f"note: the messages of calls #1-#{n} were dropped by the agent's conversation window;"
                  " only the calls are shown for them")
            for k in range(1, n + 1):
                show_call(k)
        for m in agent["messages"]:
            if m["role"] != "assistant":
                continue  # the tool results: read from the tool_call records instead
            for c in m["content"]:
                if "text" in c and c["text"].strip():
                    text = " ".join(c["text"].split())
                    if args.width and len(text) > args.width:
                        text = text[:args.width] + " ..."
                    print(f"   AGENT: {text}")
                if "toolUse" in c:
                    n += 1
                    show_call(n)

    if end:
        print(f"end: success={end.get('success')}  reason={end.get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

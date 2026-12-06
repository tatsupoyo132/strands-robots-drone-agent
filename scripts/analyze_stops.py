"""Why did each obstacle_stop happen? Checks what the decision maker already knew (docs/results.md §6).

For every move_to of a trial, the straight line from where the drone was to
the target is checked against what the decision maker had when it gave the
command: the map of the previous tool result (``map.obstacles``) and, in M3,
the structures of the mission specification. Each obstacle_stop is put in

    A  the line crossed a box that was already known
    B  the line did not cross a known box, but came within the avoidance
       clearance (0.75 m, not told to the decision maker) of one
    C  nothing known was on the way (an obstacle not seen yet)

The check uses the boxes as given (the map's own errors, e.g. #39, are not
corrected) and only the straight line (the drone's avoidance may leave it).

    python scripts/analyze_stops.py logs/20261201T145256Z_agent/*.jsonl
    python scripts/analyze_stops.py --stops-only logs/2026120*_agent/*.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from drone_agent.avoidance import AVOID_CLEARANCE_M
from drone_agent.missions.spec import for_decision_maker


def segment_hits_box(p0: np.ndarray, p1: np.ndarray, lo, hi, pad: float = 0.0) -> bool:
    """Whether the segment p0-p1 meets the box [lo, hi] grown by ``pad`` on every side (slab test)."""
    lo = np.asarray(lo, dtype=float) - pad
    hi = np.asarray(hi, dtype=float) + pad
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if p0[k] < lo[k] or p0[k] > hi[k]:
                return False
            continue
        a, b = sorted(((lo[k] - p0[k]) / d[k], (hi[k] - p0[k]) / d[k]))
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def analyze(path: Path) -> tuple[dict, list[dict]]:
    """(run_start, one row per move_to) for one trial log."""
    records = [json.loads(line) for line in path.open()]
    start = records[0]
    given = for_decision_maker(start["mission"])  # M3 without the building map: no structures were given
    spec = [(s["min"], s["max"], s["name"]) for s in given.get("building", {}).get("structures", [])]
    stops = {e["command"]: e for e in records if e["type"] == "event" and e.get("kind") == "obstacle_stop"}
    known: list[dict] = []
    pos = np.asarray(start["initial_state"]["position_m"], dtype=float)
    rows = []
    for r in (e for e in records if e["type"] == "tool_call"):
        out = r["output"]
        if r["name"] == "move_to" and out.get("status") not in ("rejected", "mission_ended"):
            i = r["input"]
            target = np.array([i["x"], i["y"], i["z"]], dtype=float)
            crossed = [f"map{b['min']}" for b in known if segment_hits_box(pos, target, b["min"], b["max"])]
            crossed += [n for lo, hi, n in spec if segment_hits_box(pos, target, lo, hi)]
            near = any(segment_hits_box(pos, target, b["min"], b["max"], AVOID_CLEARANCE_M) for b in known) or any(
                segment_hits_box(pos, target, lo, hi, AVOID_CLEARANCE_M) for lo, hi, _ in spec)
            stop = stops.get(r["index"])
            rows.append({
                "index": r["index"], "from": np.round(pos, 2).tolist(), "to": target.tolist(),
                "status": out.get("status"), "crossed": crossed,
                "category": None if stop is None else ("A" if crossed else "B" if near else "C"),
                "nearest": None if stop is None else stop["nearby"][0],
                "variant": None if stop is None else stop["is_variant_difference"],
            })
        if "map" in out:
            known = out["map"]["obstacles"]
        pos = np.asarray(r["true_state_end"]["position_m"], dtype=float)
    return start, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--stops-only", action="store_true", help="print only the obstacle_stop rows")
    args = ap.parse_args()
    total = Counter()
    for path in args.logs:
        start, rows = analyze(path)
        print(f"== {start['condition']['name']}  {start['method']}  commit {start['git']['commit'][:7]}  ({path.name})")
        for row in rows:
            if args.stops_only and row["category"] is None:
                continue
            line = f"  #{row['index']:2d} {row['from']} -> {row['to']}  {row['status']}"
            if row["category"]:
                n = row["nearest"]
                line += f"  [{row['category']}] nearest {n['object']} {n['distance_m']} m, variant={row['variant']}"
            if row["crossed"]:
                line += f"  crosses {len(row['crossed'])} known box(es)"
            print(line)
        c = Counter(r["category"] for r in rows if r["category"])
        total.update(c)
        print(f"  stops: A {c['A']}, B {c['B']}, C {c['C']}")
    print(f"total stops: A {total['A']}, B {total['B']}, C {total['C']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

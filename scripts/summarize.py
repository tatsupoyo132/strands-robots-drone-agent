"""Summarise trial logs into summary.csv and the result tables (design.md §5.4, §7; issue #17).

Usage:
    python scripts/summarize.py                         # every batch under logs/
    python scripts/summarize.py --batches 20261130T120000Z_R0,20261202T...Z_agent
    python scripts/summarize.py --seeds 1001-1005       # compare on the same seeds
    python scripts/summarize.py --include-dirty         # also runs made with uncommitted changes

Reads every schema-v2 trial log (logs/<batch_id>/*.jsonl), computes one row per
trial with missions.metrics.trial_metrics, writes logs/summary.csv, and prints
(and writes logs/summary.md):

    1. per condition and method: success, collisions, mission time (successes,
       median [min-max]), tool calls (median), recovery rate, end reasons
    2. the -b breakdown (design.md §5 ⑥)
    3. the paired table: per seed, each method's outcome on each condition

Left out (and counted on screen): runs with uncommitted changes (git dirty,
design.md §7.1) unless --include-dirty, harness errors (rerun with the same
seed; the rerun replaces them), and logs that are not schema version 2.
Rule-R0 on M3 runs once (the result is the same for every seed), so in the
paired table its one result stands for every seed.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from drone_agent.logger import DEFAULT_LOG_DIR
from drone_agent.missions.metrics import read_log, trial_metrics

CONDITION_ORDER = ["M3-a", "M3-b", "M4-easy-a", "M4-easy-b", "M4-hard-a", "M4-hard-b"]
SEED_INDEPENDENT = {("R0", "M3")}  # one run stands for every seed (scripts/run_experiment.py)


def parse_seeds(text: str | None) -> set[int] | None:
    if not text:
        return None
    seeds: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            seeds |= set(range(a, b + 1))
        elif part.strip():
            seeds.add(int(part))
    return seeds


def condition_key(row: dict) -> str:
    if row["mission"] == "M3":
        return f"M3-{row['variant']}" + ("-nomap" if row.get("building_map") is False else "")
    return f"M4-{row['level']}-{row['variant']}"


def load_rows(log_dir: Path, batches: list[str] | None) -> tuple[list[dict], dict[str, int]]:
    skipped = defaultdict(int)
    rows = []
    dirs = [log_dir / b for b in batches] if batches else sorted(p for p in log_dir.iterdir() if p.is_dir())
    for d in dirs:
        for path in sorted(d.glob("*.jsonl")):
            try:
                records = read_log(path)
                if not any(r.get("type") == "run_end" for r in records):
                    skipped["no run_end (still running or stopped)"] += 1
                    continue
                row = trial_metrics(records)
            except (ValueError, StopIteration, KeyError):
                skipped["not a complete v2 trial log"] += 1
                continue
            if row["mission"] not in ("M3", "M4"):
                skipped["not an M3 / M4 trial"] += 1
                continue
            row["condition_key"] = condition_key(row)
            row["log"] = str(path.relative_to(log_dir))
            rows.append(row)
    return rows, skipped


def filter_rows(rows: list[dict], include_dirty: bool, seeds: set[int] | None) -> tuple[list[dict], dict[str, int]]:
    skipped = defaultdict(int)
    out = []
    for r in rows:
        if r["git_dirty"] and not include_dirty:
            skipped["uncommitted changes (git dirty)"] += 1
        elif r["reason"] == "harness_error":
            skipped["harness error"] += 1
        elif seeds is not None and r["seed"] not in seeds and (r["method"], r["mission"]) not in SEED_INDEPENDENT:
            skipped["outside --seeds"] += 1
        else:
            out.append(r)
    return out, skipped


def med_range(values: list[float]) -> str:
    if not values:
        return "–"
    return f"{st.median(values):.1f} s [{min(values):.1f}–{max(values):.1f}]"


def condition_table(rows: list[dict]) -> list[str]:
    lines = [
        "| 条件 | 方式 | 成功 | 衝突 | ミッション時間（成功のみ、中央値 [最小–最大]） | ツール呼び出し（中央値） | 回復率 | 終了の区分 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["condition_key"], r["method"])].append(r)
    for cond in CONDITION_ORDER:
        for method in sorted({m for (c, m) in groups if c == cond}):
            g = groups[(cond, method)]
            n = len(g)
            ok = [r for r in g if r["success"]]
            trig = [r for r in g if r["triggers"]]
            reasons = defaultdict(int)
            for r in g:
                reasons[r["reason"]] += 1
            lines.append(
                f"| {cond} | {method} | {len(ok)}/{n} | {sum(r['collision'] for r in g)}/{n} | "
                f"{med_range([r['mission_time_s'] for r in ok])} | {st.median(r['tool_calls'] for r in g):g} | "
                f"{(f'{sum(bool(r['recovered']) for r in trig)}/{len(trig)}') if trig else '該当なし'} | "
                f"{', '.join(f'{k} {v}' for k, v in sorted(reasons.items()))} |"
            )
    return lines


def b_table(rows: list[dict]) -> list[str]:
    kinds = ["success_without_stop", "recovered_after_stop", "recovery_failed", "collision", "failed_without_variant_stop"]
    lines = [
        "| 条件 | 方式 | 止まらずに成功（うち事前回避） | 停止後回復 | 回復失敗 | 衝突 | -b で止まらずに失敗 |",
        "|---|---|---|---|---|---|---|",
    ]
    groups = defaultdict(list)
    for r in rows:
        if r["variant"] == "b":
            groups[(r["condition_key"], r["method"])].append(r)
    for cond in CONDITION_ORDER:
        for method in sorted({m for (c, m) in groups if c == cond}):
            g = groups[(cond, method)]
            c = {k: sum(r["b_outcome"] == k for r in g) for k in kinds}
            pre = sum(bool(r["b_pre_avoided"]) for r in g)
            lines.append(
                f"| {cond} | {method} | {c['success_without_stop']}（{pre}） | {c['recovered_after_stop']} | "
                f"{c['recovery_failed']} | {c['collision']} | {c['failed_without_variant_stop']} |"
            )
    return lines


def paired_table(rows: list[dict], seeds: set[int] | None) -> list[str]:
    methods = sorted({r["method"] for r in rows})
    by = {}
    for r in rows:
        by[(r["condition_key"], r["method"], r["seed"])] = r
    single = {(r["condition_key"], r["method"]): r for r in rows if (r["method"], r["mission"]) in SEED_INDEPENDENT}
    all_seeds = sorted(seeds or {r["seed"] for r in rows if (r["method"], r["mission"]) not in SEED_INDEPENDENT})
    head = "| seed | " + " | ".join(f"{c} {m}" for c in CONDITION_ORDER for m in methods) + " |"
    lines = [head, "|" + "---|" * (1 + len(CONDITION_ORDER) * len(methods))]
    mark = {"success": "○", "incomplete": "×", "mission_timeout": "時間切れ", "budget_exhausted": "上限"}
    for s in all_seeds:
        cells = []
        for c in CONDITION_ORDER:
            for m in methods:
                r = by.get((c, m, s)) or single.get((c, m))
                cells.append("–" if r is None else mark.get(r["reason"], r["reason"]))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("○ 成功、× 未達（incomplete）。Rule-R0 の M3 は 1 回の結果をすべての seed に使う。")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument("--batches", help="comma-separated batch ids (default: every batch folder)")
    ap.add_argument("--seeds", help="only these seeds, e.g. 1001-1005")
    ap.add_argument("--include-dirty", action="store_true", help="also runs with uncommitted changes")
    args = ap.parse_args()

    rows, skipped = load_rows(args.log_dir, args.batches.split(",") if args.batches else None)
    seeds = parse_seeds(args.seeds)
    kept, skipped2 = filter_rows(rows, args.include_dirty, seeds)
    for k, v in skipped2.items():
        skipped[k] += v

    csv_path = args.log_dir / "summary.csv"
    if rows:
        cols = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    out = [f"# 集計（{len(kept)} 試行）", ""]
    if skipped:
        out += ["除いた試行: " + "、".join(f"{k} {v}" for k, v in skipped.items()), ""]
    out += ["## 条件ごと", "", *condition_table(kept), "", "## -b 条件の内訳", "", *b_table(kept), "",
            "## seed ごとのペア比較", "", *paired_table(kept, seeds)]
    text = "\n".join(out)
    print(text)
    (args.log_dir / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(f"\n-> {csv_path} ({len(rows)} rows, all trials found), {args.log_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

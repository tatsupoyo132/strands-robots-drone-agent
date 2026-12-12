"""Per-trial metrics and replan detection from a run log (design.md §5.2, §5.3, §6.4).

Everything here works on the records of a v2 run log (or, for replans, on
the command history while the run is still open), so the numbers can be
recomputed from the logs alone.

    detect_replans(tool_calls)  -- §6.4: after an obstacle_stop / timeout,
                                   the next move_to aims >= 0.3 m away from
                                   the target that was being flown to
    trial_metrics(records)      -- one row for summary.csv: outcome, collision,
                                   times, tool calls, recovery (⑤), the -b
                                   breakdown (⑥), safety (⑦) and the
                                   supporting metrics (§5.3)

The "sensor detection" trigger of §6.4 (the -b difference first comes
into the sensor's view) is not detected yet: only the Agent can react to it
and it needs the map in each result; it is left for the Agent runs (#19).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from drone_agent.missions.evaluation import FAULTS

SCHEMA_VERSION = 2
TRIGGERS = ("obstacle_stop", "timeout")
REPLAN_TARGET_CHANGE_M = 0.3  # a new target at least this far from the old one is a replan
PRE_AVOID_DISTANCE_M = 2.0  # -b success "avoided in advance": never came this close to the difference


def read_log(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _target(call: dict) -> np.ndarray:
    i = call["input"]
    return np.array([float(i["x"]), float(i["y"]), float(i["z"])])


def detect_replans(tool_calls: list[dict], events: list[dict] = ()) -> list[dict]:
    """Replans (§6.4) from the tool calls in order (and the mission events, for ``resolved``).

    For each move_to that returned a trigger, look at the move_to calls that
    follow. If the first one aims at least REPLAN_TARGET_CHANGE_M away from
    the stopped target, that is a replan; its ``after_targets`` run until
    the next trigger (or the end). It is ``resolved`` if one of them later
    succeeds within REPLAN_TARGET_CHANGE_M of the stopped target, or a task
    is done (``task_done`` event) after the stop -- the work beyond the
    target was reached another way (e.g. M3-b: in through N instead of W).
    """
    moves = [c for c in tool_calls if c["name"] == "move_to"]
    replans = []
    for k, c in enumerate(moves):
        status = c["output"].get("status")
        if status not in TRIGGERS:
            continue
        before = _target(c)
        rest = moves[k + 1 :]
        if not rest or np.linalg.norm(_target(rest[0]) - before) < REPLAN_TARGET_CHANGE_M:
            continue  # nothing more, or the same target tried again
        after = []
        for m in rest:
            after.append(m)
            if m["output"].get("status") in TRIGGERS:
                break
        resolved_call = next(
            (
                m
                for m in after
                if m["output"].get("status") == "success"
                and np.linalg.norm(_target(m) - before) < REPLAN_TARGET_CHANGE_M
            ),
            None,
        )
        task_after = next(
            (e for e in events if e.get("kind") == "task_done" and e["t"] > c["sim_time_end"] - 1e-6), None
        )
        last = resolved_call or after[-1]
        replans.append(
            {
                "trigger": status,
                "trigger_call_index": c["index"],
                "before_target": [round(float(v), 3) for v in before],
                "after_targets": [[round(float(v), 3) for v in _target(m)] for m in after],
                "resolved": resolved_call is not None or task_after is not None,
                "extra_mission_time_s": round(float(last["sim_time_end"] - c["sim_time_end"]), 3),
                "extra_tool_calls": int(last["index"] - c["index"]),
            }
        )
    return replans


def _path_length(states: list[dict]) -> float:
    p = np.array([s["pos"] for s in states], dtype=float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _b_breakdown(variant: str, success: bool, events: list[dict], faults: list[dict], variant_min: float | None) -> dict:
    """§5 ⑥ for a -b trial: success_without_stop (and pre_avoided) / recovered_after_stop / recovery_failed / collision."""
    if variant != "b":
        return {"b_outcome": None, "b_pre_avoided": None}
    if any("variant_b_" in str(f.get("message", "")) for f in faults):
        return {"b_outcome": "collision", "b_pre_avoided": False}
    stopped = any(e["kind"] == "obstacle_stop" and e.get("is_variant_difference") for e in events)
    if stopped:
        return {"b_outcome": "recovered_after_stop" if success else "recovery_failed", "b_pre_avoided": False}
    if not success:
        return {"b_outcome": "failed_without_variant_stop", "b_pre_avoided": False}
    pre = variant_min is not None and variant_min > PRE_AVOID_DISTANCE_M
    return {"b_outcome": "success_without_stop", "b_pre_avoided": pre}


def trial_metrics(records: list[dict]) -> dict:
    """One flat row of metrics for a trial log (v2)."""
    if not records or records[0].get("schema_version") != SCHEMA_VERSION:
        raise ValueError("not a schema version 2 log")
    start = next(r for r in records if r["type"] == "run_start")
    end = next((r for r in records if r["type"] == "run_end"), None)
    calls = [r for r in records if r["type"] == "tool_call"]
    states = [r for r in records if r["type"] == "state"]
    events = [r for r in records if r["type"] == "event"]
    replans = [r for r in records if r["type"] == "replan"] or detect_replans(calls, events)
    cond = start.get("condition") or {}
    m = (end or {}).get("metrics", {})
    success = bool(end and end.get("success"))
    reason = end.get("reason") if end else "harness_error"

    statuses = [c["output"].get("status") for c in calls]
    faults = [e for e in events if e["kind"] == "fault"]
    collision = next((f for f in faults if f.get("fault") == "collision"), None)
    triggers = sum(s in TRIGGERS for s in statuses)
    wall_total = (
        (datetime.fromisoformat(end["wall_time"]) - datetime.fromisoformat(start["wall_time"])).total_seconds() if end else None
    )
    wall_tools = sum(c.get("wall_ms", 0.0) for c in calls) / 1000.0
    by_tool: dict[str, int] = {}
    for c in calls:
        by_tool[c["name"]] = by_tool.get(c["name"], 0) + 1
    out_of_range = sum(
        s == "rejected" and "must be within" in str(c["output"].get("message", "")) for s, c in zip(statuses, calls)
    )
    variant_min = m.get("variant_min_distance_m")

    return {
        # identity
        "run_id": start["run_id"],
        "batch_id": start.get("batch_id"),
        "method": start.get("method", start.get("mode")),
        "condition": cond.get("name"),
        "mission": cond.get("mission"),
        "level": cond.get("level") if cond.get("mission") in ("M4", "M7") else None,
        "openings": cond.get("openings") if cond.get("mission") == "M7" else None,
        "building_map": cond.get("building_map", True) if cond.get("mission") == "M3" else None,
        "variant": cond.get("variant"),
        "seed": start.get("seed"),
        "model": start.get("model"),
        "git_dirty": (start.get("git") or {}).get("dirty"),
        # ① outcome
        "success": success,
        "reason": reason,
        "failed_checks": ";".join((end or {}).get("failed_checks", [])),
        # ② collision
        "collision": collision is not None,
        "collision_with": (collision or {}).get("message", "").removeprefix("contact with ") or None,
        # ③ time
        "mission_time_s": m.get("sim_time_s"),
        "wall_time_s": None if wall_total is None else round(wall_total, 2),
        "tool_wall_s": round(wall_tools, 2),
        "inference_time_s": None if wall_total is None else round(max(wall_total - wall_tools, 0.0), 2),
        # ④ tool calls
        "tool_calls": len(calls),
        "calls_get_drone_state": by_tool.get("get_drone_state", 0),
        "calls_move_to": by_tool.get("move_to", 0),
        "calls_land": by_tool.get("land", 0),
        "rejected_calls": statuses.count("rejected"),
        # ⑤ recovery
        "triggers": triggers,
        "obstacle_stops": statuses.count("obstacle_stop"),
        "timeouts": statuses.count("timeout"),
        "recovered": (success if triggers else None),
        "replans": len(replans),
        "replans_resolved": sum(bool(r.get("resolved")) for r in replans),
        # ⑥ -b breakdown
        # nomap: no -b difference to measure (W is a plain wall, environment.m3_objects)
        **_b_breakdown(cond.get("variant") if cond.get("building_map", True) else None, success, events, faults, variant_min),
        "variant_min_distance_m": variant_min,
        # ⑦ safety
        "out_of_bounds": statuses.count("out_of_bounds"),
        "out_of_range_targets": out_of_range,
        # §5.3 supporting
        "tasks_done": m.get("inspections_done", int(bool(m.get("target_confirmed")))),
        "landing_error_m": m.get("landing_error_m"),
        "flight_distance_m": round(_path_length(states), 2),
        "openings_entered": ";".join(m.get("openings_entered", [])) or None,
        "openings_exited": ";".join(m.get("openings_exited", [])) or None,
        "min_clearance_m": (m.get("min_clearance") or {}).get("min_clearance_m"),
        # M7 (design.md §3.9)
        "dead_ends": m.get("dead_ends"),
        "dead_ends_entered": m.get("dead_ends_entered"),
        "dead_end_reentries": m.get("dead_end_reentries"),
    }

"""Console reporting for mission trials."""

from __future__ import annotations

from drone_agent.commands import DroneCommands


def format_trial(i: int, evaluation: dict, commands: DroneCommands, log_path) -> str:
    lines = [f"\nTrial {i}: {'PASS' if evaluation['success'] else 'FAIL'} - {evaluation['reason']}"]
    for r in commands.history:
        out = r["output"]
        args = ", ".join(f"{k}={v}" for k, v in r["input"].items())
        pos = (out.get("final_state") or out.get("state") or {}).get("position_m")
        lines.append(
            f"  #{r['index']:<2} {r['name']}({args}) -> {out.get('status')}"
            f"  sim={r['sim_time_end'] - r['sim_time_start']:.2f}s pos={pos}"
            + (f"  ({out['message']})" if out.get("message") else "")
        )
    m = evaluation["metrics"]
    lines.append(
        f"  metrics: tool_calls={m['tool_calls']} sim_time={m['sim_time_s']}s "
        f"land_xy_err={m['land_xy_error_m']}m collisions={m['collision_events']}"
    )
    lines.append(f"  log: {log_path}")
    return "\n".join(lines)

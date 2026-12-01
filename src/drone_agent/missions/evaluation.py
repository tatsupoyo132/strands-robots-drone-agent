"""Shared parts of the M3 / M4 evaluation (design.md §3.2, §3.5).

The evaluation uses only the command history (what was called and what it
returned), the mission monitor's events (true state while flying) and the
true final state. The decision maker's own report is never used.
"""

from __future__ import annotations

import numpy as np

from drone_agent.commands import DroneCommands

FAULTS = ("collision", "control_error", "out_of_bounds")


def flight_records(commands: DroneCommands) -> list[dict]:
    return [r for r in commands.history if r["name"] in ("move_to", "land")]


def sim_time_s(commands: DroneCommands) -> float:
    return float(sum(r["sim_elapsed_s"] for r in commands.history))


def landed_at(commands: DroneCommands, centre, radius: float, after_t: float | None) -> tuple[bool, float, bool]:
    """(landed there, horizontal error [m], landed after ``after_t``).

    Landed: the last flight command is ``land`` and it succeeded; the error
    is from the true final position to ``centre``.
    """
    flights = flight_records(commands)
    s = commands.session.state()
    err = float(np.linalg.norm(s.pos[:2] - np.asarray(centre, dtype=float)[:2]))
    if not flights or flights[-1]["name"] != "land" or flights[-1]["output"].get("status") != "success":
        return False, err, False
    after = after_t is not None and flights[-1]["sim_time_start"] >= after_t - 1e-6
    return err <= radius, err, after


def outcome(commands: DroneCommands, checks: dict[str, bool], mission_time_s: float) -> tuple[str, list[str]]:
    """The mission end reason (design.md §3.2) and the failed checks.

    Order: a fault ends the mission; then the tool-call budget (an
    experiment safeguard, counted apart) -- only when the mission was not
    completed: a success that happens to use the last call stays a success;
    then the mission time limit; otherwise success or incomplete.
    """
    statuses = [r["output"].get("status") for r in commands.history]
    failed = [name for name, ok in checks.items() if not ok]
    if "internal_error" in statuses:
        return "harness_error", failed
    fault = next((st for st in statuses if st in FAULTS), None)
    if fault:
        return fault, failed
    budget_hit = getattr(commands, "budget_exhausted", False) or any(
        "budget" in str(r["output"].get("message", "")) and r["output"].get("status") == "rejected" for r in commands.history
    )
    if budget_hit and failed:
        return "budget_exhausted", failed
    if sim_time_s(commands) > mission_time_s:
        return "mission_timeout", failed
    return ("success" if not failed else "incomplete"), failed


def command_metrics(commands: DroneCommands) -> dict:
    statuses = [r["output"].get("status") for r in flight_records(commands)]
    return {
        "tool_calls": len(commands.history),
        "flight_commands": len(statuses),
        "obstacle_stops": statuses.count("obstacle_stop"),
        "timeouts": statuses.count("timeout"),
        "rejected_commands": statuses.count("rejected"),
        "sim_time_s": round(sim_time_s(commands), 3),
    }

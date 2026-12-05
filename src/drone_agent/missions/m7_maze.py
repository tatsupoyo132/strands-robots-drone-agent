"""M7 maze without a map: recording and evaluation (design.md §3.9).

Success: took off from the start, landed in the landing zone (radius 1 m
round the goal), no fault, within the mission time limit -- the same form
as M4's landing. There is no way to the goal but through the maze (its west
and east walls reach outside the flight area), so passing through it is not
checked separately.

The maze itself (where the walls, the entrance and the exit are) is not in
the mission specification; it comes from environment.m7_layout for the log
and for judging only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drone_agent.commands import DroneCommands
from drone_agent.environment import M7Layout
from drone_agent.missions import evaluation as ev
from drone_agent.missions.monitor import MissionMonitor

START_RADIUS_M = 0.5  # took off within this of the start (as M4)


def layout_record(lay: M7Layout, openings: str) -> dict:
    """The true maze for run_start (true_layout), in plain JSON: cells are [column, row]."""
    return {
        "level": lay.level,
        "seed": lay.seed,
        "openings": openings,
        "entrance_cell": list(lay.entrance_cell),
        "exit_cell": list(lay.exit_cell),
        "entrance_window_z": list(lay.entrance_window_z) if openings == "window" else None,
        "exit_window_z": list(lay.exit_window_z) if openings == "window" else None,
        "passages": sorted(sorted(list(c) for c in p) for p in lay.passages),
        "path": [list(c) for c in lay.path],
        "dead_ends": [list(c) for c in lay.dead_ends()],
    }


@dataclass
class M7Monitor(MissionMonitor):
    spec: dict = field(default_factory=dict)
    layout: M7Layout | None = None


def evaluate(spec: dict, commands: DroneCommands, monitor: M7Monitor) -> dict:
    """§3.9 checks for M7 and the end reason (§3.2)."""
    lz = spec["landing_zone"]
    landed, err, _ = ev.landed_at(commands, lz["center"], lz["radius_m"], after_t=0.0)
    start = np.asarray(spec["start"]["position"])
    near_start = float(np.linalg.norm(monitor.start_pos[:2] - start)) <= START_RADIUS_M
    limit = spec["limits"]["mission_time_s"]

    checks = {
        "took off from the start": near_start and monitor.took_off,
        "landed in the landing zone": landed,
        "no fault": not any(r["output"].get("status") in ev.FAULTS for r in commands.history),
        f"sim time <= {limit:g} s": ev.sim_time_s(commands) <= limit,
    }
    reason, failed = ev.outcome(commands, checks, limit)
    return {
        "success": reason == "success",
        "reason": reason,
        "failed_checks": failed,
        "checks": checks,
        "metrics": {
            **ev.command_metrics(commands),
            "landing_error_m": round(err, 3),
        },
        "events": monitor.events,
    }

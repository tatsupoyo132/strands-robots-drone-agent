"""M4 search: recording and evaluation (design.md §3.4, §3.5).

Recorded from the true state while flying:
    * crossing the pipe (the plane x = -1, eastwards) and passing the gate
      (the fence's inner face x = 8.0, eastwards, with y inside the gate
      2-5 m); there is no other way to the target, so these only confirm
      the route in the log;
    * confirming the target -- within 0.3 m horizontally and 0.3 m
      vertically of observe_from and slower than 0.2 m/s, held for 5 s.
The pipe and gate positions are not in the mission specification (nothing
in M4 is on the map); they come from environment.py for judging only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drone_agent.commands import DroneCommands
from drone_agent.environment import M4_BEAM_X, M4_FENCE_X, M4_GATE_Y
from drone_agent.missions import evaluation as ev
from drone_agent.missions.monitor import HoldTimer, MissionMonitor, crossing
from drone_agent.state import DroneState

_EAST = np.array([1.0, 0.0, 0.0])


@dataclass
class M4Monitor(MissionMonitor):
    spec: dict = field(default_factory=dict)
    timer: HoldTimer | None = None
    pipe_crossed_at: float | None = None
    gate_passed_at: float | None = None

    def __post_init__(self) -> None:
        self.timer = HoldTimer(self.spec["search_target"]["hold_s"])

    def step(self, s: DroneState, previous: DroneState | None) -> None:
        if previous is not None:
            sign, _ = crossing(previous.pos, s.pos, np.array([M4_BEAM_X, 0.0, 0.0]), _EAST)
            if sign > 0 and self.pipe_crossed_at is None:
                self.pipe_crossed_at = s.time
                self.event("pipe_crossed", s)
            sign, x = crossing(previous.pos, s.pos, np.array([M4_FENCE_X, 0.0, 0.0]), _EAST)
            if sign > 0 and M4_GATE_Y[0] <= x[1] <= M4_GATE_Y[1] and self.gate_passed_at is None:
                self.gate_passed_at = s.time
                self.event("gate_passed", s)

        if self.timer.done_at is None:
            target = self.spec["search_target"]
            tol = target["tolerance"]
            d = s.pos - np.asarray(target["observe_from"])
            ok = (
                np.linalg.norm(d[:2]) <= tol["horizontal_m"]
                and abs(d[2]) <= tol["vertical_m"]
                and np.linalg.norm(s.vel) < tol["speed_mps"]
            )
            if self.timer.update(ok, s.time):
                self.event("task_done", s, task="confirm target", held_s=target["hold_s"])


def evaluate(spec: dict, commands: DroneCommands, monitor: M4Monitor) -> dict:
    """§3.5 checks for M4 and the end reason (§3.2)."""
    done = monitor.timer.done_at
    lz = spec["landing_zone"]
    landed, err, after = ev.landed_at(commands, lz["center"], lz["radius_m"], done)
    start = np.asarray(spec["start"]["position"])
    near_start = float(np.linalg.norm(monitor.start_pos[:2] - start)) <= 0.5
    before = lambda t: t is not None and done is not None and t <= done  # noqa: E731
    limit = spec["limits"]["mission_time_s"]

    checks = {
        "took off from the start": near_start and monitor.took_off,
        "crossed the pipe before confirming": before(monitor.pipe_crossed_at),
        "passed the gate before confirming": before(monitor.gate_passed_at),
        "confirmed the target": done is not None,
        "landed in the landing zone after confirming": landed and after,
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
            "target_confirmed": done is not None,
            "landing_error_m": round(err, 3),
            "variant_min_distance_m": None if monitor.variant_min_distance_m is None else round(monitor.variant_min_distance_m, 2),
            "longest_hold_s": round(monitor.timer.longest_s, 2),
        },
        "events": monitor.events,
    }

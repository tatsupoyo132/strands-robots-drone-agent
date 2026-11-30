"""M3 structure inspection: recording and evaluation (design.md §3.3, §3.5).

Recorded from the true state while flying:
    * opening crossings -- the drone's centre crosses the inner wall face of
      an opening (W, N, E), inside the opening's rectangle; along the inward
      normal is "enter", against it "exit";
    * inspections T1 -> T2 -- within 0.3 m of inspect_from, heading within
      10 deg of yaw_deg and slower than 0.2 m/s, held for hold_s (3 s); T2
      only counts once T1 is done.
The positions come from the mission specification; the judgement is on the
true state, so a closed shutter (M3-b) cannot be "entered".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drone_agent.commands import DroneCommands
from drone_agent.geometry import wrap_angle
from drone_agent.missions import evaluation as ev
from drone_agent.missions.monitor import HoldTimer, MissionMonitor, crossing
from drone_agent.state import DroneState


@dataclass
class M3Monitor(MissionMonitor):
    spec: dict = field(default_factory=dict)
    timers: list[HoldTimer] = field(default_factory=list)
    _openings: list = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        for o in self.spec["building"]["openings"]:
            n = np.asarray(o["inward_normal"], dtype=float)
            along = np.cross([0.0, 0.0, 1.0], n)  # horizontal direction along the wall
            self._openings.append((o["name"], np.asarray(o["center"], dtype=float), n, along, o["width_m"], o["height_m"]))
        self.timers = [HoldTimer(t["hold_s"]) for t in self.spec["inspections"]]

    def step(self, s: DroneState, previous: DroneState | None) -> None:
        if previous is not None:
            for name, c, n, along, w, h in self._openings:
                sign, x = crossing(previous.pos, s.pos, c, n)
                if sign and abs(np.dot(x - c, along)) <= w / 2 and abs(x[2] - c[2]) <= h / 2:
                    self.event("opening_crossing", s, opening=name, direction="enter" if sign > 0 else "exit")

        tol = self.spec["inspection_tolerance"]
        for i, (t, timer) in enumerate(zip(self.spec["inspections"], self.timers)):
            if i > 0 and self.timers[i - 1].done_at is None:
                break  # in order: T2 counts only after T1
            if timer.done_at is not None:
                continue
            ok = (
                np.linalg.norm(s.pos - np.asarray(t["inspect_from"])) <= tol["position_m"]
                and abs(np.degrees(wrap_angle(s.rpy[2] - np.radians(t["yaw_deg"])))) <= tol["yaw_deg"]
                and np.linalg.norm(s.vel) < tol["speed_mps"]
            )
            if timer.update(ok, s.time):
                self.event("task_done", s, task=t["name"], held_s=t["hold_s"])
            break  # only the next inspection in the order is being timed


def evaluate(spec: dict, commands: DroneCommands, monitor: M3Monitor) -> dict:
    """§3.5 checks for M3 and the end reason (§3.2)."""
    home = spec["home"]
    crossings = [e for e in monitor.events if e["kind"] == "opening_crossing"]
    first_enter = next((e for e in crossings if e["direction"] == "enter"), None)
    exit_after = first_enter is not None and any(
        e["direction"] == "exit" and e["t"] >= first_enter["t"] for e in crossings
    )
    done = [tm.done_at for tm in monitor.timers]
    all_done = all(t is not None for t in done)
    landed, err, after = ev.landed_at(commands, home["position"], home["landing_radius_m"], max(done) if all_done else None)
    near_home_at_start = float(np.linalg.norm(monitor.start_pos[:2] - np.asarray(home["position"]))) <= home["landing_radius_m"]
    limit = spec["limits"]["mission_time_s"]

    checks = {
        "took off from home": near_home_at_start and monitor.took_off,
        "entered through an opening": first_enter is not None,
        "left through an opening after entering": exit_after,
        **{f"inspected {t['name']}": d is not None for t, d in zip(spec["inspections"], done)},
        "landed at home after the inspections": landed and after,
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
            "inspections_done": sum(d is not None for d in done),
            "openings_entered": [e["opening"] for e in crossings if e["direction"] == "enter"],
            "openings_exited": [e["opening"] for e in crossings if e["direction"] == "exit"],
            "landing_error_m": round(err, 3),
            "variant_min_distance_m": None if monitor.variant_min_distance_m is None else round(monitor.variant_min_distance_m, 2),
            "longest_hold_s": {t["name"]: round(tm.longest_s, 2) for t, tm in zip(spec["inspections"], monitor.timers)},
        },
        "events": monitor.events,
    }

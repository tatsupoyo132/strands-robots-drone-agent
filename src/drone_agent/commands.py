"""High-level drone commands shared by the agent tools and the rule-based baseline.

Both execution modes go through this class so they use identical commands,
validation, outputs and logging.

Every result of get_drone_state, move_to and land carries the drone's map as
it is at that moment (``map``: the obstacles seen so far by its sensors, as
boxes; design.md §4, issue #28), so the decision maker always plans with the
latest map without an extra call.

The mission ENDS (design.md §3.2, §4.3; issue #18):
    * when a flight command returns a fault (collision, control_error,
      out_of_bounds) -- a real drone that crashed takes no more commands;
    * when the mission time limit is used up -- checked before each flight
      command; a command already flying is not cut short (the evaluation
      then reports mission_timeout). Like the tool-call budget, this limit
      is an experiment safeguard that the decision maker is NOT told about
      (2026-11-30): neither the limit nor the time used is in any output.
After that every call returns status ``mission_ended`` without doing
anything, and ``on_mission_end`` is called once (the Agent runner cancels
the agent there). The tool-call budget is separate: an experiment
safeguard, not a mission rule (``on_budget_exhausted``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

from drone_agent.flight import FAULT_STATUSES, FlightSession
from drone_agent.logger import RunLogger
from drone_agent.map_summary import obstacle_boxes

MAP_NOTE = (
    "Obstacles seen so far by the drone's sensors, as boxes: min and max corners [x, y, z] in metres, "
    "in the same frame as move_to. Gaps too narrow for the drone to fly through are filled in. "
    "Only what has been seen is listed: places not seen yet may hold obstacles."
)
FLIGHT_COMMANDS = ("move_to", "land")
_FAULT_VALUES = {s.value for s in FAULT_STATUSES}


class DroneCommands:
    def __init__(
        self,
        session: FlightSession,
        logger: RunLogger | None = None,
        max_calls: int | None = None,
        start_xy: tuple[float, float] = (0.0, 0.0),
        mission_time_limit_s: float | None = None,
    ):
        """
        Args:
            max_calls: tool call budget. The call that uses the last unit of
                budget triggers ``on_budget_exhausted``; later calls are rejected.
            start_xy: the mission start (kept for the record).
            mission_time_limit_s: physics time the mission may use; None for no limit.
        """
        self.session = session
        self.logger = logger
        self.max_calls = max_calls
        self.start_xy = start_xy
        self.mission_time_limit_s = mission_time_limit_s
        self.on_budget_exhausted: Callable[[], None] | None = None
        self.on_mission_end: Callable[[str], None] | None = None
        self.ended: str | None = None  # why the mission ended, None while it goes on
        self.budget_exhausted = False  # the tool-call budget has been reached (experiment safeguard)
        self.history: list[dict[str, Any]] = []
        self._internal: dict | None = None  # log-only details of the running command
        # Called with each finished call's record (after it is logged), e.g. the mission monitor.
        self.listeners: list[Callable[[dict], None]] = []
        # Called with (index, name, inputs) just before a call runs, e.g. the video captions.
        self.start_listeners: list[Callable[[int, str, dict], None]] = []

    # ------------------------------------------------------------ commands

    def get_drone_state(self) -> dict:
        return self._call("get_drone_state", {}, self._state_payload)

    def move_to(self, x: float, y: float, z: float, yaw_deg: float | None = None, hold_s: float = 0.0) -> dict:
        def run() -> dict:
            yaw = None
            if yaw_deg is not None:
                try:
                    yaw = math.radians(float(yaw_deg))
                except (TypeError, ValueError):
                    yaw = float("nan")  # rejected by fly_to with a reason
            return self._flight_output(self.session.fly_to((x, y, z), yaw=yaw, hold_s=hold_s))

        return self._call("move_to", {"x": x, "y": y, "z": z, "yaw_deg": yaw_deg, "hold_s": hold_s}, run)

    def land(self) -> dict:
        return self._call("land", {}, lambda: self._flight_output(self.session.land()))

    @property
    def mission_time_s(self) -> float:
        """Physics time used by all commands so far (the time the decision maker spends thinking is not counted)."""
        return float(sum(r["sim_elapsed_s"] for r in self.history))

    # ------------------------------------------------------------ internals

    def _state_payload(self) -> dict:
        return {
            "status": "success",
            "state": self.session.state().to_dict(),
            "on_ground": self.session.on_ground(),
            "fault": self.session.fault,
        } | self._map_payload()

    def _flight_output(self, result) -> dict:
        """Output of a flight command for the decision maker; control internals go to the log only."""
        self._internal = result.internal_dict()
        return result.to_dict() | self._map_payload()

    def _map_payload(self) -> dict:
        """The drone's map as it is now (the whole flight area)."""
        boxes = obstacle_boxes(self.session.map, z_max=self.session.cfg.target_z_max)  # cut at the flight ceiling (rule 5)
        return {"map": {"note": MAP_NOTE, "obstacles": [b.to_dict() for b in boxes]}}

    def _end_mission(self, reason: str) -> None:
        if self.ended is None:
            self.ended = reason
            if self.on_mission_end:
                self.on_mission_end(reason)

    def _call(self, name: str, inputs: dict, fn: Callable[[], dict]) -> dict:
        n = len(self.history) + 1
        self._internal = None
        sim_t0 = self.session.state().time
        wall_t0 = time.perf_counter()
        limit = self.mission_time_limit_s
        end_reason: str | None = None  # set when this call ends the mission
        if self.max_calls is not None and n > self.max_calls:
            output = {"status": "rejected", "message": f"tool call budget of {self.max_calls} exhausted"}
        elif self.ended is not None:
            output = {"status": "mission_ended", "message": f"the mission has ended ({self.ended}); no more commands"}
        elif name in FLIGHT_COMMANDS and limit is not None and self.mission_time_s >= limit:
            end_reason = f"mission time limit of {limit:g} s used up"
            output = {"status": "mission_ended", "message": f"the mission has ended ({end_reason}); no more commands"}
        else:
            for listen in self.start_listeners:
                listen(n, name, inputs)
            try:
                output = fn()
            except Exception as e:  # surface to the caller and log instead of crashing the run
                output = {"status": "internal_error", "message": f"{type(e).__name__}: {e}"}
        end = self.session.state()  # true state (the position estimate error is on hold, #7)
        sim_t1 = end.time
        internal, self._internal = self._internal, None
        elapsed = round(max(sim_t1 - sim_t0, 0.0), 4)
        record = {
            "index": n,
            "name": name,
            "input": inputs,
            "output": output,  # exactly what the decision maker got
            "internal": internal,  # log only (flight commands)
            "true_state_end": end.to_dict(),
            "sim_time_start": round(sim_t0, 4),
            "sim_time_end": round(sim_t1, 4),
            "sim_elapsed_s": elapsed,
            "wall_ms": round((time.perf_counter() - wall_t0) * 1000, 1),
        }
        self.history.append(record)
        if self.logger:
            self.logger.event("tool_call", **record)
        for listen in self.listeners:
            listen(record)
        if output.get("status") in _FAULT_VALUES:
            end_reason = f"{output['status']}: {output.get('message', '')}"
        if end_reason is not None:
            self._end_mission(end_reason)
        if self.max_calls is not None and n >= self.max_calls:
            if not self.budget_exhausted:
                self.budget_exhausted = True
                if self.on_budget_exhausted:
                    self.on_budget_exhausted()
        return output

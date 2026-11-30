"""High-level drone commands shared by the agent tools and the rule-based baseline.

Both execution modes go through this class so they use identical commands,
validation, outputs and logging.

Every result of get_drone_state, move_to and land carries the drone's map as
it is at that moment (``map``: the obstacles seen so far by its sensors, as
boxes; design.md §4, issue #28), so the decision maker always plans with the
latest map without an extra call.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

from drone_agent.flight import FlightSession
from drone_agent.logger import RunLogger
from drone_agent.map_summary import obstacle_boxes

MAP_NOTE = (
    "Obstacles seen so far by the drone's sensors, as boxes: min and max corners [x, y, z] in metres, "
    "in the same frame as move_to. Gaps too narrow for the drone to fly through are filled in. "
    "Only what has been seen is listed: places not seen yet may hold obstacles."
)


class DroneCommands:
    def __init__(
        self,
        session: FlightSession,
        logger: RunLogger | None = None,
        max_calls: int | None = None,
        start_xy: tuple[float, float] = (0.0, 0.0),
    ):
        """
        Args:
            max_calls: tool call budget. The call that uses the last unit of
                budget triggers ``on_budget_exhausted``; later calls are rejected.
            start_xy: where reset_simulation places the drone (the mission start).
        """
        self.session = session
        self.logger = logger
        self.max_calls = max_calls
        self.start_xy = start_xy
        self.on_budget_exhausted: Callable[[], None] | None = None
        self.history: list[dict[str, Any]] = []
        self._internal: dict | None = None  # log-only details of the running command
        # Called with each finished call's record (after it is logged), e.g. the mission monitor.
        self.listeners: list[Callable[[dict], None]] = []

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

    def reset_simulation(self) -> dict:
        def run() -> dict:
            self.session.reset(self.start_xy)
            x, y = self.start_xy
            msg = f"simulation reset; drone at rest on the ground at x={x}, y={y}"
            return self._state_payload() | {"message": msg}

        return self._call("reset_simulation", {}, run)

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
        return {"map": {"note": MAP_NOTE, "obstacles": [b.to_dict() for b in obstacle_boxes(self.session.map)]}}

    def _call(self, name: str, inputs: dict, fn: Callable[[], dict]) -> dict:
        n = len(self.history) + 1
        self._internal = None
        sim_t0 = self.session.state().time
        wall_t0 = time.perf_counter()
        if self.max_calls is not None and n > self.max_calls:
            output = {"status": "rejected", "message": f"tool call budget of {self.max_calls} exhausted"}
        else:
            try:
                output = fn()
            except Exception as e:  # surface to the caller and log instead of crashing the run
                output = {"status": "internal_error", "message": f"{type(e).__name__}: {e}"}
        end = self.session.state()  # true state (the position estimate error is on hold, #7)
        sim_t1 = end.time
        internal, self._internal = self._internal, None
        record = {
            "index": n,
            "name": name,
            "input": inputs,
            "output": output,  # exactly what the decision maker got
            "internal": internal,  # log only (flight commands)
            "true_state_end": end.to_dict(),
            "sim_time_start": round(sim_t0, 4),
            "sim_time_end": round(sim_t1, 4),
            # reset rewinds the sim clock; it consumes no flight time.
            "sim_elapsed_s": 0.0 if name == "reset_simulation" else round(max(sim_t1 - sim_t0, 0.0), 4),
            "wall_ms": round((time.perf_counter() - wall_t0) * 1000, 1),
        }
        self.history.append(record)
        if self.logger:
            self.logger.event("tool_call", **record)
        for listen in self.listeners:
            listen(record)
        if self.max_calls is not None and n == self.max_calls and self.on_budget_exhausted:
            self.on_budget_exhausted()
        return output

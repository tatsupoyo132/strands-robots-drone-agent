"""Recording mission events from the true state while flying (design.md §3.5, §6.3).

A mission monitor is attached to ``FlightSession.on_step``: the supervisor
calls it after every control step (250 Hz) with the TRUE state. It only
records -- it never changes the control -- and the mission evaluation uses
its events, never the decision maker's own claims.

Each event is also written to the run log as it happens (type "event",
design.md §6.3), so the log shows the events in time order between the
tool calls and states; the full list goes into the evaluation (run_end) too.

It also hears every finished command (``command``, registered on
DroneCommands.listeners) and records, for every mission:
    * ``obstacle_stop`` -- where the drone stopped, why, the true objects
      around it, and whether the -b difference stopped it: the nearest object
      at the stop is one named ``variant_b_*`` (the -b breakdown of design.md
      §5 ⑥). A stop in the dead end next to the -b fence of M4 hard does not
      count (the wall is nearer; the same stop happens in -a). A -b obstacle
      that only pushed the drone elsewhere (M4 easy-b, seed 1001) is not
      counted either; ``variant_distance_m`` is kept for such cases;
    * ``fault`` -- collision / control_error / out_of_bounds and its message;
    * ``closest_approach`` -- the true closest approach during each flight command.

This module holds the parts shared by M3 and M4:
    * attaching to / detaching from a session (keeping any other on_step);
    * ``HoldTimer``: how long a condition (e.g. "within 0.3 m of the
      inspection point, facing the target, still") has held without a break;
    * ``crossing``: whether one step crossed a plane, and where.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drone_agent.flight import FlightSession
from drone_agent.logger import RunLogger
from drone_agent.missions.evaluation import FAULTS
from drone_agent.state import DroneState

AIRBORNE_Z_M = 0.2  # above this the drone has left the ground (FlightConfig.target_z_min)
VARIANT_PREFIX = "variant_b_"  # objects that make a -b condition differ from -a (environment.py)
NEARBY_OBJECTS = 3  # true objects listed around an obstacle_stop
VARIANT_CHECK_EVERY = 10  # control steps between checks of the distance to the -b difference (25 Hz)


@dataclass
class HoldTimer:
    """Time a condition has held continuously; done once it has held for ``hold_s``."""

    hold_s: float
    since: float | None = None  # sim time the current run started (None: not holding)
    done_at: float | None = None  # sim time the hold was first completed
    longest_s: float = 0.0  # longest continuous run so far (for logs / partial credit)

    def update(self, ok: bool, t: float) -> bool:
        """Feed the condition at sim time ``t``; returns True on the step the hold completes."""
        if not ok:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        held = t - self.since
        self.longest_s = max(self.longest_s, held)
        if self.done_at is None and held >= self.hold_s - 1e-9:
            self.done_at = t
            return True
        return False


def crossing(p0: np.ndarray, p1: np.ndarray, point: np.ndarray, normal: np.ndarray) -> tuple[int, np.ndarray | None]:
    """Did the segment p0 -> p1 cross the plane (``point``, ``normal``)?

    Returns (+1, intersection) when crossing along ``normal``, (-1, intersection)
    against it, (0, None) when not crossing.
    """
    d0, d1 = float(np.dot(p0 - point, normal)), float(np.dot(p1 - point, normal))
    if d0 < 0 <= d1:
        sign = 1
    elif d0 >= 0 > d1:
        sign = -1
    else:
        return 0, None
    t = d0 / (d0 - d1)
    return sign, p0 + t * (p1 - p0)


@dataclass
class MissionMonitor:
    """Base: chains itself onto ``session.on_step`` and keeps the event list."""

    events: list[dict] = field(default_factory=list)
    start_pos: np.ndarray | None = None
    took_off: bool = False
    last: DroneState | None = None
    # Closest the drone came to the -b difference during the trial (None in -a): for the
    # "avoided in advance" part of the -b breakdown (design.md §5 ⑥).
    variant_min_distance_m: float | None = None
    _variant_idx: list = field(default_factory=list, repr=False)
    _steps: int = 0
    _session: FlightSession | None = field(default=None, repr=False)
    _previous_on_step: object = field(default=None, repr=False)
    _logger: RunLogger | None = field(default=None, repr=False)

    def attach(self, session: FlightSession, logger: RunLogger | None = None) -> None:
        """Start recording (after reset, before the first command); events also go to ``logger``.

        With a logger: attach AFTER ``logger.start`` (which sets on_step to its
        own state sampler; this monitor keeps calling it) and detach BEFORE
        ``logger.end`` (which closes the log file).
        """
        self._session = session
        self._logger = logger
        self._previous_on_step = session.on_step
        self.start_pos = session.state().pos.copy()
        names = session.clearance_monitor.names
        self._variant_idx = [i for i, n in enumerate(names) if n.startswith(VARIANT_PREFIX)]

        def on_step(s, sp, out) -> None:
            self.update(s)
            if self._previous_on_step:
                self._previous_on_step(s, sp, out)

        session.on_step = on_step

    def detach(self) -> None:
        if self._session is not None:
            self._session.on_step = self._previous_on_step
            self._session = None

    def update(self, s: DroneState) -> None:
        if s.pos[2] > AIRBORNE_Z_M:
            self.took_off = True
        self._steps += 1
        if self._variant_idx and self._steps % VARIANT_CHECK_EVERY == 1:
            d = float(self._session.clearance_monitor.distances(s.pos)[self._variant_idx].min())
            if self.variant_min_distance_m is None or d < self.variant_min_distance_m:
                self.variant_min_distance_m = d
        self.step(s, self.last)
        self.last = s

    def step(self, s: DroneState, previous: DroneState | None) -> None:
        """Mission-specific recording (overridden)."""

    def event(self, kind: str, s: DroneState, **fields) -> None:
        self._record(kind, float(s.time), s.pos, **fields)

    def _record(self, kind: str, t: float, pos, **fields) -> None:
        rec = {"kind": kind, "t": round(t, 3), "position": [round(float(v), 3) for v in pos], **fields}
        self.events.append(rec)
        if self._logger is not None:
            self._logger.event("event", **rec)

    def command(self, record: dict) -> None:
        """Hear a finished command (DroneCommands.listeners): obstacle_stop, fault, closest_approach."""
        if record["name"] not in ("move_to", "land"):
            return
        out, end = record["output"], record["true_state_end"]
        t, pos = record["sim_time_end"], end["position_m"]
        status = out.get("status")
        clearance = (record.get("internal") or {}).get("clearance")
        if clearance and clearance.get("min_clearance_m") is not None:
            self._record("closest_approach", clearance["time_s"], clearance["position"], command=record["index"],
                         clearance_m=clearance["min_clearance_m"], object=clearance["object"])
        if status in FAULTS:
            self._record("fault", t, pos, command=record["index"], fault=status, message=out.get("message"))
        if status == "obstacle_stop" and self._session is not None:
            mon = self._session.clearance_monitor
            d = mon.distances(np.asarray(pos, dtype=float))
            order = np.argsort(d)[:NEARBY_OBJECTS]
            nearby = [{"object": mon.names[i], "distance_m": round(float(d[i]), 2)} for i in order]
            variant = [float(d[i]) for i, n in enumerate(mon.names) if n.startswith(VARIANT_PREFIX)]
            near_variant = mon.names[order[0]].startswith(VARIANT_PREFIX)
            self._record("obstacle_stop", t, pos, command=record["index"], target=list(record["input"].values())[:3],
                         reason=(out.get("stuck") or {}).get("reason"), nearby=nearby,
                         is_variant_difference=near_variant,
                         variant_distance_m=round(min(variant), 2) if variant else None)

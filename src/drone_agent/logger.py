"""JSONL run logger (schema version 2, design.md §6).

One file per run: ``logs/<batch_id>/<run_id>.jsonl`` (``logs/<run_id>.jsonl``
without a batch). Every record carries ``schema_version``, ``type``,
``run_id``, ``batch_id`` and ``wall_time``. Record types:
    run_start     metadata: mode, mission, condition, configs, git commit, package versions
    tool_call     command input, the output returned to the decision maker, and what is
                  kept for the log only (internal values, true end state) -- by DroneCommands
    state         sampled true drone state, control signals and true clearance (25 Hz)
    event         mission events while flying (missions.monitor)
    agent         agent messages / usage (agent mode only)
    run_end       outcome, termination reason, metrics
"""

from __future__ import annotations

import dataclasses
import functools
import json
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from drone_agent.controller import ControlOutput, Setpoint
from drone_agent.flight import FlightSession
from drone_agent.state import DroneState

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = REPO_ROOT / "logs"
SCHEMA_VERSION = 2


def _json_default(o: Any):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if hasattr(o, "value"):  # Enum
        return o.value
    return str(o)


@functools.lru_cache(maxsize=1)
def _git_info() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


@functools.lru_cache(maxsize=1)
def _versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("strands-agents", "strands-robots", "mujoco", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


class RunLogger:
    def __init__(
        self, mode: str, log_dir: Path | str = DEFAULT_LOG_DIR, state_hz: float = 25.0, batch_id: str | None = None
    ):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}_{mode}_{uuid.uuid4().hex[:6]}"
        self.mode = mode
        self.batch_id = batch_id
        base = Path(log_dir) / batch_id if batch_id else Path(log_dir)
        self.path = base / f"{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self._state_period = 1.0 / state_hz
        self._next_state_t = -np.inf
        self._clearance = None  # the session's ClearanceMonitor, set by start()

    # ------------------------------------------------------------ records

    def event(self, type_: str, **fields: Any) -> None:
        rec = {
            "schema_version": SCHEMA_VERSION,
            "type": type_,
            "run_id": self.run_id,
            "batch_id": self.batch_id,
            "wall_time": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
        self._f.write(json.dumps(rec, default=_json_default, ensure_ascii=False) + "\n")
        self._f.flush()

    def start(self, session: FlightSession, mission: dict, seed: int | None = None, **extra: Any) -> None:
        """Write run metadata and start sampling the session's control loop."""
        session.on_step = self._on_step
        self._next_state_t = -np.inf
        self._clearance = getattr(session, "clearance_monitor", None)
        self.event(
            "run_start",
            mode=self.mode,
            mission=mission,
            seed=seed,
            initial_state=session.state().to_dict(),
            flight_config=session.cfg,
            control_dt=session.dt,
            physics_dt=session.dt / session.cfg.substeps,
            git=_git_info(),
            versions=_versions(),
            **extra,
        )

    def end(self, session: FlightSession | None, outcome: dict) -> None:
        if session is not None and session.on_step == self._on_step:
            session.on_step = None
        self.event("run_end", **outcome)
        self._f.close()

    # ------------------------------------------------------- state sampling

    def _on_step(self, s: DroneState, sp: Setpoint, out: ControlOutput) -> None:
        if s.time + 1e-9 < self._next_state_t:
            return
        self._next_state_t = s.time + self._state_period
        self.event(
            "state",
            t=round(s.time, 4),
            pos=np.round(s.pos, 4),
            vel=np.round(s.vel, 4),
            rpy_deg=np.round(np.degrees(s.rpy), 3),
            ang_vel=np.round(s.ang_vel, 4),
            setpoint=np.round(sp.pos, 4),
            setpoint_yaw_deg=round(float(np.degrees(sp.yaw)), 3),
            thrust_cmd=round(out.thrust_cmd, 4),
            torque_cmd=np.round(out.torque_cmd, 5),
            rotor_thrusts=np.round(out.mix.thrusts, 4),
            saturated=out.mix.saturated,
            **self._clearance_fields(s),
        )

    def _clearance_fields(self, s: DroneState) -> dict:
        """True distance to the nearest obstacle surface now (None without obstacles)."""
        if self._clearance is None:
            return {}
        c = self._clearance.measure(s.pos, s.time)
        if not np.isfinite(c.distance_m):
            return {"clearance_m": None, "nearest_object": None}
        return {"clearance_m": round(c.distance_m, 3), "nearest_object": c.object}

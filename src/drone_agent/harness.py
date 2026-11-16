"""Trial harness shared by the rule-based and agent runners."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from drone_agent.commands import DroneCommands
from drone_agent.flight import FlightSession
from drone_agent.logger import RunLogger
from drone_agent.mission import GoalMission

# execute(commands, logger) runs the mission and may return extra metrics.
Executor = Callable[[DroneCommands, RunLogger], dict | None]


def run_trial(
    session: FlightSession,
    mission: GoalMission,
    mode: str,
    execute: Executor,
    max_calls: int | None = None,
    **meta: Any,
) -> tuple[dict, DroneCommands, Path]:
    """Reset, run one trial, evaluate and log it.

    Exceptions inside the trial are recorded as a failed trial (with the
    traceback in the log) so a batch of trials keeps going.
    """
    session.reset(mission.start_xy)
    logger = RunLogger(mode)
    commands = DroneCommands(session, logger, max_calls=max_calls, start_xy=mission.start_xy)
    evaluation: dict | None = None
    try:
        logger.start(session, mission.to_dict(), max_calls=max_calls, **meta)
        extra = execute(commands, logger) or {}
        evaluation = mission.evaluate(commands)
        evaluation["metrics"].update(extra)
    except Exception as e:
        logger.event("error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        evaluation = mission.evaluate(commands)
        evaluation["success"] = False
        evaluation["reason"] = f"harness error: {type(e).__name__}: {e}"
    finally:
        logger.end(session, evaluation or {"success": False, "reason": "harness error"})
    return evaluation, commands, logger.path

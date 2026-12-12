"""Running one M3 / M4 / M7 trial for any decision maker (design.md §2.2, §6).

    1. build the scene for the condition and place the drone on its pad
    2. start the run log (run_start: condition, seed, mission specification,
       the true scene -- every object placed, and the M4 / M7 layout -- and the
       onboard settings: sensor, map, avoidance, obstacle list)
    3. attach the mission monitor (events also go to the log)
    4. run the decision maker (Rule-R0 here; the Agent later)
    5. evaluate, detach the monitor, write the replans found in the command
       history (design.md §6.4), end the log (run_end: the evaluation)

Every method goes through the same steps, the same DroneCommands and the
same evaluation, so only the decision maker differs.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from drone_agent import avoidance, map_summary, mapping, sensors
from drone_agent.commands import DroneCommands
from drone_agent.environment import M3_HOME, M4_START, M7_START, m3_objects, m4_layout, m4_objects, m7_layout, m7_objects
from drone_agent.flight import FlightConfig, FlightSession
from drone_agent.logger import DEFAULT_LOG_DIR, RunLogger
from drone_agent.missions import m3_inspection, m4_search, m7_maze
from drone_agent.missions.metrics import detect_replans
from drone_agent.missions.spec import m3_spec, m4_spec, m7_spec
from drone_agent.recording import FlightRecorder

# Tool-call budget per trial (an experiment safeguard, not told to the decision maker; design.md §2.2,
# §7.4): max(Rule-R0's calls x 4, 60) -> M3 12 x 4 = 48, M4 5 x 4 = 20 -> 60.
TOOL_CALL_LIMIT = 60
# Exploring without a map takes more calls: M7 (design.md §3.9, 2026-12-04) and M3 without the
# building map (§3.3, 2026-12-06).
EXPLORE_TOOL_CALL_LIMIT = 100
M7_TOOL_CALL_LIMIT = EXPLORE_TOOL_CALL_LIMIT


def tool_call_limit(cond: "Condition") -> int:
    """The tool-call budget of a condition."""
    explore = cond.mission == "M7" or (cond.mission == "M3" and not cond.building_map)
    return EXPLORE_TOOL_CALL_LIMIT if explore else TOOL_CALL_LIMIT


# execute(spec, commands) runs the decision maker and may return extra metrics.
Executor = Callable[[dict, DroneCommands], dict | None]


@dataclass(frozen=True)
class Condition:
    mission: str  # "M3" | "M4" | "M7"
    variant: str = "a"  # "a" as mapped, "b" differs from the map (M3, M4; M7 has no -b)
    level: str = "easy"  # M4, M7: "easy" | "hard"
    seed: int = 1001  # M4: the woods' layout; M7: the maze; M3: only pairs the trials (its scene does not change)
    openings: str = "full"  # M7 only: the entrance and exit, "full" | "window"
    building_map: bool = True  # M3 only: False = the building's layout is not given (spec.m3_spec)

    @property
    def name(self) -> str:
        if self.mission == "M3":
            return f"M3-{self.variant}{'' if self.building_map else '-nomap'}-s{self.seed}"
        if self.mission == "M7":
            return f"M7-{self.level}-{self.openings}-s{self.seed}"
        return f"M4-{self.level}-{self.variant}-s{self.seed}"


ALL_CONDITIONS = (
    Condition("M3", "a"),
    Condition("M3", "b"),
    Condition("M4", "a", "easy"),
    Condition("M4", "b", "easy"),
    Condition("M4", "a", "hard"),
    Condition("M4", "b", "hard"),
)

# Names shown on the video instead of the condition name (the names used in the slides);
# logs, file names and the summary keep the condition name. Keyed by the name without "-s<seed>".
# These videos do not show the model id either.
VIDEO_NAMES = {"M3-b-nomap": "Mission1"}


def video_name(cond: "Condition") -> str:
    """The name written on the video for ``cond``: VIDEO_NAMES' entry, else the condition name."""
    return VIDEO_NAMES.get(cond.name.rsplit("-s", 1)[0], cond.name)


# M7 (design.md §3.9): not in ALL_CONDITIONS -- Rule-R0 cannot get through a maze, it is for the Agent.
M7_CONDITIONS = tuple(Condition("M7", level=lv, openings=op) for lv in ("easy", "hard") for op in ("full", "window"))


def onboard_config() -> dict:
    """The onboard sensing / mapping / avoidance settings, for run_start (FlightConfig is logged separately)."""
    return {
        "sensor": {
            "range_m": sensors.SENSING_RANGE_M,
            "band_elevations_deg": [float(e) for e in sensors.BAND_ELEVATIONS],
            "cone_elevations_deg": list(sensors.CONE_ELEVATIONS),
        },
        "map": {"voxel_m": mapping.VOXEL_M, "lo": list(mapping.MAP_LO), "hi": list(mapping.MAP_HI)},
        "avoidance": {
            "clearance_m": avoidance.AVOID_CLEARANCE_M,
            "lookahead_m": avoidance.LOOKAHEAD_M,
            "sample_step_m": avoidance.SAMPLE_STEP_M,
            "min_z_m": avoidance.MIN_Z_M,
            "bearing_step_deg": avoidance.BEARING_STEP_DEG,
            "elevation_step_deg": avoidance.ELEVATION_STEP_DEG,
            "detour_step_m": avoidance.DETOUR_STEP_M,
            "previous_weight": avoidance.PREVIOUS_WEIGHT,
        },
        "obstacle_list": {"passable_gap_m": map_summary.PASSABLE_GAP_M, "small_footprint_m": map_summary.SMALL_FOOTPRINT_M},
    }


def scene(cond: Condition, cfg: FlightConfig):
    """(objects, start_xy, spec, monitor, evaluate, true layout for the log) for a condition."""
    if cond.mission == "M3":
        spec = m3_spec(cfg, building_map=cond.building_map)
        return m3_objects(cond.variant, cond.building_map), M3_HOME, spec, m3_inspection.M3Monitor(spec=spec), m3_inspection.evaluate, None
    if cond.mission == "M4":
        spec = m4_spec(cond.level, cfg)
        layout = asdict(m4_layout(cond.seed, cond.level))
        return (
            m4_objects(cond.variant, cond.seed, cond.level),
            M4_START,
            spec,
            m4_search.M4Monitor(spec=spec),
            m4_search.evaluate,
            layout,
        )
    if cond.mission == "M7":
        spec = m7_spec(cfg)
        lay = m7_layout(cond.seed, cond.level)
        return (
            m7_objects(cond.seed, cond.level, cond.openings),
            M7_START,
            spec,
            m7_maze.M7Monitor(spec=spec, layout=lay),
            m7_maze.evaluate,
            m7_maze.layout_record(lay, cond.openings),
        )
    raise ValueError(f"unknown mission {cond.mission!r}")


def run_trial(
    cond: Condition,
    method: str,
    execute: Executor,
    max_calls: int | None = TOOL_CALL_LIMIT,
    viewer: bool = False,
    log_dir: Path | str = DEFAULT_LOG_DIR,
    batch_id: str | None = None,
    extra_meta: dict | None = None,
    record: str | None = None,
) -> tuple[dict, Path]:
    """Run one trial and return (evaluation, log path). Exceptions become a harness_error trial.

    ``record``: a recording mode (recording.MODES) to save a video of the flight
    next to the log (<run_id>.mp4), or None.
    """
    cfg = FlightConfig()
    objects, start_xy, spec, monitor, evaluate, layout = scene(cond, cfg)
    session = FlightSession(cfg, objects=objects, viewer=viewer)
    evaluation: dict | None = None
    logger = RunLogger(f"{method}_{cond.name}", log_dir=log_dir, batch_id=batch_id)
    recorder = None
    try:
        session.reset(start_xy)
        commands = DroneCommands(
            session, logger, max_calls=max_calls, start_xy=start_xy,
            mission_time_limit_s=spec["limits"]["mission_time_s"],
        )
        logger.start(
            session,
            spec,
            seed=cond.seed,
            method=method,
            condition=asdict(cond) | {"name": cond.name},
            true_layout=layout,
            true_objects=objects,
            onboard_config=onboard_config(),
            max_calls=max_calls,
            **(execute.run_start_meta(spec, cfg) if hasattr(execute, "run_start_meta") else {}),
            **(extra_meta or {}),
        )
        monitor.attach(session, logger)
        commands.listeners.append(monitor.command)
        if record:
            title = f"{video_name(cond)}  {method}"
            if hasattr(execute, "model_id") and video_name(cond) == cond.name:
                title += f" ({execute.model_id})"  # not on the videos renamed for the slides (VIDEO_NAMES)
            recorder = FlightRecorder(session._m, session._d, session._bid, logger.path.with_suffix(".mp4"),
                                      mode=record, title=title)
            session.recorder = recorder
            commands.start_listeners.append(recorder.command_started)
            commands.listeners.append(recorder.command_finished)
        try:
            extra = execute(spec, commands) or {}
            evaluation = evaluate(spec, commands, monitor)
            evaluation["metrics"].update(extra)
        except Exception as e:
            logger.event("error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            evaluation = evaluate(spec, commands, monitor)
            evaluation["success"] = False
            evaluation["reason"] = "harness_error"
            evaluation["error"] = f"{type(e).__name__}: {e}"
        finally:
            monitor.detach()
            replans = detect_replans(commands.history, monitor.events)
            for rp in replans:
                logger.event("replan", **rp)
            if evaluation is not None:
                evaluation["metrics"]["min_clearance"] = session.trial_clearance.to_dict()
                evaluation["metrics"]["replans"] = len(replans)
    finally:
        if recorder is not None:
            session.recorder = None
            logger.event("video", **recorder.close())
        logger.end(session, evaluation or {"success": False, "reason": "harness_error"})
        session.close()
    return evaluation, logger.path

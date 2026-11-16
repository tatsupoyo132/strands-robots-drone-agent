"""Mission definitions and outcome evaluation.

Evaluation uses only the recorded command history and the final simulator
state, never the agent's own claims.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from drone_agent.commands import DroneCommands
from drone_agent.flight import FlightConfig

FAULTS = ("collision", "control_error", "out_of_bounds")


@dataclass(frozen=True)
class GoalMission:
    """Take off vertically, fly to a single target, land below it."""

    name: str = "goal_point"
    start_xy: tuple[float, float] = (0.0, 0.0)
    takeoff_alt: float = 1.0
    target: tuple[float, float, float] = (2.0, 1.0, 1.5)
    reach_tol: float = FlightConfig.pos_tol  # m, same as the controller's arrival tolerance
    land_xy_tol: float = 0.15  # m
    max_sim_s: float = 60.0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def takeoff_point(self) -> np.ndarray:
        return np.array([*self.start_xy, self.takeoff_alt])

    def instruction(self) -> str:
        x, y, z = self.target
        return (
            f"ミッション: 地上にいるドローンを、その場で真上に高度 {self.takeoff_alt} m まで離陸させ、"
            f"目標地点 (x={x}, y={y}, z={z}) へ移動し、到達を確認したらその場で着陸させてください。"
        )

    def rule_plan(self, commands: DroneCommands) -> None:
        """Fixed-rule baseline: the same tools in a fixed order, stopping on failure."""
        commands.get_drone_state()
        steps = (
            lambda: commands.move_to(*self.takeoff_point),
            lambda: commands.move_to(*self.target),
            commands.land,
        )
        for step in steps:
            if step().get("status") != "success":
                return

    def evaluate(self, commands: DroneCommands) -> dict:
        h = commands.history
        target = np.array(self.target)
        flights = [r for r in h if r["name"] in ("move_to", "land")]
        statuses = [r["output"].get("status") for r in flights]
        ok_moves = [r for r in flights if r["name"] == "move_to" and r["output"].get("status") == "success"]

        def near(r, point) -> bool:
            return np.linalg.norm(np.array(r["output"]["final_state"]["position_m"]) - point) < self.reach_tol

        took_off = bool(ok_moves) and near(ok_moves[0], self.takeoff_point)
        reached = any(near(r, target) for r in ok_moves)
        landed = bool(flights) and flights[-1]["name"] == "land" and statuses[-1] == "success"
        s = commands.session.state()
        land_xy_err = float(np.linalg.norm(s.pos[:2] - target[:2]))
        sim_time = sum(r["sim_elapsed_s"] for r in h)
        fault = next((st for st in statuses if st in FAULTS), None)

        checks = {
            "no fault": fault is None,
            f"took off vertically to {self.takeoff_alt} m first": took_off,
            "reached target": reached,
            "landed": landed,
            f"landed within {self.land_xy_tol} m of target xy": landed and land_xy_err < self.land_xy_tol,
            f"sim time <= {self.max_sim_s} s": sim_time <= self.max_sim_s,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if fault:
            reason = fault
        elif failed:
            reason = "incomplete: " + ", ".join(failed)
        else:
            reason = "mission complete"
        return {
            "success": not failed,
            "reason": reason,
            "checks": checks,
            "metrics": {
                "tool_calls": len(h),
                "flight_commands": len(flights),
                "collision_events": statuses.count("collision"),
                "rejected_commands": statuses.count("rejected"),
                "resets": sum(r["name"] == "reset_simulation" for r in h),
                "sim_time_s": round(sim_time, 3),
                "land_xy_error_m": round(land_xy_err, 4),
                "final_state": s.to_dict(),
            },
        }

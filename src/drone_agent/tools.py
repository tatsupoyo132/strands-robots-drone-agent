"""Strands Agent tools wrapping DroneCommands.

The agent only sees these high-level tools; it never steps physics or
writes actuator values. Limits in the tool descriptions are filled in from
the session's FlightConfig so they never drift from what is enforced.

What is told and what is not follows design.md §4.5: the coordinate frame,
the target ranges, the speed limits, each command's time limit, the
onboard avoidance and obstacle_stop, the statuses and that a fault ends the
mission are told; the abort bounds, the tilt and touchdown limits, the
tool-call budget, the mission time limit and the avoidance thresholds are not.
"""

from __future__ import annotations

from strands import tool

from drone_agent.commands import DroneCommands


def _result(payload: dict) -> dict:
    """Convert a command payload to a Strands ToolResult."""
    status = "success" if payload.get("status") == "success" else "error"
    return {"status": status, "content": [{"json": payload}]}


def make_tools(commands: DroneCommands) -> list:
    c = commands.session.cfg

    def get_drone_state() -> dict:
        """Get the drone's current state.

        Returns position [x, y, z] in metres (world frame, z up, ground at z=0),
        velocity in m/s, roll/pitch/yaw in degrees, whether the drone is on the
        ground, and the fault that ended the mission, if any.
        Also returns "map": the obstacles the drone's sensors have seen so far, as boxes
        ("min" and "max" corners [x, y, z] in metres). Places not seen yet may hold obstacles.
        """
        return _result(commands.get_drone_state())

    def move_to(x: float, y: float, z: float, yaw_deg: float | None = None, hold_s: float = 0.0) -> dict:
        return _result(commands.move_to(x, y, z, yaw_deg, hold_s))

    cc = c.controller
    move_to.__doc__ = f"""Fly the drone to a target position, optionally turn, and optionally stay there.

        Also used to take off: from the ground, move_to the same x, y with z > 0.
        Blocks until the drone has settled at the target (and held it for hold_s) or the command fails.
        The heading changes while moving; to only turn or only wait, give the current position.
        Speed limits: {cc.v_max_xy} m/s horizontal, {cc.v_max_up} m/s up, {cc.v_max_down} m/s down, {c.yaw_rate_deg_s} deg/s turning.
        Time limit for reaching the target: {c.timeout_factor} x (the time the move takes at those limits
        + {c.move_overhead_s} s) + {c.timeout_margin_s} s; hold_s is added on top.
        On the way the drone avoids nearby obstacles on its own. If it cannot get closer to the target
        while avoiding, it stops, hovers there and returns "obstacle_stop" with "stuck" (reason and
        remaining distance); this is not a fault, and the next command is accepted.
        Returns status "success" when settled within {c.pos_tol} m; otherwise, with a message:
        "obstacle_stop" (see above), "timeout" (the time limit passed; the drone hovers where it is),
        "rejected" (invalid input; the drone did not move), or a fault -- "collision", "control_error",
        "out_of_bounds" -- which ENDS the mission: every later call returns "mission_ended".
        Every result also includes "map", the obstacles seen so far (as in get_drone_state), updated by
        what the sensors saw during this move.

        Args:
            x: Target x in metres, within [-{c.target_xy_limit}, {c.target_xy_limit}].
            y: Target y in metres, within [-{c.target_xy_limit}, {c.target_xy_limit}].
            z: Target altitude in metres, within [{c.target_z_min}, {c.target_z_max}].
            yaw_deg: Heading to turn to, in degrees (0 = facing +x, counter-clockwise positive).
                Omit to keep the current heading.
            hold_s: Seconds to stay at the target after arriving, within [0, {c.max_hold_s}]. Default 0.
        """

    def land() -> dict:
        return _result(commands.land())

    land.__doc__ = f"""Land vertically at the current x, y and switch the motors off.

        Descends at {c.land_speed} m/s; nearby obstacles are NOT avoided while landing, so land where
        the ground below is clear. Time limit {c.land_timeout_s:g} s.
        Returns status "success" once the drone is resting on the ground, or "timeout" / a fault
        (which ends the mission), with the map as in get_drone_state.
        """

    return [tool(f) for f in (get_drone_state, move_to, land)]

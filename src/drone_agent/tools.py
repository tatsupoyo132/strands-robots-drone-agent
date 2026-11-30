"""Strands Agent tools wrapping DroneCommands.

The agent only sees these high-level tools; it never steps physics or
writes actuator values. Limits in the tool descriptions are filled in from
the session's FlightConfig so they never drift from what is enforced.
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
    x, y = commands.start_xy

    def get_drone_state() -> dict:
        """Get the drone's current state.

        Returns position [x, y, z] in metres (world frame, z up, ground at z=0),
        velocity in m/s, roll/pitch/yaw in degrees, whether the drone is on the
        ground, and any fault that requires reset_simulation before flying.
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
        Returns status "success" when settled within {c.pos_tol} m; otherwise "obstacle_stop", "timeout",
        "collision", "control_error", "out_of_bounds" or "rejected" with a message.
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
        """Land vertically at the current x, y and switch the motors off.

        Returns status "success" once the drone is resting on the ground, and the map as in get_drone_state.
        """
        return _result(commands.land())

    def reset_simulation() -> dict:
        return _result(commands.reset_simulation())

    reset_simulation.__doc__ = f"""Reset the simulation: drone at rest on the ground at x={x}, y={y}, faults cleared.

        Use only to recover after a collision, control_error or out_of_bounds result.
        """

    return [tool(f) for f in (get_drone_state, move_to, land, reset_simulation)]

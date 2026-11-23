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
    if c.avoidance.enabled:
        avoid_doc = (
            "The drone automatically curves around obstacles on the way, keeping at least "
            f"{c.avoidance.safe_dist_m} m from them. If it cannot find a way around, it stops and "
            'hovers with status "obstacle_stop" (not a fault): choose an intermediate waypoint '
            "around the obstacle and try again."
        )
        statuses = '"obstacle_stop", "timeout", "collision", "control_error", "out_of_bounds"'
    else:
        avoid_doc = "The drone flies in a straight line and does not avoid obstacles."
        statuses = '"timeout", "collision", "control_error", "out_of_bounds"'

    def get_drone_state() -> dict:
        """Get the drone's current state.

        Returns position [x, y, z] in metres (world frame, z up, ground at z=0),
        velocity in m/s, roll/pitch/yaw in degrees, whether the drone is on the
        ground, and any fault that requires reset_simulation before flying.
        """
        return _result(commands.get_drone_state())

    def move_to(x: float, y: float, z: float, yaw_deg: float = 0.0) -> dict:
        return _result(commands.move_to(x, y, z, yaw_deg))

    move_to.__doc__ = f"""Fly the drone to a target position and hover there.

        Also used to take off: from the ground, move_to the same x, y with z > 0.
        Blocks until the drone has settled at the target or the command fails.
        One move may cover at most {c.max_move_m} m.
        {avoid_doc}
        Returns status "success" when settled within {c.pos_tol} m; otherwise {statuses}
        or "rejected" with a message.

        Args:
            x: Target x in metres, within [-{c.target_xy_limit}, {c.target_xy_limit}].
            y: Target y in metres, within [-{c.target_xy_limit}, {c.target_xy_limit}].
            z: Target altitude in metres, within [{c.target_z_min}, {c.target_z_max}].
            yaw_deg: Target heading in degrees (0 = facing +x).
        """

    def land() -> dict:
        """Land vertically at the current x, y and switch the motors off.

        Returns status "success" once the drone is resting on the ground.
        """
        return _result(commands.land())

    def reset_simulation() -> dict:
        return _result(commands.reset_simulation())

    reset_simulation.__doc__ = f"""Reset the simulation: drone at rest on the ground at x={x}, y={y}, faults cleared.

        Use only to recover after a collision, control_error or out_of_bounds result.
        """

    return [tool(f) for f in (get_drone_state, move_to, land, reset_simulation)]

"""Flight Controller packaged as a Strands Robots Policy.

``FlightSession`` drives this policy with ``robot.run_policy`` so every rotor
command goes through the Strands Robots PolicyRunner:

    PolicyRunner: get_observation -> policy.get_actions -> send_action(substeps)

The policy is not an ML model: it is the deterministic cascade controller.
The setpoint comes from FlightSession (``track`` / ``cut_motors``), not from
the natural-language instruction, so ``reads_instruction`` is False.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
from strands_robots.policies import Policy

from drone_agent.controller import ControlOutput, FlightController, Setpoint
from drone_agent.sim import ACTION_KEYS
from drone_agent.state import DroneState, wrap_angle

_ZERO_THRUST = dict.fromkeys(ACTION_KEYS, 0.0)


class FlightControllerPolicy(Policy):
    reads_instruction = False
    instruction_free_actions = "rotor thrusts that track the position/yaw setpoint set by FlightSession"

    def __init__(
        self,
        controller: FlightController,
        dt: float,
        yaw_rate: float,
        ground_contact: Callable[[], bool],
        clock: Callable[[], float],
    ):
        """
        Args:
            controller: cascade controller producing rotor thrusts.
            dt: control period [s].
            yaw_rate: yaw reference slew rate [rad/s].
            ground_contact: returns True while the drone touches the ground
                (contacts are not part of the Strands observation).
            clock: returns the current simulation time [s].
        """
        self.controller = controller
        self._max_dyaw = yaw_rate * dt
        self._ground_contact = ground_contact
        self._clock = clock
        self._sp: Setpoint | None = None
        self._yaw_ref = 0.0
        self._state_keys: list[str] | None = None
        self.steps = 0  # get_actions calls since construction
        self.last_output: ControlOutput | None = None
        # PolicyRunner wraps exceptions raised in get_actions into a generic
        # error result; keep the original so FlightSession can re-raise it.
        self.error: BaseException | None = None

    # ------------------------------------------------------- session-facing

    def track(self, sp: Setpoint, current_yaw: float) -> None:
        """Track ``sp``; the yaw reference slews from ``current_yaw``."""
        self._sp = sp
        self._yaw_ref = current_yaw

    def cut_motors(self) -> None:
        """Command zero thrust until the next ``track``."""
        self._sp = None

    def take_error(self) -> BaseException | None:
        e, self.error = self.error, None
        return e

    # ------------------------------------------------------ Policy interface

    @property
    def provider_name(self) -> str:
        return "flight_controller"

    @property
    def requires_images(self) -> bool:
        return False

    def set_robot_state_keys(self, robot_state_keys: list[str]) -> None:
        # SimEngine.run_policy swallows exceptions raised here, so the keys
        # are only recorded and validated on the first get_actions call.
        self._state_keys = list(robot_state_keys)

    def get_actions(self, observation_dict: dict[str, Any], instruction: str, **kwargs: Any) -> list[dict]:  # type: ignore[override]
        # Synchronous on purpose: PolicyRunner accepts a plain return value,
        # and an async def would cost an event loop per control step.
        self.steps += 1
        self.last_output = None
        if self.error is not None:
            return [_ZERO_THRUST]
        try:
            if self._state_keys is not None and set(self._state_keys) != set(ACTION_KEYS):
                raise ValueError(f"expected actuator keys {ACTION_KEYS}, got {self._state_keys}")
            if self._sp is None:
                return [_ZERO_THRUST]
            s = DroneState.from_observation(observation_dict, self._clock())
            self._yaw_ref += float(
                np.clip(wrap_angle(self._sp.yaw - self._yaw_ref), -self._max_dyaw, self._max_dyaw)
            )
            out = self.controller.update(s, replace(self._sp, yaw=self._yaw_ref), on_ground=self._ground_contact())
        except BaseException as e:
            self.error = e
            return [_ZERO_THRUST]
        self.last_output = out
        return [dict(zip(ACTION_KEYS, map(float, out.mix.thrusts)))]

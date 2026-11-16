"""Control allocation: body wrench command -> per-rotor thrusts.

Saturation priority (highest first):
    1. roll/pitch torque (attitude stability)
    2. collective thrust (altitude), shifted only as needed to fit 1.
    3. yaw torque, scaled down to whatever headroom remains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MixerOutput:
    thrusts: np.ndarray  # [f1..f4] in N, within [f_min, f_max]
    wrench: np.ndarray  # achieved [T, tau_x, tau_y, tau_z]
    saturated: bool  # True if the command could not be met exactly


class Mixer:
    def __init__(self, A: np.ndarray, f_min: float, f_max: float):
        """
        Args:
            A: 4x4 map [f1..f4] -> [T, tau_x, tau_y, tau_z] (see sim.wrench_matrix).
            f_min, f_max: per-rotor thrust limits (actuator ctrlrange).
        """
        if np.linalg.matrix_rank(A) < 4:
            raise ValueError("wrench matrix is singular; was fix_yaw_gear() applied?")
        self.A = A
        self.A_inv = np.linalg.inv(A)
        self.f_min = f_min
        self.f_max = f_max
        # Unit-thrust direction: thrust rows of A sum each column to 1 and the
        # torque rows sum to 0, so a collective change is a uniform shift.
        self._u_T = self.A_inv[:, 0]

    def mix(self, T: float, tau: np.ndarray) -> MixerOutput:
        tx, ty, tz = tau
        lo, hi = self.f_min, self.f_max
        f_rp = self.A_inv @ np.array([0.0, tx, ty, 0.0])
        f_yaw = self.A_inv @ np.array([0.0, 0.0, 0.0, tz])

        # 1. roll/pitch must fit within the available span.
        span = f_rp.max() - f_rp.min()
        if span > hi - lo:
            f_rp *= (hi - lo) / span

        # 2. collective thrust: shift uniformly into range.
        f = self._u_T * T + f_rp
        if f.min() < lo:
            f += lo - f.min()
        elif f.max() > hi:
            f -= f.max() - hi

        # 3. yaw: largest scale s in [0, 1] keeping all rotors in range.
        s = 1.0
        for fi, yi in zip(f, f_yaw):
            if yi > 0:
                s = min(s, (hi - fi) / yi)
            elif yi < 0:
                s = min(s, (lo - fi) / yi)
        f = np.clip(f + max(s, 0.0) * f_yaw, lo, hi)

        wrench = self.A @ f
        target = np.array([T, tx, ty, tz])
        return MixerOutput(f, wrench, not np.allclose(wrench, target, atol=1e-6))

"""Small geometry helpers shared across modules.

Conventions (world frame, as everywhere in this package):
    bearing / yaw : 0 = +x, counter-clockwise positive
    elevation     : positive upwards
"""

from __future__ import annotations

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap an angle [rad] to (-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def unit_vector(bearing_deg, elevation_deg) -> np.ndarray:
    """Unit direction vector(s) (x, y, z) from bearing and elevation [deg].

    Accepts scalars or arrays of the same shape; the result has one more
    trailing axis of size 3. Used by the obstacle sensor (sensors.py) and the
    obstacle avoidance (avoidance.py).
    """
    a, e = np.radians(bearing_deg), np.radians(elevation_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)

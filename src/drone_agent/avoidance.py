"""Reactive obstacle avoidance that bends the flight path smoothly.

It sits between the position loop and the velocity loop of the flight
controller and rewrites the velocity setpoint every control step:

    v_nom  = position P loop toward the target (straight line)
    v_guid = v_nom deflected around nearby obstacles   (smooth steering)
    v_lp   = v_nom + low-pass filtered (v_guid - v_nom)  (no sudden turns)
    v_cmd  = v_lp projected onto the safe set            (hard safety layer)

Steering (potential field with circulation)
    Obstacles inside ``influence_m`` get a weight w = ((R - d) / (R - d_safe))^p
    that rises from 0 at the edge of the influence zone to 1 at the safety
    distance (p = ``weight_exp``; 1 starts turning early and gently). The heading is bent toward the tangent of the weighted
    obstacle normal, so the drone curves around an obstacle instead of
    stopping in front of it (the tangential term removes the classic
    potential-field dead end when the goal is straight behind the obstacle).
    The side to pass on is chosen once per encounter (toward the goal, or the
    freer side on a tie) and held, so the path does not flip-flop.

Safety (control-barrier-function style constraint)
    For each obstacle direction u at distance d the approach speed is limited
    to  v . u <= gamma * (d - d_safe).  The speed toward an obstacle goes to 0
    at the safety distance and turns into a push-away inside it, while motion
    along the obstacle is untouched (the drone slides along walls).

Progress monitor
    If the drone makes no progress toward the target for ``stuck_s`` while an
    obstacle is close, the layer reports ``stuck`` and the flight session
    ends the command with ``obstacle_stop`` (e.g. the target is behind a
    wall with no way around within reach, or the target itself is too close
    to an obstacle). Global re-planning is left to the agent / rule layer.

Distances come only from the ray-cast sensor (never from ground truth).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drone_agent.sensor import ObstacleScan


@dataclass(frozen=True)
class AvoidanceConfig:
    enabled: bool = True
    # Never command flight closer than this (CoM to obstacle surface) [m].
    # 0.75 m = design §3.1 narrow-space safety distance (X10 39 cm tip clearance + 0.35 m arm).
    safe_dist_m: float = 0.75
    # Obstacles closer than this start bending the path [m].
    influence_m: float = 2.5
    # Barrier rate [1/s]: allowed approach speed = gamma * (d - safe_dist).
    gamma: float = 1.2
    # Shape of the steering weight vs distance (1 = linear ramp).
    weight_exp: float = 1.0
    # Steering gains (dimensionless, relative to the goal direction).
    k_tangent: float = 2.0
    k_repulse: float = 0.6
    # Up to this fraction of speed is shed when heading straight at an obstacle.
    slow_down: float = 0.5
    # Low-pass time constant on the steered velocity [s].
    smooth_tau_s: float = 0.3
    # Keep the chosen passing side until no obstacle is in range for this long [s].
    side_hold_s: float = 1.0
    # Sensor update rate [Hz] (design §3.1: 50 Hz). Between scans the cached
    # distances are corrected for the drone's own motion.
    scan_hz: float = 50.0
    # Progress monitor: no gain of stuck_progress_m toward the target for stuck_s -> stuck.
    stuck_s: float = 4.0
    stuck_progress_m: float = 0.1


def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def constraints_from_scan(scan: ObstacleScan, max_dist: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce a scan to one constraint per sector / hemisphere.

    Returns (distances [k], unit directions toward the obstacle [k, 3], geom ids [k])
    for the closest hit in each horizontal sector and above / below, keeping only
    those within ``max_dist``.
    """
    hit = scan.hit & (scan.dist < max_dist)
    if not hit.any():
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=int)
    idx = np.flatnonzero(hit)
    dirs = scan.dirs[idx]
    n_sec = round(360.0 / scan.sector_deg)
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) % 360.0
    key = np.minimum((az // scan.sector_deg).astype(int), n_sec - 1)
    reg = scan.region[idx]
    key = np.where(reg == 0, key, n_sec + (reg > 0))  # n_sec = below, n_sec + 1 = above
    order = np.lexsort((scan.dist[idx], key))
    first = np.ones(len(order), dtype=bool)
    first[1:] = key[order][1:] != key[order][:-1]
    sel = idx[order[first]]
    return scan.dist[sel].copy(), scan.dirs[sel].copy(), scan.geom[sel].copy()


class ObstacleAvoidance:
    """Stateful velocity-setpoint filter; one instance per flight session."""

    def __init__(self, config: AvoidanceConfig, dt: float, fence: tuple[float, float, float] | None = None):
        """
        Args:
            fence: virtual walls (|x|, |y| <= xy, z_min <= z <= z_max) that the
                safety layer never lets the drone cross, so sliding along an
                obstacle cannot carry it out of the flight envelope.
        """
        self.cfg = config
        self.dt = dt
        self.fence = fence
        self._alpha = 1.0 - np.exp(-dt / config.smooth_tau_s) if config.smooth_tau_s > 0 else 1.0
        self.scan_every = max(1, round(1.0 / (config.scan_hz * dt)))
        self.reset()

    # ----------------------------------------------------------- lifecycle

    def reset(self, goal: np.ndarray | None = None) -> None:
        """Start a new command toward ``goal`` (None: avoidance idle)."""
        self.goal = None if goal is None else np.asarray(goal, dtype=float)
        self._v_lp: np.ndarray | None = None
        self._side = 0
        self._clear_t = 0.0
        self._d = np.zeros(0)
        self._u = np.zeros((0, 3))
        self._g = np.zeros(0, dtype=int)
        self._scan_pos = np.zeros(3)
        self._steps = 0
        self._best = np.inf
        self._since_progress = 0.0
        self._near_t = 0.0
        # Diagnostics for the current command.
        self.stuck = False
        self.weight = 0.0
        self.min_dist = np.inf  # closest obstacle seen by the sensor [m]
        self.closest: tuple[float, np.ndarray, int] | None = None  # (dist, dir, geom) at min_dist
        self.last_scan: ObstacleScan | None = None

    # -------------------------------------------------------------- update

    def needs_scan(self) -> bool:
        return self._steps % self.scan_every == 0

    def set_scan(self, scan: ObstacleScan) -> None:
        self.last_scan = scan
        self._d, self._u, self._g = constraints_from_scan(scan, self.cfg.influence_m + 1.0)
        self._scan_pos = scan.origin.copy()
        if len(self._d):
            i = int(np.argmin(self._d))
            if self._d[i] < self.min_dist:
                self.min_dist = float(self._d[i])
                self.closest = (float(self._d[i]), self._u[i].copy(), int(self._g[i]))

    def filter(self, pos: np.ndarray, v_nom: np.ndarray) -> np.ndarray:
        """Return the velocity setpoint to fly instead of ``v_nom``."""
        c = self.cfg
        self._steps += 1
        # Cached distances corrected for motion since the scan (static obstacles).
        d = self._d - self._u @ (pos - self._scan_pos) if len(self._d) else self._d
        u = self._u

        # Only the steering correction is low-passed, so in free space the
        # command equals v_nom and the controller behaves exactly as without avoidance.
        dv = self._steer(v_nom, d, u) - v_nom
        if self._v_lp is None:
            self._v_lp = dv.copy()
        else:
            self._v_lp += self._alpha * (dv - self._v_lp)
        v = v_nom + self._v_lp

        # Hard layer: approach speed toward each obstacle <= gamma * (d - safe),
        # toward each fence wall <= gamma * distance.
        near = d < c.influence_m
        dn, un = d[near] - c.safe_dist_m, u[near]
        if self.fence is not None:
            xy, z0, z1 = self.fence
            fd = np.array([xy - pos[0], xy + pos[0], xy - pos[1], xy + pos[1], z1 - pos[2], pos[2] - z0])
            fu = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
            close = fd < c.influence_m
            dn, un = np.concatenate([dn, fd[close]]), np.vstack([un, fu[close]])
        if len(dn):
            order = np.argsort(dn)
            for _ in range(3):  # a few sweeps of sequential projection
                done = True
                for k in order:
                    allowed = c.gamma * dn[k]
                    excess = float(v @ un[k]) - allowed
                    if excess > 1e-9:
                        v -= excess * un[k]
                        done = False
                if done:
                    break
        self._monitor(pos, near.any())
        return v

    # ------------------------------------------------------------ internals

    def _steer(self, v_nom: np.ndarray, d: np.ndarray, u: np.ndarray) -> np.ndarray:
        c = self.cfg
        v = v_nom.astype(float).copy()
        w = np.clip((c.influence_m - d) / (c.influence_m - c.safe_dist_m), 0.0, 1.0) ** c.weight_exp if len(d) else d
        n_h = -u[:, :2] if len(d) else np.zeros((0, 2))
        h = np.linalg.norm(n_h, axis=1) if len(d) else d
        use = (w > 0) & (h > 0.2)  # horizontal steering only from mostly-horizontal obstacles
        W = float(w[use].max()) if use.any() else 0.0
        self.weight = W
        if W == 0.0:
            self._clear_t += self.dt
            if self._clear_t >= c.side_hold_s:
                self._side = 0
            return v
        self._clear_t = 0.0

        speed = _norm(v[:2])
        if speed < 1e-6:
            return v
        g = v[:2] / speed
        N = (w[use, None] * n_h[use] / h[use, None]).sum(axis=0)
        if _norm(N) < 1e-9:
            return v
        n = N / _norm(N)  # weighted direction pointing away from the obstacles
        t_left = np.array([-n[1], n[0]])
        if self._side == 0:
            self._side = self._choose_side(g, t_left)
        t = self._side * t_left
        approach = float(-(g @ n))  # 1 = heading straight at the obstacle
        f = W * float(np.clip(0.5 + 0.5 * approach, 0.0, 1.0))
        heading = g + f * (c.k_tangent * t + c.k_repulse * n)
        if _norm(heading) < 1e-9:
            heading = t
        heading /= _norm(heading)
        speed *= 1.0 - c.slow_down * W * max(approach, 0.0)
        v[:2] = speed * heading
        return v

    def _choose_side(self, g: np.ndarray, t_left: np.ndarray) -> int:
        """+1 = pass with the obstacle on the right (turn left), -1 = turn right."""
        lean = float(g @ t_left)
        if abs(lean) > 0.15:
            return 1 if lean > 0 else -1
        if self.last_scan is not None:
            sec = self.last_scan.sectors()
            w = self.last_scan.sector_deg

            def free(direction: np.ndarray) -> float:
                az = np.degrees(np.arctan2(direction[1], direction[0])) % 360.0
                ks = [int(((az + off) % 360.0) // w) % len(sec) for off in (-30, -20, -10, 0, 10, 20, 30)]
                vals = np.minimum(sec[ks], 20.0)
                return float(vals.mean())

            left, right = free(t_left), free(-t_left)
            if abs(left - right) > 0.05:
                return 1 if left > right else -1
        return 1

    def _monitor(self, pos: np.ndarray, obstacle_near: bool) -> None:
        c = self.cfg
        if self.goal is None:
            return
        dist = _norm(self.goal - pos)
        self._near_t = c.stuck_s if obstacle_near else max(self._near_t - self.dt, 0.0)
        if dist < self._best - c.stuck_progress_m:
            self._best = dist
            self._since_progress = 0.0
        else:
            self._since_progress += self.dt
        # Only an obstacle-related stall counts; a slow approach in free space is the timeout's job.
        if self._since_progress >= c.stuck_s and self._near_t > 0.0 and dist > 0.3:
            self.stuck = True

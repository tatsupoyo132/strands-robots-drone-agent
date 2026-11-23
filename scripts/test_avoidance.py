"""Obstacle avoidance test: one straight move_to command through obstacles.

Each scenario places static obstacles between the takeoff point and the
target, takes off, and issues a single fly_to straight at the target. The
avoidance layer must bend the path around the obstacles without stopping.

    pillar : one cylinder right on the straight line
    wall   : a 2 m wide wall across the straight line
    slalom : two pillars offset to either side of the line
    blocked: target behind a wall that spans the whole flight area
             (expected result: obstacle_stop, no collision)

Checks per scenario: expected status, no fault, true clearance (ground-truth
geometry) never below the safety distance minus a small margin. A top-view
SVG of the path is written next to the logs.

Usage: python scripts/test_avoidance.py [--scenario NAME ...] [--no-avoidance] [--viewer]
Exit code 0 only if all scenarios pass.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from drone_agent.avoidance import AvoidanceConfig
from drone_agent.flight import FlightConfig, FlightSession, FlightStatus
from drone_agent.sim import Obstacle

LOG_DIR = Path("logs")
CLEARANCE_MARGIN_M = 0.05  # allowed dip below the safety distance (tracking error)


@dataclass(frozen=True)
class Scenario:
    name: str
    obstacles: tuple[Obstacle, ...]
    target: tuple[float, float, float]
    expect: FlightStatus = FlightStatus.SUCCESS
    start_xy: tuple[float, float] = (-3.0, 0.0)
    takeoff_z: float = 1.0


SCENARIOS = {
    s.name: s
    for s in (
        Scenario("pillar", (Obstacle("pillar", "cylinder", (0.0, 0.0, 1.5), (0.6, 0.0, 3.0)),), (3.0, 0.0, 1.0)),
        Scenario("wall", (Obstacle("wall", "box", (0.0, 0.0, 1.5), (0.2, 2.0, 3.0)),), (3.0, 0.2, 1.0)),
        Scenario(
            "slalom",
            (
                Obstacle("pillar_a", "cylinder", (-1.0, 0.4, 1.5), (0.6, 0.0, 3.0)),
                Obstacle("pillar_b", "cylinder", (1.2, -0.4, 1.5), (0.6, 0.0, 3.0)),
            ),
            (3.0, 0.0, 1.5),
        ),
        Scenario(
            "blocked",
            (Obstacle("long_wall", "box", (0.0, 0.0, 2.0), (0.2, 10.0, 4.0)),),
            (3.0, 0.0, 1.0),
            expect=FlightStatus.OBSTACLE_STOP,
        ),
    )
}


def clearance(p: np.ndarray, ob: Obstacle) -> float:
    """True distance from point ``p`` to the obstacle surface (ground-truth geometry)."""
    c = np.asarray(ob.position, dtype=float)
    if ob.shape == "cylinder":
        r, h = ob.size[0] / 2, ob.size[2] / 2
        dr = max(np.hypot(*(p[:2] - c[:2])) - r, 0.0)
        dz = max(abs(p[2] - c[2]) - h, 0.0)
        return float(np.hypot(dr, dz))
    if ob.shape == "box":
        q = np.maximum(np.abs(p - c) - np.asarray(ob.size) / 2, 0.0)
        return float(np.linalg.norm(q))
    raise ValueError(ob.shape)


def write_svg(path: Path, sc: Scenario, track: np.ndarray, safe: float) -> None:
    lim, px = 4.5, 60.0  # world half-width shown [m], pixels per metre

    def X(x: float) -> float:
        return (x + lim) * px

    def Y(y: float) -> float:
        return (lim - y) * px

    size = 2 * lim * px
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size:.0f}" height="{size:.0f}" viewBox="0 0 {size:.0f} {size:.0f}">',
        '<rect width="100%" height="100%" fill="#fafafa"/>',
    ]
    for g in np.arange(-4, 5):
        parts.append(f'<line x1="{X(g)}" y1="0" x2="{X(g)}" y2="{size}" stroke="#e3e3e3"/>')
        parts.append(f'<line x1="0" y1="{Y(g)}" x2="{size}" y2="{Y(g)}" stroke="#e3e3e3"/>')
    for ob in sc.obstacles:
        cx, cy = ob.position[0], ob.position[1]
        if ob.shape == "cylinder":
            r = ob.size[0] / 2
            parts.append(f'<circle cx="{X(cx)}" cy="{Y(cy)}" r="{(r + safe) * px}" fill="#f5c6c6" opacity="0.5"/>')
            parts.append(f'<circle cx="{X(cx)}" cy="{Y(cy)}" r="{r * px}" fill="#666"/>')
        else:
            w, h = ob.size[0], ob.size[1]
            parts.append(
                f'<rect x="{X(cx - w / 2 - safe)}" y="{Y(cy + h / 2 + safe)}" width="{(w + 2 * safe) * px}" '
                f'height="{(h + 2 * safe) * px}" rx="{safe * px}" fill="#f5c6c6" opacity="0.5"/>'
            )
            parts.append(f'<rect x="{X(cx - w / 2)}" y="{Y(cy + h / 2)}" width="{w * px}" height="{h * px}" fill="#666"/>')
    s0, t = track[0], sc.target
    parts.append(
        f'<line x1="{X(s0[0])}" y1="{Y(s0[1])}" x2="{X(t[0])}" y2="{Y(t[1])}" stroke="#999" stroke-dasharray="6 4"/>'
    )
    pts = " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in track)
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#1f6feb" stroke-width="3"/>')
    parts.append(f'<circle cx="{X(t[0])}" cy="{Y(t[1])}" r="6" fill="#2da44e"/>')
    parts.append(f'<circle cx="{X(s0[0])}" cy="{Y(s0[1])}" r="6" fill="#1f6feb"/>')
    parts.append(f'<text x="10" y="22" font-family="sans-serif" font-size="16">{sc.name} (top view, 1 grid = 1 m)</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def run(sc: Scenario, cfg: FlightConfig, viewer: bool) -> bool:
    track: list[np.ndarray] = []
    session = FlightSession(
        cfg, on_step=lambda s, _sp, _out: track.append(s.pos.copy()), viewer=viewer, obstacles=sc.obstacles
    )
    try:
        session.reset(sc.start_xy)
        up = session.fly_to((*sc.start_xy, sc.takeoff_z))
        if not up.ok:
            print(f"[{sc.name}] FAIL takeoff: {up.status.value} {up.message}")
            return False
        n0 = len(track)
        r = session.fly_to(sc.target)
    finally:
        if viewer and sys.stdin.isatty():
            input("Press Enter to close the viewer...")
        session.close()

    path = np.array(track[n0:])
    safe = cfg.avoidance.safe_dist_m
    min_clear = min(clearance(p, ob) for p in path for ob in sc.obstacles)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    straight = float(np.linalg.norm(np.asarray(sc.target) - path[0]))
    max_dev = _max_deviation(path, path[0], np.asarray(sc.target))
    LOG_DIR.mkdir(exist_ok=True)
    svg = LOG_DIR / f"avoidance_{sc.name}{'' if cfg.avoidance.enabled else '_off'}.svg"
    write_svg(svg, sc, path, safe)

    ok = r.status is sc.expect and min_clear >= safe - CLEARANCE_MARGIN_M
    if not cfg.avoidance.enabled:
        ok = r.status is sc.expect  # baseline run: only report
    print(
        f"[{sc.name}] {'PASS' if ok else 'FAIL'}  status={r.status.value} (expected {sc.expect.value})  "
        f"msg={r.message!r}\n"
        f"    sim={r.sim_elapsed_s:.2f}s  path={length:.2f}m (straight {straight:.2f}m)  "
        f"max_lateral_dev={max_dev:.2f}m  min_true_clearance={min_clear:.3f}m (safe {safe}m)  "
        f"max_tilt={r.max_tilt_deg:.1f}deg  saturated={r.saturated_steps}\n"
        f"    final={np.round(r.final_state.pos, 3).tolist()}  obstacle={r.obstacle}\n"
        f"    svg: {svg.resolve()}"
    )
    return ok


def _max_deviation(path: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = np.clip((path - a) @ ab / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(path - (a + t[:, None] * ab), axis=1).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", nargs="*", choices=sorted(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--no-avoidance", action="store_true", help="baseline: fly straight (expect collisions)")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer and run in real time")
    args = ap.parse_args()

    cfg = FlightConfig()
    if args.no_avoidance:
        cfg = replace(cfg, avoidance=AvoidanceConfig(enabled=False))
    passed = 0
    for name in args.scenario:
        sc = SCENARIOS[name]
        if args.no_avoidance:
            sc = replace(sc, expect=FlightStatus.COLLISION)
        passed += run(sc, cfg, args.viewer)
    print(f"\nRESULT: {passed}/{len(args.scenario)} passed")
    return 0 if passed == len(args.scenario) else 1


if __name__ == "__main__":
    sys.exit(main())

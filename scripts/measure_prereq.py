"""Pre-mission measurements (design.md §3.7, issue #8).

Flies fixed command sequences that the M3 / M4 missions will rely on but
that the MVP never tried, and reports per command: status, simulated time,
maximum tilt, mixer saturation, true arrival error and how far the drone got
from the origin. No Bedrock calls; no obstacles (empty scene).

Checks implemented so far (more are added with later stages):
    2-1  long moves (6, 7, 8 m) at 2 m altitude
    2-2  the four corners (+-11, +-11) of the flight area
    2-3  one long diagonal move across the area (28 m, no per-move limit)
    3-1  ten waypoints in a row, alternating 2.0 / 3.0 m altitude
    3-2  high altitude: 2.5-3.0 m and 6.5-8.0 m, climbing, cruising, descending
    4    turning in place and while moving, holding (move_to yaw / hold_s)

Usage: python scripts/measure_prereq.py [--checks 2-1,2-2,2-3,3-1,3-2,4] [--viewer]
Exit code 0 if every selected check passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from drone_agent.flight import FlightConfig, FlightResult, FlightSession, FlightStatus
from drone_agent.logger import RunLogger

Point = tuple[float, float, float]
# A waypoint: (x, y, z) or (x, y, z, yaw_deg, hold_s); yaw_deg None keeps the heading.
Waypoint = tuple


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    start_xy: tuple[float, float]
    waypoints: tuple[Waypoint, ...]  # flown with fly_to in order, then land()


def _corners() -> tuple[Point, ...]:
    """Around the area through the four corners, legs split to <= 8 m moves."""
    z = 2.0
    corners = [(11.0, 11.0), (11.0, -11.0), (-11.0, -11.0), (-11.0, 11.0), (11.0, 11.0)]
    pts: list[Point] = [(0.0, 0.0, z), (5.5, 5.5, z)]
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        if not pts or pts[-1][:2] != (x0, y0):
            pts.append((x0, y0, z))
        for k in (1, 2):  # 22 m legs in three 7.33 m moves
            pts.append((x0 + (x1 - x0) * k / 3, y0 + (y1 - y0) * k / 3, z))
    pts.append((11.0, 11.0, z))
    return tuple(pts)


CHECKS = (
    Check(
        "2-1",
        "long moves 6 / 7 / 8 m at 2 m",
        (-4.0, -4.0),
        ((-4.0, -4.0, 2.0), (2.0, -4.0, 2.0), (2.0, 3.0, 2.0), (-6.0, 3.0, 2.0)),
    ),
    Check("2-2", "corners of the flight area (+-11, +-11)", (0.0, 0.0), _corners()),
    Check("2-3", "one 28 m diagonal move across the area", (-10.0, -10.0), ((-10.0, -10.0, 2.0), (10.0, 10.0, 2.0))),
    Check(
        "3-1",
        "ten waypoints, alternating 2.0 / 3.0 m",
        (0.0, 0.0),
        tuple(
            (4.0 * np.cos(np.radians(a)), 4.0 * np.sin(np.radians(a)), 2.0 if i % 2 == 0 else 3.0)
            for i, a in enumerate(range(0, 360, 36))
        ),
    ),
    Check(
        "3-2",
        "high altitude 2.5-3.0 m and 6.5-8.0 m",
        (0.0, 0.0),
        ((0.0, 0.0, 2.5), (3.0, 0.0, 3.0), (3.0, 0.0, 8.0), (3.0, 4.0, 7.0), (-3.0, 4.0, 6.5), (-3.0, 4.0, 2.5)),
    ),
    Check(
        "4",
        "turning in place and while moving, holding",
        (0.0, 0.0),
        (
            (0.0, 0.0, 2.0),
            (0.0, 0.0, 2.0, 90.0, 3.0),  # turn 90 deg in place, hold 3 s
            (0.0, 0.0, 2.0, -90.0, 0.0),  # turn 180 deg in place
            (6.0, 0.0, 2.0, 0.0, 0.0),  # move 6 m while turning 90 deg
            (6.0, 0.0, 2.0, 180.0, 5.0),  # turn 180 deg in place, hold 5 s
            (0.0, 0.0, 3.0, None, 0.0),  # move keeping the heading (180 deg)
        ),
    ),
)


def run_check(session: FlightSession, check: Check) -> tuple[bool, list[dict], str]:
    """Fly one check, log it, and return (passed, per-command rows, log path)."""
    cfg = session.cfg
    session.reset(check.start_xy)
    logger = RunLogger("prereq")
    logger.start(session, {"check": check.key, "title": check.title, "waypoints": check.waypoints})

    # Track how far out the drone gets (overshoot near the area edge).
    sampled_on_step = session.on_step
    reach = {"max_abs_xy": 0.0}

    def on_step(s, sp, out) -> None:
        reach["max_abs_xy"] = max(reach["max_abs_xy"], float(np.max(np.abs(s.pos[:2]))))
        sampled_on_step(s, sp, out)

    session.on_step = on_step

    rows: list[dict] = []
    def fly(w: Waypoint) -> FlightResult:
        yaw_deg, hold = (w[3], w[4]) if len(w) == 5 else (None, 0.0)
        return session.fly_to(w[:3], yaw=None if yaw_deg is None else np.radians(yaw_deg), hold_s=hold)

    commands: list[tuple[str, Waypoint | None, Callable[[], FlightResult]]] = [
        ("fly_to", w, (lambda w=w: fly(w))) for w in check.waypoints
    ]
    commands.append(("land", None, session.land))
    passed = True
    for name, target, run in commands:
        reach["max_abs_xy"] = 0.0
        t0 = time.perf_counter()
        r = run()
        wall = time.perf_counter() - t0
        pos = r.final_state.pos
        err = float(np.linalg.norm(pos - np.asarray(target[:3]))) if target is not None else None
        yaw_deg = target[3] if target is not None and len(target) == 5 else None
        yaw_err = None
        if yaw_deg is not None:
            yaw_err = round(float((np.degrees(r.final_state.rpy[2]) - yaw_deg + 180) % 360 - 180), 2)
        row = {
            "command": name,
            "target": None if target is None else tuple(target[:3]),
            "yaw_deg": yaw_deg,
            "hold_s": target[4] if target is not None and len(target) == 5 else 0.0,
            "final_yaw_deg": round(float(np.degrees(r.final_state.rpy[2])), 2),
            "yaw_error_deg": yaw_err,
            "status": r.status.value,
            "sim_s": round(r.sim_elapsed_s, 3),
            "wall_s": round(wall, 2),
            "max_tilt_deg": round(r.max_tilt_deg, 2),
            "saturated_steps": r.saturated_steps,
            "final_pos": [round(float(v), 3) for v in pos],
            "arrival_error_m": None if err is None else round(err, 4),
            "max_abs_xy_m": round(reach["max_abs_xy"], 3),
        }
        rows.append(row)
        logger.event("command", **row)
        if r.status is not FlightStatus.SUCCESS:
            passed = False
            break

    max_reach = max(r["max_abs_xy_m"] for r in rows)
    outcome = {
        "check": check.key,
        "passed": passed,
        "sim_time_s": round(sum(r["sim_s"] for r in rows), 3),
        "max_tilt_deg": max(r["max_tilt_deg"] for r in rows),
        "saturated_steps": sum(r["saturated_steps"] for r in rows),
        "max_arrival_error_m": max((r["arrival_error_m"] or 0.0) for r in rows),
        "max_abs_xy_m": max_reach,
        "abort_xy_limit_m": cfg.xy_limit,
    }
    session.on_step = None
    logger.end(None, outcome)
    return passed, rows, str(logger.path)


def print_rows(check: Check, rows: list[dict]) -> None:
    print(f"\n[{check.key}] {check.title}")
    print(
        f"  {'#':>2} {'command':7} {'target':>22} {'yaw°':>5} {'hold':>4} {'status':9} {'sim s':>6} "
        f"{'tilt°':>6} {'sat':>4} {'err m':>7} {'yaw err°':>8} {'max|xy| m':>9}"
    )
    for i, r in enumerate(rows, 1):
        tgt = "" if r["target"] is None else "(" + ", ".join(f"{v:.2f}" for v in r["target"]) + ")"
        err = "" if r["arrival_error_m"] is None else f"{r['arrival_error_m']:.4f}"
        yaw = "" if r["yaw_deg"] is None else f"{r['yaw_deg']:g}"
        hold = f"{r['hold_s']:g}" if r["hold_s"] else ""
        yerr = "" if r["yaw_error_deg"] is None else f"{r['yaw_error_deg']:.2f}"
        print(
            f"  {i:>2} {r['command']:7} {tgt:>22} {yaw:>5} {hold:>4} {r['status']:9} {r['sim_s']:>6.2f} "
            f"{r['max_tilt_deg']:>6.2f} {r['saturated_steps']:>4} {err:>7} {yerr:>8} {r['max_abs_xy_m']:>9.3f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", default=",".join(c.key for c in CHECKS), help="comma-separated keys, e.g. 2-1,3-2")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer and run in real time")
    args = ap.parse_args()
    wanted = [k.strip() for k in args.checks.split(",") if k.strip()]
    unknown = set(wanted) - {c.key for c in CHECKS}
    if unknown:
        ap.error(f"unknown checks: {sorted(unknown)}")

    session = FlightSession(viewer=args.viewer)
    summary = []
    try:
        for check in (c for c in CHECKS if c.key in wanted):
            passed, rows, path = run_check(session, check)
            print_rows(check, rows)
            print(f"  -> {'PASS' if passed else 'FAIL'}   log: {path}")
            summary.append((check, passed, rows))
        if args.viewer and sys.stdin.isatty():
            input("\nPress Enter to close the viewer...")
    finally:
        session.close()

    print("\nSummary")
    for check, passed, rows in summary:
        sim = sum(r["sim_s"] for r in rows)
        reach = max(r["max_abs_xy_m"] for r in rows)
        print(
            f"  [{check.key}] {'PASS' if passed else 'FAIL'}  commands {len(rows):2d}  sim {sim:7.2f} s  "
            f"max tilt {max(r['max_tilt_deg'] for r in rows):5.2f}°  saturated {sum(r['saturated_steps'] for r in rows)}  "
            f"max |x|,|y| {reach:.3f} m (abort {FlightConfig().xy_limit} m)"
        )
    return 0 if all(p for _, p, _ in summary) else 1


if __name__ == "__main__":
    sys.exit(main())

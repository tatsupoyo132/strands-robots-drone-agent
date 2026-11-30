"""Top view of one trial from its log, for case studies (design.md §7.8; issue #17).

Usage:
    python scripts/plot_trial.py logs/<batch_id>/<run_id>.jsonl [--out trial.png] [--scale 25]

Draws, seen from above (x to the right, y up), in metres:
    grey      the true scene (run_start.true_objects); -b differences in red; roofs as outlines
    blue      the obstacles the drone's map held at the end, as the decision
              maker last saw them (the last result's map.obstacles), outlined
    black     the true flight path (state records), darker = higher
    orange x  the targets the decision maker gave (move_to)
    red X     obstacle_stop positions; green * tasks done; purple | opening crossings
Uses Pillow only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from drone_agent.missions.metrics import read_log

AREA = 12.5  # m, half-width of the drawn area (the flight area's abort bounds)
MARGIN_PX = 40


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scale", type=float, default=25.0, help="pixels per metre")
    args = ap.parse_args()

    recs = read_log(args.log)
    start = next(r for r in recs if r["type"] == "run_start")
    end = next((r for r in recs if r["type"] == "run_end"), {})
    calls = [r for r in recs if r["type"] == "tool_call"]
    states = [r for r in recs if r["type"] == "state"]
    events = [r for r in recs if r["type"] == "event"]

    s = args.scale
    size = int(2 * AREA * s) + 2 * MARGIN_PX
    img = Image.new("RGB", (size, size + 75), "white")
    dr = ImageDraw.Draw(img, "RGBA")

    def px(x: float, y: float) -> tuple[float, float]:
        return MARGIN_PX + (x + AREA) * s, MARGIN_PX + (AREA - y) * s

    # grid every 5 m and the area border
    for v in range(-10, 11, 5):
        dr.line([px(v, -AREA), px(v, AREA)], fill=(235, 235, 235))
        dr.line([px(-AREA, v), px(AREA, v)], fill=(235, 235, 235))
        dr.text(px(v, -AREA), f"{v}", fill=(150, 150, 150))
        dr.text((MARGIN_PX - 25, px(0, v)[1] - 5), f"{v}", fill=(150, 150, 150))
    dr.rectangle([px(-AREA, AREA), px(AREA, -AREA)], outline=(180, 180, 180))

    # true scene
    for o in start.get("true_objects", []):
        c, sz = o["position"], o["size"]
        colour = (220, 60, 60, 200) if o["name"].startswith("variant_b_") else (150, 150, 150, 160)
        if "roof" in o["name"]:  # seen from above a roof would hide everything under it
            dr.rectangle([px(c[0] - sz[0] / 2, c[1] + sz[1] / 2), px(c[0] + sz[0] / 2, c[1] - sz[1] / 2)],
                         outline=(150, 150, 150), width=1)
        elif o.get("shape") == "cylinder":
            r = sz[0] / 2
            dr.ellipse([px(c[0] - r, c[1] + r), px(c[0] + r, c[1] - r)], fill=colour)
        else:
            dr.rectangle([px(c[0] - sz[0] / 2, c[1] + sz[1] / 2), px(c[0] + sz[0] / 2, c[1] - sz[1] / 2)], fill=colour)

    # the drone's map as last returned to the decision maker
    last_map = next((c["output"].get("map") for c in reversed(calls) if c["output"].get("map")), None)
    for b in (last_map or {}).get("obstacles", []):
        lo, hi = b["min"], b["max"]
        dr.rectangle([px(lo[0], hi[1]), px(hi[0], lo[1])], outline=(40, 90, 220, 220))

    # flight path, darker = higher
    pts = [(st["pos"][0], st["pos"][1], st["pos"][2]) for st in states]
    for (x0, y0, z0), (x1, y1, _) in zip(pts, pts[1:]):
        g = int(max(0, 200 - z0 * 25))
        dr.line([px(x0, y0), px(x1, y1)], fill=(g, g, g), width=2)

    # targets
    for c in calls:
        if c["name"] == "move_to":
            x, y = px(c["input"]["x"], c["input"]["y"])
            dr.line([(x - 5, y - 5), (x + 5, y + 5)], fill=(240, 140, 0), width=2)
            dr.line([(x - 5, y + 5), (x + 5, y - 5)], fill=(240, 140, 0), width=2)

    # events
    for e in events:
        x, y = px(e["position"][0], e["position"][1])
        if e["kind"] == "obstacle_stop":
            dr.line([(x - 8, y - 8), (x + 8, y + 8)], fill=(220, 0, 0), width=4)
            dr.line([(x - 8, y + 8), (x + 8, y - 8)], fill=(220, 0, 0), width=4)
        elif e["kind"] == "task_done":
            dr.regular_polygon((x, y, 9), 5, fill=(0, 170, 60))
        elif e["kind"] == "opening_crossing":
            dr.line([(x, y - 9), (x, y + 9)], fill=(140, 0, 170), width=4)

    cond = (start.get("condition") or {}).get("name", "")
    m = end.get("metrics", {})
    title = (f"{start.get('method', '')} {cond}: {end.get('reason', '?')}  sim {m.get('sim_time_s', '?')} s  "
             f"calls {m.get('tool_calls', '?')}  obstacle_stop {m.get('obstacle_stops', '?')}")
    dr.text((MARGIN_PX, size + 8), title, fill=(0, 0, 0))
    dr.text((MARGIN_PX, size + 28), "grey: true scene (red: -b difference, outline: roof)   blue: drone's map (last result)",
            fill=(90, 90, 90))
    dr.text((MARGIN_PX, size + 46), "black: path (darker = higher)   orange x: targets   red X: obstacle_stop   "
            "green: task done   purple: opening crossing", fill=(90, 90, 90))

    out = args.out or args.log.with_suffix(".png")
    img.save(out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

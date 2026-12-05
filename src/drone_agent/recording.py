"""Video of a trial's flight (mp4), rendered offscreen from the simulation.

Frames are taken in simulation time (``fps`` per simulated second) from the
control loop, so the video plays the flight at its real speed. Time spent
outside the simulation -- the decision maker thinking between commands --
does not appear: the video cuts from one command straight to the next.

Views (``mode``):
    chase           a camera behind the drone, looking where it is flying
                    (the horizontal velocity, smoothed; it keeps its last
                    heading while the drone hovers or climbs). If a wall is
                    between the drone and the camera, the camera is pulled in
                    in front of it (a ray from the drone, ``mj_ray``), so the
                    view is not blocked at corners or in dead ends (#47): it
                    comes in at once and goes back out over CAMERA_RETURN_S
    chase+overview  the same, with a top-down map of the whole flight area
                    (orthographic, square) in the bottom-right corner: the
                    drone as a red dot and its path as a yellow trail

Text on the frame: the title (condition, method), the simulation time, the
command being run and the result of the previous command. When a command
ends, its last frame is held for ``RESULT_HOLD_S`` with the result shown, so
a stop (obstacle_stop, ...) can be seen before the next command starts.

Speed (WSL2, D3D12): every render waits about 35-40 ms for the GPU whatever
the size, and shadows add much more (M4: 270 ms with them). Shadows and
reflections are off, and the overview is re-rendered only every
``INSET_EVERY`` frames (about 10 per second); in between the last one is
reused.

The renderer is created on the first frame, in the thread that runs the
control loop (an OpenGL context belongs to the thread that made it).
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from drone_agent.mapping import MAP_HI, MAP_LO

MODES = ("chase", "chase+overview")
FPS = 30
SIZE = (1280, 720)  # width, height
INSET_SCALE = 1 / 3  # the overview is a square, a third of the frame's height
INSET_MARGIN = 16  # px from the frame's edges
INSET_EVERY = 3  # re-render the overview every this many frames
INSET_EXTENT_M = 26.0  # the overview shows this many metres across (the flight area is 25 m)
RESULT_HOLD_S = 1.0  # a finished command's last frame is shown this long with its result

CHASE_DISTANCE_M = 3.5
CHASE_ELEVATION_DEG = -15.0
CAMERA_WALL_MARGIN_M = 0.3  # the camera stays this far in front of a wall between it and the drone
CAMERA_RAY_START_M = 0.5  # the ray starts this far out from the drone, so it does not hit the drone itself
CAMERA_MIN_DISTANCE_M = 0.6  # never closer to the drone than this
CAMERA_RETURN_S = 0.5  # time to go back out the whole CHASE_DISTANCE_M once the wall is passed
HEADING_MIN_SPEED = 0.3  # m/s: below this the heading is kept
HEADING_TAU_S = 0.7  # smoothing time of the heading
TRAIL_EVERY_S = 0.25  # one trail point per this much simulated time


def _caption_value(v) -> str:
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def describe_call(index: int, name: str, inputs: dict) -> str:
    """'#5 move_to (0.0, -3.5, 4.5) yaw -90 hold 3' -- short, for the video."""
    if name != "move_to":
        return f"#{index} {name}"
    text = f"#{index} move_to ({inputs['x']:.1f}, {inputs['y']:.1f}, {inputs['z']:.1f})"
    if inputs.get("yaw_deg") is not None:
        text += f" yaw {_caption_value(inputs['yaw_deg'])}"
    if inputs.get("hold_s"):
        text += f" hold {_caption_value(inputs['hold_s'])} s"
    return text


class FlightRecorder:
    """Writes an mp4 of one trial. Call ``on_step`` from the control loop and ``close`` at the end."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, body_id: int, path: Path | str,
                 mode: str = "chase", title: str = "", fps: int = FPS, size: tuple[int, int] = SIZE):
        if mode not in MODES:
            raise ValueError(f"unknown recording mode {mode!r} (choose from {MODES})")
        self.m, self.d, self.body_id = model, data, body_id
        self.path = Path(path)
        self.mode, self.title, self.fps = mode, title, fps
        self.width, self.height = size
        self.frames = 0
        self._next_t = -math.inf
        self._heading: np.ndarray | None = None  # unit vector (x, y) the chase camera looks along
        self._trail: list[np.ndarray] = []
        self._next_trail_t = -math.inf
        self._command = ""
        self._last_result = ""
        self._last_view: tuple[float, np.ndarray] | None = None  # (time, position) of the last frame
        self._cam_distance = CHASE_DISTANCE_M  # chase camera's distance now (pulled in by walls)
        self._cam_time: float | None = None  # sim time of the last chase camera update
        self._renderer: mujoco.Renderer | None = None
        self._inset: mujoco.Renderer | None = None
        self._inset_img: np.ndarray | None = None
        self._writer = None

    # ---------------------------------------------------------- captions

    def command_started(self, index: int, name: str, inputs: dict) -> None:
        self._command = describe_call(index, name, inputs)

    def command_finished(self, record: dict) -> None:
        status = record["output"].get("status", "")
        self._last_result = f"last: {describe_call(record['index'], record['name'], record['input'])} -> {status}"
        if self._last_view is not None and record["name"] in ("move_to", "land"):
            # Hold the last frame with the result before the next command starts.
            t, pos = self._last_view
            self._command = ""
            frame = self._render(t, pos, fresh_inset=True)
            for _ in range(round(RESULT_HOLD_S * self.fps)):
                self._write(frame)

    # ------------------------------------------------------------ frames

    def on_step(self, t: float, pos: np.ndarray, vel: np.ndarray, yaw: float) -> None:
        """Called at every control step; renders a frame when one is due (``fps`` per simulated second)."""
        if t >= self._next_trail_t:
            self._trail.append(np.array(pos, dtype=float))
            self._next_trail_t = t + TRAIL_EVERY_S
        if t < self._next_t:
            return
        self._next_t = t + 1.0 / self.fps
        self._update_heading(vel, yaw, 1.0 / self.fps if self.frames else 0.0)
        self._last_view = (t, np.array(pos, dtype=float))
        self._write(self._render(t, pos, fresh_inset=self.frames % INSET_EVERY == 0))

    def _update_heading(self, vel: np.ndarray, yaw: float, dt: float) -> None:
        if self._heading is None:
            self._heading = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.asarray(vel[:2], dtype=float)
        speed = float(np.linalg.norm(v))
        if speed < HEADING_MIN_SPEED or dt <= 0:
            return
        a = min(1.0, dt / HEADING_TAU_S)
        h = self._heading + a * (v / speed - self._heading)
        n = float(np.linalg.norm(h))
        if n > 1e-6:
            self._heading = h / n

    def _setup(self) -> None:
        # The offscreen buffer must be at least as large as the frame.
        vis = self.m.vis.global_
        vis.offwidth = max(vis.offwidth, self.width)
        vis.offheight = max(vis.offheight, self.height)
        self._renderer = mujoco.Renderer(self.m, self.height, self.width)
        if self.mode == "chase+overview":
            side = int(self.height * INSET_SCALE)
            self._inset = mujoco.Renderer(self.m, side, side)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264", quality=7, macro_block_size=8)

    @staticmethod
    def _no_shadows(r: mujoco.Renderer) -> None:
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    def _render(self, t: float, pos: np.ndarray, fresh_inset: bool = True) -> np.ndarray:
        if self._renderer is None:
            self._setup()
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = pos
        cam.elevation = CHASE_ELEVATION_DEG
        cam.azimuth = math.degrees(math.atan2(self._heading[1], self._heading[0]))
        cam.distance = self._chase_distance(t, np.asarray(pos, dtype=float), cam.azimuth, cam.elevation)
        self._renderer.update_scene(self.d, cam)
        self._no_shadows(self._renderer)
        frame = self._renderer.render().copy()
        if self._inset is not None:
            if fresh_inset or self._inset_img is None:
                self._inset_img = self._render_inset(pos)
            self._paste_inset(frame, self._inset_img)
        self._draw_text(frame, t)
        return frame

    def _wall_distance(self, pos: np.ndarray, azimuth_deg: float, elevation_deg: float) -> float:
        """How far the camera can be from the drone before a wall: CHASE_DISTANCE_M if nothing is in the way."""
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        to_camera = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        geom = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(self.m, self.d, pos + CAMERA_RAY_START_M * to_camera, to_camera,
                            None, 1, self.body_id, geom)
        if hit < 0:
            return CHASE_DISTANCE_M
        return max(CAMERA_MIN_DISTANCE_M, min(CHASE_DISTANCE_M, CAMERA_RAY_START_M + hit - CAMERA_WALL_MARGIN_M))

    def _chase_distance(self, t: float, pos: np.ndarray, azimuth_deg: float, elevation_deg: float) -> float:
        """Pulled in at once when a wall comes between; back out at CHASE_DISTANCE_M / CAMERA_RETURN_S."""
        allowed = self._wall_distance(pos, azimuth_deg, elevation_deg)
        dt = 0.0 if self._cam_time is None else max(0.0, t - self._cam_time)
        self._cam_time = t
        if allowed <= self._cam_distance:
            self._cam_distance = allowed
        else:
            self._cam_distance = min(allowed, self._cam_distance + CHASE_DISTANCE_M / CAMERA_RETURN_S * dt)
        return self._cam_distance

    def _render_inset(self, pos: np.ndarray) -> np.ndarray:
        """Top-down orthographic map of the flight area with the drone and its trail."""
        r = self._inset
        lo, hi = np.array(MAP_LO), np.array(MAP_HI)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0]
        cam.distance = 30.0  # above everything (orthographic: the distance does not scale the view)
        cam.elevation = -90.0
        cam.azimuth = 90.0  # +y up, +x to the right
        r.update_scene(self.d, cam)
        # A free camera ignores MjvCamera.orthographic (MuJoCo 3.17), so make the
        # scene's cameras orthographic directly: the frustum is then in metres.
        for c in r.scene.camera:
            c.orthographic = 1
            c.frustum_bottom, c.frustum_top = -INSET_EXTENT_M / 2, INSET_EXTENT_M / 2
            c.frustum_center = 0.0
            c.frustum_near = 1.0
        self._no_shadows(r)
        for p in self._trail:
            self._add_sphere(r.scene, p, 0.12, (1.0, 0.85, 0.1, 1.0))
        self._add_sphere(r.scene, pos, 0.45, (1.0, 0.1, 0.1, 1.0))
        return r.render().copy()

    def _paste_inset(self, frame: np.ndarray, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        y0 = self.height - h - INSET_MARGIN
        x0 = self.width - w - INSET_MARGIN
        frame[y0 - 2:y0 + h + 2, x0 - 2:x0 + w + 2] = 255  # white border
        frame[y0:y0 + h, x0:x0 + w] = img

    @staticmethod
    def _add_sphere(scene: mujoco.MjvScene, p, radius: float, rgba) -> None:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                            np.asarray(p, dtype=float), np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
        scene.ngeom += 1

    def _draw_text(self, frame: np.ndarray, t: float) -> None:
        lines = [(self.title, (255, 255, 255)), (f"t = {t:6.1f} s   {self._command}", (255, 255, 255))]
        if self._last_result:
            ok = self._last_result.endswith("success")
            lines.append((self._last_result, (140, 255, 140) if ok else (255, 170, 90)))
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        y = 34
        for text, color in lines:
            if not text:
                continue
            (tw, th), base = cv2.getTextSize(text, font, scale, thick)
            sub = frame[y - th - 8:y + base + 4, 10:20 + tw]
            sub[:] = (sub * 0.45).astype(np.uint8)  # darken behind the text
            cv2.putText(frame, text, (15, y), font, scale, color, thick, cv2.LINE_AA)
            y += th + base + 14

    def _write(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)
        self.frames += 1

    def close(self) -> dict:
        """Finish the file; returns a summary for the log."""
        if self._writer is not None:
            self._writer.close()
        for r in (self._renderer, self._inset):
            if r is not None:
                try:
                    r.close()
                except Exception:  # a context made on another thread may refuse; the file is already written
                    pass
        return {"path": str(self.path), "mode": self.mode, "frames": self.frames, "fps": self.fps,
                "seconds": round(self.frames / self.fps, 1)}

"""Check mixer signs/axes on the Skydio X2 with small open-loop torque pulses.

Each case starts at rest at z=1 m with hover thrust, applies a positive torque
on one axis for PULSE_S, then holds hover thrust (no torque) until TOTAL_S.
Commands go through Strands Robots ``send_action`` every physics step.

Expected (right-hand rule, MuJoCo world: z up):
    hover : no rotation, altitude held
    +tau_x: roll  rate > 0, body tilts so thrust points -y -> drifts -y
    +tau_y: pitch rate > 0, thrust points +x            -> drifts +x
    +tau_z: yaw   rate > 0, little translation

Usage: python scripts/check_signs.py
"""

import mujoco
import numpy as np

from drone_agent.mixer import Mixer
from drone_agent.sim import ACTION_KEYS, ROBOT_NAME, actuator_ids, create_sim, hover_thrust, wrench_matrix

START_Z = 1.0
PULSE_S = 0.1
TOTAL_S = 0.5
TAU = 0.1  # Nm

CASES = {
    "hover": np.zeros(3),
    "+tau_x": np.array([TAU, 0, 0]),
    "+tau_y": np.array([0, TAU, 0]),
    "+tau_z": np.array([0, 0, TAU]),
}


def run_case(robot, mixer: Mixer, T0: float, tau: np.ndarray) -> dict:
    m, d = robot.mj_model, robot.mj_data
    robot.reset()
    d.qpos[2] = START_Z
    mujoco.mj_forward(m, d)

    dt = m.opt.timestep
    peak_w = np.zeros(3)
    for k in range(round(TOTAL_S / dt)):
        cmd = tau if k * dt < PULSE_S else np.zeros(3)
        out = mixer.mix(T0, cmd)
        res = robot.send_action(dict(zip(ACTION_KEYS, out.thrusts)), robot_name=ROBOT_NAME, n_substeps=1)
        if res["status"] != "success":
            raise RuntimeError(res)
        w = d.qvel[3:6]  # free joint angular velocity, body frame
        peak_w = np.where(np.abs(w) > np.abs(peak_w), w, peak_w)
    return {"dpos": d.qpos[:3] - [0, 0, START_Z], "peak_w": peak_w.copy(), "saturated": out.saturated}


def judge(name: str, r: dict) -> list[tuple[str, bool]]:
    dx, dy, dz = r["dpos"]
    wx, wy, wz = r["peak_w"]
    checks = {
        "hover": [("no rotation", np.abs(r["peak_w"]).max() < 1e-3), ("altitude held (|dz|<1cm)", abs(dz) < 0.01)],
        "+tau_x": [("roll rate > 0", wx > 0), ("roll dominant", abs(wx) > 5 * max(abs(wy), abs(wz))), ("drift -y", dy < 0)],
        "+tau_y": [("pitch rate > 0", wy > 0), ("pitch dominant", abs(wy) > 5 * max(abs(wx), abs(wz))), ("drift +x", dx > 0)],
        "+tau_z": [("yaw rate > 0", wz > 0), ("yaw dominant", abs(wz) > 5 * max(abs(wx), abs(wy)))],
    }
    return checks[name]


def main() -> None:
    np.set_printoptions(precision=4, suppress=True)
    robot = create_sim()
    try:
        m = robot.mj_model
        lo, hi = m.actuator_ctrlrange[actuator_ids(m)].T
        mixer = Mixer(wrench_matrix(m, robot.mj_data), lo.max(), hi.min())
        T0 = hover_thrust(m)
        print(f"hover thrust {T0:.4f} N, per rotor {mixer.mix(T0, np.zeros(3)).thrusts}")

        all_ok = True
        for name, tau in CASES.items():
            r = run_case(robot, mixer, T0, tau)
            print(f"\n[{name}] tau={tau}  dpos={r['dpos']}  peak_w(body)={r['peak_w']}")
            for label, ok in judge(name, r):
                all_ok &= ok
                print(f"  {'PASS' if ok else 'FAIL'}  {label}")
        print("\nRESULT:", "ALL PASS" if all_ok else "SOME CHECKS FAILED")
    finally:
        robot.cleanup()


if __name__ == "__main__":
    main()

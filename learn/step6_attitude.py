"""Step 6: 姿勢制御（傾きを水平に戻す）

ゴール:
    高度 1.0 m で、傾いた状態（roll 20°, pitch -10°, yaw 30°）から始めて、
    PD 姿勢制御で水平（roll=pitch=0, yaw=0）に戻し、高さも保つ。
    姿勢制御なしの場合と比べる。

実行: リポジトリのルートで  python learn/step6_attitude.py

制御則（各コマ）:
    roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
    w = data.qvel[3:6]                                   # 角速度（機体から見た [ωx, ωy, ωz]）
    e_att = [0 - roll, 0 - pitch, wrap(0 - yaw)]         # 角度の誤差
    tau = INERTIA * (KP_ATT * e_att - KD_ATT * w)        # 要素ごとの掛け算
    T = M * (G + KP_Z * (Z_REF - z) - KD_Z * vz)          # Step 5 の高度 PD
    T = T / (cos(roll) * cos(pitch))                     # 傾いた分を補う
    f, _ = mix(A, T, tau)
"""

import math
import time  # noqa: F401

import mujoco  # noqa: F401
import numpy as np
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear, mix  # noqa: F401
from strands_robots import Robot  # noqa: F401

np.set_printoptions(precision=3, suppress=True)

G = 9.81
M = 1.325
Z_REF = 1.0
KP_Z, KD_Z = 4.0, 4.0  # Step 5 の PD

# 機体から見た慣性モーメント [Ixx, Iyy, Izz] [kg m^2]
INERTIA = np.array([0.0367, 0.0254, 0.0605])
# 姿勢 PD のゲイン（軸ごと）。高度より速く反応させる。
KP_ATT = np.array([100.0, 100.0, 16.0])
KD_ATT = np.array([18.0, 18.0, 7.2])

START_RPY_DEG = (20.0, -10.0, 30.0)  # 開始時の傾き [deg]
DURATION = 3.0
PRINT_TIMES = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]
VIEWER = True


# ---------------------------------------------------------------- 用意済みの関数
def quat_to_rpy(q) -> np.ndarray:
    """クォータニオン [w, x, y, z] -> [roll, pitch, yaw] [rad]（ZYX 順）。"""
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


def rpy_to_quat(roll, pitch, yaw) -> np.ndarray:
    """[roll, pitch, yaw] [rad] -> クォータニオン [w, x, y, z]（ZYX 順）。"""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def wrap(angle: float) -> float:
    """角度を -pi〜pi に収める（例: 350° -> -10°）。"""
    return math.atan2(math.sin(angle), math.cos(angle))
# ------------------------------------------------------------------------------


def run_case(robot, A, use_attitude: bool) -> None:
    model, data = robot.mj_model, robot.mj_data
    robot.reset()
    data.qpos[2] = Z_REF
    data.qpos[3:7] = rpy_to_quat(*np.radians(START_RPY_DEG))
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    print(f"\n=== 姿勢制御 {'あり' if use_attitude else 'なし'} ===")
    print(" 時刻   roll  pitch    yaw [deg]      z [m]   x,y [m]")

    # TODO 1: round(DURATION / dt) 回ループする。各コマで
    #   a) 姿勢 (roll, pitch, yaw)、角速度 w、高さ z、上下速度 vz を読む
    #   b) use_attitude が True なら制御則（冒頭コメント）で tau を計算、False なら tau = [0, 0, 0]
    #   c) 高度 PD で T を計算し、傾いた分を補う
    #   d) mix -> send_action（status も確認）
    #   e) PRINT_TIMES の時刻なら、送信後の roll/pitch/yaw [deg]・z・x,y を表示
    #   f) VIEWER なら time.sleep(dt)
    #   ヒント: 開始時刻 0.0 も表示したいので、ループの前に一度表示してもよい
    for _ in range(round(DURATION / dt)):
        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        w = data.qvel[3:6]
        z = data.qpos[2]
        vz = data.qvel[2]

        if use_attitude:
            e_att = np.array([0 - roll, 0 - pitch, wrap(0 - yaw)])
            tau = INERTIA * (KP_ATT * e_att - KD_ATT * w)
        else:
            tau = np.array([0.0, 0.0, 0.0])

        T = M * (G + KP_Z * (Z_REF - z) - KD_Z * vz)
        T /= math.cos(roll) * math.cos(pitch)

        f, _ = mix(A, T, tau)
        res = robot.send_action(f, robot_name="skydio_x2")
        if res["status"] != "success":
            raise RuntimeError(f"send_action failed: {res}")

        if round(data.time, 3) in PRINT_TIMES:
            x, y = data.qpos[0], data.qpos[1]
            print(f"{data.time:5.1f} {np.degrees(roll):6.1f} {np.degrees(pitch):6.1f} "
                  f"{np.degrees(yaw):6.1f} {z:8.3f} {x:6.3f},{y:6.3f}")

        if VIEWER:
            time.sleep(dt)

def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        fix_yaw_gear(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        A = wrench_matrix(robot.mj_model, robot.mj_data)
        if VIEWER:
            robot.open_viewer()

        # TODO 2: 姿勢制御なし -> あり の順に run_case を実行する
        #   （wrench_matrix は水平な状態で計算すること。傾けた後に計算し直さない）
        run_case(robot, A, use_attitude=False)
        run_case(robot, A, use_attitude=True)
    finally:
        if VIEWER:
            robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

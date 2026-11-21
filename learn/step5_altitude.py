"""Step 5: 高度制御（初めての閉ループ制御）

ゴール:
    地上 (z=0) から高度 1.0 m まで上昇してホバリングする PID 制御を書き、
    P・D・I それぞれの役割を実験で確かめる。

実行: リポジトリのルートで  python learn/step5_altitude.py

制御則（各コマで計算する）:
    e = z_ref - z                         # 高さの誤差
    integral += e * dt                    # 誤差の積分
    T = m_est * (g + kp*e - kd*vz + ki*integral)   # 合計推力 [N]
    f = mix(A, T, [0, 0, 0])              # 傾けないので τ はゼロ

    m_est は「制御器が思っている機体の質量」。本当の質量 1.325 kg と
    ずらすと、質量を間違えて覚えている状況を再現できる。
"""

import time

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear, mix  # noqa: F401
from strands_robots import Robot  # noqa: F401

G = 9.81
Z_REF = 1.0  # 目標高度 [m]
DURATION = 8.0  # [s]
PRINT_TIMES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]  # この時刻の高さを表示する

# (名前, kp, kd, ki, m_est)
CASES = [
    ("P のみ", 4.0, 0.0, 0.0, 1.325),
    ("PD", 4.0, 4.0, 0.0, 1.325),
    ("PD・質量を間違えている", 4.0, 4.0, 0.0, 1.2),
    ("PID・質量を間違えている", 4.0, 4.0, 1.0, 1.2),
]


def run_case(robot, A, kp, kd, ki, m_est) -> dict:
    """地上から開始して DURATION 秒飛ばし、{時刻: 高さ} を返す。"""
    model, data = robot.mj_model, robot.mj_data
    robot.reset()
    data.qpos[2] = 0.0  # 地面に置いた状態から始める
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    integral = 0.0
    heights = {}

    # TODO 1: round(DURATION / dt) 回ループする。各コマで
    #   a) 今の高さ z と上下速度 vz を data から読む
    #   b) 制御則（このファイル冒頭のコメント）で T を計算する
    #   c) mix() で 4 つの推力にし、send_action で 1 コマ進める
    #   d) data.time が PRINT_TIMES のどれかに（ほぼ）一致したら heights に記録する
    #      ヒント: round(data.time, 3) in PRINT_TIMES
    for _ in range(round(DURATION / dt)):
        
        z = data.qpos[2]
        vz = data.qvel[2]
        e = Z_REF - z
        integral += e * dt
        T = m_est * (G + kp * e - kd * vz + ki * integral)
        f, _ = mix(A, T, [0, 0, 0])
        res = robot.send_action(f, robot_name="skydio_x2")
        if res["status"] != "success":
            raise RuntimeError(f"send_action failed: {res}")
        if round(data.time, 3) in PRINT_TIMES:
            z = data.qpos[2]
            heights[round(data.time, 3)] = z
        time.sleep(dt) 

    return heights


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        fix_yaw_gear(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        A = wrench_matrix(robot.mj_model, robot.mj_data)
        robot.open_viewer()
        # TODO 2: CASES の各ケースを run_case で実行し、表の形で表示する
        #   例:  時刻   P のみ   PD   ...
        #        0.5   0.43   0.38  ...
        heights = {name: {} for name, _, _, _, _ in CASES}
        print("時刻", end="")
        for name, kp, kd, ki, m_est in CASES:
            print(f"   {name}", end="")
            heights[name] = run_case(robot, A, kp, kd, ki, m_est)

        print()
        for t in PRINT_TIMES:
            print(f"{t:.1f}", end="")
            for name, _, _, _, _ in CASES:
                print(f"   {heights[name].get(t, 0.0):.2f}", end="")
            print()
    finally:
        robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

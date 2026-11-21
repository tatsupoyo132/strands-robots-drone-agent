"""Step 7b: 着陸

ゴール:
    高度 3.5 m でホバリングしている状態から着陸し、モーターを止める。
    「いきなり地面を目標にする」と「目標高度をゆっくり下げる」を比べ、
    地面の高さを見誤ったときに何が起きるかを確かめる。

実行: リポジトリのルートで  python learn/step7b_landing.py

準備（TODO 0）:
    step7_position.py の制御ループの「1コマ分の計算」を関数にまとめる（リファクタリング）:

        def compute_thrusts(data, A, target, yaw_ref) -> np.ndarray:
            ...  # 位置 PD -> desired_tilt -> 姿勢 PD -> 高度 PD -> mix
            return f

    step7_position.py の main() もこの関数を使うように書き換え、
    結果が変わらない（6 秒後に目標まで 0.007 m）ことを確認してから、ここで import する。

使う API:
    data.ncon          # 今接触している組の数（このシーンでは「機体と地面」だけ）
"""

import math  # noqa: F401
import time  # noqa: F401

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear, mix  # noqa: F401
from step6_attitude import quat_to_rpy  # noqa: F401
from strands_robots import Robot  # noqa: F401

from step7_position import compute_thrusts   # TODO 0 が終わったらコメントを外す

START = np.array([0.0, 0.0, 3.5])  # 着陸開始位置 [m]
LAND_SPEED = 0.3  # ゆっくり降りるときの速さ [m/s]
TOUCHDOWN_HOLD = 0.3  # 「接地して止まっている」状態がこれだけ続いたら着地とみなす [s]
MOTOR_OFF_S = 0.5  # モーター停止後に様子を見る時間 [s]
TIMEOUT = 20.0

# (名前, 降り方, 最終的な目標高度)
#   z_final = -0.1 : 地面（z=0）の少し下を目標にする（地面の高さを正しく知っている）
#   z_final = -1.0 : 地面の高さを 0.9 m 見誤っている状況
CASES = [
    ("いきなり・地面を正しく知っている", "direct", -0.1),
    ("いきなり・地面を見誤っている", "direct", -1.0),
    ("ゆっくり・地面を見誤っている", "ramp", -1.0),
]


def land(robot, A, mode: str, z_final: float) -> None:
    model, data = robot.mj_model, robot.mj_data
    robot.reset()
    data.qpos[0:3] = START
    mujoco.mj_forward(model, data)
    dt = model.opt.timestep

    # TODO 1: 降下ループ（最大 TIMEOUT 秒）。各コマで
    #   a) 目標高度 z_ref を決める
    #        direct: いきなり z_final
    #        ramp  : 前のコマの z_ref から LAND_SPEED * dt ずつ下げる（z_final より下には下げない）
    #   b) compute_thrusts(data, A, [START[0], START[1], z_ref], 0.0) -> send_action（status 確認）
    #   c) 降下中の最高速度（vz の最小値）を記録する
    #   d) 初めて data.ncon > 0 になったときの vz を「接地速度」として記録する
    #   e) 「接地している かつ |vz| < 0.1」が TOUCHDOWN_HOLD 秒続いたらループを抜ける
    max_speed = 0.0
    touchdown_vz = None
    touchdown_start = None
    z_ref = START[2]
    for _ in range(round(TIMEOUT / dt)):
        if mode == "direct":
            z_ref = z_final
        elif mode == "ramp":
            z_ref = max(z_final, z_ref - LAND_SPEED * dt)
        f = compute_thrusts(data, A, [START[0], START[1], z_ref], 0.0)
        res = robot.send_action(f, robot_name="skydio_x2")
        if res["status"] != "success":
            raise RuntimeError(f"send_action failed: {res}")
        vz = data.qvel[2]
        max_speed = min(max_speed, vz)
        if data.ncon > 0 and touchdown_vz is None:
            touchdown_vz = vz
        if data.ncon > 0 and abs(vz) < 0.1:
            if touchdown_start is None:
                touchdown_start = data.time
            elif data.time - touchdown_start >= TOUCHDOWN_HOLD:
                break
        elif data.ncon == 0 or abs(vz) >= 0.1:
            touchdown_start = None
        time.sleep(dt)


    # TODO 2: モーター停止。推力 [0, 0, 0, 0] を MOTOR_OFF_S 秒送り続ける
    for _ in range(round(MOTOR_OFF_S / dt)):
        res = robot.send_action(np.zeros(4), robot_name="skydio_x2")
        if res["status"] != "success":
            raise RuntimeError(f"send_action failed: {res}")
        time.sleep(dt)
    
    # TODO 3: 結果を表示する
    #   降下中の最高速度、接地速度、着地までの時間、最終位置、最終の roll/pitch [deg]
    #   接地速度が 0.5 m/s を超えていたら「激突」と表示する
    rpy = quat_to_rpy(data.qpos[3:7])
    print(f"降下中の最高速度: {max_speed:.3f} m/s")
    print(f"接地速度: {touchdown_vz:.3f} m/s")
    print(f"着地までの時間: {touchdown_start:.3f} s")
    print(f"最終位置: {data.qpos[0]:.3f}, {data.qpos[1]:.3f}, {data.qpos[2]:.3f}")
    print(f"最終の roll/pitch: {np.degrees(rpy[0]):.1f}, {np.degrees(rpy[1]):.1f} deg")
    if abs(touchdown_vz) > 0.5:
        print("激突！")


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        fix_yaw_gear(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        A = wrench_matrix(robot.mj_model, robot.mj_data)
        robot.open_viewer()
        for name, mode, z_final in CASES:
            print(f"\n=== {name} ===")
            land(robot, A, mode, z_final)
    finally:
        robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

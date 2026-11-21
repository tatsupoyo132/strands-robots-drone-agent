"""Step 7: 位置制御（カスケード制御で目標地点へ移動する）

ゴール:
    高度 1.0 m・水平でホバリングしている状態から、目標地点 (2.0, 1.0, 1.5) へ移動して止まる。

実行: リポジトリのルートで  python learn/step7_position.py

制御の流れ（各コマ）:
    [外側] 位置 PD:  a = KP_POS * (目標xy - 今のxy) - KD_POS * 今の速度xy     # 欲しい横加速度 [m/s^2]
           加速度 -> 目標の傾き:  pitch_d, roll_d （TODO 1 で自分で導く）
           傾きの上限:  ±MAX_TILT に切り詰める
    [内側] 姿勢 PD（Step 6）:  e_att = [roll_d - roll, pitch_d - pitch, wrap(YAW_REF - yaw)]
    [高度] 高度 PD（Step 5）:  目標高さを TARGET[2] にする
    ミキサー -> send_action
"""

import math
import time  # noqa: F401

import mujoco  # noqa: F401
import numpy as np
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear, mix  # noqa: F401
from step6_attitude import G, INERTIA, KD_ATT, KD_Z, KP_ATT, KP_Z, M, quat_to_rpy, wrap  # noqa: F401
from strands_robots import Robot  # noqa: F401

np.set_printoptions(precision=3, suppress=True)

TARGET = np.array([2.0, 1.0, 1.5])  # 目標地点 [m]
YAW_REF = math.radians(90)  # 目標の向き [rad]（発展課題で 90° にする）
KP_POS = 2.0  # 位置 PD（外側）。姿勢（内側, Kp=100）よりずっと遅くする
KD_POS = 2.8
MAX_TILT = math.radians(25)  # 傾きの上限
DURATION = 6.0
PRINT_TIMES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
VIEWER = True


def desired_tilt(a_x: float, a_y: float, yaw: float) -> tuple[float, float]:
    """欲しい横加速度 (a_x, a_y)（ワールド座標）から、目標の (roll_d, pitch_d) [rad] を返す。

    TODO 1: まず yaw = 0 の場合だけ考えて書く。
      - 推力 T で傾き θ のとき、横向きの加速度は約 g·θ（θ が小さいとき）。
      - +x に加速したいとき、pitch はプラス？マイナス？（Step 4 TODO 4 / Step 2 Q2 を思い出す）
      - +y に加速したいとき、roll はプラス？マイナス？
        （ヒント: roll が + = x 軸まわりに右手の法則で回す = 右側(-y)が下がる。推力はどちらを向く？）
      最後に ±MAX_TILT に切り詰める。

    発展（TODO 4）: yaw ≠ 0 のときは、機体の前方向が +x ではなくなる。
      ワールドの (a_x, a_y) を、機体から見た前後・左右の加速度に回転してから使う。
    """
    # TODO 1 の解答例（yaw = 0 の場合のみ）
    forward = (math.cos(yaw), math.sin(yaw))  # 機体の前方向（ワールド座標）
    left = (-forward[1], forward[0])  # 機体の左方向（ワールド座標）
    a_forward = a_x * forward[0] + a_y * forward[1]
    a_left = a_x * left[0] + a_y * left[1]
    
    pitch_d = a_forward / G
    roll_d = -a_left / G
    pitch_d = np.clip(pitch_d, -MAX_TILT, MAX_TILT)
    roll_d = np.clip(roll_d, -MAX_TILT, MAX_TILT)

    return roll_d, pitch_d

def compute_thrusts(data, A, target_pos, target_yaw) -> np.ndarray:
    """位置 PD -> desired_tilt -> 姿勢 PD -> 高度 PD -> mix"""
    p = data.qpos[0:3]
    v = data.qvel[0:3]
    rpy = quat_to_rpy(data.qpos[3:7])
    w = data.qvel[3:6]

    # 外側: 位置 PD -> 欲しい横加速度 a_x, a_y
    e_pos = target_pos[0:2] - p[0:2]
    e_vel = -v[0:2]
    a_x, a_y = KP_POS * e_pos + KD_POS * e_vel
    roll_d, pitch_d = desired_tilt(a_x, a_y, rpy[2])

    # 内側: 姿勢 PD -> tau
    e_att = np.array([roll_d - rpy[0], pitch_d - rpy[1], wrap(target_yaw - rpy[2])])
    tau = INERTIA * (KP_ATT * e_att - KD_ATT * w)

    # 高度: Step 5/6 の PD -> T
    e_z = target_pos[2] - p[2]
    e_vz = -v[2]
    T = M * (G + KP_Z * e_z + KD_Z * e_vz)
    T /= math.cos(rpy[0]) * math.cos(rpy[1])

    f, _ = mix(A, T, tau)
    return f

def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        model, data = robot.mj_model, robot.mj_data
        fix_yaw_gear(model)
        mujoco.mj_forward(model, data)
        A = wrench_matrix(model, data)
        if VIEWER:
            robot.open_viewer()

        robot.reset()
        data.qpos[2] = 1.0  # 高度 1 m・水平・静止から開始
        mujoco.mj_forward(model, data)

        # TODO 2: 制御ループ（round(DURATION / dt) 回）。各コマで
        #   a) 位置 p = qpos[0:3]、速度 v = qvel[0:3]、姿勢 rpy、角速度 w を読む
        #   b) 外側: 欲しい横加速度 a_x, a_y を位置 PD で計算 -> desired_tilt で roll_d, pitch_d
        #   c) 内側: Step 6 の姿勢 PD（目標角度を roll_d, pitch_d, YAW_REF にする）で tau
        #   d) 高度: Step 5/6 の PD（目標高さ TARGET[2]）で T、傾き分を補う
        #   e) mix -> send_action（status 確認）
        #   f) 傾き（|roll|, |pitch| の大きいほう）の最大値を記録しておく
        dt = model.opt.timestep
        max_tilt = 0.0
        for _ in range(round(DURATION / dt)):
            f = compute_thrusts(data, A, TARGET, YAW_REF)
            res = robot.send_action(f, robot_name="skydio_x2")
            if res["status"] != "success":
                raise RuntimeError(f"send_action failed: {res}")
            
            rpy = quat_to_rpy(data.qpos[3:7])
            max_tilt = max(max_tilt, abs(rpy[0]), abs(rpy[1]))

            

        # TODO 3: PRINT_TIMES に、送信後の位置・目標との距離・roll/pitch [deg] を表示し、
        #   最後に「最大の傾き [deg]」を表示する
            if round(data.time, 3) in PRINT_TIMES:
                p = data.qpos[0:3]
                rpy = quat_to_rpy(data.qpos[3:7])
                dist = np.linalg.norm(TARGET - p)
                print(f"{data.time:5.1f} {p[0]:6.3f},{p[1]:6.3f},{p[2]:6.3f} "
                      f"{dist:8.3f} {np.degrees(rpy[0]):6.1f},{np.degrees(rpy[1]):6.1f}")

            if VIEWER:
                time.sleep(dt)
                        
        print(f"最大の傾き [deg]: {np.degrees(max_tilt)}")

        if VIEWER:
            input("Enter で終了")
    finally:
        if VIEWER:
            robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

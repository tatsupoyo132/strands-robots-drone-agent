"""Step 2: 推力を与えて浮かせる（開ループ制御）

ゴール:
    4つのモーターに同じ推力 f を与え続けたとき、1秒後に機体がどうなるかを
    「手計算で予想 → シミュレーションで確認」する。

実行: リポジトリのルートで  python learn/step2_open_loop.py

使う API（Step 1 のものに加えて）:
    robot.reset()                  # 初期状態に戻す（高さ z=0.1 m、速度 0、時刻 0）
    data.qpos[2] = 1.0             # 高さを直接書き換える（qpos = [x, y, z, qw, qx, qy, qz]）
    mujoco.mj_forward(model, data) # qpos を書き換えたら呼ぶ（派生量を再計算する）
    robot.send_action(
        {"thrust1": f, "thrust2": f, "thrust3": f, "thrust4": f},
        robot_name="skydio_x2",
        n_substeps=1,              # この指令のまま物理を何コマ進めるか
    )                              # 戻り値 {"status": "success" or "error", ...}
    data.time                      # シミュレーション時刻 [s]
    data.qpos[2], data.qvel[2]     # 高さ z [m]、上下方向の速度 vz [m/s]
"""

import time
import mujoco  # noqa: F401
from strands_robots import Robot  # noqa: F401

THRUSTS = [3.0, 3.2495625, 3.5]  # 試す推力 [N/モーター]
DURATION = 1.0  # [s]


def main() -> None:
    # TODO 1: Robot を作る（try/finally で cleanup）
    robot = Robot(name="skydio_x2", mode="sim")
    try:

    # TODO 2: THRUSTS の各 f について次を行う
    #   a) reset() して、高さを 1.0 m に置き直す（地面から離して始めるため）
    #   b) 4つのモーターに f を与え、DURATION 秒ぶん物理を進める
    #      ヒント: 1コマ = timestep 秒。何回 send_action すれば 1 秒になる？
    #   c) 時刻・高さ z・速度 vz を表示する
        robot.open_viewer()
        for f in THRUSTS:
            robot.reset()
            robot.mj_data.qpos[2] = 1.0  # 高さを直接書き換える
            mujoco.mj_forward(robot.mj_model, robot.mj_data)  # 派生量を再計算する

            n_steps = int(DURATION / robot.mj_model.opt.timestep)
            for _ in range(n_steps):
                robot.send_action(
                    {"thrust1": f, "thrust2": f, "thrust3": f, "thrust4": f},
                    robot_name="skydio_x2",
                    n_substeps=1,
                )
                time.sleep(robot.mj_model.opt.timestep) 

            print(f"f={f} N/モーター: time={robot.mj_data.time:.3f} s, z={robot.mj_data.qpos[2]:.3f} m, vz={robot.mj_data.qvel[2]:.3f} m/s")
        input("Enter で終了")
    finally:
        robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

"""Step 4: ミキサー（「こう回したい」[T, τx, τy, τz] -> 4つの推力）

ゴール:
    逆行列で推力を計算し、モーターの上限・下限（0〜13 N）を超えたときに
    何が起きるかを確かめる。最後にシミュレーションで回る向きを確認する。

実行: リポジトリのルートで  python learn/step4_mixer.py

使う API:
    from step3_wrench_matrix import wrench_matrix   # Step 3 で自分で書いた関数を再利用
    np.linalg.inv(A)           # 逆行列
    A_inv @ w                  # 行列 × ベクトル
    np.clip(f, lo, hi)         # 範囲に切り詰める
    np.allclose(a, b)          # ほぼ等しいか
"""

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from strands_robots import Robot  # noqa: F401

np.set_printoptions(precision=4, suppress=True)

F_MIN, F_MAX = 0.0, 13.0  # モーター1つあたりの推力の範囲 [N]


def fix_yaw_gear(model) -> None:
    """Step 3 の TODO 5 で見つけた補正（thrust3, thrust4 の反トルクの符号を反転）。"""
    # TODO 1: Step 3 と同じ補正を書く
    for i in range(2, 4):
        model.actuator_gear[i, 5] *= -1


def mix(A, T, tau):
    """[T, τx, τy, τz] から 4つの推力を計算する。

    Returns:
        f        : 実際にモーターに入れる推力（F_MIN〜F_MAX に収めたもの）
        achieved : その f で実際に出る [T, τx, τy, τz]（= A @ f）
    """
    # TODO 2: 逆行列で f を計算 -> 範囲に切り詰め -> achieved を計算して返す
    w = np.array([T, tau[0], tau[1], tau[2]])
    A_inv = np.linalg.inv(A)
    f = A_inv @ w
    f_clipped = np.clip(f, F_MIN, F_MAX)
    achieved = A @ f_clipped
    return f_clipped, achieved


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        model, data = robot.mj_model, robot.mj_data
        fix_yaw_gear(model)
        mujoco.mj_forward(model, data)
        A = wrench_matrix(model, data)
        mg = 1.325 * 9.81  # ホバーに必要な合計推力 [N]

        # TODO 3: 次の指令それぞれについて、f と achieved を表示する。
        #   要求した [T, τx, τy, τz] と achieved が一致するかも表示する（np.allclose）。
        cases = {
            "hover": (mg, [0.0, 0.0, 0.0]),
            "roll +0.5": (mg, [0.5, 0.0, 0.0]),
            "yaw +0.1": (mg, [0.0, 0.0, 0.1]),
            "roll +3.0 (強すぎ)": (mg, [3.0, 0.0, 0.0]),
        }
        for name, (T, tau) in cases.items():
            f, achieved = mix(A, T, tau)
            print(f"{name}:")
            print("  f =", f)
            print("  achieved =", achieved)
            print("  allclose =", np.allclose(achieved, [T, tau[0], tau[1], tau[2]]))

        # TODO 4: シミュレーションで確認する
        #   高さ 1.0 m に置き、"roll +0.5" の f を 0.2 秒与え続けて、
        #   角速度 data.qvel[3:6]（機体から見た [ωx, ωy, ωz]）を表示する。
        #   ωx が正（roll がプラス方向に回る）になれば、ミキサーの符号は正しい。
        robot.reset()                                     # 初期状態に戻す（高さ 0.1 m、速度 0）
        data.qpos[2] = 1.0                       # 高さ z を 1.0 m にする
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        f, _ = mix(A, mg, [0.5, 0.0, 0.0])
        action = dict(zip(["thrust1", "thrust2", "thrust3", "thrust4"], f))  # actuator 名と推力を対応させる dict
        print("action =", action)


        for _ in range(int(0.2 / robot.mj_model.opt.timestep)):
            robot.send_action(action, robot_name="skydio_x2", n_substeps=1)
        print("qvel[3:6] =", data.qvel[3:6])
    finally:
        robot.cleanup()


if __name__ == "__main__":
    main()

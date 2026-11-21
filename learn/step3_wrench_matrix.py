"""Step 3: 4つの推力が「どの向きに、どれだけ回すか」を行列にする

ゴール:
    推力 [f1, f2, f3, f4] -> [T, τx, τy, τz] の 4x4 行列 A をモデルから計算し、
    rank を調べて、このモデルの問題を自分で見つけて直す。

実行: リポジトリのルートで  python learn/step3_wrench_matrix.py

使う API（Step 1, 2 のものに加えて）:
    model.actuator_trnid[i, 0]   # actuator i が力をかける site の番号
    data.site_xpos[site_id]      # その site のワールド座標 [x, y, z]
    data.xipos[body_id]          # body の重心のワールド座標
    model.actuator_gear[i]       # 6つの数 [fx, fy, fz, tx, ty, tz]（入力 1 N あたりの力とトルク）
    np.cross(r, F)               # 外積 r × F
    np.linalg.matrix_rank(A)     # 行列の rank
    np.column_stack([...])       # 列ベクトルを並べて行列にする

注意:
    data.site_xpos / data.xipos は mj_forward を呼んだ後の値を使うこと。
    reset 直後の機体は水平（傾きなし）なので、ワールド座標の差をそのまま
    機体から見た位置として使ってよい。
"""

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from strands_robots import Robot  # noqa: F401

np.set_printoptions(precision=4, suppress=True)


def wrench_matrix(model, data):
    """4x4 行列 A を返す。列 i = actuator i に 1 N 入れたときの [T, τx, τy, τz]。"""
    # TODO 1: 重心の位置 com を求める（body 名は "skydio_x2/x2"）
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "skydio_x2/x2")
    com = data.xipos[body_id]

    # TODO 2: 各 actuator i (0..3) について
    #   r   = site の位置 - 重心               （重心から見た推力の位置）
    #   F   = gear の前半3つ                    （1 N あたりの力ベクトル）
    #   tau = r × F  +  gear の後半3つ          （てこによるトルク + 反トルク）
    #   列  = [F の z 成分, tau の x, y, z]
    columns = []
    for i in range(4):
        site_id = model.actuator_trnid[i, 0]
        r = data.site_xpos[site_id] - com
        F = model.actuator_gear[i, :3]
        tau = np.cross(r, F) + model.actuator_gear[i, 3:6]
        columns.append([F[2], tau[0], tau[1], tau[2]])

    # TODO 3: 4つの列を並べて 4x4 行列にして返す
    return np.column_stack(columns)


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        model, data = robot.mj_model, robot.mj_data
        mujoco.mj_forward(model, data)

        # TODO 4: A を計算して表示し、rank を表示する
        #   各行（T, τx, τy, τz）の符号の並びを見比べて、気づいたことをメモする
        A = wrench_matrix(model, data)
        print("A =\n", A)
        rank = np.linalg.matrix_rank(A)
        print("rank =", rank)

        # TODO 5: （TODO 4 で問題に気づいてから）gear の 6 番目の値 = model.actuator_gear[i, 5]
        #   の符号を書き換えて、rank が 4 になるようにする。A と rank を再表示する。
        #   ヒント: 実機のクアッドコプターでは、対角にあるプロペラ同士が同じ向きに回る。
        for i in range(2, 4):
            model.actuator_gear[i, 5] *= -1  # 反トルクの符号を反転
        A = wrench_matrix(model, data)
        print("A (after fixing gear) =\n", A)
        rank = np.linalg.matrix_rank(A)
        print("rank (after fixing gear) =", rank)
    finally:
        robot.cleanup()


if __name__ == "__main__":
    main()

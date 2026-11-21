"""Step 1: Skydio X2 のモデルを読み込んで中身を調べる

ゴール:
    Strands Robots でシミュレーションを作り、MuJoCo のモデル情報から
    「ホバリングに必要な推力」を自分で計算できるようになる。

実行: リポジトリのルートで  python learn/step1_load_model.py

使う API（必要なものだけ）:
    from strands_robots import Robot
    robot = Robot(name="skydio_x2", mode="sim")   # シミュレーションを作る
    robot.mj_model     # MjModel: 変わらない情報（質量・形・actuator など）
    robot.mj_data      # MjData : 変わる情報（位置・速度・時刻・ctrl など）
    robot.cleanup()    # 終了処理（必ず finally で呼ぶ）

    model.opt.timestep, model.opt.gravity
    model.nq, model.nv, model.nu
    model.actuator_ctrlrange[i]             # actuator i の入力範囲
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)   # 番号 -> 名前
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "skydio_x2/x2")  # 名前 -> 番号
    model.body_subtreemass[body_id]         # その body 以下の質量の合計 [kg]
"""

import mujoco  # noqa: F401  (TODO で使う)
from strands_robots import Robot  # noqa: F401


def main() -> None:
    # TODO 1: Robot を作り、try/finally で必ず cleanup() されるようにする
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        


    # TODO 2: 次を表示する
    #   - timestep（物理計算の刻み）[s]
    #   - nq（位置の変数の数）、nv（速度の変数の数）、nu（actuator の数）
        print(f"timestep: {robot.mj_model.opt.timestep}")
        print(f"nq: {robot.mj_model.nq}, nv: {robot.mj_model.nv}, nu: {robot.mj_model.nu}")

    # TODO 3: 全 actuator について「番号・名前・ctrlrange」を表示する
        for i in range(robot.mj_model.nu):
            actuator_name = mujoco.mj_id2name(robot.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            ctrl_range = robot.mj_model.actuator_ctrlrange[i]
            print(f"actuator {i}: name={actuator_name}, ctrlrange={ctrl_range}")

    # TODO 4: 機体の質量 m [kg] を取得し、ホバリングに必要な
    #   「1つのモーターあたりの推力」[N] を計算して表示する
    #   ヒント: 4つのモーターの推力の合計が重力 m*g と釣り合えば浮いたまま
        body_id = mujoco.mj_name2id(robot.mj_model, mujoco.mjtObj.mjOBJ_BODY, "skydio_x2/x2")
        mass = robot.mj_model.body_subtreemass[body_id]
        g = robot.mj_model.opt.gravity[2]  # 重力加速度 [m/s^2] (z軸方向)
        thrust_per_motor = (mass * -g) / 4  # 4つのモーターで支える
        print(f"機体の質量: {mass} kg, ホバリングに必要な1つのモーターあたりの推力: {thrust_per_motor} N")

    finally:
        robot.cleanup()

if __name__ == "__main__":
    main()

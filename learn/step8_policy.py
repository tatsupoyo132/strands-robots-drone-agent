"""Step 8: 制御器を Strands Robots の Policy にして run_policy で動かす

ゴール:
    Step 7 の compute_thrusts を Strands Robots の Policy として包み、
    自分で書いていた制御ループを robot.run_policy() に任せる。
    結果が Step 7（yaw=0 で 6 秒後に目標まで 0.007 m）と一致することを確認する。

実行: リポジトリのルートで  python learn/step8_policy.py

Policy に必要なもの（strands_robots.policies.Policy を継承）:
    set_robot_state_keys(self, keys)     # run_policy の開始時に actuator 名 ["thrust1", ...] が渡される
    get_actions(self, observation_dict, instruction, **kwargs) -> list[dict]
                                         # 観測 -> [ {actuator 名: 値} ] （リストの長さ 1 でよい）
    provider_name (property)             # Policy の名前（表示用）
    requires_images (property)           # カメラ画像が必要か（TODO 1 の Q を参照）

PolicyRunner が毎ステップやること:
    observation = robot.get_observation()      # {"base_pos", "base_quat", "base_lin_vel", "base_ang_vel"}
    actions = policy.get_actions(observation, instruction)
    robot.send_action(actions[0], n_substeps=control_substeps)

robot.run_policy の主な引数:
    robot_name="skydio_x2", policy_object=<Policy>, n_steps=<最大ステップ数>,
    control_frequency=<制御周波数 Hz>, control_substeps=<1 ステップの物理コマ数>,
    action_horizon=1,             # 毎ステップ観測し直す
    fast_mode=True,               # 実時間を待たずに最速で回す（False だと実時間ペース）
    stop_when=<関数(sim) -> bool>  # True を返したら途中で終了（省略可）
"""

import math  # noqa: F401
import types  # noqa: F401

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear  # noqa: F401
from step7_position import compute_thrusts  # noqa: F401
from strands_robots import Robot  # noqa: F401
from strands_robots.policies import Policy  # noqa: F401

TARGET = np.array([2.0, 1.0, 1.5])
YAW_REF = 0.0
DURATION = 6.0
VIEWER = True


class FlightPolicy(Policy):
    """Step 7 の制御器を Strands Robots の Policy にしたもの。"""

    def __init__(self, A, target, yaw_ref):
        # TODO 1: A, target, yaw_ref と、actuator 名を入れる変数を保存する
        self.A = A
        self.target = target
        self.yaw_ref = yaw_ref
        self.actuator_names = []

    def set_robot_state_keys(self, robot_state_keys):
        # TODO 1: actuator 名のリストを保存する
        self.actuator_names = robot_state_keys

    @property
    def provider_name(self) -> str:
        return "learn_flight"

    @property
    def requires_images(self) -> bool:
        # TODO 1: Q. ここが True だと何が起きる？（既定値は True）
        return False

    def get_actions(self, observation_dict, instruction, **kwargs):
        # TODO 2: 観測 -> 推力
        #   compute_thrusts(data, ...) は data.qpos / data.qvel を読む関数だった。
        #   観測から qpos・qvel と同じ並びの配列を作り、
        #   types.SimpleNamespace(qpos=..., qvel=...) を data の代わりに渡す。
        #     qpos = [base_pos(3), base_quat(4)]
        #     qvel = [base_lin_vel(3), base_ang_vel(3)]
        #   返り値は [ {actuator 名: 推力, ...} ]（float に変換しておく）
        #
        #   注: Policy の get_actions は本来 async def だが、PolicyRunner は普通の def も受け付ける。
        #       async にすると毎ステップ event loop を作る分だけ遅くなるので、ここでは普通の def にする。
        qpos = np.concatenate([observation_dict["base_pos"], observation_dict["base_quat"]])
        qvel = np.concatenate([observation_dict["base_lin_vel"], observation_dict["base_ang_vel"]])
        data = types.SimpleNamespace(qpos=qpos, qvel=qvel)
        thrusts = compute_thrusts(data, self.A, self.target, self.yaw_ref)
        return [{name: float(thrust) for name, thrust in zip(self.actuator_names, thrusts)}]


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        model, data = robot.mj_model, robot.mj_data
        fix_yaw_gear(model)
        mujoco.mj_forward(model, data)
        A = wrench_matrix(model, data)
        if VIEWER:
            robot.open_viewer()

        # TODO 3: 高度 1 m・水平・静止にリセットし、run_policy で DURATION 秒飛ばす
        #   Step 5〜7 と同じく、毎コマ（timestep ごと）制御するので
        #   control_frequency = 1 / timestep、control_substeps = 1
        #   n_steps = DURATION 秒ぶんのステップ数
        #   fast_mode は VIEWER のとき False（実時間ペース）、それ以外は True
        #   戻り値 res の status を確認し、最終位置と目標までの距離を表示する
        robot.reset()
        data.qpos[2] = 1.0  # 高度 1 m
        mujoco.mj_forward(model, data)
        policy = FlightPolicy(A, TARGET, YAW_REF)
        res = robot.run_policy(
            policy_object=policy,
            n_steps=round(DURATION / model.opt.timestep),
            control_frequency=1 / model.opt.timestep,
            control_substeps=1,
            fast_mode=not VIEWER,
        )
        if res["status"] != "success":
            raise RuntimeError(f"run_policy failed: {res}")
        final_pos = data.qpos[0:3]
        distance_to_target = np.linalg.norm(final_pos - TARGET)
        print(f"最終位置: {final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}")
        print(f"目標までの距離: {distance_to_target:.3f} m")

        # TODO 4: もう一度リセットし、今度は stop_when で「到着したら止める」
        #   到着 = 目標まで 0.1 m 未満 かつ 速さ 0.15 m/s 未満
        #   止まった時刻・目標までの距離・stop_when が呼ばれた回数を表示する
        #   （res["content"][0]["text"] も表示してみる）
        robot.reset()
        data.qpos[2] = 1.0  # 高度 1 m
        mujoco.mj_forward(model, data)
        calls = 0
        
        def arrived(sim):
            nonlocal calls
            calls += 1
            pos = sim.mj_data.qpos[0:3]
            vel = sim.mj_data.qvel[0:3]
            return np.linalg.norm(pos - TARGET) < 0.1 and np.linalg.norm(vel) < 0.15
        
        res = robot.run_policy(
            policy_object=policy,
            n_steps=round(DURATION / model.opt.timestep),
            control_frequency=1 / model.opt.timestep,
            control_substeps=1,
            fast_mode=not VIEWER,
            stop_when=arrived,
        )
        if res["status"] != "success":
            raise RuntimeError(f"run_policy failed: {res}")

        info = res["content"][1]["json"]
        final_pos = data.qpos[0:3]
        distance_to_target = np.linalg.norm(final_pos - TARGET)
        print(f"止まった時刻: {data.time:.3f} s")
        print(f"目標までの距離: {distance_to_target:.3f} m")
        print(f"stop_when が呼ばれた回数: {calls}")
        print(f"実行したステップ数: {info['steps_used']}")
        print(f"止まった理由: {info['stopped_reason']}")
        print(f"res['content'][0]['text']: {res['content'][0]['text']}")

        if VIEWER:
            input("Enter で終了")
    finally:
        if VIEWER:
            robot.close_viewer()
        robot.cleanup()


if __name__ == "__main__":
    main()

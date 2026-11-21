"""Step 9a: Agent 用のツールを作る（LLM はまだ使わない）

ゴール:
    get_drone_state / move_to / land の 3 つのツールを Strands の @tool で作り、
    自分のコードから直接呼んで「離陸 -> (2, 1, 1.5) へ移動 -> 着陸」を成功させる。
    （Step 9b で、同じツールを Agent に渡す）

実行: リポジトリのルートで  python learn/step9a_tools.py

@tool の使い方:
    from strands import tool

    @tool
    def move_to(x: float, y: float, z: float) -> dict:
        \"\"\"ここに書いた説明文が、そのまま LLM への「ツールの説明」になる。

        Args:
            x: 引数の説明も LLM に渡される
        \"\"\"
        ...
        return {"status": "success", "content": [{"json": {...結果...}}]}

    - 型ヒント（x: float）から、LLM に渡す引数の型が自動で作られる
    - 戻り値を {"status": "success" or "error", "content": [{"json": ...}]} の形にすると、
      Strands はそれをそのまま「ツールの実行結果」として LLM に返す
    - @tool を付けた関数も、普通の関数として直接呼べる: move_to(0, 0, 1)
"""

import time
import threading

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear  # noqa: F401
from step6_attitude import quat_to_rpy  # noqa: F401
from step8_policy import FlightPolicy  # noqa: F401
from strands import tool  # noqa: F401
from strands_robots import Robot  # noqa: F401

ARRIVE_DIST = 0.1  # [m]
ARRIVE_SPEED = 0.15  # [m/s]
ARRIVE_HOLD = 0.5  # この時間続けて満たしたら到着 [s]
LAND_SPEED = 0.3  # [m/s]
TIMEOUT = 20.0  # 1 回の move_to / land の上限 [s]
YAW_REF = 0.0
VIEWER = True


class LandPolicy(FlightPolicy):
    """目標高度を LAND_SPEED でゆっくり下げながら飛ぶ Policy（Step 7b の ramp）。

    TODO 1: get_actions を上書きする。
      毎ステップ self.target の z を LAND_SPEED * dt だけ下げ（z_final より下には下げない）、
      あとは親クラス（FlightPolicy）の get_actions を呼ぶ: super().get_actions(...)
      dt と z_final は __init__ で受け取って保存する。
    """
    def __init__(self, A, target, yaw_ref, dt, z_final=-0.2):
        super().__init__(A, target, yaw_ref)
        self.dt = dt
        self.z_final = z_final

    def get_actions(self, observation_dict, instruction, **kwargs):
        # TODO 1: self.target[2] を LAND_SPEED * dt だけ下げる（z_final より下には下げない）
        self.target[2] = max(self.target[2] - LAND_SPEED * self.dt, self.z_final)
        # あとは親クラスの get_actions を呼ぶ
        return super().get_actions(observation_dict, instruction, **kwargs)

def make_tools(robot, A, on_call=None) -> list:
    """robot と A を「覚えた」ツール関数を作って返す。

    関数の中で関数を定義すると、内側の関数は外側の変数（robot, A）を使える（クロージャ）。
    LLM がツールを呼ぶときに robot や A を渡さなくて済むようにするための形。
    """
    model, data = robot.mj_model, robot.mj_data
    dt = model.opt.timestep

    def state_dict() -> dict:
        """今の状態を、LLM に渡しやすい形（普通の数値・丸めたリスト）にまとめる。"""
        # TODO 2: 位置 [m]、速度 [m/s]、roll/pitch/yaw [deg]、接地しているか（data.ncon > 0）を
        #   dict にして返す。numpy の値は float() や round() で普通の数値にしておく。
        rpy = np.degrees(quat_to_rpy(data.qpos[3:7]))
        return {
            "position": [float(round(data.qpos[0], 2)), float(round(data.qpos[1], 2)), float(round(data.qpos[2], 2))],
            "velocity": [float(round(data.qvel[0], 2)), float(round(data.qvel[1], 2)), float(round(data.qvel[2], 2))],
            "attitude": [float(round(rpy[0], 2)), float(round(rpy[1], 2)), float(round(rpy[2], 2))],
            "on_ground": bool(data.ncon > 0)
        }

    def fly(policy, done) -> dict:
        """policy で飛び、done(data) が ARRIVE_HOLD 秒続いたら止める。結果を dict で返す。"""
        # TODO 3: Step 8 の TODO 4 と同じく run_policy + stop_when。
        #   - stop_when の中で「done(data) が続いている時間」を数え、ARRIVE_HOLD 以上で True
        #   - n_steps は TIMEOUT 秒ぶん
        #   - 戻り値の stopped_reason が "predicate" なら成功、それ以外（時間切れ）なら失敗
        #   - 返す dict の例: {"status": "success", "message": "...", "elapsed_s": ..., "state": state_dict()}
        t0 = data.time
        held = 0.0
        def stop_when(sim):
            nonlocal held
            held = held + dt if done(data) else 0.0    # 満たしている間だけ加算し、崩れたら 0 に戻す
            return held >= ARRIVE_HOLD

        
        n_steps = int(TIMEOUT / dt)
        res = robot.run_policy(
            robot_name="skydio_x2",
            policy_object=policy,
            n_steps=n_steps,
            control_frequency=1 / dt,
            control_substeps=1,
            action_horizon=1,
            fast_mode=not VIEWER,
            stop_when=stop_when
        )
        if res["status"] != "success":
            raise RuntimeError(f"run_policy failed: {res}")
        info = res["content"][1]["json"]
        return {
            "status": "success" if info["stopped_reason"] == "predicate" else "error",
            "message": f"stopped_reason={info['stopped_reason']}, steps_used={info['steps_used']}",
            "elapsed_s": data.time - t0,
            "state": state_dict()
        }

    @tool
    def get_drone_state() -> dict:
        """ドローンの現在の状態を取得する。

        位置 [x, y, z]（メートル、z が上、地面は z=0）、速度、姿勢（度）、接地しているかを返す。
        """
        # TODO 4: state_dict() を ToolResult の形で返す
        if on_call:
            on_call({
                "name": "get_drone_state",
                "input": {},
                "output": state_dict(),
                "start_time": data.time,
                "end_time": data.time
            })
        return {"status": "success", "content": [{"json": state_dict()}]}

    @tool
    def move_to(x: float, y: float, z: float) -> dict:
        """ドローンを目標地点へ移動させ、到着して止まるまで待つ。

        地上にいるときは、同じ x, y で z を上げれば離陸になる。

        Args:
            x: 目標の x 座標 [m]
            y: 目標の y 座標 [m]
            z: 目標の高さ [m]（0.2 以上）
        """
        # TODO 5: FlightPolicy で fly() し、結果を ToolResult の形で返す
        #   到着判定 done(data): 目標まで ARRIVE_DIST 未満 かつ 速さ ARRIVE_SPEED 未満
        #   失敗したら status を "error" にする
        target = np.array([x, y, z], dtype=np.float64)
        policy = FlightPolicy(A, target, YAW_REF)
        def done(data):
            pos = data.qpos[0:3]
            vel = data.qvel[0:3]
            return np.linalg.norm(pos - target) < ARRIVE_DIST and np.linalg.norm(vel) < ARRIVE_SPEED
        res = fly(policy, done)
        if on_call:
            on_call({
                "name": "move_to",
                "input": {"x": x, "y": y, "z": z},
                "output": res,
                "start_time": data.time - res["elapsed_s"],
                "end_time": data.time
            })
        return {"status": res["status"], "content": [{"json": res}]}

    @tool
    def land() -> dict:
        """今いる x, y の真下に、ゆっくり着陸してモーターを止める。"""
        # TODO 6: LandPolicy（目標 z_final = -0.2）で fly() する
        #   到着判定 done(data): 接地している かつ |vz| < 0.1
        #   成功したら、Step 7b と同じく推力 0 を 0.5 秒送ってモーターを止める
        target = np.array([robot.mj_data.qpos[0], robot.mj_data.qpos[1], robot.mj_data.qpos[2]], dtype=np.float64)
        policy = LandPolicy(A, target, YAW_REF , dt=dt, z_final=-0.2)
        def done(data):
            return data.ncon > 0 and abs(data.qvel[2]) < 0.1
        res = fly(policy, done)
        if res["status"] != "success":
            res["status"] = "error"
            res["message"] = f"land failed: {res['message']}"
        else:
            # モーター停止
            for _ in range(round(0.5 / dt)):
                send_res = robot.send_action([0.0, 0.0, 0.0, 0.0], robot_name="skydio_x2")
                if send_res["status"] != "success":
                    raise RuntimeError(f"send_action failed: {send_res}")
                if VIEWER:
                    time.sleep(dt)
        if on_call:
            on_call({
                "name": "land",
                "input": {},
                "output": res,
                "start_time": data.time - res["elapsed_s"],
                "end_time": data.time
            })
        return {"status": res["status"], "content": [{"json": res}]}

    return [get_drone_state, move_to, land]


def main() -> None:
    robot = Robot(name="skydio_x2", mode="sim")
    try:
        fix_yaw_gear(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        A = wrench_matrix(robot.mj_model, robot.mj_data)
        if VIEWER:
            before = set(threading.enumerate())
            robot.open_viewer()
            viewer_threads = [t for t in threading.enumerate() if t not in before]

        robot.reset()
        robot.mj_data.qpos[2] = 0.0  # 地上から開始
        mujoco.mj_forward(robot.mj_model, robot.mj_data)

        get_drone_state, move_to, land = make_tools(robot, A)

        # TODO 7: LLM の代わりに、自分でツールを順番に呼ぶ（固定ルール方式）
        #   get_drone_state -> move_to(0, 0, 1.0) -> move_to(2, 1, 1.5) -> land -> get_drone_state
        #   それぞれの戻り値を表示する
        print(get_drone_state())
        print(move_to(0, 0, 1.0))
        print(move_to(2, 1, 1.5))
        print(land())
        print(get_drone_state())
    finally:
        if VIEWER:
            robot.close_viewer()
            for t in viewer_threads:
                t.join(timeout=5) 
        robot.cleanup()


if __name__ == "__main__":
    main()

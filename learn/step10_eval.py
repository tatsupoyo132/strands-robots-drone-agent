"""Step 10: ログと評価

ゴール:
    1 試行 = 1 つの JSONL ファイルに「何を指示し、何が返ってきたか」を記録し、
    ツールの履歴と最終状態だけから成否を自動で判定する。
    固定ルール方式（rule）と Agent 方式（agent）を同じ形式で記録・評価する。

実行: リポジトリのルートで
    python learn/step10_eval.py --mode rule --trials 3     # Bedrock を使わない
    python learn/step10_eval.py --mode agent --trials 1    # Bedrock を 1 回使う（料金に注意）

準備（TODO 0）: step9a_tools.py の make_tools を、ツールが呼ばれるたびに記録できるようにする
    def make_tools(robot, A, on_call=None) -> list:
    各ツール（get_drone_state / move_to / land）の中で、結果を返す直前に
        if on_call:
            on_call(ツール名, 入力の dict, 結果の json 部分, 開始時の data.time, 終了時の data.time)
    を呼ぶ。on_call=None のときは今までどおり動く（Step 9a / 9b が壊れないこと）。

JSONL ファイルの中身（1 行 = 1 イベント）の例:
    {"type": "run_start", "run_id": "...", "mode": "rule", "mission": {...}, "time": "..."}
    {"type": "tool_call", "index": 1, "name": "move_to", "input": {...}, "output": {...},
     "sim_time_start": 0.0, "sim_time_end": 2.506}
    {"type": "run_end", "evaluation": {...}}
"""
import threading
import argparse  # noqa: F401
import json  # noqa: F401
import uuid  # noqa: F401
from datetime import datetime  # noqa: F401
from pathlib import Path  # noqa: F401

import mujoco  # noqa: F401
import numpy as np  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear  # noqa: F401
from step9a_tools import make_tools  # noqa: F401
from strands_robots import Robot  # noqa: F401

VIEWER = True
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"  # リポジトリの logs/（git 管理外）
LOG_DIR.mkdir(parents=True, exist_ok=True)

MISSION = {
    "takeoff": [0.0, 0.0, 1.0],
    "target": [2.0, 1.0, 1.5],
    "reach_tol": 0.1,  # move_to の到着判定と同じ [m]
    "land_xy_tol": 0.15,  # 着陸位置の許容誤差（目標の真下から）[m]
}


class RunLogger:
    """1 試行ぶんのログを JSONL ファイルに書く。"""

    def __init__(self, mode: str):
        # TODO 1: run_id（例: 時刻 + mode + uuid の先頭 6 文字）を作り、
        #   LOG_DIR / f"{run_id}.jsonl" を書き込みモードで開く（フォルダがなければ作る）
        self.run_id = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{mode}_{str(uuid.uuid4())[:6]}"
        self.file = (LOG_DIR / f"{self.run_id}.jsonl").open("w")

    def event(self, type_: str, **fields) -> None:
        # TODO 1: {"type": type_, "run_id": ..., **fields} を JSON にして 1 行書く。
        #   日本語をそのまま書くために ensure_ascii=False。書いたらすぐ flush() する（途中で落ちても残るように）
        json.dump({"type": type_, "run_id": self.run_id, **fields}, self.file, ensure_ascii=False)
        self.file.write("\n")
        self.file.flush()

    def close(self) -> None:
        # TODO 1: ファイルを閉じる
        self.file.close()


def evaluate(history: list[dict], final_pos: np.ndarray) -> dict:
    """ツールの履歴と最終位置だけから成否を判定する（LLM の返事は使わない）。

    history の各要素: {"index", "name", "input", "output", "sim_time_start", "sim_time_end"}

    TODO 2: 次の判定項目をそれぞれ True/False で求め、すべて True なら成功。
      - "no_error"   : output の status が error のツール呼び出しが 1 つもない
      - "took_off"   : 最初に成功した move_to の到着位置が MISSION["takeoff"] から reach_tol 以内
      - "reached"    : 成功した move_to のどれかの到着位置が MISSION["target"] から reach_tol 以内
      - "landed"     : 最後のツール呼び出し（get_drone_state を除く）が land で、status が success
      - "land_xy_ok" : final_pos の x, y が target の x, y から land_xy_tol 以内
      到着位置は output["state"]["position"] にある（Step 9a の fly() が返したもの）。
    返す dict の例:
      {"success": bool, "checks": {...}, "tool_calls": 回数, "sim_time_s": 合計飛行時間, "land_xy_error_m": ...}
    """
    moves_ok = [
        c for c in history
        if c["name"] == "move_to" and c["output"].get("status") == "success"
    ]

    def near(call, point) -> bool:
        """その move_to の到着位置が point から reach_tol 以内か。"""
        pos = np.array(call["output"]["state"]["position"])
        return bool(np.linalg.norm(pos - np.array(point)) < MISSION["reach_tol"])
    
    actions = [c for c in history if c["name"] != "get_drone_state"]
    checks = {
        "no_error": all(call["output"].get("status") != "error" for call in history),
        "took_off": len(moves_ok) > 0 and near(moves_ok[0], MISSION["takeoff"]),
        "reached": any(near(c, MISSION["target"]) for c in moves_ok),
        "landed": (
        len(actions) > 0
        and actions[-1]["name"] == "land"
        and actions[-1]["output"].get("status") == "success"
        ),
        "land_xy_ok": bool(np.linalg.norm(final_pos[0:2] - np.array(MISSION["target"][0:2])) < MISSION["land_xy_tol"]),
    }
    success = all(checks.values())
    tool_calls = len(history)
    sim_time_s = sum(call["end_time"] - call["start_time"] for call in history)
    land_xy_error_m = np.linalg.norm(final_pos[0:2] - np.array(MISSION["target"][0:2]))
    return {
        "success": success,
        "checks": checks,
        "tool_calls": tool_calls,
        "sim_time_s": sim_time_s,
        "land_xy_error_m": land_xy_error_m,
    }


def run_rule(tools) -> None:
    """固定ルール方式: Step 9a と同じ順番でツールを呼ぶ。"""
    get_drone_state, move_to, land = tools
    # TODO 3: get_drone_state -> move_to(takeoff) -> move_to(target) -> land
    #   途中で status が error になったら、そこで止める
    res = get_drone_state()
    if res["status"] != "success":
        return
    res = move_to(*MISSION["takeoff"])
    if res["status"] != "success":
        return
    res = move_to(*MISSION["target"])
    if res["status"] != "success":
        return
    res = land()
    if res["status"] != "success":
        return
    return


def run_agent(tools) -> None:
    """Agent 方式: Step 9b と同じ Agent に INSTRUCTION を 1 回だけ実行させる。"""
    from step9b_agent import INSTRUCTION, MODEL_ID, SYSTEM_PROMPT
    from strands import Agent

    # TODO 4: Agent を作り（callback_handler=None）、INSTRUCTION を実行する
    agent = Agent(
        model=MODEL_ID,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        callback_handler=None,
    )
    result = agent(INSTRUCTION)
    print(f"Agent の最終返事: {result}")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "agent"], default="rule")
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args()

    robot = Robot(name="skydio_x2", mode="sim")
    try:
        fix_yaw_gear(robot.mj_model)
        mujoco.mj_forward(robot.mj_model, robot.mj_data)
        A = wrench_matrix(robot.mj_model, robot.mj_data)
        if VIEWER:
            before = set(threading.enumerate())
            robot.open_viewer()
            viewer_threads = [t for t in threading.enumerate() if t not in before]

        for trial in range(1, args.trials + 1):
            # TODO 5: 1 試行の流れ
            #   a) reset して地上 (0, 0, 0) に置く
            #   b) RunLogger を作り、run_start を記録（mode, trial, MISSION）
            #   c) history = [] と、ツール呼び出しを history に追加しつつ logger に "tool_call" として書く
            #      on_call 関数を作り、make_tools(robot, A, on_call) でツールを作る
            #   d) mode に応じて run_rule / run_agent を実行
            #   e) evaluate(history, 最終位置) で判定し、run_end を記録して close
            #   f) 判定結果とログファイルのパスを表示する
            robot.reset()
            robot.mj_data.qpos[2] = 0.0
            mujoco.mj_forward(robot.mj_model, robot.mj_data)
            logger = RunLogger(mode=args.mode)
            logger.event("run_start", mode=args.mode, trial=trial, mission=MISSION)
            history = []
            def on_call(tool_call):
                history.append(tool_call)
                logger.event("tool_call", **tool_call)
            tools = make_tools(robot, A, on_call=on_call)
            if args.mode == "rule":
                run_rule(tools)
            elif args.mode == "agent":
                run_agent(tools)
            final_pos = robot.mj_data.qpos[0:3].copy()
            evaluation = evaluate(history, final_pos)
            logger.event("run_end", evaluation=evaluation)
            logger.close()
            print(f"Trial {trial}: evaluation={evaluation}, log_file={logger.file.name}")
            
    finally:
        if VIEWER:
            robot.close_viewer()
            for t in viewer_threads:
                t.join(timeout=5) 
        robot.cleanup()


if __name__ == "__main__":
    main()

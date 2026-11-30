"""Run the goal-point mission through a Strands Agent.

The agent only has the high-level tools (get_drone_state, move_to, land,
reset_simulation). Each trial uses a fresh agent and the same reset state,
and writes logs/<run_id>.jsonl including the agent's messages.

Requires AWS credentials with Bedrock access.

Usage: python scripts/run_agent_mission.py [--trials 3] [--viewer] [--model MODEL_ID] [--max-calls 20]
Exit code 0 only if all trials pass.
"""

import argparse
import sys
import time

from strands import Agent
from strands.tools.executors import SequentialToolExecutor

from drone_agent.commands import DroneCommands
from drone_agent.flight import FlightConfig, FlightSession
from drone_agent.harness import run_trial
from drone_agent.logger import RunLogger
from drone_agent.mission import GoalMission
from drone_agent.report import format_trial
from drone_agent.tools import make_tools

DEFAULT_MODEL = "global.amazon.nova-2-lite-v1:0"


def system_prompt(c: FlightConfig) -> str:
    return f"""\
あなたはシミュレーション上のドローン（Skydio X2）のミッション担当オペレーターです。
姿勢制御や推力は自動の Flight Controller が担当します。あなたはツールで高レベルの指示だけを出します。

座標系: 単位はメートル。z が上向きで、地面は z=0。yaw は度で、0 が +x 方向。
飛行可能な目標範囲: x, y は [-{c.target_xy_limit}, {c.target_xy_limit}]、z は [{c.target_z_min}, {c.target_z_max}]。
move_to の時間制限は、移動距離と速度の上限から決まる（ツールの説明を参照）。

地図: get_drone_state・move_to・land の結果には map が付く。map.obstacles は、機体のセンサーで今までに見えた
障害物を箱（min と max の角の座標 [x, y, z]、単位 m、move_to と同じ座標系）で表したもの。まだ見ていない場所に
障害物があるかもしれない。機体は移動中に近くの障害物を自分で避けるが、壁のように大きな物は回り込めずに
止まる（obstacle_stop）ことがある。

ルール:
- 最初に get_drone_state で現在の状態と地図を確認すること。
- ツールは1回に1つずつ呼び、結果の status を確認してから次の行動を決めること。
- 離陸するときは、現在の x, y のまま move_to で高度を上げること。
- 経由点は、map に載っている障害物を突き抜けない線になるように決めること。
- move_to が success 以外を返したら、結果の message・final_state・map を確認し、計画を見直すこと。
- collision / control_error / out_of_bounds の後は、reset_simulation しないと操作できない。
- ミッションが完了したら、実行した内容と最終状態を簡潔に報告すること。
"""


def make_executor(model: str, prompt: str, instruction: str):
    def execute(commands: DroneCommands, logger: RunLogger) -> dict:
        agent = Agent(
            model=model,
            tools=make_tools(commands),
            system_prompt=prompt,
            tool_executor=SequentialToolExecutor(),
            callback_handler=None,
        )
        commands.on_budget_exhausted = lambda: agent.cancel(
            message="tool call budget exhausted", after_current_tools=True
        )
        wall0 = time.perf_counter()
        try:
            result = agent(instruction)
        except Exception:
            logger.event("agent", messages=agent.messages, wall_s=round(time.perf_counter() - wall0, 2))
            raise
        wall = round(time.perf_counter() - wall0, 2)
        logger.event(
            "agent",
            final_text=str(result),
            stop_reason=result.stop_reason,
            usage=result.metrics.accumulated_usage,
            cycles=result.metrics.cycle_count,
            wall_s=wall,
            messages=agent.messages,
        )
        print(f"  agent ({result.stop_reason}, {wall}s): {str(result).strip()[:200]}")
        return {"wall_time_s": wall, "agent_stop_reason": result.stop_reason}

    return execute


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer and run in real time")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-calls", type=int, default=20, help="tool call budget per trial")
    args = ap.parse_args()

    mission = GoalMission()
    session = FlightSession(viewer=args.viewer)
    prompt = system_prompt(session.cfg)
    execute = make_executor(args.model, prompt, mission.instruction())
    passed = 0
    try:
        print(f"model={args.model}  mission={mission.to_dict()}")
        for i in range(1, args.trials + 1):
            print(f"\n--- trial {i} ---")
            evaluation, commands, log_path = run_trial(
                session,
                mission,
                "agent",
                execute,
                max_calls=args.max_calls,
                trial=i,
                model=args.model,
                system_prompt=prompt,
                instruction=mission.instruction(),
            )
            passed += evaluation["success"]
            print(format_trial(i, evaluation, commands, log_path))
    finally:
        if args.viewer and sys.stdin.isatty():
            input("\nPress Enter to close the viewer...")
        session.close()
    print(f"\nRESULT: {passed}/{args.trials} passed")
    return 0 if passed == args.trials else 1


if __name__ == "__main__":
    sys.exit(main())

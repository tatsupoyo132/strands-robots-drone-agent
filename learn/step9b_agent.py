"""Step 9b: Step 9a のツールを Strands Agent に渡して、LLM に操縦させる

ゴール:
    「離陸して (2, 1, 1.5) へ行き、着陸して」と自然言語で頼み、
    LLM が自分でツールを選んで呼ぶ様子を agent.messages で確かめる。

!!! Bedrock を呼ぶので料金がかかります。実行は 1 回だけにしてください !!!
    （Step 9a のツールが正しく動くことを先に確認しておくこと）

実行: リポジトリのルートで  python learn/step9b_agent.py

使う API:
    from strands import Agent
    agent = Agent(
        model="global.amazon.nova-2-lite-v1:0",   # Bedrock のモデル ID
        tools=[...],                              # @tool を付けた関数のリスト
        system_prompt="...",                      # Agent の役割・ルール
    )
    result = agent("ここに指示を書く")            # LLM がツールを呼びながら考え、最後に返事をする
    str(result)                                   # 最後の返事（テキスト）
    agent.messages                                # 会話の履歴（ツール呼び出しと結果も入っている）
"""

import threading

import mujoco  # noqa: F401
from step3_wrench_matrix import wrench_matrix  # noqa: F401
from step4_mixer import fix_yaw_gear  # noqa: F401
from step9a_tools import make_tools  # noqa: F401
from strands import Agent  # noqa: F401
from strands_robots import Robot  # noqa: F401

VIEWER = True
MODEL_ID = "global.amazon.nova-2-lite-v1:0"
INSTRUCTION = "地上にいるドローンを、その場で真上に高度 1.0 m まで離陸させ、(x=2, y=1, z=1.5) へ移動し、到着したら着陸させてください。"

# TODO 1: システムプロンプトを書く（Agent の役割とルール）
#   入れるとよいこと:
#   - あなたは何者で、何をするのか（ドローンのオペレーター。制御は自動なので高レベルの指示だけ出す）
#   - 座標系と単位（メートル、z が上、地面は z=0）
#   - ツールの使い方のルール（最初に状態を確認する / 1 回に 1 つずつ呼ぶ / 結果の status を確認する）
#   - 失敗したときにどうするか
SYSTEM_PROMPT = """
あなたは、シミュレーション上のドローン（Skydio X2）を操縦するオペレーターです。
姿勢の安定化やモーターの制御は、自動の Flight Controller が行います。
あなたは、ツールを使って「どこへ行くか」「いつ着陸するか」という高レベルの指示だけを出します。

## 座標系
- 単位はメートル。x, y は水平方向、z は上向き（地面は z = 0）。
- 飛行してよい範囲: x, y は -4.0〜4.0、z は 0.2〜3.5。

## ツールの使い方のルール
1. 最初に必ず get_drone_state で現在の状態を確認すること。
2. ツールは 1 回に 1 つずつ呼び、結果の status を確認してから次の行動を決めること。
3. 離陸するときは、現在の x, y のまま move_to で高度だけを上げること。
4. 着陸は land を使うこと（move_to で z を 0 にしてはいけない）。

## 失敗したとき
- status が error のときは、get_drone_state で現在の位置を確認し、原因を考えてから行動すること。
- 同じ指示を 2 回試しても失敗する場合は、無理に続けず、その時点の状態と失敗の内容を報告すること。

## 最後に
- ミッションが終わったら、実行した手順と最終的な位置を簡潔に報告すること。
"""


def print_history(messages) -> None:
    """agent.messages から、ツール呼び出しとその結果を順番に表示する。

    messages は [{"role": "user" or "assistant", "content": [ブロック, ...]}, ...] のリスト。
    ブロックの種類:
        {"text": "..."}                                   LLM の文章
        {"toolUse": {"name": ..., "input": {...}}}         LLM がツールを呼んだ
        {"toolResult": {"status": ..., "content": [...]}}  ツールの結果（user 側のメッセージに入る）
    """
    # TODO 3: 各メッセージの各ブロックを見て、toolUse なら「ツール名と入力」、
    #   toolResult なら「status」を表示する。text なら先頭 100 文字を表示する。
    for msg in messages:
        role = msg["role"]
        for block in msg["content"]:
            if "text" in block:
                text = block["text"]
                print(f"[{role}] text: {text[:100]}")
            elif "toolUse" in block:
                tool_name = block["toolUse"]["name"]
                tool_input = block["toolUse"]["input"]
                print(f"[{role}] toolUse: {tool_name}, input: {tool_input}")
            elif "toolResult" in block:
                status = block["toolResult"]["status"]
                print(f"[{role}] toolResult: status={status}")
            else:
                print(f"[{role}] unknown block: {block}")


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
        robot.mj_data.qpos[2] = 0.0
        mujoco.mj_forward(robot.mj_model, robot.mj_data)

        # TODO 2: make_tools でツールを作り、Agent を作って INSTRUCTION を 1 回だけ実行する。
        #   最後の返事を表示し、print_history(agent.messages) で履歴を表示する。
        #   最後に robot.mj_data.qpos[0:3] で、本当に (2, 1) 付近に着陸したかも確認する。
        #   （LLM の返事を信じるのではなく、シミュレーションの状態で確かめる）
        tools = make_tools(robot, A)
        agent = Agent(
            model=MODEL_ID,
            tools=tools,
            system_prompt=SYSTEM_PROMPT
        )
        result = agent(INSTRUCTION)
        print(str(result))
        print_history(agent.messages)
        print(f"Final position: {robot.mj_data.qpos[0:3]}")
    finally:
        if VIEWER:
            robot.close_viewer()
            for t in viewer_threads:
                t.join(timeout=5) 
        robot.cleanup()


if __name__ == "__main__":
    main()

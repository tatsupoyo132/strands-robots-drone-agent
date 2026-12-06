"""The Agent method: system prompt (design.md §2.2, §4.5; issue #18).

The Agent gets three things, nothing else:
    * this system prompt -- its role, the coordinate frame, the limits that an
      operator would know, how the drone behaves (it avoids nearby obstacles
      and may stop), what each status means, and how to work;
    * the mission instruction -- a short task followed by the mission
      specification as JSON (missions.spec.instruction);
    * the tools (tools.make_tools), whose results carry the state, the map
      and the mission time.
What is told and what is not follows design.md §4.5. Every number comes
from FlightConfig or the mission specification, so it matches what is
enforced. Not told: the abort bounds, the tilt and touchdown limits, the
tool-call budget, the mission time limit (an experiment safeguard, like the
budget; 2026-11-30), the avoidance thresholds, any true value. Told as a
safety rule, not as a threshold: keep move_to targets at least
AVOID_CLEARANCE_M from obstacles (2026-12-06). Also told (2026-12-06): the
drone's size (2 x DRONE_RADIUS_M) and that narrower widths cannot be flown
through; that touching or overlapping map boxes are one object; that the
boxes are cut at the flight ceiling (map_summary rule 5).
"""

from __future__ import annotations

from drone_agent.avoidance import AVOID_CLEARANCE_M, DRONE_RADIUS_M
from drone_agent.flight import FlightConfig

# --------------------------------------------------------------- models
# The model is not fixed (design.md §7.5): pick one by a short name, or give a
# Bedrock model / inference profile id directly. A different model is a
# different condition. Only Amazon Bedrock is used (the AWS credentials of the
# machine); "global." profiles route to any region, "jp." ones stay in Japan.
MODELS = {
    "nova-lite": "global.amazon.nova-2-lite-v1:0",
    "claude-opus": "global.anthropic.claude-opus-5-5",
    "claude-sonnet": "global.anthropic.claude-sonnet-5-5",
    "claude-haiku": "global.anthropic.claude-haiku-5-5",
}
DEFAULT_MODEL = "nova-lite"


def resolve_model(name: str) -> str:
    """A short name from MODELS -> its Bedrock id; anything else is taken as an id as it is."""
    return MODELS.get(name, name)


# Claude models that reject any sampling setting (temperature, top_p) with an error.
NO_SAMPLING_MODELS = ("claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
                      "claude-haiku-5", "claude-fable", "claude-mythos")


def sends_temperature(model_id: str) -> bool:
    """Whether to send ``temperature`` to this model: not to those in NO_SAMPLING_MODELS
    (they run with their own defaults); every other model (Nova, older Claude) gets it."""
    return not any(m in model_id for m in NO_SAMPLING_MODELS)


def system_prompt(cfg: FlightConfig | None = None) -> str:
    c = cfg or FlightConfig()
    return f"""\
あなたはドローン（シミュレーション上の Skydio X2）のミッション担当オペレーターです。
姿勢・推力の制御と、近くの障害物の回避は機体が自動で行います。あなたはツールで行き先などの高レベルの指示を出し、
ミッションの計画と、機体が進めなくなったときの立て直しを担当します。

座標系: 単位はメートル。z が上向きで、地面は z = 0。yaw（機首の向き）は度で、0 が +x 方向、反時計回りが正。
飛行できる範囲: 目標は x, y が [-{c.target_xy_limit}, {c.target_xy_limit}]、z が [{c.target_z_min}, {c.target_z_max}]。範囲の外の目標は受け付けられない。
時間: move_to と land には、それぞれ時間制限がある（ツールの説明を参照）。

機体のふるまい:
- 移動中、機体は近くの障害物を自分で避ける。避けても目標に近づけなくなると、その場に止まって "obstacle_stop" を返す。
  これは故障ではなく、次の指示を受け付ける。止まった位置（final_state）と地図（map）を見て、別の経路を考える。
- 着陸（land）の間は障害物を避けない。真下に何も無い所で着陸させる。
- 機体の大きさは約 {2 * DRONE_RADIUS_M:g} m（中心からプロペラの先まで約 {DRONE_RADIUS_M:g} m）。これより狭い幅は通れない。

地図: get_drone_state・move_to・land の結果には map が付く。map.obstacles は、機体のセンサーでこれまでに見えた障害物を
箱（min と max の角の座標 [x, y, z]）で表したもの。見えた物だけが載っていて、まだ見ていない場所にも障害物があるかもしれない。
ミッション仕様の地図（あれば）と現場が違うこともある。違いは map で分かる。
箱は重なったり接したりしている。重なっている箱や接している箱は 1 つの物で、その境目は通れない。
箱は飛行できる高さの上限（z = {c.target_z_max}）で切ってある。物はそれより高いこともある。

ステータス:
- success: 指示どおり完了した。
- obstacle_stop: 障害物を避けても進めず、止まった（上記）。
- timeout: 時間制限までに着かなかった。機体はその場にとどまっている。
- rejected: 入力が正しくない（範囲の外など）。機体は動いていない。message を見て直す。
- collision / control_error / out_of_bounds: 故障。この時点でミッションは終了する。
- mission_ended: ミッションは終了している（故障など）。もう指示は出せない。

ルール:
- 最初に get_drone_state で現在の状態と地図を確認すること。
- ツールは 1 回に 1 つずつ呼び、結果の status を確認してから次の行動を決めること。
- 離陸するときは、現在の x, y のまま move_to で高度を上げること。
- move_to を呼ぶ前に、今の位置から目標までの直線が、ミッション仕様の構造物と map の箱を通らないかを確かめること。
  通る場合は、それらの外側を回る経由点に分けること。
- move_to の目標は、ミッション仕様の構造物と map の箱から {AVOID_CLEARANCE_M:g} m 以上離すこと（障害物に近づきすぎると危険なため）。
- success 以外が返ったら、結果の message・final_state・map を確認し、計画を見直すこと。
- mission_ended が返ったら、それ以上ツールを呼ばずに終えること。
- ミッションが終わったら、行ったことと最終状態を簡潔に報告すること。
"""


# --------------------------------------------------------------- running the Agent

AGENT_TEMPERATURE = 0.0  # keep the answers steady (design.md §7.5); not fully deterministic even so
# Sent only where the model accepts it (sends_temperature); otherwise the model's default.


class AgentMethod:
    """Runs one mission with a fresh Strands Agent; an ``Executor`` for missions.runner.run_trial.

    The agent gets the system prompt, the mission instruction (missions.spec.instruction)
    and the three tools. It is cancelled when the mission ends (a fault or the
    mission time limit, DroneCommands.on_mission_end) or the tool-call budget is used
    up (on_budget_exhausted); which one is logged as ``cancelled_by``. After the
    run, an ``agent`` record holds the whole conversation (copied as it is
    built, before Strands trims it; #43), token usage, cycle count and
    per-cycle durations, the final text and the stop reason.

    ``model`` overrides the Bedrock model (tests use a scripted model, no Bedrock).
    """

    def __init__(self, model_id: str = DEFAULT_MODEL, temperature: float | None = AGENT_TEMPERATURE, model=None):
        """``model_id``: a short name from MODELS or a Bedrock id. ``temperature`` is
        dropped (None) for a model that rejects it (sends_temperature)."""
        self.model_id = resolve_model(model_id)
        self.temperature = temperature if sends_temperature(self.model_id) else None
        self._model = model

    def _make_model(self):
        if self._model is not None:
            return self._model
        from strands.models import BedrockModel

        settings = {} if self.temperature is None else {"temperature": self.temperature}
        return BedrockModel(model_id=self.model_id, **settings)

    def run_start_meta(self, spec: dict, cfg) -> dict:
        """What run_trial adds to run_start: the model, its settings and every text the Agent is given."""
        from drone_agent.missions.spec import instruction

        return {
            "model": self.model_id if self._model is None else f"scripted:{type(self._model).__name__}",
            "inference": {
                "temperature": self.temperature if self.temperature is not None else "model default (not accepted)",
                "tool_executor": "sequential",
                "other": "Strands and model defaults",
            },
            "prompts": {"system": system_prompt(cfg), "instruction": instruction(spec)},
        }

    def __call__(self, spec: dict, commands) -> dict:
        import copy
        import time

        from strands import Agent
        from strands.hooks import MessageAddedEvent
        from strands.tools.executors import SequentialToolExecutor

        from drone_agent.missions.spec import instruction
        from drone_agent.tools import make_tools

        tools = make_tools(commands)
        agent = Agent(
            model=self._make_model(),
            tools=tools,
            system_prompt=system_prompt(commands.session.cfg),
            tool_executor=SequentialToolExecutor(),
            callback_handler=None,
        )
        cancelled_by: list[str] = []

        def cancel(why: str) -> None:
            if not cancelled_by:
                cancelled_by.append(why)
                agent.cancel(message=f"stopped: {why}", after_current_tools=True)

        # The whole conversation for the log (#43). Strands keeps only the latest
        # 40 messages (SlidingWindowConversationManager) and trims at the END of
        # the run, so agent.messages afterwards misses a long trial's start. Copy
        # each message as it is added; what the Agent is given is not touched.
        transcript: list[dict] = []
        agent.add_hook(lambda event: transcript.append(copy.deepcopy(event.message)), MessageAddedEvent)

        commands.on_mission_end = lambda reason: cancel(f"mission ended ({reason})")
        commands.on_budget_exhausted = lambda: cancel("tool call budget exhausted")
        logger = commands.logger
        if logger is not None:
            logger.event("agent_tools", tools=[{"name": t.tool_name, "spec": t.tool_spec} for t in tools])

        wall0 = time.perf_counter()
        result, error = None, None
        try:
            result = agent(instruction(spec))
        except Exception as e:  # logged, then re-raised for run_trial (harness_error)
            error = e
        wall = round(time.perf_counter() - wall0, 2)
        m = result.metrics if result is not None else agent.event_loop_metrics
        usage = dict(m.accumulated_usage)
        record = {
            "final_text": None if result is None else str(result),
            "stop_reason": None if result is None else result.stop_reason,
            "cancelled_by": cancelled_by[0] if cancelled_by else None,
            "usage": usage,
            "cycles": m.cycle_count,
            "cycle_durations_s": [round(d, 3) for d in m.cycle_durations],
            "wall_s": wall,
            "error": None if error is None else f"{type(error).__name__}: {error}",
            "messages": transcript,  # every message, in order (not trimmed)
            "messages_kept": len(agent.messages),  # how many the agent still held after the run
        }
        if logger is not None:
            logger.event("agent", **record)
        if error is not None:
            raise error
        return {
            "agent_wall_s": wall,
            "agent_stop_reason": record["stop_reason"],
            "agent_cancelled_by": record["cancelled_by"],
            "input_tokens": usage.get("inputTokens"),
            "output_tokens": usage.get("outputTokens"),
            "agent_cycles": m.cycle_count,
        }

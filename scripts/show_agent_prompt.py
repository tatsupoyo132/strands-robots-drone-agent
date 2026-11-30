"""Print everything the Agent is given, for review (design.md §4.5). No Bedrock calls.

Usage:
    python scripts/show_agent_prompt.py --mission M3
    python scripts/show_agent_prompt.py --mission M4 --level hard

Prints the system prompt, each tool's description (as the model sees it), and
the mission instruction with the mission specification.
"""

from __future__ import annotations

import argparse
import json
import sys

from drone_agent.agent_method import system_prompt
from drone_agent.commands import DroneCommands
from drone_agent.flight import FlightConfig, FlightSession
from drone_agent.missions.spec import instruction, m3_spec, m4_spec
from drone_agent.tools import make_tools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", default="M3", choices=("M3", "M4"))
    ap.add_argument("--level", default="easy", choices=("easy", "hard"))
    args = ap.parse_args()

    cfg = FlightConfig()
    spec = m3_spec(cfg) if args.mission == "M3" else m4_spec(args.level, cfg)
    session = FlightSession(cfg)
    try:
        tools = make_tools(DroneCommands(session))
        print("=" * 30, "system prompt", "=" * 30)
        print(system_prompt(cfg))
        for t in tools:
            print("=" * 30, f"tool: {t.tool_name}", "=" * 30)
            print(t.tool_spec["description"])
            print("input schema:", json.dumps(t.tool_spec["inputSchema"]["json"].get("properties", {}), ensure_ascii=False))
        print("=" * 30, "mission instruction", "=" * 30)
        print(instruction(spec))
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

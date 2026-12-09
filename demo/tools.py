"""Multi-turn tool-calling demo."""

from __future__ import annotations

import json

from cli.console import print_compaction_event
from client.llm_client import LLMClient
from demo.prompts import WEATHER_PROMPT
from demo.render import show_result
from tools.demo_weather import WEATHER_TOOL, get_weather


def run_tools(client: LLMClient) -> None:
    result = client.complete(
        WEATHER_PROMPT,
        tools=[WEATHER_TOOL],
        handlers={"get_weather": get_weather},
        max_agent_loop=4,
        on_compaction_event=print_compaction_event,
    )
    show_result(client, result)
    print(f"[iterations={result.iterations} tool_calls={result.tool_calls_made}]")
    print(json.dumps(result.messages or [], indent=2, ensure_ascii=False))

"""Single-turn chat demo."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from cli.console import print_compaction_event
from client.llm_client import LLMClient
from demo.prompts import PROMPT, SYSTEM_PROMPT
from demo.render import show_result
from tools.demo_weather import WEATHER_TOOL, get_weather
from tools.web import GET_TIME_TOOL, get_time


def run_chat(
    client: LLMClient,
    *,
    prompt: str | None = None,
    system: str | None = None,
    images: Sequence[str | Path] | None = None,
) -> None:
    show_result(
        client,
        client.complete(
            prompt or PROMPT,
            system=system or SYSTEM_PROMPT,
            images=images,
            tools=[WEATHER_TOOL, GET_TIME_TOOL],
            handlers={"get_weather": get_weather, "get_time": get_time},
            on_compaction_event=print_compaction_event,
        ),
    )

"""Single-turn chat demo."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from demo.prompts import PROMPT, SYSTEM_PROMPT
from demo.render import show_result
from models.llm_client import LLMClient


def run_chat(
    client: LLMClient,
    *,
    prompt: str | None = None,
    system: str | None = None,
    images: Sequence[str | Path] | None = None,
) -> None:
    show_result(
        client,
        client.complete(prompt or PROMPT, system=system or SYSTEM_PROMPT, images=images),
    )

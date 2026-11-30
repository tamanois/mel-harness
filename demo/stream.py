"""Streaming demo with time-to-first-token metrics."""

from __future__ import annotations

import time
from typing import Any

from demo.prompts import PROMPT, SYSTEM_PROMPT
from models.llm_client import LLMClient


def run_stream(client: LLMClient) -> None:
    """Stream one turn, measuring time-to-first-token.

    Note: ``stream()`` is a generator, so nothing is sent until it is iterated.
    """
    started = time.perf_counter()
    first_token: float | None = None
    first_answer: float | None = None
    thinking_parts: list[str] = []
    chunks = 0
    usage: dict[str, Any] = {}
    finish: str | None = None

    for chunk in client.stream(PROMPT, system=SYSTEM_PROMPT):
        if chunk.thinking_delta or chunk.delta:
            if first_token is None:
                first_token = time.perf_counter() - started
        if chunk.thinking_delta:
            thinking_parts.append(chunk.thinking_delta)
        if chunk.delta:
            if first_answer is None:
                first_answer = time.perf_counter() - started
            chunks += 1
            print(chunk.delta, end="", flush=True)
        if chunk.finish_reason:
            finish = chunk.finish_reason
        if chunk.usage:
            usage = chunk.usage

    print()
    thinking = "".join(thinking_parts)
    if thinking:
        if client.show_thinking:
            print(f"\n--- thinking ({len(thinking)} chars) ---")
            print(thinking.strip())
            print("--- end thinking ---")
        else:
            print(f"\n[thinking hidden: {len(thinking)} chars - set LLM_SHOW_THINKING=true to display]")

    elapsed_ms = (time.perf_counter() - started) * 1000
    ttft = f"{first_token * 1000:.0f} ms" if first_token is not None else "n/a"
    answer_at = f"{first_answer * 1000:.0f} ms" if first_answer is not None else "n/a"
    completion = usage.get("completion_tokens")
    speed = f"{completion / (elapsed_ms / 1000):.1f} tok/s" if isinstance(completion, int) else "n/a"
    details = usage.get("completion_tokens_details") or {}
    reported_thinking = details.get("reasoning_tokens")

    parts = [
        f"ttft={ttft}",
        f"answer_at={answer_at}",
        f"{elapsed_ms:.0f} ms",
        f"chunks={chunks}",
        speed,
        f"prompt={usage.get('prompt_tokens', '?')}",
        f"completion={usage.get('completion_tokens', '?')}",
        f"total={usage.get('total_tokens', '?')}",
    ]
    if isinstance(reported_thinking, int):
        parts.append(f"thinking={reported_thinking} tokens")
    parts.append(f"finish={finish}")
    print("\n[" + " | ".join(parts) + "]")

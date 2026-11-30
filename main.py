"""Scratch demo for the litellm-backed LLM client.

Usage:
    python main.py        # single chat completion (thinking on)

Behaviour is driven by Settings fields (see .env.example):
    LLM_SHOW_THINKING=true   # print the reasoning block
    LLM_DEMO_TOOLS=true      # run the multi-turn tool-calling demo instead
    LLM_DEMO_STREAM=true     # stream tokens instead of a single response
"""

import json
import time
from typing import Any

from config import Settings
from models.llm_client import LLMClient, LLMResult
from tools import WEATHER_TOOL, get_weather

SYSTEM_PROMPT = "You are a helpful assistant"

PROMPT = (
    "Provide a prompt that will be passed to a model, in order to generate an image of a bridge "
    "over a lake at sunset, with mountains in the background and a reflection in the water. "
    "The style should be realistic and detailed. Max 200 words"
)

def format_metrics(result: LLMResult) -> str:
    """One-line summary: latency, token counts, provider speeds, thinking cost."""

    def speed(value: float | None) -> str:
        return f"{value:.1f}" if value is not None else "n/a"

    usage = result.usage
    parts = [
        f"{result.latency_ms:.0f} ms",
        f"prompt={usage.get('prompt_tokens', '?')}",
        f"completion={usage.get('completion_tokens', '?')}",
        f"total={usage.get('total_tokens', '?')}",
        f"prefill={speed(result.prefill_tokens_per_second)} tok/s",
        f"decode={speed(result.decode_tokens_per_second)} tok/s",
    ]
    if result.thinking_tokens is not None:
        suffix = " (est.)" if result.thinking_tokens_estimated else ""
        parts.append(f"thinking={result.thinking_tokens} tokens{suffix}")
    parts.append(f"finish={result.finish_reason}")
    return " | ".join(parts)


def show_result(result: LLMResult, *, show_thinking: bool) -> None:
    if result.thinking:
        if show_thinking:
            print(result.thinking.strip())
            print()
        else:
            print(f"[thinking hidden: {len(result.thinking)} chars - set LLM_SHOW_THINKING=true to display]")
    print(result.text)
    print(f"\n[{format_metrics(result)}]")
    if result.finish_reason == "length":
        print("[output truncated: max_tokens reached]")


def run_chat(client: LLMClient, *, show_thinking: bool) -> None:
    show_result(client.chat(PROMPT, system=SYSTEM_PROMPT), show_thinking=show_thinking)


def run_tools(client: LLMClient, *, show_thinking: bool) -> None:
    run = client.run_tools(
        [{"role": "user", "content": "What is the weather in Lisbon? Use the tool."}],
        tools=[WEATHER_TOOL],
        handlers={"get_weather": get_weather},
        max_iterations=4,
    )
    show_result(run.result, show_thinking=show_thinking)
    print(f"[iterations={run.iterations} tool_calls={run.tool_calls_made}]")
    print(json.dumps(run.messages, indent=2, ensure_ascii=False))


def run_stream(client: LLMClient, *, show_thinking: bool) -> None:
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

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PROMPT},
    ]
    for chunk in client.stream(messages):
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
        if show_thinking:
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


def main() -> None:
    settings = Settings()
    client = LLMClient(settings)
    if settings.llm_demo_stream:
        run_stream(client, show_thinking=settings.llm_show_thinking)
    elif settings.llm_demo_tools:
        run_tools(client, show_thinking=settings.llm_show_thinking)
    else:
        run_chat(client, show_thinking=settings.llm_show_thinking)


if __name__ == "__main__":
    main()

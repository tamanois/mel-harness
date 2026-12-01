"""Terminal rendering helpers shared by the demo runners."""

from __future__ import annotations

from client.llm_client import LLMClient, LLMResult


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


def show_result(client: LLMClient, result: LLMResult) -> None:
    if result.thinking:
        if client.show_thinking:
            print(f"--- thinking ({len(result.thinking)} chars) ---")
            print(result.thinking.strip())
            print("--- end thinking ---")
            print()
        else:
            print(f"[thinking hidden: {len(result.thinking)} chars - set LLM_SHOW_THINKING=true to display]")
    print(result.text)
    print(f"\n[{format_metrics(result)}]")
    if result.finish_reason == "length":
        print("[output truncated: max_tokens reached]")

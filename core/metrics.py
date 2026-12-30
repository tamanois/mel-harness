"""Formatting helpers for durations and token usage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def token_totals(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Integer token counters present in one ``usage`` mapping."""
    totals: dict[str, int] = {}
    if not usage:
        return totals
    for key in USAGE_KEYS:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            totals[key] = value
    return totals


def format_duration(seconds: float | None) -> str:
    """Human-readable duration: ``412ms``, ``4.7s``, ``2m03.4s``, ``1h05m``."""
    if seconds is None:
        return "?"
    if seconds < 0:
        return "?"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    seconds = round(seconds, 1)  # 59.96 must read 1m00.0s, never 60.0s or 1m60.0s
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{remainder:04.1f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes:02d}m"


def format_usage(usage: Mapping[str, Any] | None) -> str:
    """One-line token summary; missing counters render as ``?``."""
    usage = usage or {}
    return (
        f"prompt={usage.get('prompt_tokens', '?')} "
        f"completion={usage.get('completion_tokens', '?')} "
        f"total={usage.get('total_tokens', '?')}"
    )

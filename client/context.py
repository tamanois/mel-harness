"""Context budget: estimating prompts, capping tool results, eliding and compacting.

Deliberately provider-agnostic: this module never imports litellm and never raises
from estimation. The client turns the numbers into decisions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Deliberately conservative: prose is ~4 chars/token, code and JSON more.
CHARS_PER_TOKEN = 4
_IMAGE_TOKENS = 1024


def estimate_text(text: str) -> int:
    """Rough token count for one string; never raises, never returns less than 1."""
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def _content_tokens(content: Any) -> int:
    if isinstance(content, str):
        return estimate_text(content)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        total = 0
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "text":
                total += estimate_text(str(part.get("text") or ""))
            elif isinstance(part, Mapping) and "image_url" in part:
                total += _IMAGE_TOKENS
            else:
                total += estimate_text(str(part))
        return total
    return estimate_text(str(content or ""))


@dataclass(frozen=True)
class Composition:
    """Where an estimated prompt's tokens are spent.

    ``messages`` covers every message; ``system`` and ``tool_results`` are
    diagnostic breakdowns of it, not additional tokens.
    """

    system: int
    tools: int
    messages: int
    tool_results: int

    @property
    def total(self) -> int:
        return self.messages + self.tools

    def format(self, limit: int | None = None) -> str:
        suffix = f" limit={limit}" if limit else ""
        return (
            f"prompt~{self.total}{suffix} sys={self.system} tools={self.tools} "
            f"msgs={self.messages} tool_results={self.tool_results}"
        )


def estimate_request(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> Composition:
    """Estimate the whole request: messages, tool schemas and tool results."""
    system = 0
    tool_results = 0
    messages_total = 0
    for message in messages:
        tokens = _content_tokens(message.get("content")) + 4
        messages_total += tokens
        role = message.get("role")
        if role == "system":
            system += tokens
        elif role == "tool":
            tool_results += tokens

    tools_total = 0
    if tools:
        tools_total = estimate_text(
            json.dumps(list(tools), separators=(",", ":"), ensure_ascii=False, default=str)
        )
    return Composition(
        system=system,
        tools=tools_total,
        messages=messages_total,
        tool_results=tool_results,
    )


def should_compact(composition: Composition, limit: int, ratio: float) -> bool:
    """True when the estimate reached ``ratio`` of the usable budget."""
    if limit <= 0:
        return False
    return composition.total >= int(limit * ratio)


def hard_limit_exceeded(composition: Composition, limit: int) -> bool:
    """True when the estimate leaves no room for the request at all."""
    return limit > 0 and composition.total > limit


def cap_tool_result(text: str, max_chars: int) -> str:
    """Truncate one tool result, telling the model how to get the rest."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return (
        text[:max_chars]
        + f"\n...[truncated {omitted} chars; use a narrower range or a paging argument]"
    )


def elide_old_tool_results(
    messages: Sequence[Mapping[str, Any]],
    *,
    keep_last: int,
    keep_bytes: int | None = None,
    descriptions: Mapping[str, str] | None = None,
    already_elided: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Blank out old tool results, keeping a contiguous recent tail.

    Only the ``content`` is replaced; ``role`` and ``tool_call_id`` stay intact so
    the provider still sees a valid tool-response pairing. Returns the new list and
    the ids that are now elided (or were already).

    ``keep_bytes`` selects the eviction policy:

    * ``None`` (default) keeps the most recent ``keep_last`` results — the legacy
      count-based behaviour.
    * ``0`` disables elision entirely, so the context stays append-only.
    * ``> 0`` keeps at least ``keep_last`` results (a recency floor) and keeps
      older ones only while their cumulative size stays within the byte budget.
      Once the budget is exceeded the remaining older results are elided.
    """
    result = [dict(message) for message in messages]
    descriptions = descriptions or {}
    elided: set[str] = set(already_elided or ())

    indexes = [index for index, message in enumerate(result) if message.get("role") == "tool"]
    if keep_bytes == 0 or not indexes:
        return result, elided

    to_elide: list[int]
    if keep_bytes is None:
        if keep_last <= 0 or len(indexes) <= keep_last:
            return result, elided
        to_elide = indexes[:-keep_last]
    else:
        kept = 0
        total = 0
        for position, index in enumerate(reversed(indexes)):
            size = len(str(result[index].get("content") or ""))
            within_floor = position < keep_last
            within_budget = total + size <= keep_bytes
            if not (within_floor or within_budget):
                break
            total += size
            kept += 1
        to_elide = indexes[: max(0, len(indexes) - kept)]

    for index in to_elide:
        message = result[index]
        call_id = str(message.get("tool_call_id") or "")
        label = descriptions.get(call_id) or "tool result"
        original = str(message.get("content") or "")
        message["content"] = f"[elided: {label}; {len(original)} chars]"
        elided.add(call_id)
    return result, elided


def compact_history(
    messages: Sequence[Mapping[str, Any]],
    *,
    keep_last: int,
    summary: str | None = None,
    notes: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Keep the system message, the first user turn, a notice, and a safe tail.

    The tail starts on a ``user`` or ``assistant`` message, never a ``tool`` message,
    so a tool result is never separated from the assistant call that produced it and
    no ``tool_call_id`` is orphaned. Allowing an assistant start means one goal turn —
    a single user message followed by many tool groups — can compact too.
    """
    system = [dict(message) for message in messages if message.get("role") == "system"]
    first_user = next(
        (dict(message) for message in messages if message.get("role") == "user"), None
    )

    start = max(0, len(messages) - keep_last * 2)
    while start > 0 and messages[start].get("role") not in ("user", "assistant"):
        start -= 1
    tail = [dict(message) for message in messages[start:] if message.get("role") != "system"]

    notice_parts = ["[context compacted: earlier turns elided]"]
    notice_parts.extend(note for note in notes if note)
    if summary:
        notice_parts.append("Summary of earlier work:\n" + summary.strip())
    notice = {"role": "user", "content": "\n\n".join(notice_parts)}

    history: list[dict[str, Any]] = list(system)
    if first_user is not None and first_user not in tail and first_user not in history:
        history.append(first_user)
    history.append(notice)
    history.extend(tail)
    return history

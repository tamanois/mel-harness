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

    def format(self, limit: int | None = None, real: int | None = None) -> str:
        """One line summary; ``real`` replaces the estimate when it is known."""
        suffix = f" limit={limit}" if limit else ""
        # ``~`` marks an estimate, a plain number is the provider's own count.
        prompt = f"prompt={real}" if real else f"prompt~{self.total}"
        return (
            f"{prompt}{suffix} sys={self.system} tools={self.tools} "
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


def _usage_int(usage: Mapping[str, Any] | None, key: str) -> int | None:
    """One integer counter from a provider usage mapping; ``None`` when absent."""
    if not isinstance(usage, Mapping):
        return None
    value = usage.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class PromptUsage:
    """The provider's real prompt tokens, anchored to the messages they counted.

    ``usage.prompt_tokens`` is the only exact measurement of a request, but it
    describes the request that has just finished. The next request differs by the
    messages appended since, so :meth:`total` adds the chars/4 estimate of that
    delta only. A code-heavy transcript — where chars/4 under-counts by 2x or more
    — is therefore measured by the provider's number instead of a guess.

    A rewrite of the anchored prefix (compaction, elision) invalidates the anchor:
    the real count then describes text that is no longer there, and the loop falls
    back to the plain estimate until the next response re-anchors it.
    """

    real: int = 0
    anchor: int = 0

    @property
    def active(self) -> bool:
        """True while a real measurement backs the estimate."""
        return self.real > 0

    def update(self, usage: Mapping[str, Any] | None, anchor: int) -> None:
        """Record the prompt tokens the provider reported for ``anchor`` messages."""
        tokens = _usage_int(usage, "prompt_tokens")
        if not tokens or tokens <= 0:
            self.invalidate()
            return
        self.real = tokens
        self.anchor = max(0, int(anchor))

    def invalidate(self) -> None:
        """Drop the anchor so the next decision uses the plain estimate."""
        self.real = 0
        self.anchor = 0

    def total(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> int:
        """Prompt tokens: the real baseline plus the estimated appended delta."""
        # A count for a longer list cannot describe a shorter one: the caller is
        # looking at a different conversation, so the anchor does not apply.
        if not self.active or len(messages) < self.anchor:
            return estimate_request(messages, tools).total
        # Tools are already inside ``real``; only the appended messages are new.
        return self.real + estimate_request(messages[self.anchor :], None).total


def should_compact(composition: Composition, limit: int, ratio: float) -> bool:
    """True when the estimate reached ``ratio`` of the usable budget."""
    return should_compact_tokens(composition.total, limit, ratio)


def should_compact_tokens(tokens: int, limit: int, ratio: float) -> bool:
    """True when ``tokens`` reached ``ratio`` of the usable budget."""
    if limit <= 0:
        return False
    return tokens >= int(limit * ratio)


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

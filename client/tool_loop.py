"""The guarded multi-turn tool loop driven by ``LLMClient.complete``.

The loop owns guard policy and per-loop accounting only: it never imports
litellm, never builds requests and never normalizes responses. Provider I/O and
tool execution are injected as callables, which keeps this module readable and
testable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.errors import LLMToolLoopError
from core.metrics import token_totals
from core.text import canonical_json, shorten

if TYPE_CHECKING:  # pragma: no cover - typing only
    from client.llm_client import LLMResult

Invoke = Callable[[Sequence[Mapping[str, Any]], dict[str, Any]], "LLMResult"]
RunHandler = Callable[[Mapping[str, Callable[..., Any]], str, str], tuple[str, bool]]
ProgressCallback = Callable[["LoopProgress"], None]


@dataclass(slots=True)
class ToolLoopLimits:
    """Guard thresholds for one tool loop."""

    agent_loop: int
    tool_calls: int
    consecutive_errors: int
    identical_calls: int
    stagnant_rounds: int
    max_seconds: float | None = None


@dataclass(slots=True)
class LoopProgress:
    """Snapshot of one completed agent loop: one assistant turn plus its tools."""

    iteration: int
    limit: int
    elapsed_ms: float
    total_elapsed_ms: float
    usage: dict[str, Any]
    cumulative_usage: dict[str, int]
    tool_names: list[str]
    text: str | None


def run_tool_loop(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]],
    handlers: Mapping[str, Callable[..., Any]],
    payload: dict[str, Any],
    limits: ToolLoopLimits,
    invoke: Invoke,
    run_handler: RunHandler,
    logger: logging.Logger,
    on_loop: ProgressCallback | None = None,
) -> "LLMResult":
    """Drive the model until it answers without requesting tools.

    ``agent_loop`` is the hard turn ceiling. ``tool_calls``, ``consecutive_errors``,
    ``identical_calls`` and ``max_seconds`` are soft: they inject a
    ``[tool-loop guard]`` user message and keep the loop running.
    ``stagnant_rounds`` is the second hard stop: it detects a repeated
    tool-call/result cycle after a warning.

    ``on_loop`` receives one :class:`LoopProgress` per assistant turn, including
    the final answer and the turn that trips a guard.
    """
    seconds = limits.max_seconds
    deadline = None if seconds is None else time.monotonic() + float(seconds)
    loop_started = time.perf_counter()

    logger.info(
        "tool loop start tools=%s agent_loop=%d tool_calls=%d consecutive_errors=%d "
        "identical_calls=%d stagnant_rounds=%d max_seconds=%s",
        [str((tool.get("function") or {}).get("name")) for tool in tools if isinstance(tool, Mapping)],
        limits.agent_loop,
        limits.tool_calls,
        limits.consecutive_errors,
        limits.identical_calls,
        limits.stagnant_rounds,
        seconds,
    )

    conversation: list[dict[str, Any]] = [dict(message) for message in messages]
    payload = {**payload, "tools": list(tools)}
    iterations = 0
    tool_calls_made = 0
    consecutive_errors = 0
    last_error: str | None = None
    seen_calls: dict[str, int] = {}
    round_history: list[tuple[tuple[str, str, str], ...]] = []
    cycle_streaks: dict[int, int] = {}
    cumulative_usage: dict[str, int] = {}
    stagnation_warned = False
    deadline_warned = False
    tool_budget_warned = False

    def emit(
        iteration_started: float,
        *,
        tool_names: list[str],
        text: str | None,
        usage: Mapping[str, Any] | None,
    ) -> None:
        """Report one finished loop without letting a bad observer break the run."""
        if on_loop is None:
            return
        progress = LoopProgress(
            iteration=iterations,
            limit=limits.agent_loop,
            elapsed_ms=_elapsed_ms(iteration_started),
            total_elapsed_ms=_elapsed_ms(loop_started),
            usage=dict(usage or {}),
            cumulative_usage=dict(cumulative_usage),
            tool_names=list(tool_names),
            text=text,
        )
        try:
            on_loop(progress)
        except Exception as exc:  # noqa: BLE001 - an observer must never break the run
            logger.warning(
                "tool loop progress callback failed: %s: %s", type(exc).__name__, exc
            )

    while True:
        iteration_started = time.perf_counter()
        top_notices: list[str] = []
        if deadline is not None and time.monotonic() >= deadline and not deadline_warned:
            top_notices.append(
                f"max_seconds={seconds} was exceeded; continue only if necessary, "
                "otherwise finish with the information you have."
            )
            deadline_warned = True
        if iterations >= limits.agent_loop:
            raise _loop_error(
                logger,
                f"tool loop hit max_agent_loop={limits.agent_loop} without a final answer",
                "max_agent_loop",
                conversation,
                iterations,
                tool_calls_made,
                elapsed_ms=_elapsed_ms(loop_started),
                usage=dict(cumulative_usage),
            )
        _append_guard_notice(logger, conversation, top_notices)

        iterations += 1
        logger.info("tool loop agent_loop %d/%d", iterations, limits.agent_loop)
        result = invoke(conversation, payload)
        _accumulate(cumulative_usage, result.usage)

        if not result.tool_calls:
            logger.info(
                "tool loop finished iterations=%d tool_calls_made=%d finish=%s",
                iterations,
                tool_calls_made,
                result.finish_reason,
            )
            emit(iteration_started, tool_names=[], text=result.text, usage=result.usage)
            result.messages = conversation
            result.iterations = iterations
            result.tool_calls_made = tool_calls_made
            result.elapsed_ms = _elapsed_ms(loop_started)
            result.cumulative_usage = dict(cumulative_usage)
            return result

        tool_names = [str((call.get("function") or {}).get("name")) for call in result.tool_calls]
        logger.info(
            "assistant requested %d tool call(s): %s",
            len(result.tool_calls),
            tool_names,
        )

        conversation.append(
            {
                "role": "assistant",
                "content": result.text,
                "tool_calls": result.tool_calls,
            }
        )

        turn_notices: list[str] = []
        round_items: list[tuple[str, str, str]] = []
        repeated_notice = False

        for call in result.tool_calls:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw_arguments = str(function.get("arguments") or "{}")
            canonical_arguments = canonical_json(raw_arguments)

            signature = f"{name}:{canonical_arguments}"
            seen_calls[signature] = seen_calls.get(signature, 0) + 1
            logger.debug("tool call %s seen %d time(s)", name, seen_calls[signature])

            if tool_calls_made >= limits.tool_calls:
                content = json.dumps(
                    {
                        "error": f"tool call budget reached ({limits.tool_calls})",
                        "hint": "Do not call more tools; finish with the information you have "
                        "or report what is still missing.",
                    }
                )
                ok = False
                if not tool_budget_warned:
                    turn_notices.append(
                        f"max_tool_calls={limits.tool_calls} was reached; further calls are blocked."
                    )
                    tool_budget_warned = True
            elif seen_calls[signature] > limits.identical_calls:
                content = json.dumps(
                    {
                        "error": f"repeated identical tool call: {name} "
                        f"({seen_calls[signature]} times)",
                        "hint": "Change the arguments, choose another tool, or finish with the "
                        "information you have.",
                    }
                )
                ok = False
                if not repeated_notice:
                    turn_notices.append(
                        f"tool '{name}' was blocked because it repeated identical arguments."
                    )
                    repeated_notice = True
            else:
                tool_calls_made += 1
                content, ok = run_handler(handlers, name, raw_arguments)

            if ok:
                consecutive_errors = 0
                last_error = None
            else:
                consecutive_errors += 1
                last_error = content

            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": content,
                }
            )
            round_items.append(
                (
                    name,
                    canonical_arguments,
                    hashlib.sha256(content.encode("utf-8")).hexdigest(),
                )
            )

        if consecutive_errors >= limits.consecutive_errors:
            turn_notices.append(
                f"{consecutive_errors} consecutive tool calls failed. Last error: "
                f"{shorten(last_error or '', 200)} Retry with different arguments, try "
                "another approach, or finish and report the failure."
            )
            consecutive_errors = 0
            last_error = None

        if round_items:
            round_history.append(tuple(round_items))
            max_period = min(5, len(round_history) // 2)
            matched = False
            hard_period = 0
            for period in range(1, max_period + 1):
                # Only compare complete, aligned cycles; this avoids treating
                # a half-finished cycle (A,B,A,B,A) as a full repeated block.
                if len(round_history) % period:
                    continue
                if round_history[-period:] == round_history[-2 * period : -period]:
                    cycle_streaks[period] = cycle_streaks.get(period, 0) + 1
                    matched = True
                    if cycle_streaks[period] >= limits.stagnant_rounds - 1:
                        hard_period = period
                else:
                    cycle_streaks[period] = 0
            if matched:
                if not stagnation_warned:
                    turn_notices.append(
                        "the same tool-call/result cycle has repeated; change approach or "
                        "finish. Further repetition will stop the run."
                    )
                    stagnation_warned = True
                if hard_period:
                    _append_guard_notice(logger, conversation, turn_notices)
                    emit(iteration_started, tool_names=tool_names, text=result.text, usage=result.usage)
                    raise _loop_error(
                        logger,
                        f"tool loop stagnated: the same {hard_period}-round cycle "
                        f"repeated {limits.stagnant_rounds} times",
                        "stagnation",
                        conversation,
                        iterations,
                        tool_calls_made,
                        elapsed_ms=_elapsed_ms(loop_started),
                        usage=dict(cumulative_usage),
                    )
            elif not any(cycle_streaks.values()):
                stagnation_warned = False

        _append_guard_notice(logger, conversation, turn_notices)
        emit(iteration_started, tool_names=tool_names, text=result.text, usage=result.usage)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _accumulate(target: dict[str, int], usage: Mapping[str, Any] | None) -> None:
    """Add one response's token counters to the cumulative totals."""
    for key, value in token_totals(usage).items():
        target[key] = target.get(key, 0) + value


def _append_guard_notice(
    logger: logging.Logger,
    conversation: list[dict[str, Any]],
    notices: Sequence[str],
) -> None:
    if not notices:
        return
    message = "[tool-loop guard] " + " ".join(notices)
    logger.warning("tool loop guard: %s", message)
    conversation.append({"role": "user", "content": message})


def _loop_error(
    logger: logging.Logger,
    message: str,
    stop_reason: str,
    messages: list[dict[str, Any]],
    iterations: int,
    tool_calls_made: int,
    *,
    elapsed_ms: float | None = None,
    usage: dict[str, Any] | None = None,
) -> LLMToolLoopError:
    logger.warning(
        "tool loop aborted (%s) after %.1fs: %s",
        stop_reason,
        (elapsed_ms or 0) / 1000,
        message,
    )
    return LLMToolLoopError(
        message,
        stop_reason=stop_reason,
        messages=messages,
        iterations=iterations,
        tool_calls_made=tool_calls_made,
        elapsed_ms=elapsed_ms,
        usage=usage,
    )

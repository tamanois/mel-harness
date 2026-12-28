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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from core.errors import LLMContextLengthError, LLMToolLoopError
from core.metrics import token_totals
from core.text import canonical_json, shorten
from client.context import (
    PromptUsage,
    cap_tool_result,
    elide_old_tool_results,
    estimate_request,
    should_compact_tokens,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from client.llm_client import LLMResult

#: ``(messages, payload, prompt_tokens)``; ``prompt_tokens`` is the measured
#: prompt size when known, else ``None``. It is logging only, never a payload key.
Invoke = Callable[[Sequence[Mapping[str, Any]], dict[str, Any], int | None], "LLMResult"]
RunHandler = Callable[[Mapping[str, Callable[..., Any]], str, str], tuple[str, bool]]
ProgressCallback = Callable[["LoopProgress"], None]
#: Called with an assistant turn's text and tool names before those tools run.
MessageCallback = Callable[[str, Sequence[str]], None]
Compactor = Callable[
    [list[dict[str, Any]], int | None],
    tuple[list[dict[str, Any]], "Compaction"],
]
#: Client-side stop condition: true when one assistant turn already carries the answer.
TurnValidator = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class TurnMessage:
    """One queued user turn: the text for the model plus journal-only meta.

    ``meta`` is display metadata for the journal (what the person typed, the
    attached files), never a provider payload key — it rides the journal observer
    exactly like the guard notices' meta.
    """

    text: str
    meta: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TurnControl:
    """One control decision for the next assistant-turn boundary.

    ``action`` is ``"continue"``, ``"pause"`` or ``"stop"``; ``messages`` are
    user turns to append before the next request (delivered for ``continue``
    too, so an injected direction lands exactly once). An entry is either the
    text itself or a :class:`TurnMessage` whose ``meta`` reaches the journal only.
    """

    action: str
    messages: tuple[str | TurnMessage, ...] = ()


class RunControl(Protocol):
    """A policy-level hook polled at the top of every loop iteration.

    Like ``on_loop``/``validate_turn`` it never enters the provider payload, and
    a raising implementation is logged at WARNING and ignored. It is called with
    no arguments and returns the next :class:`TurnControl` decision, or ``None``
    to keep running.
    """

    def __call__(self) -> TurnControl | None: ...


def stop_control(cancelled: Callable[[], bool]) -> RunControl:
    """A :class:`RunControl` that answers ``stop`` once ``cancelled()`` is true.

    The side-effect-free control a sub-agent session gets from its run's cancel
    scope: unlike the executor's control it never pauses or injects, it only ends
    the nested loop at its next assistant-turn boundary.
    """

    def control() -> TurnControl | None:
        return TurnControl(action="stop") if cancelled() else None

    return control


@dataclass(slots=True)
class LoopState:
    """Carry-over accounting so a resumed loop keeps counting across a pause."""

    iterations: int = 0
    tool_calls_made: int = 0
    cumulative_usage: dict[str, int] = field(default_factory=dict)

#: Read-only tools whose repeated call can be answered from the earlier result.
_CACHEABLE_TOOLS = frozenset(
    {
        "read_file",
        "list_files",
        "search_names",
        "search_content",
        "web_fetch",
        "checklist_status",
    }
)

#: Tools that can change the workspace, so a cached read may no longer hold.
_MUTATING_TOOLS = frozenset(
    {
        "write_file",
        "edit_file",
        "delete_path",
        "move_path",
        "create_directory",
        "tick_checklist_item",
        "exec_command",
        "job",
        "save_skill",
    }
)


@dataclass(slots=True)
class ToolLoopLimits:
    """Guard thresholds for one tool loop."""

    agent_loop: int
    tool_calls_per_loop: int
    consecutive_errors: int
    identical_calls: int
    stagnant_rounds: int
    max_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class Compaction:
    """One context compaction: why it ran, how far it shrank, and how long it took.

    ``before`` is the measured prompt size when ``source`` is ``"provider"``
    (the real count from the last response), otherwise the chars/4 estimate.
    ``after`` is the estimate after the rebuild, or ``None`` on the ``"start"``
    event. ``limit`` and ``ratio`` are the budget and trigger that caused it.
    The start/finish pair rides the ``on_compaction_event`` observer so a console
    can show the pause while it happens; the finished snapshot also rides
    :class:`LoopProgress`.
    """

    before: int
    after: int | None
    source: str
    limit: int
    ratio: float
    phase: str = "finish"
    elapsed_ms: float | None = None
    messages_before: int = 0
    messages_after: int | None = None
    checkpoint: bool | None = None
    # False when the rebuild did not make the context smaller (the attempt still ran).
    applied: bool = True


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
    # Set when a compaction ran before this turn (pre-loop or mid-loop); else None.
    compaction: Compaction | None = None
    # The prompt size the next request will carry: the measured provider count
    # (anchored, plus the estimated appended delta) when there is one, else the
    # chars/4 estimate. ``context_limit`` is the budget those numbers are against.
    context_tokens: int = 0
    context_source: str = "estimate"
    context_limit: int | None = None
    #: Messages the conversation carries right now (the context the next request sends).
    messages: int = 0
    #: Tool calls executed so far in this loop (cumulative, carry included).
    tool_calls_made: int = 0


@dataclass(frozen=True, slots=True)
class FinalTurn:
    """Overrides for the one extra turn sent after the tool budget is spent.

    The loop sends that turn once, drops ``tools``/``tool_choice`` unless
    ``drop_tools`` is false, appends ``message`` as a user turn when it is set, and
    merges ``payload`` over the request. It lets a caller force a shaped final answer
    (for example a ``response_format`` JSON object) without the loop knowing anything
    about that caller.
    """

    payload: Mapping[str, Any] = field(default_factory=dict)
    drop_tools: bool = True
    message: str | None = None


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
    on_message: MessageCallback | None = None,
    validate_turn: TurnValidator | None = None,
    final_turn: FinalTurn | None = None,
    journal: Callable[[Mapping[str, Any]], None] | None = None,
    tool_result_max_chars: int = 0,
    tool_result_keep_last: int = 6,
    tool_result_keep_bytes: int | None = None,
    tool_result_dedupe: bool = False,
    context_limit: int | None = None,
    context_ratio: float = 0.75,
    elide_ratio: float = 0.6,
    compact: Compactor | None = None,
    initial_compaction: Compaction | None = None,
    on_compaction_event: Callable[[Compaction], None] | None = None,
    control: RunControl | None = None,
    carry: LoopState | None = None,
    prompt_usage: PromptUsage | None = None,
) -> "LLMResult":
    """Drive the model until it answers without requesting tools.

    ``agent_loop`` is the hard turn ceiling. ``tool_calls_per_loop``, ``consecutive_errors``,
    ``identical_calls`` and ``max_seconds`` are soft: they inject a
    ``[tool-loop guard]`` user message and keep the loop running.
    ``stagnant_rounds`` is the second hard stop: it detects a repeated
    tool-call/result cycle after a warning.

    ``tool_calls_per_loop`` bounds the calls executed in a single assistant turn; there
    is deliberately no cap on the total for the run, which ``agent_loop`` bounds instead.
    ``identical_calls`` and ``consecutive_errors`` are counted per assistant turn and restart on
    every turn, so a repeat or a failure in a later turn is a fresh decision rather than a
    continuation of an earlier one; ``consecutive_errors`` also resets on any successful call.
    ``stagnant_rounds`` counts *successive* repeats of the same cycle; a round that does not
    repeat the cycle resets the count for that period.

    ``on_loop`` receives one :class:`LoopProgress` per assistant turn, including
    the final answer and the turn that trips a guard. ``on_message`` receives that
    turn's text and tool names *before* any handler runs, so a slow tool (a security
    review, a user approval) cannot hide the model's explanation behind it; it is
    called for every tool-calling turn, with an empty text when the model said
    nothing, so a caller never reuses an older message. Like ``on_loop`` it is a
    client-side observer: it never enters the payload, and a raising observer is
    logged at WARNING and ignored.

    ``validate_turn`` is a client-side stop condition: it sees each assistant
    turn's text and, when it returns true, the loop ends with that turn's result
    even if the model also requested tools. With a ``final_turn`` configured, an
    answer without a verdict is not terminal: the loop sends exactly one extra
    request with the tool schemas withheld, ``final_turn.message`` appended as a
    user turn (when set) and ``final_turn.payload`` merged over it, so a caller can
    force a shaped final answer instead of prose. The same forced turn is sent when
    ``agent_loop`` is spent. Both are policy: like ``on_loop`` they never enter the
    provider payload.
    """
    seconds = limits.max_seconds
    deadline = None if seconds is None else time.monotonic() + float(seconds)
    loop_started = time.perf_counter()

    logger.info(
        "tool loop start tools=%s agent_loop=%d tool_calls_per_loop=%d consecutive_errors=%d "
        "identical_calls=%d stagnant_rounds=%d max_seconds=%s",
        [str((tool.get("function") or {}).get("name")) for tool in tools if isinstance(tool, Mapping)],
        limits.agent_loop,
        limits.tool_calls_per_loop,
        limits.consecutive_errors,
        limits.identical_calls,
        limits.stagnant_rounds,
        seconds,
    )

    conversation: list[dict[str, Any]] = [dict(message) for message in messages]

    def append(message: dict[str, Any], *, meta: dict[str, Any] | None = None) -> None:
        """Append one context message and mirror it into the journal observer.

        ``meta`` travels only to the journal (the UI's notice styling); the provider
        conversation keeps the plain ``role``/``content`` message.
        """
        conversation.append(message)
        if journal is not None:
            journal({**message, "meta": meta} if meta else message)

    payload = {**payload, "tools": list(tools)}
    iterations = carry.iterations if carry is not None else 0
    final_turn_used = False
    pending_forced = False
    tool_calls_made = carry.tool_calls_made if carry is not None else 0
    round_history: list[tuple[tuple[str, str, str], ...]] = []
    cycle_streaks: dict[int, int] = {}
    streak_rounds: dict[int, int] = {}
    cumulative_usage: dict[str, int] = (
        dict(carry.cumulative_usage) if carry is not None else {}
    )
    stagnation_warned = False
    deadline_warned = False
    compactions = 0
    iteration_compaction: Compaction | None = None
    # The provider's real prompt count, anchored to the messages it measured.
    # A caller (the session) may hand in its own instance so the anchor survives
    # a pause and is re-seeded on a cold resume.
    measured = prompt_usage if prompt_usage is not None else PromptUsage()
    descriptions: dict[str, str] = {}
    elided_ids: set[str] = set()
    result_cache: dict[str, tuple[str, str]] = {}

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
        # The size the next request would carry, measured over the conversation
        # as it now stands (provider count when anchored, estimate otherwise).
        context_tokens = measured.total(conversation, None)
        progress = LoopProgress(
            iteration=iterations,
            limit=limits.agent_loop,
            elapsed_ms=_elapsed_ms(iteration_started),
            total_elapsed_ms=_elapsed_ms(loop_started),
            usage=dict(usage or {}),
            cumulative_usage=dict(cumulative_usage),
            tool_names=list(tool_names),
            text=text,
            compaction=iteration_compaction,
            context_tokens=context_tokens,
            context_source="provider" if measured.active else "estimate",
            context_limit=context_limit,
            messages=len(conversation),
            tool_calls_made=tool_calls_made,
        )
        try:
            on_loop(progress)
        except Exception as exc:  # noqa: BLE001 - an observer must never break the run
            logger.warning(
                "tool loop progress callback failed: %s: %s", type(exc).__name__, exc
            )

    while True:
        iteration_started = time.perf_counter()
        iteration_compaction = initial_compaction if iterations == 0 else None
        decision = _poll_control(logger, control)
        if decision is not None:
            for text, meta in _queued_turns(decision.messages):
                append({"role": "user", "content": text}, meta=meta)
            if decision.action in ("pause", "stop"):
                raise _control_error(
                    logger,
                    decision,
                    conversation,
                    iterations,
                    tool_calls_made,
                    elapsed_ms=_elapsed_ms(loop_started),
                    usage=dict(cumulative_usage),
                )
            # "continue" (or an unknown action) keeps the queued messages and runs.
        top_notices: list[str] = []
        if deadline is not None and time.monotonic() >= deadline and not deadline_warned:
            top_notices.append(
                f"max_seconds={seconds} was exceeded; continue only if necessary, "
                "otherwise finish with the information you have."
            )
            deadline_warned = True
        forced = False
        if pending_forced:
            pending_forced = False
            forced = True
        elif iterations >= limits.agent_loop:
            if final_turn is None or final_turn_used:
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
            forced = True
        if forced:
            final_turn_used = True
            logger.info(
                "tool loop final turn: tools=%s payload_keys=%s",
                "withheld" if final_turn is not None and final_turn.drop_tools else "kept",
                sorted(str(key) for key in (final_turn.payload if final_turn else {})),
            )
        withheld = forced and final_turn is not None and final_turn.drop_tools
        _append_guard_notice(logger, conversation, top_notices, journal)
        if forced and final_turn is not None and final_turn.message:
            # Tell the model its budget is spent before the tools-withheld request, so a
            # forced answer is based on what it already investigated rather than silence.
            append(
                {"role": "user", "content": final_turn.message},
                meta={"kind": "notice", "subtype": "final_turn", "label": "final turn"},
            )

        # Keep the context bounded before asking again. Elide only once the prompt
        # is near the budget: below it the conversation stays append-only so the
        # provider prefix cache survives, and a small tool result never evicts a
        # large page it is not competing with. Both decisions use the provider's
        # real prompt count when there is one, because chars/4 under-counts code.
        active_tools = None if withheld else tools
        prompt_tokens = measured.total(conversation, active_tools)
        if context_limit and prompt_tokens >= int(context_limit * elide_ratio):
            known = len(elided_ids)
            conversation, elided_ids = elide_old_tool_results(
                conversation,
                keep_last=tool_result_keep_last,
                keep_bytes=tool_result_keep_bytes,
                descriptions=descriptions,
                already_elided=elided_ids,
            )
            if len(elided_ids) > known:
                # Elision rewrote what the anchor counted.
                measured.invalidate()
                prompt_tokens = measured.total(conversation, active_tools)
        if (
            compact is not None
            and context_limit
            and should_compact_tokens(prompt_tokens, context_limit, context_ratio)
        ):
            measured_before = prompt_tokens if measured.active else None
            compacted, compaction = compact(conversation, measured_before)
            if compacted is not conversation:
                logger.info(
                    "context compaction triggered prompt=%d source=%s estimated~%d limit=%d "
                    "ratio=%.2f elapsed_ms=%.0f",
                    compaction.before,
                    compaction.source,
                    estimate_request(conversation, active_tools).total,
                    context_limit,
                    context_ratio,
                    compaction.elapsed_ms or 0.0,
                )
                conversation = compacted
                compactions += 1
                # The compacted list is not the prefix the provider counted.
                measured.invalidate()
                prompt_tokens = measured.total(conversation, active_tools)
                iteration_compaction = compaction

        iterations += 1
        if forced:
            logger.info(
                "tool loop final turn after %d/%d turns",
                iterations - 1,
                limits.agent_loop,
            )
        else:
            logger.info("tool loop agent_loop %d/%d", iterations, limits.agent_loop)
        turn_payload = payload
        if forced and final_turn is not None:
            turn_payload = (
                {
                    key: value
                    for key, value in payload.items()
                    if key not in ("tools", "tool_choice")
                }
                if final_turn.drop_tools
                else dict(payload)
            )
            turn_payload.update(dict(final_turn.payload))
        try:
            result = invoke(conversation, turn_payload, prompt_tokens)
        except LLMContextLengthError as exc:
            # The estimator under-counted: compact once and give the turn one retry.
            if compact is None:
                raise _context_error(
                    exc, iterations, tool_calls_made, loop_started, cumulative_usage
                ) from exc
            measured_before = prompt_tokens if measured.active else None
            compacted, compaction = compact(conversation, measured_before)
            if compacted is conversation:
                raise _context_error(
                    exc, iterations, tool_calls_made, loop_started, cumulative_usage
                ) from exc
            logger.warning("context overflow from the provider; compacting and retrying once")
            conversation = compacted
            compactions += 1
            measured.invalidate()
            prompt_tokens = measured.total(conversation, active_tools)
            iteration_compaction = compaction
            try:
                result = invoke(conversation, turn_payload, prompt_tokens)
            except LLMContextLengthError as retry_exc:
                raise _context_error(
                    retry_exc, iterations, tool_calls_made, loop_started, cumulative_usage
                ) from retry_exc
        # Anchor the real prompt count to the messages just sent, before the
        # assistant message and tool results are appended.
        measured.update(result.usage, len(conversation))
        _accumulate(cumulative_usage, result.usage)

        if (
            validate_turn is not None
            and not forced
            and _validator_passed(logger, validate_turn, result.text)
        ):
            logger.info(
                "tool loop validator matched iterations=%d tool_calls=%d",
                iterations,
                len(result.tool_calls),
            )
            emit(
                iteration_started,
                tool_names=[
                    str((call.get("function") or {}).get("name"))
                    for call in result.tool_calls
                ],
                text=result.text,
                usage=result.usage,
            )
            result.messages = conversation
            result.iterations = iterations
            result.tool_calls_made = tool_calls_made
            result.elapsed_ms = _elapsed_ms(loop_started)
            result.cumulative_usage = dict(cumulative_usage)
            result.compactions = compactions
            return result

        if forced and result.tool_calls:
            logger.warning(
                "tool loop final turn requested %d tool call(s) although tools were %s; "
                "treating the answer as final",
                len(result.tool_calls),
                "withheld" if withheld else "kept",
            )
            result.tool_calls = []

        if not result.tool_calls:
            if (
                validate_turn is not None
                and final_turn is not None
                and not forced
                and not final_turn_used
            ):
                # An answer without a verdict is not terminal for this loop: send
                # one shaped turn instead of accepting prose.
                logger.info(
                    "tool loop answer without a verdict; forcing one final turn"
                )
                emit(
                    iteration_started,
                    tool_names=[],
                    text=result.text,
                    usage=result.usage,
                )
                pending_forced = True
                continue
            if not forced and iterations < limits.agent_loop:
                decision = _poll_control(logger, control)
                if (
                    decision is not None
                    and decision.action == "continue"
                    and decision.messages
                ):
                    # A direction injected while this answer was being generated has
                    # no later boundary inside the loop: keep the superseded answer
                    # in the context, append the queued user turn(s), answer next.
                    logger.info(
                        "tool loop late injection after answer: messages=%d",
                        len(decision.messages),
                    )
                    append({"role": "assistant", "content": result.text})
                    for text, meta in _queued_turns(decision.messages):
                        append({"role": "user", "content": text}, meta=meta)
                    emit(
                        iteration_started,
                        tool_names=[],
                        text=result.text,
                        usage=result.usage,
                    )
                    continue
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
            result.compactions = compactions
            return result

        tool_names = [str((call.get("function") or {}).get("name")) for call in result.tool_calls]
        logger.info(
            "assistant requested %d tool call(s): %s",
            len(result.tool_calls),
            tool_names,
        )

        append(
            {
                "role": "assistant",
                "content": result.text,
                "tool_calls": result.tool_calls,
            }
        )
        # Before any handler runs: the model's own words are the context for the
        # review and the approval prompt that may follow.
        _notify_message(logger, on_message, result.text or "", tool_names)

        turn_notices: list[str] = []
        round_items: list[tuple[str, str, str]] = []
        repeated_notice = False
        round_calls = 0
        loop_budget_warned = False
        # Per-turn by design: the same arguments in a later turn are a fresh
        # decision, not a continuation of the previous turn's repeats.
        seen_calls: dict[str, int] = {}
        # Errors are per turn too: a failing turn must not push the next one
        # over the threshold.
        consecutive_errors = 0
        last_error: str | None = None

        held_turns: list[tuple[str, dict[str, Any] | None]] = []
        for call_index, call in enumerate(result.tool_calls):
            # A stop or pause that lands mid-turn must not wait for the remaining
            # calls: fill their results as cancelled so the transcript stays valid
            # (the assistant message already lists every call), then abort.
            decision = _poll_control(logger, control)
            if decision is not None:
                if decision.action in ("pause", "stop"):
                    _skip_remaining_calls(append, result.tool_calls, call_index)
                    raise _control_error(
                        logger,
                        decision,
                        conversation,
                        iterations,
                        tool_calls_made,
                        elapsed_ms=_elapsed_ms(loop_started),
                        usage=dict(cumulative_usage),
                    )
                if decision.action == "continue":
                    # A queued direction lands after this turn's tool results, the
                    # same place the next boundary would have appended it.
                    held_turns.extend(_queued_turns(decision.messages))
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw_arguments = str(function.get("arguments") or "{}")
            canonical_arguments = canonical_json(raw_arguments)

            signature = f"{name}:{canonical_arguments}"
            seen_calls[signature] = seen_calls.get(signature, 0) + 1
            logger.debug("tool call %s seen %d time(s)", name, seen_calls[signature])
            descriptions[str(call.get("id") or "")] = f"{name}({shorten(raw_arguments, 80)})"

            cached = result_cache.get(signature)
            executed = False
            if round_calls >= limits.tool_calls_per_loop:
                content = json.dumps(
                    {
                        "error": f"per-turn tool budget reached "
                        f"({limits.tool_calls_per_loop})",
                        "hint": "This turn's tool budget is used up; finish with the information "
                        "you have and request fewer tools in your next turn.",
                    }
                )
                ok = False
                if not loop_budget_warned:
                    turn_notices.append(
                        f"max_tool_calls_per_loop={limits.tool_calls_per_loop} was reached in "
                        "this turn; further calls were blocked."
                    )
                    loop_budget_warned = True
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
            elif (
                tool_result_dedupe
                and name in _CACHEABLE_TOOLS
                and cached is not None
                and cached[0] not in elided_ids
            ):
                # The result is still in the conversation: do not pay for it twice.
                content = json.dumps(
                    {
                        "duplicate": f"identical {name} call already ran earlier; the result is "
                        "unchanged",
                        "hint": "Reuse the earlier result, or call it with different arguments.",
                    }
                )
                ok = True
            else:
                tool_calls_made += 1
                round_calls += 1
                content, ok = run_handler(handlers, name, raw_arguments)
                executed = True

            content = cap_tool_result(content, tool_result_max_chars)
            if name in _MUTATING_TOOLS:
                # Anything cached may now be stale.
                result_cache.clear()
            elif executed and ok and name in _CACHEABLE_TOOLS:
                result_cache[signature] = (str(call.get("id") or ""), content)

            if ok:
                consecutive_errors = 0
                last_error = None
            else:
                consecutive_errors += 1
                last_error = content

            append(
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

        for text, meta in held_turns:
            append({"role": "user", "content": text}, meta=meta)

        if consecutive_errors >= limits.consecutive_errors:
            turn_notices.append(
                f"{consecutive_errors} consecutive tool calls failed. Last error: "
                f"{shorten(last_error or '', 200)} Retry with different arguments, try "
                "another approach, or finish and report the failure."
            )

        if round_items:
            round_history.append(tuple(round_items))
            rounds = len(round_history)
            max_period = min(5, rounds // 2)
            matched = False
            hard_period = 0
            for period in range(1, max_period + 1):
                # Only compare complete, aligned cycles; this avoids treating
                # a half-finished cycle (A,B,A,B,A) as a full repeated block.
                if rounds % period:
                    continue
                repeats = round_history[-period:] == round_history[-2 * period : -period]
                # Successive only: the streak survives when this period also
                # matched at its previous checkpoint, exactly `period` rounds
                # ago. Any round that breaks the cycle restarts the count.
                if repeats and streak_rounds.get(period) == rounds - period:
                    cycle_streaks[period] = cycle_streaks.get(period, 0) + 1
                else:
                    cycle_streaks[period] = 1 if repeats else 0
                streak_rounds[period] = rounds
                if repeats:
                    matched = True
                    if cycle_streaks[period] >= limits.stagnant_rounds - 1:
                        hard_period = period
            if matched:
                if not stagnation_warned:
                    turn_notices.append(
                        "the same tool-call/result cycle has repeated; change approach or "
                        "finish. Further repetition will stop the run."
                    )
                    stagnation_warned = True
                if hard_period:
                    _append_guard_notice(logger, conversation, turn_notices, journal)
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
            else:
                # A round that repeats nothing ends the stagnation: re-arm the
                # warning so a later cycle is reported again.
                stagnation_warned = False

        _append_guard_notice(logger, conversation, turn_notices, journal)
        emit(iteration_started, tool_names=tool_names, text=result.text, usage=result.usage)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _queued_turns(
    messages: Sequence[str | TurnMessage],
) -> list[tuple[str, dict[str, Any] | None]]:
    """Split queued user turns into ``(text, journal meta)`` pairs.

    A plain string carries no meta; a :class:`TurnMessage`'s meta is copied so a
    later mutation by the caller cannot reach the journal.
    """
    out: list[tuple[str, dict[str, Any] | None]] = []
    for item in messages:
        if isinstance(item, TurnMessage):
            out.append((item.text, dict(item.meta) if item.meta else None))
        else:
            out.append((str(item), None))
    return out


def _control_error(
    logger: logging.Logger,
    decision: TurnControl,
    messages: list[dict[str, Any]],
    iterations: int,
    tool_calls_made: int,
    *,
    elapsed_ms: float,
    usage: dict[str, Any],
) -> LLMToolLoopError:
    """The loop abort for a pause/stop decision, with its real progress attached."""
    paused = decision.action == "pause"
    return _loop_error(
        logger,
        "run paused by the caller" if paused else "run stopped by the caller",
        "paused" if paused else "cancelled",
        messages,
        iterations,
        tool_calls_made,
        elapsed_ms=elapsed_ms,
        usage=usage,
    )


def _skip_remaining_calls(
    append: Callable[..., None],
    calls: Sequence[Mapping[str, Any]],
    start: int,
) -> None:
    """Record a cancelled result for every tool call that did not run.

    The assistant message already carries all the calls, so a transcript missing
    their matching ``role="tool"`` messages would be invalid for a later resume;
    skipped calls get an honest cancelled result instead.
    """
    content = json.dumps(
        {
            "status": "cancelled",
            "note": "the run was interrupted before this tool call ran; it did not execute",
        }
    )
    for call in calls[start:]:
        append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content})


def _poll_control(
    logger: logging.Logger, control: RunControl | None
) -> TurnControl | None:
    """Ask the run-control hook; a raising hook never breaks the loop."""
    if control is None:
        return None
    try:
        return control()
    except Exception as exc:  # noqa: BLE001 - a controller must never break the run
        logger.warning("tool loop control poll failed: %s: %s", type(exc).__name__, exc)
        return None


def _notify_message(
    logger: logging.Logger,
    observer: MessageCallback | None,
    text: str,
    tool_names: Sequence[str],
) -> None:
    """Report one tool turn's text before its tools run, never breaking the loop."""
    if observer is None:
        return
    try:
        observer(text, list(tool_names))
    except Exception as exc:  # noqa: BLE001 - an observer must never break the run
        logger.warning(
            "tool loop message callback failed: %s: %s", type(exc).__name__, exc
        )


def _validator_passed(
    logger: logging.Logger, validate: TurnValidator, text: str | None
) -> bool:
    """Run a client-side verdict check; a raising check never breaks the loop."""
    try:
        return bool(validate(text or ""))
    except Exception as exc:  # noqa: BLE001 - a validator must never break the run
        logger.warning("tool loop validator failed: %s: %s", type(exc).__name__, exc)
        return False


def _accumulate(target: dict[str, int], usage: Mapping[str, Any] | None) -> None:
    """Add one response's token counters to the cumulative totals."""
    for key, value in token_totals(usage).items():
        target[key] = target.get(key, 0) + value


def _append_guard_notice(
    logger: logging.Logger,
    conversation: list[dict[str, Any]],
    notices: Sequence[str],
    journal: Callable[[Mapping[str, Any]], None] | None = None,
) -> None:
    if not notices:
        return
    message = "[tool-loop guard] " + " ".join(notices)
    logger.warning("tool loop guard: %s", message)
    conversation.append({"role": "user", "content": message})
    if journal is not None:
        journal(
            {
                "role": "user",
                "content": message,
                "meta": {"kind": "notice", "subtype": "guard", "label": "guard"},
            }
        )


def _context_error(
    exc: LLMContextLengthError,
    iterations: int,
    tool_calls_made: int,
    loop_started: float,
    usage: Mapping[str, Any],
) -> LLMContextLengthError:
    """Re-raise a context failure with the loop's real progress attached."""
    return LLMContextLengthError(
        str(exc),
        original=exc.original or exc,
        iterations=iterations,
        tool_calls_made=tool_calls_made,
        elapsed_ms=_elapsed_ms(loop_started),
        usage=dict(usage),
    )


def _loop_error(
    logger: logging.Logger,    message: str,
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

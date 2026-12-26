"""Conversation-persistent agent turns over :class:`models.llm_client.LLMClient`.

:class:`ChatSession` is deliberately thin: it does not reimplement the tool
loop — ``LLMClient.complete(..., handlers=...)`` already drives the model until
it answers without requesting a tool and enforces every guard. The session only
adds multi-turn persistence and a per-turn status result.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agents.agent import Agent
from client.context import PromptUsage
from client.llm_client import LLMClient, LLMResult
from client.tool_loop import Compaction, LoopProgress, LoopState, MessageCallback, RunControl
from core.errors import LLMContextLengthError, LLMError, LLMToolLoopError
from core.metrics import token_totals


def _elapsed_ms(reported: float | None, started: float) -> float:
    """Prefer the client-reported loop duration, else measure the whole turn."""
    if reported is not None:
        return reported
    return (time.perf_counter() - started) * 1000


class RunStatus(str, Enum):
    """Outcome of one :meth:`ChatSession.send` turn."""

    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass(slots=True)
class RunResult:
    """The normalized outcome of one agent turn."""

    status: RunStatus
    text: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    error: str | None = None
    iterations: int = 1
    tool_calls_made: int = 0
    # Wall-clock milliseconds for the whole turn and the tokens it consumed.
    elapsed_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    # Provider-reported prefill speed from the final turn; a context-cache proxy.
    prefill_tokens_per_second: float | None = None
    # Provider-reported decode speed from the final turn; None when unmeasured.
    decode_tokens_per_second: float | None = None
    # Times the conversation was compacted during the turn.
    compactions: int = 0


@dataclass(slots=True)
class SessionTotals:
    """Cumulative accounting across every turn a session has run.

    This is the accounting the conversation itself carries (the checkpoint the
    next resume starts from), not the run-wide total across phases: a planner or
    reviewer runs on its own session.
    """

    iterations: int = 0
    tool_calls_made: int = 0
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "tool_calls_made": self.tool_calls_made,
            "usage": dict(self.usage),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SessionTotals":
        source = data if isinstance(data, Mapping) else {}
        usage = source.get("usage")
        return cls(
            iterations=max(0, int(source.get("iterations") or 0)),
            tool_calls_made=max(0, int(source.get("tool_calls_made") or 0)),
            usage={k: int(v) for k, v in usage.items() if isinstance(v, int)}
            if isinstance(usage, Mapping)
            else {},
        )


@dataclass(slots=True)
class ChatSession:
    """Runs one agent turn per user message, committing the resulting transcript.

    History stores the system message (when the agent has instructions) as
    element 0; :meth:`reset` returns to that initial state.
    """

    client: LLMClient
    agent: Agent
    on_loop: Callable[[LoopProgress], None] | None = None
    # Called with a tool turn's text before its handlers run; console narration and
    # the context an approval prompt shows. Never part of the provider payload.
    on_message: MessageCallback | None = None
    # Append-only execution-journal observer; one call per message the loop appends.
    journal: Callable[[Mapping[str, Any]], None] | None = None
    # Compaction checkpoint observer; called with the recovered knowledge text.
    on_compaction: Callable[[str], None] | None = None
    # Compaction start/finish observer; called with a Compaction snapshot.
    on_compaction_event: Callable[[Compaction], None] | None = None
    # Run-control hook polled at every assistant-turn boundary (pause/stop/inject).
    control: RunControl | None = None
    history: list[dict[str, Any]] = field(init=False, default_factory=list)
    _loop_state: LoopState | None = field(init=False, default=None)
    # Assistant turns, tool calls and tokens accumulated across this session's turns.
    totals: SessionTotals = field(init=False, default_factory=SessionTotals)
    # The provider's real prompt-count anchor for the conversation this session
    # is growing; shared across turns and replaced on reset.
    prompt_usage: PromptUsage = field(init=False, default_factory=PromptUsage)

    @property
    def pending_loop(self) -> LoopState | None:
        """The carry-over accounting of a paused turn, or ``None`` when running."""
        return self._loop_state

    def __post_init__(self) -> None:
        self.history = self._seed()

    def _seed(self) -> list[dict[str, Any]]:
        system = self.agent.system_message()
        return [system] if system is not None else []

    def send(self, user_text: str) -> RunResult:
        """Run one turn for ``user_text`` and commit the resulting transcript."""
        messages = [*self.history, {"role": "user", "content": user_text}]
        return self._send(messages)

    def _send(
        self, messages: Sequence[dict[str, Any]], *, carry: LoopState | None = None
    ) -> RunResult:
        started = time.perf_counter()
        try:
            result = self._complete(messages, carry=carry)
        except LLMToolLoopError as exc:
            # Guard abort: keep the partial transcript so the model sees its
            # failed attempt on the next turn. A pause carries the loop state
            # forward so ``continue_turn`` can resume the same conversation.
            self.history = [dict(message) for message in exc.messages]
            if exc.stop_reason == "paused":
                self._loop_state = LoopState(
                    iterations=exc.iterations,
                    tool_calls_made=exc.tool_calls_made,
                    cumulative_usage=dict(exc.usage),
                )
            return self._finish(
                RunResult(
                    status=RunStatus.ABORTED,
                    messages=self.history,
                    stop_reason=exc.stop_reason,
                    error=str(exc),
                    iterations=exc.iterations,
                    tool_calls_made=exc.tool_calls_made,
                    elapsed_ms=_elapsed_ms(exc.elapsed_ms, started),
                    usage=dict(exc.usage),
                ),
                carry,
            )
        except LLMContextLengthError as exc:
            # Fatal for the turn, but the loop's real progress is still worth reporting.
            return self._finish(
                RunResult(
                    status=RunStatus.FAILED,
                    error=str(exc),
                    iterations=exc.iterations,
                    tool_calls_made=exc.tool_calls_made,
                    elapsed_ms=_elapsed_ms(exc.elapsed_ms, started),
                    usage=dict(exc.usage),
                ),
                carry,
            )
        except LLMError as exc:
            # Provider/boundary failure: leave history unchanged so the turn
            # can be retried.
            return self._finish(
                RunResult(
                    status=RunStatus.FAILED,
                    error=str(exc),
                    elapsed_ms=_elapsed_ms(None, started),
                ),
                carry,
            )

        # The tool-loop transcript excludes the final assistant answer (it lives
        # only in result.text); append it before committing.
        if result.messages is not None:
            transcript = [*result.messages, {"role": "assistant", "content": result.text}]
        else:
            transcript = [*messages, {"role": "assistant", "content": result.text}]
        self.history = transcript
        return self._finish(
            RunResult(
                status=RunStatus.COMPLETED,
                text=result.text,
                messages=transcript,
                iterations=result.iterations,
                tool_calls_made=result.tool_calls_made,
                elapsed_ms=_elapsed_ms(result.elapsed_ms, started),
                usage=dict(result.cumulative_usage),
                prefill_tokens_per_second=result.prefill_tokens_per_second,
                decode_tokens_per_second=result.decode_tokens_per_second,
                compactions=result.compactions,
            ),
            carry,
        )

    def _finish(self, result: RunResult, carry: LoopState | None) -> RunResult:
        """Add one turn's accounting (minus any carried part) to the session totals."""
        prior_iterations = carry.iterations if carry is not None else 0
        prior_calls = carry.tool_calls_made if carry is not None else 0
        prior_usage = token_totals(carry.cumulative_usage if carry is not None else None)
        self.totals.iterations += max(0, int(result.iterations) - prior_iterations)
        self.totals.tool_calls_made += max(0, int(result.tool_calls_made) - prior_calls)
        for key, value in token_totals(result.usage).items():
            delta = value - prior_usage.get(key, 0)
            if delta > 0:
                self.totals.usage[key] = self.totals.usage.get(key, 0) + delta
        return result

    def reset(self) -> None:
        """Drop the conversation, keeping only the system message."""
        self.history = self._seed()
        self._loop_state = None
        self.totals = SessionTotals()
        self.prompt_usage = PromptUsage()

    def replace_history(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        usage: PromptUsage | None = None,
        totals: SessionTotals | None = None,
    ) -> list[dict[str, Any]]:
        """Adopt ``messages`` as the conversation, re-rooted to this agent's system.

        Used by a cold resume that rebuilds a checkpointed conversation: the stored
        system message is replaced with the agent's current one (tools and
        instructions may have changed since the snapshot), any dangling tail — an
        assistant ``tool_calls`` message whose results were never appended — is
        dropped, and the loop state resets. ``totals`` seeds the accounting the
        resumed conversation continues from. The sanitized history is returned.
        """
        seed = self._seed()
        system = seed[0] if seed else None
        body = [dict(message) for message in messages if message.get("role") != "system"]
        body = _drop_dangling_tool_calls(body)
        self.history = [system, *body] if system is not None else body
        self._loop_state = None
        self.totals = totals if totals is not None else SessionTotals()
        self.prompt_usage = usage if usage is not None else PromptUsage()
        return [dict(message) for message in self.history]

    def continue_turn(self) -> RunResult | None:
        """Resume a paused turn from the saved conversation and accounting.

        Sends no new user message: the paused loop already holds the transcript.
        Returns ``None`` when there is no pause to continue (a fresh session, or
        the pause already raced to completion).
        """
        state = self._loop_state
        if state is None:
            return None
        self._loop_state = None
        return self._send(self.history, carry=state)

    def _complete(
        self, messages: Sequence[dict[str, Any]], carry: LoopState | None = None
    ) -> LLMResult:
        kwargs = dict(self.agent.model_kwargs)
        if self.agent.handlers is not None:
            kwargs["tools"] = self.agent.tools
            kwargs["handlers"] = self.agent.handlers
            if self.on_loop is not None:
                kwargs["on_loop"] = self.on_loop
            if self.on_message is not None:
                kwargs["on_message"] = self.on_message
            if self.journal is not None:
                kwargs["journal"] = self.journal
            if self.on_compaction is not None:
                kwargs["on_compaction"] = self.on_compaction
            if self.on_compaction_event is not None:
                kwargs["on_compaction_event"] = self.on_compaction_event
            if self.control is not None:
                kwargs["control"] = self.control
            if carry is not None:
                kwargs["carry"] = carry
            kwargs["prompt_usage"] = self.prompt_usage
        if self.agent.context_notes:
            kwargs["context_notes"] = self.agent.context_notes
        return self.client.complete(messages, **kwargs)


def _drop_dangling_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove a trailing assistant turn whose tool results never arrived.

    A run stopped between the assistant's ``tool_calls`` message and its ``role=tool``
    results would otherwise persist an unanswerable request the provider rejects.
    Only the tail can dangle: mid-conversation the loop always appends results.
    """
    result = list(messages)
    while result:
        last = result[-1]
        if last.get("role") == "assistant" and last.get("tool_calls"):
            result.pop()
            continue
        break
    return result

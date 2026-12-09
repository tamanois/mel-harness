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
from client.llm_client import LLMClient, LLMResult
from client.tool_loop import Compaction, LoopProgress, MessageCallback
from core.errors import LLMContextLengthError, LLMError, LLMToolLoopError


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
    # Times the conversation was compacted during the turn.
    compactions: int = 0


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
    history: list[dict[str, Any]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.history = self._seed()

    def _seed(self) -> list[dict[str, Any]]:
        system = self.agent.system_message()
        return [system] if system is not None else []

    def send(self, user_text: str) -> RunResult:
        """Run one turn for ``user_text`` and commit the resulting transcript."""
        started = time.perf_counter()
        messages = [*self.history, {"role": "user", "content": user_text}]

        try:
            result = self._complete(messages)
        except LLMToolLoopError as exc:
            # Guard abort: keep the partial transcript so the model sees its
            # failed attempt on the next turn.
            self.history = [dict(message) for message in exc.messages]
            return RunResult(
                status=RunStatus.ABORTED,
                messages=self.history,
                stop_reason=exc.stop_reason,
                error=str(exc),
                iterations=exc.iterations,
                tool_calls_made=exc.tool_calls_made,
                elapsed_ms=_elapsed_ms(exc.elapsed_ms, started),
                usage=dict(exc.usage),
            )
        except LLMContextLengthError as exc:
            # Fatal for the turn, but the loop's real progress is still worth reporting.
            return RunResult(
                status=RunStatus.FAILED,
                error=str(exc),
                iterations=exc.iterations,
                tool_calls_made=exc.tool_calls_made,
                elapsed_ms=_elapsed_ms(exc.elapsed_ms, started),
                usage=dict(exc.usage),
            )
        except LLMError as exc:
            # Provider/boundary failure: leave history unchanged so the turn
            # can be retried.
            return RunResult(
                status=RunStatus.FAILED,
                error=str(exc),
                elapsed_ms=_elapsed_ms(None, started),
            )

        # The tool-loop transcript excludes the final assistant answer (it lives
        # only in result.text); append it before committing.
        if result.messages is not None:
            transcript = [*result.messages, {"role": "assistant", "content": result.text}]
        else:
            transcript = [*messages, {"role": "assistant", "content": result.text}]
        self.history = transcript
        return RunResult(
            status=RunStatus.COMPLETED,
            text=result.text,
            messages=transcript,
            iterations=result.iterations,
            tool_calls_made=result.tool_calls_made,
            elapsed_ms=_elapsed_ms(result.elapsed_ms, started),
            usage=dict(result.cumulative_usage),
            prefill_tokens_per_second=result.prefill_tokens_per_second,
            compactions=result.compactions,
        )

    def reset(self) -> None:
        """Drop the conversation, keeping only the system message."""
        self.history = self._seed()

    def _complete(self, messages: Sequence[dict[str, Any]]) -> LLMResult:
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
        if self.agent.context_notes:
            kwargs["context_notes"] = self.agent.context_notes
        return self.client.complete(messages, **kwargs)

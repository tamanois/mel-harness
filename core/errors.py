"""Exception hierarchy for the LLM client.

Callers deal with these types only; litellm/provider exceptions are translated
at the client boundary so the rest of the codebase never imports litellm.
"""

from __future__ import annotations

from typing import Any


class LLMError(Exception):
    """Base class for every error raised by :class:`models.llm_client.LLMClient`."""

    def __init__(self, message: str, *, original: BaseException | None = None) -> None:
        super().__init__(message)
        self.original = original


class LLMAuthError(LLMError):
    """Invalid or missing credentials. Never retried."""


class LLMRateLimitError(LLMError):
    """Provider throttled the request."""


class LLMTimeoutError(LLMError):
    """The request timed out."""


class LLMConnectionError(LLMError):
    """The provider endpoint could not be reached."""


class LLMContextLengthError(LLMError):
    """The prompt exceeded the model context window.

    Carries the tool loop's progress so an aborted run still reports its real
    iteration and tool-call counts instead of the single-turn defaults.
    """

    def __init__(
        self,
        message: str,
        *,
        original: BaseException | None = None,
        iterations: int = 1,
        tool_calls_made: int = 0,
        elapsed_ms: float | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, original=original)
        self.iterations = iterations
        self.tool_calls_made = tool_calls_made
        self.elapsed_ms = elapsed_ms
        self.usage = usage or {}


class LLMRequestError(LLMError):
    """The provider rejected the request payload."""


class LLMImageError(LLMError):
    """An image source could not be read, downloaded, decoded or re-encoded."""


class TelegramError(LLMError):
    """A Telegram Bot API call failed. Messages never contain the bot token."""


class LLMToolLoopError(LLMError):
    """The multi-turn tool loop was aborted by a hard safety guard.

    Carries the conversation built so far so callers can inspect or persist it.
    """

    def __init__(
        self,
        message: str,
        *,
        stop_reason: str,
        messages: list[dict[str, Any]],
        iterations: int,
        tool_calls_made: int,
        elapsed_ms: float | None = None,
        usage: dict[str, Any] | None = None,
        original: BaseException | None = None,
    ) -> None:
        super().__init__(message, original=original)
        self.stop_reason = stop_reason
        self.messages = messages
        self.iterations = iterations
        self.tool_calls_made = tool_calls_made
        self.elapsed_ms = elapsed_ms
        self.usage = usage or {}

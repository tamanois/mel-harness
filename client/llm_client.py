"""Opinionated, synchronous wrapper around ``litellm.completion``.

Responsibilities:
  * merge call kwargs over instance defaults over hardcoded defaults
  * normalize the "thinking" toggle for llama.cpp/vLLM and native reasoning APIs
  * normalize responses into :class:`LLMResult`
  * normalize image inputs (local paths, URLs, data URLs) into resized data URLs
  * log every request/response/tool execution (secrets redacted)
  * translate provider exceptions into :mod:`models.errors`
  * run a guarded multi-turn tool loop (:meth:`LLMClient.complete` with ``handlers``)
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litellm import completion
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    ContextWindowExceededError,
    RateLimitError,
    Timeout as LiteLLMTimeout,
)
from litellm.utils import token_counter

from client.images import image_part
from client.context import (
    Composition,
    PromptUsage,
    compact_history,
    estimate_request,
    hard_limit_exceeded,
    should_compact,
)
from client.tool_loop import (
    Compaction,
    FinalTurn,
    LoopProgress,
    LoopState,
    MessageCallback,
    RunControl,
    ToolLoopLimits,
    TurnValidator,
    run_tool_loop,
)
from core.config import Settings, compaction_settings
from core.errors import (
    LLMAuthError,
    LLMConnectionError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMTimeoutError,
    LLMToolLoopError,
)
from core.metrics import token_totals
from core.text import shorten, stringify


class _Unset:
    """Sentinel distinguishing "not provided" from an explicit ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNSET"


UNSET = _Unset()


@dataclass(slots=True)
class LLMResult:
    """Provider-agnostic view of one chat completion.

    Speed fields are provider-reported when available (llama.cpp returns a
    ``timings`` block); :attr:`tokens_per_second` degrades to a client-side
    estimate otherwise.
    """

    text: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    usage: dict[str, Any]
    model: str
    latency_ms: float
    thinking: str | None = None
    thinking_tokens: int | None = None
    thinking_tokens_estimated: bool = False
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    # Tool-loop metadata: left at their defaults for a single turn.
    messages: list[dict[str, Any]] | None = None
    iterations: int = 1
    tool_calls_made: int = 0
    # Number of times the conversation was compacted during the call.
    compactions: int = 0
    # Wall-clock milliseconds for the whole call: the request for a single turn,
    # the entire tool loop when tools were driven.
    elapsed_ms: float | None = None
    cumulative_usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None

    @property
    def tokens_per_second(self) -> float | None:
        """Provider-reported decode speed, else completion tokens / wall clock."""
        if self.decode_tokens_per_second is not None:
            return self.decode_tokens_per_second
        completion = self.usage.get("completion_tokens")
        if isinstance(completion, int) and self.latency_ms > 0:
            return completion / (self.latency_ms / 1000)
        return None


@dataclass(slots=True)
class LLMStreamChunk:
    """One normalized streaming delta."""

    delta: str | None
    thinking_delta: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


def _resolve(value: Any, default: Any) -> Any:
    return default if isinstance(value, _Unset) else value


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` over ``base`` (override wins)."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


_DEBUG_TEXT_LIMIT = 2000
_DEBUG_TOOL_LIMIT = 4000


def _redact(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    safe = dict(kwargs)
    if safe.get("api_key"):
        safe["api_key"] = "***"
    messages = safe.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        safe["messages"] = [_redact_message(message) for message in messages]
    return safe


def _redact_message(message: Any) -> Any:
    """Replace base64 image payloads with their size so logs stay readable."""
    if not isinstance(message, Mapping):
        return message
    content = message.get("content")
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return message
    redacted = dict(message)
    redacted["content"] = [_redact_content_part(part) for part in content]
    return redacted


def _redact_content_part(part: Any) -> Any:
    if not isinstance(part, Mapping):
        return part
    image = part.get("image_url")
    if not isinstance(image, Mapping):
        return part
    url = image.get("url")
    if not isinstance(url, str) or not url.startswith("data:"):
        return part
    header, _, payload = url.partition(",")
    redacted = dict(part)
    redacted["image_url"] = {**image, "url": f"{header},<{len(payload)} chars omitted>"}
    return redacted


def _thinking_label(kwargs: Mapping[str, Any]) -> str:
    thinking = kwargs.get("thinking")
    if isinstance(thinking, Mapping):
        return json.dumps(thinking, default=str)
    if "reasoning_effort" in kwargs:
        return f"effort={kwargs['reasoning_effort']}"
    template = (kwargs.get("extra_body") or {}).get("chat_template_kwargs") or {}
    if "enable_thinking" in template:
        return f"enable_thinking={template['enable_thinking']}"
    return "-"


def _translate(exc: BaseException) -> LLMError:
    """Map a litellm/provider exception onto the local hierarchy."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, ContextWindowExceededError):
        return LLMContextLengthError(str(exc), original=exc)
    if isinstance(exc, AuthenticationError):
        return LLMAuthError(str(exc), original=exc)
    if isinstance(exc, RateLimitError):
        return LLMRateLimitError(str(exc), original=exc)
    if isinstance(exc, LiteLLMTimeout):
        return LLMTimeoutError(str(exc), original=exc)
    if isinstance(exc, APIConnectionError):
        return LLMConnectionError(str(exc), original=exc)
    if isinstance(exc, BadRequestError):
        return LLMRequestError(str(exc), original=exc)
    if isinstance(exc, APIError):
        return LLMError(str(exc), original=exc)
    return LLMError(f"{type(exc).__name__}: {exc}", original=exc)


def _completion(**kwargs: Any) -> Any:
    """Call ``litellm.completion`` with an untyped result.

    litellm's overloads return ``ChatResult | Coroutine``; this client is sync-only,
    so the union is narrowed here once instead of at every call site.
    """
    return completion(**kwargs)


def _notify_compaction(
    logger: logging.Logger,
    callback: Callable[[Compaction], None] | None,
    event: Compaction,
) -> None:
    """Fire a compaction observer without letting it break the run."""
    if callback is None:
        return
    try:
        callback(event)
    except Exception as exc:  # noqa: BLE001 - an observer must never break the run
        logger.warning("compaction observer failed: %s: %s", type(exc).__name__, exc)


#: Provider errors that will never succeed on a retry.
_DETERMINISTIC_ERRORS = (ContextWindowExceededError, BadRequestError, AuthenticationError)
_RETRY_BACKOFF_CAP = 8.0


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return dict(usage.model_dump())
    if isinstance(usage, Mapping):
        return dict(usage)
    return {}


def _as_float(value: Any) -> float | None:
    """Coerce provider numbers, ignoring bools and junk."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _reasoning_tokens(usage: Mapping[str, Any]) -> int | None:
    """``usage.completion_tokens_details.reasoning_tokens`` when the provider reports it."""
    details = usage.get("completion_tokens_details")
    if isinstance(details, Mapping):
        value = details.get("reasoning_tokens")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _count_tokens(text: str, model: str, logger: logging.Logger | None = None) -> int | None:
    """Best-effort token count for text the provider did not meter.

    Same approach litellm uses for streamed reasoning: tokenize the reasoning
    text. llama.cpp reports no per-reasoning-token count (``timings.predicted_n``
    covers answer + thinking), so this is an approximation, never authoritative.
    """
    try:
        return int(token_counter(model=model, text=text, count_response_tokens=True))
    except Exception as exc:  # noqa: BLE001 - estimation must never break a request
        if logger is not None:
            logger.debug(
                "thinking token estimate failed model=%s: %s: %s",
                model,
                type(exc).__name__,
                exc,
            )
        return None


def _provider_timings(response: Any) -> dict[str, Any]:
    """llama.cpp/llama-server ``timings`` block, surfaced by litellm as an extra field."""
    extra = getattr(response, "model_extra", None)
    timings = extra.get("timings") if isinstance(extra, Mapping) else None
    return dict(timings) if isinstance(timings, Mapping) else {}


def _to_result(response: Any, latency_ms: float, logger: logging.Logger | None = None) -> LLMResult:
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)

    text = getattr(message, "content", None) if message is not None else None

    tool_calls: list[dict[str, Any]] = []
    for call in getattr(message, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        tool_calls.append(
            {
                "id": getattr(call, "id", "") or "",
                "type": "function",
                "function": {
                    "name": getattr(function, "name", "") or "",
                    "arguments": getattr(function, "arguments", "") or "{}",
                },
            }
        )

    thinking = getattr(message, "reasoning_content", None) if message is not None else None
    if thinking is None and message is not None:
        thinking = (getattr(message, "model_extra", None) or {}).get("reasoning_content")

    usage = _usage_dict(getattr(response, "usage", None))
    timings = _provider_timings(response)
    model = getattr(response, "model", "") or ""

    thinking_tokens = _reasoning_tokens(usage)
    thinking_estimated = False
    if thinking_tokens is None and isinstance(thinking, str) and thinking:
        thinking_tokens = _count_tokens(thinking, model, logger)
        thinking_estimated = thinking_tokens is not None
        if thinking_estimated and logger is not None:
            logger.debug("thinking tokens estimated model=%s tokens=%d", model, thinking_tokens)

    return LLMResult(
        text=text,
        tool_calls=tool_calls,
        finish_reason=getattr(choice, "finish_reason", None) if choice is not None else None,
        usage=usage,
        model=model,
        latency_ms=latency_ms,
        thinking=thinking,
        thinking_tokens=thinking_tokens,
        thinking_tokens_estimated=thinking_estimated,
        prefill_tokens_per_second=_as_float(timings.get("prompt_per_second")),
        decode_tokens_per_second=_as_float(timings.get("predicted_per_second")),
        raw=response,
    )


class LLMClient:
    """Thin, sync-only chat client over litellm."""

    def __init__(self, config: Settings, *, logger: logging.Logger | None = None) -> None:
        self.model_name = config.model_name
        self.api_key = config.api_key.get_secret_value()
        self.timeout = config.timeout
        self.llm_host = config.llm_host
        self.api_base = config.api_base or config.llm_host
        self.num_retries = config.num_retries
        self.show_thinking = config.llm_show_thinking

        self.max_agent_loop = config.max_agent_loop
        self.max_tool_calls_per_loop = config.max_tool_calls_per_loop
        self.max_consecutive_tool_errors = config.max_consecutive_tool_errors
        self.max_identical_tool_calls = config.max_identical_tool_calls
        self.max_stagnant_rounds = config.max_stagnant_rounds

        self._image_options: dict[str, Any] = {
            "max_side": config.image_max_side,
            "quality": config.image_jpeg_quality,
            "timeout": config.image_download_timeout,
            "max_download_bytes": config.image_max_download_bytes,
            "user_agent": config.image_user_agent,
        }

        self._log_payloads = config.log_payloads
        self._logger = logger or logging.getLogger(__name__)
        self.settings = config
        self._last_prompt_estimate = 0
        self._compaction_client_cached: LLMClient | None = None
        self._defaults: dict[str, Any] = {
            "temperature": config.default_temperature,
            "max_tokens": config.default_max_tokens,
            "stream": False,
            "thinking": config.enable_thinking,
        }
        self._logger.debug(
            "llm client ready model=%s api_base=%s timeout=%ss retries=%d "
            "defaults(temperature=%s max_tokens=%s thinking=%s) "
            "guards(agent_loop=%d calls_per_loop=%d consecutive_errors=%d identical_calls=%d stagnant_rounds=%d) "
            "images(max_side=%d quality=%d download_timeout=%ss max_download_bytes=%d)",
            self.model_name,
            self.api_base,
            self.timeout,
            self.num_retries,
            self._defaults["temperature"],
            self._defaults["max_tokens"],
            config.enable_thinking,
            self.max_agent_loop,
            self.max_tool_calls_per_loop,
            self.max_consecutive_tool_errors,
            self.max_identical_tool_calls,
            self.max_stagnant_rounds,
            self._image_options["max_side"],
            self._image_options["quality"],
            self._image_options["timeout"],
            self._image_options["max_download_bytes"],
        )

    # ------------------------------------------------------------------ public

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        system: str | None = None,
        images: Sequence[str | Path] | None = None,
        temperature: float | None | _Unset = UNSET,
        max_tokens: int | None | _Unset = UNSET,
        top_p: float | None | _Unset = UNSET,
        thinking: bool | str | Mapping[str, Any] | None | _Unset = UNSET,
        tools: Sequence[Mapping[str, Any]] | None | _Unset = UNSET,
        tool_choice: str | Mapping[str, Any] | None | _Unset = UNSET,
        response_format: Mapping[str, Any] | None | _Unset = UNSET,
        stop: str | Sequence[str] | None | _Unset = UNSET,
        seed: int | None | _Unset = UNSET,
        extra_body: Mapping[str, Any] | None | _Unset = UNSET,
        stream: bool | _Unset = UNSET,
        handlers: Mapping[str, Callable[..., Any]] | None = None,
        max_agent_loop: int | _Unset = UNSET,
        max_tool_calls_per_loop: int | _Unset = UNSET,
        max_consecutive_tool_errors: int | _Unset = UNSET,
        max_identical_tool_calls: int | _Unset = UNSET,
        max_stagnant_rounds: int | _Unset = UNSET,
        max_seconds: float | None | _Unset = UNSET,
        on_loop: Callable[[LoopProgress], None] | None = None,
        on_message: MessageCallback | None = None,
        validate_turn: TurnValidator | None = None,
        final_turn: FinalTurn | None = None,
        journal: Callable[[Mapping[str, Any]], None] | None = None,
        on_compaction: Callable[[str], None] | None = None,
        on_compaction_event: Callable[[Compaction], None] | None = None,
        context_notes: Sequence[str] = (),
        control: RunControl | None = None,
        carry: LoopState | None = None,
        prompt_usage: PromptUsage | None = None,
        **overrides: Any,
    ) -> LLMResult:
        """Run one turn, or a guarded tool loop when ``handlers`` is given.

        ``messages`` is a prompt string (optionally paired with ``system``) or a
        full message list. ``images`` entries are local paths, HTTP(S) URLs or
        ``data:`` URLs; each is resized and re-encoded to a data URL. Supplying
        ``handlers`` requires ``tools`` and drives the conversation until the
        model answers without requesting a tool; the returned result then carries
        the transcript, iteration count and tool-call count.

        ``validate_turn`` and ``final_turn`` shape a tool loop only: the first
        ends it as soon as it returns true, the second adds one tools-free turn
        at the ceiling, optionally appending ``final_turn.message`` as a user turn.
        ``on_loop`` reports each finished turn; ``on_message`` reports a tool
        turn's text before its handlers run. All of these are client-side policy
        and never enter the payload.
        """
        payload: dict[str, Any] = {}
        for key, value in (
            ("temperature", temperature),
            ("max_tokens", max_tokens),
            ("top_p", top_p),
            ("thinking", thinking),
            ("tools", tools),
            ("tool_choice", tool_choice),
            ("response_format", response_format),
            ("stop", stop),
            ("seed", seed),
            ("extra_body", extra_body),
            ("stream", stream),
        ):
            if not isinstance(value, _Unset):
                payload[key] = value
        payload.update(overrides)

        if payload.get("stream"):
            raise ValueError("complete() is non-streaming; use stream() instead")

        if handlers is None and (
            validate_turn is not None
            or final_turn is not None
            or control is not None
            or carry is not None
        ):
            raise ValueError(
                "validate_turn/final_turn/control/carry require handlers=; "
                "they only apply to the tool loop"
            )

        prepared = self._prepare_messages(messages, system, images)
        self._logger.debug(
            "complete: mode=%s messages=%d images=%d tools=%d handlers=%d",
            "tool-loop" if handlers is not None else "single",
            len(prepared),
            len(images or ()),
            0 if isinstance(tools, _Unset) or tools is None else len(tools),
            len(handlers or {}),
        )

        if handlers is None:
            result = self._invoke(prepared, payload, None)
            result.elapsed_ms = result.latency_ms
            result.cumulative_usage = token_totals(result.usage)
            return result

        if isinstance(tools, _Unset) or not tools:
            raise ValueError("handlers require tools; declare the tool schemas first")

        prepared, pre_compactions, initial_compaction = self._compact_if_needed(
            prepared, list(tools), context_notes, on_compaction, on_compaction_event
        )
        result = self._run_tool_loop(
            prepared,
            tools=list(tools),
            handlers=handlers,
            payload=payload,
            max_agent_loop=max_agent_loop,
            max_tool_calls_per_loop=max_tool_calls_per_loop,
            max_consecutive_tool_errors=max_consecutive_tool_errors,
            max_identical_tool_calls=max_identical_tool_calls,
            max_stagnant_rounds=max_stagnant_rounds,
            max_seconds=max_seconds,
            on_loop=on_loop,
            on_message=on_message,
            validate_turn=validate_turn,
            final_turn=final_turn,
            journal=journal,
            on_compaction=on_compaction,
            context_notes=context_notes,
            initial_compaction=initial_compaction,
            on_compaction_event=on_compaction_event,
            control=control,
            carry=carry,
            prompt_usage=prompt_usage,
        )
        result.compactions += pre_compactions
        return result

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        *,
        system: str | None = None,
        images: Sequence[str | Path] | None = None,
        **overrides: Any,
    ) -> Iterator[LLMStreamChunk]:
        """Yield normalized deltas for a single turn.

        Tool schemas are rejected here: use ``complete(..., handlers=...)``.
        """
        if overrides.pop("tools", None):
            raise ValueError("streaming with tools is not supported; use complete(..., handlers=...) instead")
        prepared = self._prepare_messages(messages, system, images)
        return self._iter_stream(prepared, overrides)

    # ----------------------------------------------------------------- private

    def _run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[Mapping[str, Any]],
        handlers: Mapping[str, Callable[..., Any]],
        payload: dict[str, Any],
        max_agent_loop: int | _Unset,
        max_tool_calls_per_loop: int | _Unset,
        max_consecutive_tool_errors: int | _Unset,
        max_identical_tool_calls: int | _Unset,
        max_stagnant_rounds: int | _Unset,
        max_seconds: float | None | _Unset,
        on_loop: Callable[[LoopProgress], None] | None = None,
        on_message: MessageCallback | None = None,
        validate_turn: TurnValidator | None = None,
        final_turn: FinalTurn | None = None,
        journal: Callable[[Mapping[str, Any]], None] | None = None,
        on_compaction: Callable[[str], None] | None = None,
        context_notes: Sequence[str] = (),
        initial_compaction: Compaction | None = None,
        on_compaction_event: Callable[[Compaction], None] | None = None,
        control: RunControl | None = None,
        carry: LoopState | None = None,
        prompt_usage: PromptUsage | None = None,
    ) -> LLMResult:
        """Resolve the guard limits and hand control to :mod:`client.tool_loop`."""
        self._validate_tools(tools, handlers)
        limits = ToolLoopLimits(
            agent_loop=_resolve(max_agent_loop, self.max_agent_loop),
            tool_calls_per_loop=_resolve(
                max_tool_calls_per_loop, self.max_tool_calls_per_loop
            ),
            consecutive_errors=_resolve(
                max_consecutive_tool_errors, self.max_consecutive_tool_errors
            ),
            identical_calls=_resolve(max_identical_tool_calls, self.max_identical_tool_calls),
            stagnant_rounds=_resolve(max_stagnant_rounds, self.max_stagnant_rounds),
            max_seconds=_resolve(max_seconds, None),
        )
        return run_tool_loop(
            messages,
            tools=tools,
            handlers=handlers,
            payload=payload,
            limits=limits,
            invoke=self._invoke,
            run_handler=self._run_handler,
            logger=self._logger,
            on_loop=on_loop,
            on_message=on_message,
            validate_turn=validate_turn,
            final_turn=final_turn,
            journal=journal,
            tool_result_max_chars=self.settings.llm_tool_result_max_chars,
            tool_result_keep_last=self.settings.llm_tool_result_keep_last,
            tool_result_keep_bytes=self.settings.llm_tool_result_keep_bytes,
            tool_result_dedupe=self.settings.llm_tool_result_dedupe,
            context_limit=self._context_budget(),
            context_ratio=self.settings.llm_context_compact_ratio,
            elide_ratio=self.settings.llm_context_elide_ratio,
            compact=lambda history, measured: self._compact(
                history,
                notes=context_notes,
                tools=tools,
                on_checkpoint=on_compaction,
                on_event=on_compaction_event,
                measured=measured,
            ),
            initial_compaction=initial_compaction,
            on_compaction_event=on_compaction_event,
            control=control,
            carry=carry,
            prompt_usage=prompt_usage,
        )

    def _prepare_messages(
        self,
        messages: Sequence[Mapping[str, Any]] | str,
        system: str | None,
        images: Sequence[str | Path] | None,
    ) -> list[dict[str, Any]]:
        """Build the message list, attaching normalized images to the last user turn."""
        if isinstance(messages, str):
            prepared: list[dict[str, Any]] = []
            if system:
                prepared.append({"role": "system", "content": system})
            content: Any = messages
            if images:
                content = [{"type": "text", "text": messages}, *self._image_parts(images)]
            prepared.append({"role": "user", "content": content})
            return prepared

        if system is not None:
            raise ValueError("system= is only supported with a prompt string; put it in the message list")

        prepared = [dict(message) for message in messages]
        if not images:
            return prepared
        if not prepared:
            raise ValueError("images= requires at least one message")

        last = prepared[-1]
        if last.get("role") != "user":
            raise ValueError("images= can only be attached to a trailing user message")

        parts = self._image_parts(images)
        content = last.get("content")
        if isinstance(content, str):
            last["content"] = [{"type": "text", "text": content}, *parts]
        elif isinstance(content, list):
            last["content"] = [*content, *parts]
        else:
            raise ValueError("images= requires string or list content in the trailing user message")
        return prepared

    def _image_parts(self, images: Sequence[str | Path]) -> list[dict[str, Any]]:
        return [image_part(source, **self._image_options) for source in images]

    def _invoke(
        self,
        messages: Sequence[Mapping[str, Any]],
        payload: dict[str, Any],
        measured_tokens: int | None = None,
    ) -> LLMResult:
        """Send one request; ``measured_tokens`` is the caller's real prompt size.

        The tool loop knows the provider's exact count for the conversation it is
        growing, so it passes it for logging and for the INFO gate. The preflight
        below stays on the chars/4 estimate: it is a safety rail, not a measurement.
        """
        kwargs = self._build_kwargs(messages, dict(payload))
        started = time.perf_counter()

        composition = estimate_request(kwargs["messages"], kwargs.get("tools"))
        self._log_composition(composition, measured_tokens)
        budget = self._context_budget()
        if hard_limit_exceeded(composition, budget):
            raise LLMContextLengthError(
                f"prompt estimate exceeds the context budget: {composition.format(budget)}"
            )

        self._log_request(kwargs)
        # litellm would retry a deterministic 4xx as well; retry here instead.
        retries = max(0, int(kwargs.pop("num_retries", 0) or 0))
        attempt = 0
        while True:
            try:
                response = _completion(**kwargs)
                break
            except Exception as exc:  # noqa: BLE001 - boundary layer translates everything
                translated = _translate(exc)
                if isinstance(exc, _DETERMINISTIC_ERRORS) or attempt >= retries:
                    self._log_error(exc, translated, started)
                    raise translated from exc
                attempt += 1
                self._logger.warning(
                    "llm request failed after %.0f ms (attempt %d/%d, retrying): %s",
                    (time.perf_counter() - started) * 1000,
                    attempt,
                    retries,
                    exc,
                )
                time.sleep(min(2 ** (attempt - 1), _RETRY_BACKOFF_CAP))

        result = _to_result(response, (time.perf_counter() - started) * 1000, self._logger)
        self._log_response(result)
        return result

    # ---------------------------------------------------------------- context

    def _context_budget(self) -> int:
        """Usable prompt budget: the window minus the room kept for the answer."""
        window = max(1, self.settings.llm_context_tokens)
        # A reserve larger than the window would leave no budget at all.
        reserve = min(max(0, self.settings.llm_context_reserve_tokens), window // 2)
        return max(1, window - reserve)

    def _compaction_client(self) -> "LLMClient":
        """A dedicated client for the consolidation call, carrying its own overrides.

        Falls back to the base configuration when no compaction override is set. The
        client is built once per run and never compacts (a single turn has no handlers).
        """
        if self._compaction_client_cached is None:
            self._compaction_client_cached = LLMClient(
                compaction_settings(self.settings), logger=self._logger
            )
        return self._compaction_client_cached

    def _log_composition(self, composition: Composition, measured: int | None = None) -> None:
        """One line per request: INFO when it matters, DEBUG otherwise.

        ``measured`` is the provider's count for the prompt about to be sent; it
        drives both the line and the INFO gate so the reported size is the real
        one rather than the chars/4 guess, which under-counts code and JSON.
        """
        budget = self._context_budget()
        tokens = measured or composition.total
        growing = tokens >= self._last_prompt_estimate * 1.2
        if tokens * 2 >= budget or growing:
            self._logger.info("context %s", composition.format(budget, measured))
        else:
            self._logger.debug("context %s", composition.format(budget, measured))
        self._last_prompt_estimate = tokens

    def _compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        notes: Sequence[str],
        on_checkpoint: Callable[[str], None] | None = None,
        on_event: Callable[[Compaction], None] | None = None,
    ) -> tuple[list[dict[str, Any]], int, Compaction | None]:
        """Compact before the first request when it is already over the ratio."""
        composition = estimate_request(messages, tools)
        budget = self._context_budget()
        if not should_compact(composition, budget, self.settings.llm_context_compact_ratio):
            return messages, 0, None
        compacted, compaction = self._compact(
            messages, notes=notes, tools=tools, on_checkpoint=on_checkpoint, on_event=on_event
        )
        if compacted is messages:
            return messages, 0, None
        return compacted, 1, compaction

    def _compact(
        self,
        messages: list[dict[str, Any]],
        *,
        notes: Sequence[str] = (),
        tools: Sequence[Mapping[str, Any]] = (),
        on_checkpoint: Callable[[str], None] | None = None,
        on_event: Callable[[Compaction], None] | None = None,
        measured: int | None = None,
    ) -> tuple[list[dict[str, Any]], Compaction]:
        """Consolidate the conversation into a checkpoint, then drop the middle.

        Fires ``on_event`` with a start snapshot before the consolidation call and a
        finish snapshot (carrying ``elapsed_ms``) after the rebuild, so a console
        observer can show the pause while it happens. Returns the rebuilt list and the
        finish snapshot; the list is the same object when compaction would not shrink
        the prompt (for example when the tool schemas dominate), so callers can detect it.
        """
        started = time.perf_counter()
        before_est = estimate_request(messages, tools).total
        before = before_est if measured is None else measured
        source = "estimate" if measured is None else "provider"
        budget = self._context_budget()
        ratio = self.settings.llm_context_compact_ratio
        _notify_compaction(
            self._logger,
            on_event,
            Compaction(
                before=before,
                after=None,
                source=source,
                limit=budget,
                ratio=ratio,
                phase="start",
                messages_before=len(messages),
            ),
        )

        checkpoint = None
        # A consolidation costs a round trip and cannot remove tool schemas, so it
        # is pointless once the prompt is already over the hard limit.
        if self.settings.llm_context_summary and before_est <= budget:
            try:
                checkpoint = self._consolidate(messages) or self._summarize(messages)
            except Exception as exc:  # noqa: BLE001 - consolidation must never break a run
                self._logger.warning(
                    "context consolidation failed: %s: %s", type(exc).__name__, exc
                )
        elif self.settings.llm_context_summary:
            self._logger.info("context consolidation skipped: prompt is already over the budget")

        compacted = compact_history(
            messages,
            keep_last=self.settings.llm_context_keep_last,
            summary=checkpoint,
            notes=notes,
        )
        after = estimate_request(compacted, tools).total
        shrank = after < before_est

        # Persist the checkpoint before the caller swaps in the compacted context,
        # so nothing important is lost if the swap is interrupted.
        if shrank and checkpoint and on_checkpoint is not None:
            try:
                on_checkpoint(checkpoint)
            except Exception as exc:  # noqa: BLE001 - a failed write must not kill the run
                self._logger.warning(
                    "checkpoint persistence failed: %s: %s", type(exc).__name__, exc
                )

        elapsed_ms = (time.perf_counter() - started) * 1000
        finish = Compaction(
            # A non-shrinking attempt reports the estimator's own before/after so the
            # console never compares a provider count with an estimate and looks like
            # it shrank when it did not.
            before=before if shrank else before_est,
            after=after,
            source=source if shrank else "estimate",
            limit=budget,
            ratio=ratio,
            phase="finish",
            elapsed_ms=elapsed_ms,
            messages_before=len(messages),
            messages_after=len(compacted),
            checkpoint=bool(checkpoint),
            applied=shrank,
        )
        _notify_compaction(self._logger, on_event, finish)

        if not shrank:
            self._logger.debug(
                "context compaction skipped: estimated %d -> %d elapsed_ms=%.0f",
                before_est,
                after,
                elapsed_ms,
            )
            return messages, finish

        self._logger.info(
            "context compacted messages=%d->%d est=%d->%d checkpoint=%s elapsed_ms=%.0f",
            len(messages),
            len(compacted),
            before_est,
            after,
            "yes" if checkpoint else "no",
            elapsed_ms,
        )
        return compacted, finish

    def _consolidate(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Ask the model for a checkpoint that lets the run continue after compaction."""
        client = self._compaction_client()
        budget = client._context_budget()
        transcript = self._summary_input(messages, max_chars=max(2_000, (budget // 2) * 4))
        system = (
            "You are preparing an agent to continue its task with less conversation context. "
            "Write a checkpoint, not a summary. Preserve: progress (what is done, what remains); "
            "active findings with the evidence paths or ids that support them; decisions and why; "
            "unresolved questions and contradictions; failed approaches; and the next actions. "
            "Reference files and evidence ids verbatim so they can be re-read, and keep the numbers "
            "the next step needs. Do not invent facts. Plain text with short headings."
        )
        self._logger.info("context consolidation start chars=%d", len(transcript))
        result = client.complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": transcript},
            ],
            max_tokens=max(128, self.settings.llm_context_summary_max_words * 2),
        )
        text = self._parse_checkpoint((result.text or "").strip())
        self._logger.info(
            "context consolidation done chars=%d elapsed_ms=%.0f",
            len(text),
            result.latency_ms,
        )
        return text

    def _parse_checkpoint(self, text: str) -> str:
        """Leniently clean a free-text checkpoint; never raises."""
        body = text.strip()
        if body.startswith("```") and body.endswith("```"):
            lines = body.splitlines()
            if len(lines) >= 3:
                body = "\n".join(lines[1:-1]).strip()
        limit = self.settings.llm_context_summary_max_words
        words = body.split()
        if len(words) > limit:
            body = " ".join(words[:limit]) + " …"
        return body

    def _summarize(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Ask the model for a short recap of the turns about to be elided."""
        client = self._compaction_client()
        budget = client._context_budget()
        transcript = self._summary_input(messages, max_chars=max(2_000, (budget // 2) * 4))
        system = (
            "Summarise the work so far in at most "
            f"{self.settings.llm_context_summary_max_words} words. Keep the goal, the decisions, "
            "the files created or changed, the commands run, the errors hit and what is still "
            "pending. Do not invent facts. Plain text, no headings."
        )
        self._logger.info("context summary start chars=%d", len(transcript))
        result = client.complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": transcript},
            ],
            max_tokens=max(128, self.settings.llm_context_summary_max_words * 2),
        )
        text = (result.text or "").strip()
        self._logger.info(
            "context summary done chars=%d elapsed_ms=%.0f", len(text), result.latency_ms
        )
        return text

    @staticmethod
    def _summary_input(messages: Sequence[Mapping[str, Any]], *, max_chars: int) -> str:
        """Render the transcript for the summariser, truncated head+tail when needed."""
        parts: list[str] = []
        for message in messages:
            role = str(message.get("role") or "")
            if role == "system":
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content:
                calls = message.get("tool_calls") or []
                content = f"[{len(calls)} tool call(s)]" if calls else ""
            if content:
                parts.append(f"{role}: {content}")
        text = "\n\n".join(parts)
        if len(text) <= max_chars:
            return text
        half = max_chars // 2
        omitted = len(text) - max_chars
        return f"{text[:half]}\n\n[...{omitted} chars omitted...]\n\n{text[-half:]}"

    def _iter_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        overrides: Mapping[str, Any],
    ) -> Iterator[LLMStreamChunk]:
        kwargs = self._build_kwargs(messages, dict(overrides))
        kwargs["stream"] = True
        kwargs.setdefault("stream_options", {"include_usage": True})
        self._log_request(kwargs)
        self._logger.info(
            "llm stream start model=%s messages=%d",
            kwargs.get("model"),
            len(kwargs.get("messages") or []),
        )
        started = time.perf_counter()
        chunks = 0
        first_delta_ms: float | None = None
        finish_reason: str | None = None
        last_usage: dict[str, Any] = {}
        try:
            for chunk in _completion(**kwargs):
                choices = getattr(chunk, "choices", None) or []
                choice = choices[0] if choices else None
                delta_obj = None
                if choice is not None:
                    delta_obj = getattr(choice, "delta", None) or getattr(choice, "message", None)
                text = getattr(delta_obj, "content", None) if delta_obj is not None else None
                thinking = getattr(delta_obj, "reasoning_content", None) if delta_obj is not None else None
                if thinking is None and delta_obj is not None:
                    thinking = (getattr(delta_obj, "model_extra", None) or {}).get("reasoning_content")
                finish = getattr(choice, "finish_reason", None) if choice is not None else None
                usage = _usage_dict(getattr(chunk, "usage", None)) or None
                if not text and not thinking and finish is None and not usage:
                    continue

                chunks += 1
                if first_delta_ms is None:
                    first_delta_ms = (time.perf_counter() - started) * 1000
                    self._logger.debug(
                        "llm stream first delta after %.0f ms (text=%s thinking=%s)",
                        first_delta_ms,
                        bool(text),
                        bool(thinking),
                    )
                if finish is not None:
                    finish_reason = finish
                if usage:
                    last_usage = usage
                yield LLMStreamChunk(delta=text, thinking_delta=thinking, finish_reason=finish, usage=usage)
        except Exception as exc:  # noqa: BLE001 - boundary layer translates everything
            self._logger.warning(
                "llm stream failed after %.0f ms: %s: %s",
                (time.perf_counter() - started) * 1000,
                type(exc).__name__,
                exc,
            )
            raise _translate(exc) from exc
        self._logger.info(
            "llm stream finished in %.0f ms chunks=%d first_delta_ms=%s finish=%s usage=%s",
            (time.perf_counter() - started) * 1000,
            chunks,
            "n/a" if first_delta_ms is None else f"{first_delta_ms:.0f}",
            finish_reason,
            {key: last_usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        )

    def _build_kwargs(self, messages: Sequence[Mapping[str, Any]], overrides: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for name, default in self._defaults.items():
            value = overrides.pop(name, UNSET)
            payload[name] = default if isinstance(value, _Unset) else value
        payload.update(overrides)

        extra_body = payload.pop("extra_body", None)
        thinking = payload.pop("thinking", UNSET)

        thinking_extra: dict[str, Any] = {}
        if isinstance(thinking, bool):
            # llama.cpp / vLLM chat-template switch
            thinking_extra = {"chat_template_kwargs": {"enable_thinking": thinking}}
        elif isinstance(thinking, str):
            # OpenAI-style effort: "low" | "medium" | "high"
            payload["reasoning_effort"] = thinking
        elif isinstance(thinking, Mapping):
            # Anthropic / Gemini style native param
            payload["thinking"] = dict(thinking)

        merged_extra = _deep_merge(thinking_extra, extra_body or {})
        if merged_extra:
            payload["extra_body"] = merged_extra

        # Drop unset optionals so litellm keeps its own provider defaults.
        payload = {key: value for key, value in payload.items() if value is not None}

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "api_base": self.api_base,
            "api_key": self.api_key,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }
        kwargs.update(payload)
        return kwargs

    def _validate_tools(
        self,
        tools: Sequence[Mapping[str, Any]],
        handlers: Mapping[str, Callable[..., Any]],
    ) -> None:
        declared: set[str] = set()
        for tool in tools:
            function = tool.get("function") if isinstance(tool, Mapping) else None
            if not isinstance(function, Mapping) or not function.get("name"):
                raise ValueError(
                    "each tool must look like {'type': 'function', 'function': {'name': ..., 'parameters': ...}}"
                )
            declared.add(str(function["name"]))

        missing = declared - set(handlers)
        if missing:
            raise ValueError(f"tools declared without handlers: {sorted(missing)}")

    def _run_handler(
        self,
        handlers: Mapping[str, Callable[..., Any]],
        name: str,
        raw_arguments: str,
    ) -> tuple[str, bool]:
        """Execute one tool call, returning ``(content_for_model, succeeded)``."""
        self._logger.info("tool call -> %s(%s)", name, shorten(raw_arguments))
        try:
            parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            self._logger.warning("tool %s got invalid JSON arguments: %s", name, exc)
            return json.dumps({"error": f"invalid JSON arguments: {exc}"}), False

        if not isinstance(parsed, dict):
            self._logger.warning("tool %s got non-object arguments: %s", name, shorten(raw_arguments))
            return json.dumps({"error": "tool arguments must be a JSON object"}), False

        handler = handlers.get(name)
        if handler is None:
            self._logger.warning("model called undeclared tool %s", name)
            return json.dumps({"error": f"unknown tool '{name}'"}), False

        started = time.perf_counter()
        try:
            output = handler(**parsed)
        except Exception as exc:  # noqa: BLE001 - tool failures become tool messages
            self._logger.warning("tool %s failed: %s", name, exc)
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), False

        elapsed_ms = (time.perf_counter() - started) * 1000
        content = stringify(output)
        self._logger.info("tool result <- %s in %.1f ms: %s", name, elapsed_ms, shorten(content))
        if self._log_payloads:
            self._logger.debug(
                "tool payload %s args=%s result=%s",
                name,
                shorten(raw_arguments, _DEBUG_TOOL_LIMIT),
                shorten(content, _DEBUG_TOOL_LIMIT),
            )
        return content, True

    # ----------------------------------------------------------------- logging

    def _log_request(self, kwargs: Mapping[str, Any]) -> None:
        tools = kwargs.get("tools") or []
        names = [str((tool.get("function") or {}).get("name")) for tool in tools if isinstance(tool, Mapping)]
        self._logger.info(
            "llm request model=%s api_base=%s messages=%d tools=%s temperature=%s max_tokens=%s stream=%s thinking=%s",
            kwargs.get("model"),
            kwargs.get("api_base"),
            len(kwargs.get("messages") or []),
            names or "-",
            kwargs.get("temperature"),
            kwargs.get("max_tokens"),
            kwargs.get("stream", False),
            _thinking_label(kwargs),
        )
        messages = kwargs.get("messages") or []
        self._logger.debug(
            "llm request detail roles=%s tool_choice=%s response_format=%s extra_body_keys=%s",
            [message.get("role") for message in messages if isinstance(message, Mapping)],
            kwargs.get("tool_choice"),
            bool(kwargs.get("response_format")),
            sorted((kwargs.get("extra_body") or {}).keys()),
        )
        if self._log_payloads:
            self._logger.debug(
                "llm request payload: %s",
                json.dumps(_redact(kwargs), indent=2, default=str, ensure_ascii=False),
            )

    def _log_response(self, result: LLMResult) -> None:
        tool_names = [call.get("function", {}).get("name") for call in result.tool_calls]
        self._logger.info(
            "llm response model=%s latency_ms=%.0f finish_reason=%s tool_calls=%d "
            "tool_names=%s thinking_chars=%d usage=%s",
            result.model,
            result.latency_ms,
            result.finish_reason,
            len(result.tool_calls),
            tool_names or "-",
            len(result.thinking or ""),
            {key: result.usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        )
        self._logger.debug(
            "llm response detail prefill_tps=%s decode_tps=%s thinking_tokens=%s estimated=%s",
            result.prefill_tokens_per_second,
            result.decode_tokens_per_second,
            result.thinking_tokens,
            result.thinking_tokens_estimated,
        )
        if self._log_payloads:
            self._logger.debug("llm response text: %s", (result.text or "")[:2000])
            if result.thinking:
                self._logger.debug(
                    "llm response thinking: %s", shorten(result.thinking, _DEBUG_TEXT_LIMIT)
                )
            if result.tool_calls:
                self._logger.debug(
                    "llm response tool_calls: %s",
                    json.dumps(result.tool_calls, indent=2, default=str, ensure_ascii=False),
                )

    def _log_error(self, exc: BaseException, translated: LLMError, started: float) -> None:
        self._logger.error(
            "llm request failed after %.0f ms: %s: %s (original=%s)",
            (time.perf_counter() - started) * 1000,
            type(translated).__name__,
            translated,
            type(exc).__name__,
        )


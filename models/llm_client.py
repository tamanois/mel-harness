"""Opinionated, synchronous wrapper around ``litellm.completion``.

Responsibilities:
  * merge call kwargs over instance defaults over hardcoded defaults
  * normalize the "thinking" toggle for llama.cpp/vLLM and native reasoning APIs
  * normalize responses into :class:`LLMResult`
  * log every request/response/tool execution (secrets redacted)
  * translate provider exceptions into :mod:`models.errors`
  * run a guarded multi-turn tool loop (:meth:`LLMClient.run_tools`)
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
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

from config import Settings
from models.errors import (
    LLMAuthError,
    LLMConnectionError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMTimeoutError,
    LLMToolLoopError,
)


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


@dataclass(slots=True)
class LLMToolRunResult:
    """Outcome of :meth:`LLMClient.run_tools`."""

    result: LLMResult
    messages: list[dict[str, Any]]
    iterations: int
    tool_calls_made: int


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


def _canonical_json(raw: str) -> str:
    """Stable representation of tool arguments, used for repeat detection."""
    try:
        return json.dumps(json.loads(raw), sort_keys=True, default=str)
    except (ValueError, TypeError):
        return raw


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except TypeError:  # pragma: no cover - defensive
        return str(value)


def _redact(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    safe = dict(kwargs)
    if safe.get("api_key"):
        safe["api_key"] = "***"
    return safe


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


def _count_tokens(text: str, model: str) -> int | None:
    """Best-effort token count for text the provider did not meter.

    Same approach litellm uses for streamed reasoning: tokenize the reasoning
    text. llama.cpp reports no per-reasoning-token count (``timings.predicted_n``
    covers answer + thinking), so this is an approximation, never authoritative.
    """
    try:
        return int(token_counter(model=model, text=text, count_response_tokens=True))
    except Exception:  # noqa: BLE001 - estimation must never break a request
        return None


def _provider_timings(response: Any) -> dict[str, Any]:
    """llama.cpp/llama-server ``timings`` block, surfaced by litellm as an extra field."""
    extra = getattr(response, "model_extra", None)
    timings = extra.get("timings") if isinstance(extra, Mapping) else None
    return dict(timings) if isinstance(timings, Mapping) else {}


def _to_result(response: Any, latency_ms: float) -> LLMResult:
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
        thinking_tokens = _count_tokens(thinking, model)
        thinking_estimated = thinking_tokens is not None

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

        self.max_tool_iterations = config.max_tool_iterations
        self.max_tool_calls = config.max_tool_calls
        self.max_consecutive_tool_errors = config.max_consecutive_tool_errors
        self.max_identical_tool_calls = config.max_identical_tool_calls

        self._log_payloads = config.log_payloads
        self._logger = logger or logging.getLogger(__name__)
        self._defaults: dict[str, Any] = {
            "temperature": config.default_temperature,
            "max_tokens": config.default_max_tokens,
            "stream": False,
            "thinking": config.enable_thinking,
        }

    # ------------------------------------------------------------------ public

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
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
        **overrides: Any,
    ) -> LLMResult:
        """Single chat completion. ``stream=True`` is rejected; use :meth:`stream`."""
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

        return self._invoke(messages, payload)

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        **overrides: Any,
    ) -> LLMResult:
        """Convenience wrapper: build a ``system`` + ``user`` message list."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.complete(messages, **overrides)

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        **overrides: Any,
    ) -> Iterator[LLMStreamChunk]:
        """Yield normalized deltas for a single turn.

        Tool schemas are rejected here: use :meth:`run_tools` for tool calling.
        """
        if overrides.get("tools"):
            raise ValueError("streaming with tools is not supported; use run_tools() instead")
        return self._iter_stream(messages, overrides)

    def run_tools(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        handlers: Mapping[str, Callable[..., Any]],
        *,
        max_iterations: int | _Unset = UNSET,
        max_tool_calls: int | _Unset = UNSET,
        max_consecutive_tool_errors: int | _Unset = UNSET,
        max_identical_tool_calls: int | _Unset = UNSET,
        max_seconds: float | None | _Unset = UNSET,
        **overrides: Any,
    ) -> LLMToolRunResult:
        """Run the model until it stops requesting tools.

        Guards (all overridable per call) abort with :class:`LLMToolLoopError` and
        carry the partial transcript:
          * ``max_iterations``          - assistant turns
          * ``max_tool_calls``          - total tool executions
          * ``max_consecutive_tool_errors`` - failing tools in a row
          * ``max_identical_tool_calls``    - same tool + arguments repeats
          * ``max_seconds``             - wall-clock budget for the whole loop
        """
        self._validate_tools(tools, handlers)
        iteration_limit = _resolve(max_iterations, self.max_tool_iterations)
        tool_call_limit = _resolve(max_tool_calls, self.max_tool_calls)
        error_limit = _resolve(max_consecutive_tool_errors, self.max_consecutive_tool_errors)
        identical_limit = _resolve(max_identical_tool_calls, self.max_identical_tool_calls)
        seconds = _resolve(max_seconds, None)
        deadline = None if seconds is None else time.monotonic() + float(seconds)

        conversation: list[dict[str, Any]] = [dict(message) for message in messages]
        iterations = 0
        tool_calls_made = 0
        consecutive_errors = 0
        seen_calls: dict[str, int] = {}

        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise self._loop_error(
                    f"tool loop exceeded max_seconds={seconds}",
                    "timeout",
                    conversation,
                    iterations,
                    tool_calls_made,
                )
            if iterations >= iteration_limit:
                raise self._loop_error(
                    f"tool loop hit max_iterations={iteration_limit} without a final answer",
                    "max_iterations",
                    conversation,
                    iterations,
                    tool_calls_made,
                )

            iterations += 1
            result = self.complete(conversation, tools=list(tools), **overrides)

            if not result.tool_calls:
                return LLMToolRunResult(
                    result=result,
                    messages=conversation,
                    iterations=iterations,
                    tool_calls_made=tool_calls_made,
                )

            conversation.append(
                {
                    "role": "assistant",
                    "content": result.text,
                    "tool_calls": result.tool_calls,
                }
            )

            for call in result.tool_calls:
                if tool_calls_made >= tool_call_limit:
                    raise self._loop_error(
                        f"tool loop exceeded max_tool_calls={tool_call_limit}",
                        "max_tool_calls",
                        conversation,
                        iterations,
                        tool_calls_made,
                    )
                tool_calls_made += 1

                function = call.get("function") or {}
                name = str(function.get("name") or "")
                raw_arguments = str(function.get("arguments") or "{}")

                signature = f"{name}:{_canonical_json(raw_arguments)}"
                seen_calls[signature] = seen_calls.get(signature, 0) + 1
                if seen_calls[signature] > identical_limit:
                    raise self._loop_error(
                        f"tool '{name}' called {seen_calls[signature]} times with identical arguments",
                        "repeated_tool_call",
                        conversation,
                        iterations,
                        tool_calls_made,
                    )

                content, ok = self._run_handler(handlers, name, raw_arguments)
                consecutive_errors = 0 if ok else consecutive_errors + 1
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": content,
                    }
                )
                if consecutive_errors >= error_limit:
                    raise self._loop_error(
                        f"tool loop aborted after {consecutive_errors} consecutive tool errors",
                        "tool_errors",
                        conversation,
                        iterations,
                        tool_calls_made,
                    )

    # ----------------------------------------------------------------- private

    def _invoke(self, messages: Sequence[Mapping[str, Any]], payload: dict[str, Any]) -> LLMResult:
        kwargs = self._build_kwargs(messages, dict(payload))
        started = time.perf_counter()
        self._log_request(kwargs)
        try:
            response = _completion(**kwargs)
        except Exception as exc:  # noqa: BLE001 - boundary layer translates everything
            self._log_error(exc, started)
            raise _translate(exc) from exc

        result = _to_result(response, (time.perf_counter() - started) * 1000)
        self._log_response(result)
        return result

    def _iter_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        overrides: Mapping[str, Any],
    ) -> Iterator[LLMStreamChunk]:
        kwargs = self._build_kwargs(messages, dict(overrides))
        kwargs["stream"] = True
        kwargs.setdefault("stream_options", {"include_usage": True})
        self._log_request(kwargs)
        started = time.perf_counter()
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
                yield LLMStreamChunk(delta=text, thinking_delta=thinking, finish_reason=finish, usage=usage)
        except Exception as exc:  # noqa: BLE001 - boundary layer translates everything
            self._logger.warning("llm stream failed after %.0f ms: %s", (time.perf_counter() - started) * 1000, exc)
            raise _translate(exc) from exc
        self._logger.info("llm stream finished in %.0f ms", (time.perf_counter() - started) * 1000)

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
        try:
            parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            self._logger.warning("tool %s got invalid JSON arguments: %s", name, exc)
            return json.dumps({"error": f"invalid JSON arguments: {exc}"}), False

        if not isinstance(parsed, dict):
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
        self._logger.info("tool %s ok in %.1f ms args=%s", name, elapsed_ms, raw_arguments[:200])
        return _stringify(output), True

    def _loop_error(
        self,
        message: str,
        stop_reason: str,
        messages: list[dict[str, Any]],
        iterations: int,
        tool_calls_made: int,
    ) -> LLMToolLoopError:
        self._logger.warning("tool loop aborted (%s): %s", stop_reason, message)
        return LLMToolLoopError(
            message,
            stop_reason=stop_reason,
            messages=messages,
            iterations=iterations,
            tool_calls_made=tool_calls_made,
        )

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
        if self._log_payloads:
            self._logger.debug(
                "llm request payload: %s",
                json.dumps(_redact(kwargs), indent=2, default=str, ensure_ascii=False),
            )

    def _log_response(self, result: LLMResult) -> None:
        self._logger.info(
            "llm response model=%s latency_ms=%.0f finish_reason=%s tool_calls=%d usage=%s",
            result.model,
            result.latency_ms,
            result.finish_reason,
            len(result.tool_calls),
            {key: result.usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
        )
        if self._log_payloads:
            self._logger.debug("llm response text: %s", (result.text or "")[:2000])
            if result.tool_calls:
                self._logger.debug(
                    "llm response tool_calls: %s",
                    json.dumps(result.tool_calls, indent=2, default=str, ensure_ascii=False),
                )

    def _log_error(self, exc: BaseException, started: float) -> None:
        self._logger.error(
            "llm request failed after %.0f ms: %s: %s",
            (time.perf_counter() - started) * 1000,
            type(exc).__name__,
            exc,
        )


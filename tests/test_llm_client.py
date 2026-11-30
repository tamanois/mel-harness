"""Unit tests for LLMClient. Litellm is mocked; no network access required.

Run with: python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import unittest
from typing import Any
from unittest import mock

from config import Settings
from models import llm_client as llm_client_module
from models.errors import LLMError, LLMToolLoopError
from models.llm_client import LLMClient

WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class _Function:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        self.id = call_id
        self.type = "function"
        self.function = _Function(name, json.dumps(arguments))


class _Message:
    def __init__(self, content: str | None = None, tool_calls: list[_ToolCall] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []
        self.model_extra: dict[str, Any] = {}


class _Choice:
    def __init__(self, message: _Message, finish_reason: str = "stop") -> None:
        self.message = message
        self.finish_reason = finish_reason


class _Response:
    def __init__(
        self,
        message: _Message,
        finish_reason: str = "stop",
        usage: dict[str, Any] | None = None,
        model_extra: dict[str, Any] | None = None,
    ) -> None:
        self.choices = [_Choice(message, finish_reason)]
        self.usage = usage or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        self.model = "fake-model"
        self.model_extra = model_extra or {}


def _response(content: str) -> _Response:
    return _Response(_Message(content))


def _tool_response(*calls: _ToolCall) -> _Response:
    return _Response(_Message(None, list(calls)), finish_reason="tool_calls")


class _StreamDelta:
    def __init__(self, content: str | None = None, reasoning_content: str | None = None) -> None:
        self.content = content
        self.reasoning_content = reasoning_content


class _StreamChoice:
    def __init__(self, delta: _StreamDelta, finish_reason: str | None = None) -> None:
        self.delta = delta
        self.finish_reason = finish_reason


class _StreamChunk:
    def __init__(
        self,
        content: str | None = None,
        thinking: str | None = None,
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        self.choices = [_StreamChoice(_StreamDelta(content, thinking), finish_reason)]
        self.usage = usage


def _client(**overrides: Any) -> LLMClient:
    # Explicit values keep assertions independent of a local .env or of process
    # env vars (VS Code loads .env into terminal environments).
    values: dict[str, Any] = {
        "api_key": "none",
        "api_base": "http://localhost:9/v1",
        "model_name": "test-model",
        "default_temperature": None,
        "default_max_tokens": None,
        "enable_thinking": None,
        "num_retries": 0,
        "log_payloads": False,
        "max_tool_iterations": 8,
        "max_tool_calls": 200,
        "max_consecutive_tool_errors": 3,
        "max_identical_tool_calls": 4,
    }
    values.update(overrides)
    # _cli_parse_args=[] stops Settings from consuming unittest's argv.
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = Settings(_cli_parse_args=[], _env_file=None, **values)
    return LLMClient(settings)


class DefaultsTests(unittest.TestCase):
    def test_defaults_are_forwarded(self) -> None:
        client = _client(default_temperature=0.25, enable_thinking=True)
        with mock.patch.object(llm_client_module, "completion", return_value=_response("hi")) as call:
            result = client.complete([{"role": "user", "content": "yo"}])

        kwargs = call.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.25)
        self.assertEqual(kwargs["api_base"], "http://localhost:9/v1")
        self.assertEqual(kwargs["api_key"], "none")
        self.assertFalse(kwargs["stream"])
        self.assertTrue(kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(result.text, "hi")

    def test_call_kwargs_beat_defaults(self) -> None:
        client = _client(default_temperature=0.9)
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            client.complete([{"role": "user", "content": "yo"}], temperature=0.0, max_tokens=64)

        kwargs = call.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["max_tokens"], 64)

    def test_thinking_unset_sends_no_extra_body(self) -> None:
        client = _client()
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            client.complete([{"role": "user", "content": "yo"}])

        self.assertNotIn("extra_body", call.call_args.kwargs)

    def test_native_thinking_dict_is_passed_through(self) -> None:
        client = _client()
        thinking = {"type": "enabled", "budget_tokens": 1024}
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            client.complete([{"role": "user", "content": "yo"}], thinking=thinking)

        self.assertEqual(call.call_args.kwargs["thinking"], thinking)
        self.assertNotIn("extra_body", call.call_args.kwargs)

    def test_caller_extra_body_wins_over_thinking(self) -> None:
        client = _client(enable_thinking=True)
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            client.complete(
                [{"role": "user", "content": "yo"}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )

        merged = call.call_args.kwargs["extra_body"]["chat_template_kwargs"]
        self.assertFalse(merged["enable_thinking"])

    def test_complete_rejects_stream(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete([{"role": "user", "content": "yo"}], stream=True)


class ErrorTranslationTests(unittest.TestCase):
    def test_unknown_exception_becomes_llm_error(self) -> None:
        with mock.patch.object(llm_client_module, "completion", side_effect=RuntimeError("boom")):
            with self.assertRaises(LLMError) as ctx:
                _client().complete([{"role": "user", "content": "yo"}])

        self.assertIsInstance(ctx.exception.original, RuntimeError)


class MetricsTests(unittest.TestCase):
    def test_llama_cpp_timings_are_exposed(self) -> None:
        response = _Response(
            _Message("hi"),
            model_extra={"timings": {"prompt_per_second": 123.4, "predicted_per_second": 45.6}},
        )
        with mock.patch.object(llm_client_module, "completion", return_value=response):
            result = _client().complete([{"role": "user", "content": "yo"}])

        self.assertAlmostEqual(result.prefill_tokens_per_second or 0, 123.4)
        self.assertAlmostEqual(result.decode_tokens_per_second or 0, 45.6)
        self.assertAlmostEqual(result.tokens_per_second or 0, 45.6)

    def test_missing_timings_fall_back_to_latency_estimate(self) -> None:
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        with mock.patch.object(llm_client_module, "completion", return_value=_Response(_Message("hi"), usage=usage)):
            result = _client().complete([{"role": "user", "content": "yo"}])

        self.assertIsNone(result.prefill_tokens_per_second)
        self.assertIsNone(result.decode_tokens_per_second)
        self.assertIsNotNone(result.tokens_per_second)

    def test_reasoning_tokens_come_from_usage_details(self) -> None:
        usage: dict[str, Any] = {
            "prompt_tokens": 10,
            "completion_tokens": 50,
            "total_tokens": 60,
            "completion_tokens_details": {"reasoning_tokens": 32},
        }
        with mock.patch.object(llm_client_module, "completion", return_value=_Response(_Message("hi"), usage=usage)):
            result = _client().complete([{"role": "user", "content": "yo"}])

        self.assertEqual(result.thinking_tokens, 32)
        self.assertFalse(result.thinking_tokens_estimated)

    def test_reasoning_content_is_captured_and_tokenized(self) -> None:
        message = _Message("answer")
        message.model_extra = {"reasoning_content": "because..."}
        with mock.patch.object(llm_client_module, "completion", return_value=_Response(message)):
            with mock.patch.object(llm_client_module, "token_counter", return_value=42) as counter:
                result = _client().complete([{"role": "user", "content": "yo"}])

        self.assertEqual(result.thinking, "because...")
        self.assertEqual(result.thinking_tokens, 42)
        self.assertTrue(result.thinking_tokens_estimated)
        self.assertEqual(counter.call_args.kwargs["text"], "because...")

    def test_tokenizer_failure_leaves_count_unknown(self) -> None:
        message = _Message("answer")
        message.model_extra = {"reasoning_content": "because..."}
        with mock.patch.object(llm_client_module, "completion", return_value=_Response(message)):
            with mock.patch.object(llm_client_module, "token_counter", side_effect=RuntimeError("no vocab")):
                result = _client().complete([{"role": "user", "content": "yo"}])

        self.assertIsNone(result.thinking_tokens)
        self.assertFalse(result.thinking_tokens_estimated)
        self.assertEqual(result.text, "answer")


class StreamTests(unittest.TestCase):
    def test_stream_yields_text_and_usage(self) -> None:
        chunks = [
            _StreamChunk("Hello"),
            _StreamChunk(", world", finish_reason="stop"),
            _StreamChunk(usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
        ]
        with mock.patch.object(llm_client_module, "completion", return_value=iter(chunks)) as call:
            received = list(_client().stream([{"role": "user", "content": "hi"}]))

        self.assertEqual("".join(chunk.delta or "" for chunk in received), "Hello, world")
        self.assertEqual(received[1].finish_reason, "stop")
        self.assertEqual(received[-1].usage, {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
        kwargs = call.call_args.kwargs
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["stream_options"], {"include_usage": True})

    def test_stream_exposes_thinking_deltas(self) -> None:
        chunks = [_StreamChunk(thinking="pondering"), _StreamChunk("answer")]
        with mock.patch.object(llm_client_module, "completion", return_value=iter(chunks)):
            received = list(_client().stream([{"role": "user", "content": "hi"}]))

        self.assertEqual(received[0].thinking_delta, "pondering")
        self.assertIsNone(received[0].delta)
        self.assertEqual(received[1].delta, "answer")

    def test_stream_rejects_tools_immediately(self) -> None:
        with self.assertRaises(ValueError):
            _client().stream([{"role": "user", "content": "hi"}], tools=[WEATHER_TOOL])

    def test_mid_stream_error_is_translated(self) -> None:
        def boom(**kwargs: Any) -> Any:
            yield _StreamChunk("partial")
            raise RuntimeError("connection dropped")

        with mock.patch.object(llm_client_module, "completion", side_effect=boom):
            with self.assertRaises(LLMError):
                list(_client().stream([{"role": "user", "content": "hi"}]))


class ToolLoopTests(unittest.TestCase):
    def test_tool_call_is_executed_and_fed_back(self) -> None:
        calls: list[str] = []

        def get_weather(city: str) -> dict[str, Any]:
            calls.append(city)
            return {"city": city, "temperature_c": 21}

        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("It is 21C in Lisbon."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            run = _client().run_tools(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": get_weather},
            )

        self.assertEqual(calls, ["Lisbon"])
        self.assertEqual(run.iterations, 2)
        self.assertEqual(run.tool_calls_made, 1)
        self.assertEqual(run.result.text, "It is 21C in Lisbon.")
        self.assertEqual(run.messages[-2]["role"], "assistant")
        self.assertEqual(run.messages[-1]["role"], "tool")
        self.assertEqual(run.messages[-1]["tool_call_id"], "call_1")

    def test_max_iterations_guard(self) -> None:
        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client().run_tools(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: city},
                    max_iterations=2,
                )

        self.assertEqual(ctx.exception.stop_reason, "max_iterations")
        self.assertEqual(ctx.exception.iterations, 2)

    def test_identical_call_guard(self) -> None:
        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client().run_tools(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: city},
                    max_iterations=10,
                    max_identical_tool_calls=2,
                )

        self.assertEqual(ctx.exception.stop_reason, "repeated_tool_call")

    def test_tool_call_budget_guard(self) -> None:
        two_calls = _tool_response(
            _ToolCall("a", "get_weather", {"city": "A"}),
            _ToolCall("b", "get_weather", {"city": "B"}),
        )
        with mock.patch.object(llm_client_module, "completion", return_value=two_calls):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client().run_tools(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: city},
                    max_tool_calls=1,
                )

        self.assertEqual(ctx.exception.stop_reason, "max_tool_calls")

    def test_unknown_tool_becomes_error_message(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "delete_everything", {})),
            _response("Understood."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            run = _client().run_tools(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: city},
            )

        self.assertIn("unknown tool", run.messages[-1]["content"])
        self.assertEqual(run.result.text, "Understood.")

    def test_handler_exception_is_reported_to_the_model(self) -> None:
        def explode(city: str) -> None:
            raise RuntimeError(f"no data for {city}")

        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Mars"})),
            _response("Sorry."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            run = _client().run_tools(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": explode},
            )

        self.assertIn("RuntimeError", run.messages[-1]["content"])

    def test_consecutive_error_guard(self) -> None:
        def explode(city: str) -> None:
            raise RuntimeError("down")

        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client().run_tools(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": explode},
                    max_consecutive_tool_errors=2,
                )

        self.assertEqual(ctx.exception.stop_reason, "tool_errors")

    def test_missing_handler_is_rejected_up_front(self) -> None:
        with self.assertRaises(ValueError):
            _client().run_tools(
                [{"role": "user", "content": "hi"}],
                tools=[WEATHER_TOOL],
                handlers={},
            )


if __name__ == "__main__":
    unittest.main()

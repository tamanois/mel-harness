"""Unit tests for LLMClient. Litellm is mocked; no network access required.

Run with: python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import unittest
from typing import Any
from unittest import mock

from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings
from core.errors import LLMError, LLMToolLoopError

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
        "max_agent_loop": 200,
        "max_tool_calls": 25,
        "max_consecutive_tool_errors": 3,
        "max_identical_tool_calls": 4,
        "max_stagnant_rounds": 3,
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

    def test_show_thinking_is_exposed_by_the_client(self) -> None:
        self.assertTrue(_client(llm_show_thinking=True).show_thinking)
        self.assertFalse(_client().show_thinking)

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


class MessageTests(unittest.TestCase):
    def test_prompt_string_with_system_builds_messages(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            _client().complete("hello", system="be brief")

        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "be brief"})
        self.assertEqual(messages[1], {"role": "user", "content": "hello"})

    def test_system_with_message_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete([{"role": "user", "content": "hi"}], system="be brief")

    def test_handlers_require_tools(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete(
                [{"role": "user", "content": "hi"}],
                handlers={"get_weather": lambda city: city},
            )

    def test_guard_kwargs_are_not_forwarded(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
            _client().complete(
                [{"role": "user", "content": "hi"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: city},
                max_agent_loop=3,
                max_tool_calls=5,
                max_stagnant_rounds=4,
            )

        kwargs = call.call_args.kwargs
        self.assertNotIn("max_agent_loop", kwargs)
        self.assertNotIn("max_tool_calls", kwargs)
        self.assertNotIn("max_stagnant_rounds", kwargs)

    def test_images_are_attached_to_the_trailing_user_message(self) -> None:
        part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}
        with mock.patch.object(llm_client_module, "image_part", return_value=part) as image:
            with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")) as call:
                _client(image_max_side=1024).complete("what is this?", images=["photo.png"])

        self.assertEqual(image.call_args.args, ("photo.png",))
        self.assertEqual(image.call_args.kwargs["max_side"], 1024)
        content = call.call_args.kwargs["messages"][-1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "what is this?"})
        self.assertEqual(content[1], part)

    def test_images_require_a_trailing_user_message(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete([{"role": "assistant", "content": "hi"}], images=["photo.png"])

    def test_stream_accepts_a_prompt_string(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", return_value=iter([_StreamChunk("hi")])
        ) as call:
            list(_client().stream("hello", system="be brief"))

        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "be brief"})
        self.assertEqual(messages[1], {"role": "user", "content": "hello"})


class RedactionTests(unittest.TestCase):
    def test_data_urls_are_truncated_in_logged_payloads(self) -> None:
        payload = {
            "api_key": "secret",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + "A" * 40},
                        },
                    ],
                }
            ],
        }

        redacted = llm_client_module._redact(payload)

        self.assertEqual(redacted["api_key"], "***")
        part = redacted["messages"][0]["content"][1]
        self.assertEqual(part["image_url"]["url"], "data:image/jpeg;base64,<40 chars omitted>")
        self.assertTrue(
            payload["messages"][0]["content"][1]["image_url"]["url"].endswith("A" * 40)
        )


class LoggingTests(unittest.TestCase):
    def test_single_turn_logs_request_and_response_at_info(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")):
            with self.assertLogs("client.llm_client", level="INFO") as logs:
                _client().complete("hello")

        output = "\n".join(logs.output)
        self.assertIn("llm request model=test-model", output)
        self.assertIn("llm response model=fake-model", output)

    def test_payloads_are_only_logged_when_enabled(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")):
            with self.assertLogs("client.llm_client", level="DEBUG") as logs:
                _client().complete("hello")
        self.assertNotIn("llm request payload", "\n".join(logs.output))

        with mock.patch.object(llm_client_module, "completion", return_value=_response("ok")):
            with self.assertLogs("client.llm_client", level="DEBUG") as logs:
                _client(log_payloads=True).complete("hello")
        self.assertIn("llm request payload", "\n".join(logs.output))

    def test_request_failure_logs_translated_error(self) -> None:
        with mock.patch.object(llm_client_module, "completion", side_effect=RuntimeError("boom")):
            with self.assertLogs("client.llm_client", level="ERROR") as logs:
                with self.assertRaises(LLMError):
                    _client().complete("hello")

        output = "\n".join(logs.output)
        self.assertIn("llm request failed", output)
        self.assertIn("LLMError", output)
        self.assertIn("original=RuntimeError", output)

    def test_tool_loop_lifecycle_is_logged_at_info(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("Sunny."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertLogs("client.llm_client", level="INFO") as logs:
                _client().complete(
                    [{"role": "user", "content": "weather?"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                )

        output = "\n".join(logs.output)
        self.assertIn("tool loop start", output)
        self.assertIn("tool loop agent_loop 1/", output)
        self.assertIn("assistant requested 1 tool call(s)", output)
        self.assertIn("tool call -> get_weather", output)
        self.assertIn("tool result <- get_weather", output)
        self.assertIn("tool loop finished", output)

    def test_non_object_tool_arguments_log_a_warning(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", "{bad")),
            _response("ok"),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertLogs("client.llm_client", level="WARNING") as logs:
                _client().complete(
                    [{"role": "user", "content": "weather?"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: city},
                )

        self.assertIn("non-object arguments", "\n".join(logs.output))

    def test_thinking_token_estimate_logs_debug(self) -> None:
        message = _Message("answer")
        message.model_extra = {"reasoning_content": "because..."}
        with mock.patch.object(llm_client_module, "completion", return_value=_Response(message)):
            with mock.patch.object(llm_client_module, "token_counter", return_value=42):
                with self.assertLogs("client.llm_client", level="DEBUG") as logs:
                    _client().complete("hello")

        self.assertIn("thinking tokens estimated", "\n".join(logs.output))

    def test_stream_logs_lifecycle(self) -> None:
        chunks = [_StreamChunk("Hello"), _StreamChunk(" world", finish_reason="stop")]
        with mock.patch.object(llm_client_module, "completion", return_value=iter(chunks)):
            with self.assertLogs("client.llm_client", level="INFO") as logs:
                list(_client().stream([{"role": "user", "content": "hi"}]))

        output = "\n".join(logs.output)
        self.assertIn("llm stream start", output)
        self.assertIn("llm stream finished", output)
        self.assertIn("chunks=2", output)

    def test_stream_first_delta_logged_at_debug(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", return_value=iter([_StreamChunk("hi")])
        ):
            with self.assertLogs("client.llm_client", level="DEBUG") as logs:
                list(_client().stream([{"role": "user", "content": "hi"}]))

        self.assertIn("llm stream first delta after", "\n".join(logs.output))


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
            result = _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": get_weather},
            )

        messages = result.messages or []
        self.assertEqual(calls, ["Lisbon"])
        self.assertEqual(result.iterations, 2)
        self.assertEqual(result.tool_calls_made, 1)
        self.assertEqual(result.text, "It is 21C in Lisbon.")
        self.assertEqual(messages[-2]["role"], "assistant")
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertEqual(messages[-1]["tool_call_id"], "call_1")

    def test_max_agent_loop_guard_aborts(self) -> None:
        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client(max_stagnant_rounds=10).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_agent_loop=2,
                )

        self.assertEqual(ctx.exception.stop_reason, "max_agent_loop")
        self.assertEqual(ctx.exception.iterations, 2)

    def test_identical_call_guard_blocks_and_continues(self) -> None:
        same_call = _ToolCall("call_x", "get_weather", {"city": "X"})
        responses = [
            _tool_response(same_call),
            _tool_response(same_call),
            _tool_response(same_call),
            _response("Done."),
        ]
        calls: list[str] = []
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client(max_stagnant_rounds=10).complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: calls.append(city) or {"city": city}},
                max_identical_tool_calls=2,
            )

        self.assertEqual(calls, ["X", "X"])
        self.assertEqual(result.text, "Done.")
        self.assertEqual(result.tool_calls_made, 2)
        self.assertIn("repeated identical tool call", str(result.messages))
        self.assertIn("blocked because it repeated", str(result.messages))

    def test_tool_call_budget_guard_blocks_and_continues(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _tool_response(
                _ToolCall("b", "get_weather", {"city": "B"}),
                _ToolCall("c", "get_weather", {"city": "C"}),
            ),
            _response("Done."),
        ]
        calls: list[str] = []
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client().complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: calls.append(city) or {"city": city}},
                max_tool_calls=1,
            )

        self.assertEqual(calls, ["A"])
        self.assertEqual(result.tool_calls_made, 1)
        self.assertEqual(result.text, "Done.")
        self.assertIn("tool call budget reached", str(result.messages))
        self.assertIn("max_tool_calls=1", str(result.messages))

    def test_unknown_tool_becomes_error_message(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "delete_everything", {})),
            _response("Understood."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: city},
            )

        messages = result.messages or []
        self.assertIn("unknown tool", messages[-1]["content"])
        self.assertEqual(result.text, "Understood.")

    def test_handler_exception_is_reported_to_the_model(self) -> None:
        def explode(city: str) -> None:
            raise RuntimeError(f"no data for {city}")

        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Mars"})),
            _response("Sorry."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": explode},
            )

        messages = result.messages or []
        self.assertIn("RuntimeError", messages[-1]["content"])

    def test_consecutive_error_guard_warns_and_continues(self) -> None:
        def explode(city: str) -> None:
            raise RuntimeError(f"down for {city}")

        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _tool_response(_ToolCall("b", "get_weather", {"city": "B"})),
            _tool_response(_ToolCall("c", "get_weather", {"city": "C"})),
            _response("Done."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client(max_stagnant_rounds=10).complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": explode},
                max_consecutive_tool_errors=2,
            )

        self.assertEqual(result.text, "Done.")
        self.assertEqual(result.tool_calls_made, 3)
        self.assertIn("2 consecutive tool calls failed", str(result.messages))
        self.assertIn("Last error", str(result.messages))

    def test_max_seconds_guard_warns_and_continues(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _response("Done."),
        ]
        with mock.patch.object(
            llm_client_module.time,
            "monotonic",
            side_effect=[0.0, 0.0, 2.0],
        ):
            with mock.patch.object(llm_client_module, "completion", side_effect=responses):
                result = _client(max_stagnant_rounds=10).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_seconds=1,
                )

        self.assertEqual(result.text, "Done.")
        self.assertIn("max_seconds=1", str(result.messages))

    def test_stagnation_guard_aborts_repeated_round(self) -> None:
        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client(max_stagnant_rounds=3).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_agent_loop=20,
                    max_tool_calls=100,
                    max_identical_tool_calls=100,
                )

        self.assertEqual(ctx.exception.stop_reason, "stagnation")
        self.assertEqual(ctx.exception.iterations, 3)

    def test_stagnation_guard_detects_alternating_cycle(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _tool_response(_ToolCall("b", "get_weather", {"city": "B"})),
        ] * 3
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client(max_stagnant_rounds=3).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_agent_loop=20,
                    max_tool_calls=100,
                    max_identical_tool_calls=100,
                )

        self.assertEqual(ctx.exception.stop_reason, "stagnation")
        self.assertEqual(ctx.exception.iterations, 6)

    def test_stagnation_warning_does_not_block_a_broken_cycle(self) -> None:
        repeated = _tool_response(_ToolCall("a", "get_weather", {"city": "A"}))
        responses = [
            repeated,
            repeated,
            _tool_response(_ToolCall("b", "get_weather", {"city": "B"})),
            _response("Done."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client(max_stagnant_rounds=3).complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                max_agent_loop=20,
                max_identical_tool_calls=100,
            )

        self.assertEqual(result.text, "Done.")
        self.assertIn("same tool-call/result cycle", str(result.messages))

    def test_missing_handler_is_rejected_up_front(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete(
                [{"role": "user", "content": "hi"}],
                tools=[WEATHER_TOOL],
                handlers={},
            )


class LoopMetricsTests(unittest.TestCase):
    def test_loop_reports_elapsed_time_and_cumulative_tokens(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("It is 21C."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
            )

        self.assertIsNotNone(result.elapsed_ms)
        self.assertGreaterEqual(result.elapsed_ms or 0, 0.0)
        # Two responses, each reporting 1/1/2 tokens.
        self.assertEqual(
            result.cumulative_usage,
            {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        )

    def test_single_turn_reports_latency_and_usage(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_response("hi")):
            result = _client().complete("hello")

        self.assertEqual(result.elapsed_ms, result.latency_ms)
        self.assertEqual(result.cumulative_usage["total_tokens"], 2)

    def test_on_loop_is_called_once_per_agent_loop(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("It is 21C."),
        ]
        progress: list[Any] = []
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                on_loop=progress.append,
            )

        self.assertEqual([item.iteration for item in progress], [1, 2])
        self.assertEqual(progress[0].limit, 200)
        self.assertEqual(progress[0].tool_names, ["get_weather"])
        self.assertEqual(progress[1].tool_names, [])
        self.assertEqual(progress[1].text, "It is 21C.")
        self.assertEqual(progress[1].cumulative_usage["total_tokens"], 4)
        self.assertGreaterEqual(progress[1].total_elapsed_ms, progress[1].elapsed_ms)

    def test_on_loop_runs_before_a_guard_abort(self) -> None:
        always_tool = _tool_response(_ToolCall("call_x", "get_weather", {"city": "X"}))
        progress: list[Any] = []
        with mock.patch.object(llm_client_module, "completion", return_value=always_tool):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client(max_stagnant_rounds=3).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_agent_loop=20,
                    max_tool_calls=100,
                    max_identical_tool_calls=100,
                    on_loop=progress.append,
                )

        self.assertEqual([item.iteration for item in progress], [1, 2, 3])
        self.assertIsNotNone(ctx.exception.elapsed_ms)
        self.assertGreater(ctx.exception.usage.get("total_tokens", 0), 0)

    def test_on_loop_is_not_forwarded_to_litellm(self) -> None:
        with mock.patch.object(
            llm_client_module, "_completion", return_value=_response("hi")
        ) as completion:
            _client().complete("hello", on_loop=lambda progress: None)

        self.assertNotIn("on_loop", completion.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()

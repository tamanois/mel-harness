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
from client.context import estimate_request
from client.llm_client import LLMClient
from client.tool_loop import Compaction, FinalTurn, LoopProgress, TurnControl, TurnMessage
from core.config import Settings
from core.errors import LLMContextLengthError, LLMError, LLMToolLoopError
from tests import support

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

READ_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}

WRITE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path"],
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


def _response(content: str, usage: dict[str, Any] | None = None) -> _Response:
    return _Response(_Message(content), usage=usage)


def _tool_response(*calls: _ToolCall, usage: dict[str, Any] | None = None) -> _Response:
    return _Response(_Message(None, list(calls)), finish_reason="tool_calls", usage=usage)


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
        "max_tool_calls_per_loop": 25,
        "max_consecutive_tool_errors": 3,
        "max_identical_tool_calls": 4,
        "max_stagnant_rounds": 3,
    }
    values.update(overrides)
    # _cli_parse_args=[] stops Settings from consuming unittest's argv.
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = support.settings(**values)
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
                max_tool_calls_per_loop=5,
                max_stagnant_rounds=4,
            )

        kwargs = call.call_args.kwargs
        self.assertNotIn("max_agent_loop", kwargs)
        self.assertNotIn("max_tool_calls_per_loop", kwargs)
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

    def test_a_message_injected_during_the_final_answer_is_answered(self) -> None:
        responses = [_response("first answer"), _response("second answer")]
        completed = {"count": 0}
        delivered = {"done": False}

        def completion(*args: Any, **kwargs: Any) -> _Response:
            response = responses[completed["count"]]
            completed["count"] += 1
            return response

        def control() -> Any:
            # The user typed while the first final answer was being generated.
            if completed["count"] >= 1 and not delivered["done"]:
                delivered["done"] = True
                return TurnControl(action="continue", messages=("late direction",))
            return None

        with mock.patch.object(
            llm_client_module, "completion", side_effect=completion
        ) as call:
            result = _client(max_stagnant_rounds=10).complete(
                [{"role": "user", "content": "goal"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                control=control,
            )

        self.assertEqual(result.text, "second answer")
        self.assertEqual(result.iterations, 2)
        sent = call.call_args_list[1].kwargs["messages"]
        self.assertEqual(sent[-2], {"role": "assistant", "content": "first answer"})
        self.assertEqual(sent[-1], {"role": "user", "content": "late direction"})

    def test_a_queued_turn_message_keeps_its_meta_in_the_journal_only(self) -> None:
        responses = [_response("first answer"), _response("second answer")]
        completed = {"count": 0}
        delivered = {"done": False}
        journal: list[dict[str, object]] = []
        calls: list[dict[str, Any]] = []
        attachments = [{"name": "notes.md", "path": ".task/uploads/notes.md", "size": 5, "kind": "text"}]
        meta = {"user_text": "look at this", "attachments": attachments}

        def completion(*args: Any, **kwargs: Any) -> _Response:
            calls.append(kwargs)
            response = responses[completed["count"]]
            completed["count"] += 1
            return response

        def control() -> Any:
            if completed["count"] >= 1 and not delivered["done"]:
                delivered["done"] = True
                return TurnControl(
                    action="continue",
                    messages=(
                        TurnMessage(
                            "look at this\n\nAttached files (saved inside the workspace):\n"
                            "- `.task/uploads/notes.md` (5 B, text) — read it as needed.",
                            meta,
                        ),
                    ),
                )
            return None

        with mock.patch.object(llm_client_module, "completion", side_effect=completion):
            result = _client(max_stagnant_rounds=10).complete(
                [{"role": "user", "content": "goal"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                control=control,
                journal=journal.append,
            )

        self.assertEqual(result.text, "second answer")
        injected = [entry for entry in journal if entry.get("role") == "user" and "look at this" in str(entry.get("content"))]
        self.assertEqual(len(injected), 1)
        self.assertEqual(injected[0]["meta"], meta)
        # The provider payload stays the plain role/content message.
        for call in calls:
            for message in call["messages"]:  # type: ignore[union-attr]
                self.assertNotIn("meta", message)
        # The loop copies the meta, so a later caller edit cannot reach the journal.
        meta["user_text"] = "changed"
        self.assertEqual(injected[0]["meta"]["user_text"], "look at this")

    def test_a_stop_between_tool_calls_cancels_the_remaining_calls(self) -> None:
        called: list[str] = []
        state = {"stop": False}
        two_calls = _tool_response(
            _ToolCall("call_1", "get_weather", {"city": "A"}),
            _ToolCall("call_2", "get_weather", {"city": "B"}),
        )

        def get_weather(city: str) -> dict[str, Any]:
            called.append(city)
            # The user clicked Stop while this call was running.
            state["stop"] = True
            return {"city": city}

        def control() -> Any:
            return TurnControl(action="stop") if state["stop"] else None

        with mock.patch.object(llm_client_module, "completion", return_value=two_calls):
            with self.assertRaises(LLMToolLoopError) as ctx:
                _client(max_stagnant_rounds=10).complete(
                    [{"role": "user", "content": "goal"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": get_weather},
                    control=control,
                )

        self.assertEqual(ctx.exception.stop_reason, "cancelled")
        self.assertEqual(called, ["A"])
        messages = ctx.exception.messages or []
        assistant = [message for message in messages if message.get("tool_calls")][-1]
        self.assertEqual(
            [call["id"] for call in assistant["tool_calls"]], ["call_1", "call_2"]
        )
        # Every requested call has its tool message, so a later resume is valid.
        results = {
            message["tool_call_id"]: json.loads(message["content"])
            for message in messages
            if message.get("role") == "tool"
        }
        self.assertEqual(set(results), {"call_1", "call_2"})
        self.assertEqual(results["call_1"]["city"], "A")
        self.assertEqual(results["call_2"]["status"], "cancelled")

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

    def test_identical_call_guard_resets_every_turn(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "X"})),
            _tool_response(_ToolCall("b", "get_weather", {"city": "X"})),
            _tool_response(_ToolCall("c", "get_weather", {"city": "X"})),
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

        # One identical call per turn is never a repeat: the counter restarts.
        self.assertEqual(calls, ["X", "X", "X"])
        self.assertEqual(result.tool_calls_made, 3)
        self.assertEqual(result.text, "Done.")
        self.assertNotIn("repeated identical tool call", str(result.messages))

    def test_identical_call_guard_blocks_repeats_within_one_turn(self) -> None:
        responses = [
            _tool_response(
                _ToolCall("a", "get_weather", {"city": "X"}),
                _ToolCall("b", "get_weather", {"city": "X"}),
                _ToolCall("c", "get_weather", {"city": "X"}),
            ),
            _tool_response(_ToolCall("d", "get_weather", {"city": "X"})),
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

        # Two run, the third in the same turn is blocked; the next turn restarts
        # the count, so its repeat executes again.
        self.assertEqual(calls, ["X", "X", "X"])
        self.assertEqual(result.tool_calls_made, 3)
        self.assertEqual(result.text, "Done.")
        self.assertIn("repeated identical tool call", str(result.messages))
        self.assertIn("blocked because it repeated", str(result.messages))

    def test_per_loop_tool_budget_blocks_extra_calls_in_the_same_turn(self) -> None:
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
                max_tool_calls_per_loop=1,
            )

        # One call per turn: A in turn 1, B in turn 2, C rejected in turn 2.
        self.assertEqual(calls, ["A", "B"])
        self.assertEqual(result.tool_calls_made, 2)
        self.assertEqual(result.text, "Done.")
        self.assertIn("per-turn tool budget reached", str(result.messages))
        self.assertIn("max_tool_calls_per_loop=1", str(result.messages))

    def test_the_per_loop_budget_resets_on_every_turn(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _tool_response(_ToolCall("b", "get_weather", {"city": "B"})),
            _tool_response(_ToolCall("c", "get_weather", {"city": "C"})),
            _response("Done."),
        ]
        calls: list[str] = []
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client().complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: calls.append(city) or {"city": city}},
                max_tool_calls_per_loop=1,
            )

        # One call per turn is always within budget: the run has no tool-call cap.
        self.assertEqual(calls, ["A", "B", "C"])
        self.assertEqual(result.tool_calls_made, 3)
        self.assertNotIn("per-turn tool budget reached", str(result.messages))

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

    def test_consecutive_error_guard_warns_within_one_turn(self) -> None:
        def explode(city: str) -> None:
            raise RuntimeError(f"down for {city}")

        responses = [
            _tool_response(
                _ToolCall("a", "get_weather", {"city": "A"}),
                _ToolCall("b", "get_weather", {"city": "B"}),
            ),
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
        self.assertEqual(result.tool_calls_made, 2)
        self.assertIn("2 consecutive tool calls failed", str(result.messages))
        self.assertIn("Last error", str(result.messages))

    def test_consecutive_error_guard_resets_every_turn(self) -> None:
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

        # One failure per turn never accumulates into a consecutive run.
        self.assertEqual(result.text, "Done.")
        self.assertEqual(result.tool_calls_made, 3)
        self.assertNotIn("consecutive tool calls failed", str(result.messages))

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

    def test_guard_notices_are_journaled_as_notices_without_meta_in_the_payload(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _response("Done."),
        ]
        journal: list[dict[str, object]] = []
        calls: list[dict[str, object]] = []

        def fake_completion(**kwargs: object) -> object:
            calls.append(kwargs)
            return responses[len(calls) - 1]

        with mock.patch.object(
            llm_client_module.time, "monotonic", side_effect=[0.0, 0.0, 2.0]
        ):
            with mock.patch.object(
                llm_client_module, "completion", side_effect=fake_completion
            ):
                _client(max_stagnant_rounds=10).complete(
                    [{"role": "user", "content": "loop"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    max_seconds=1,
                    journal=journal.append,
                )

        notices = [
            entry for entry in journal if "tool-loop guard" in str(entry.get("content"))
        ]
        self.assertTrue(notices)
        self.assertEqual(
            notices[0]["meta"],
            {"kind": "notice", "subtype": "guard", "label": "guard"},
        )
        # The provider conversation never carries the journal-only metadata.
        for call in calls:
            for message in call["messages"]:  # type: ignore[union-attr]
                self.assertNotIn("meta", message)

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

    def test_stagnation_streak_restarts_after_a_broken_cycle(self) -> None:
        a = _tool_response(_ToolCall("a", "get_weather", {"city": "A"}))
        b = _tool_response(_ToolCall("b", "get_weather", {"city": "B"}))
        responses = [a, a, b, a, a, b, a, a, _response("Done.")]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            result = _client(max_stagnant_rounds=3).complete(
                [{"role": "user", "content": "loop"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                max_agent_loop=20,
            )

        # A,A recurs three times across the run but never twice in a row, so a
        # successive counter must never reach the hard-stop threshold.
        self.assertEqual(result.text, "Done.")
        self.assertEqual(result.iterations, 9)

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

    def test_on_message_fires_before_the_handler_and_only_for_tool_turns(self) -> None:
        seen: list[str] = []
        responses = [
            _Response(
                _Message(
                    "Checking Lisbon.",
                    [_ToolCall("call_1", "get_weather", {"city": "Lisbon"})],
                ),
                finish_reason="tool_calls",
            ),
            _response("It is 21C."),
        ]

        def handler(city: str) -> dict[str, Any]:
            seen.append("handler")
            return {"city": city}

        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": handler},
                on_message=lambda text, names: seen.append(f"{text}|{names}"),
            )

        # Once, with the turn's own text and tools, and before the tool ran.
        self.assertEqual(seen, ["Checking Lisbon.|['get_weather']", "handler"])

    def test_a_tool_turn_without_a_message_reports_empty_text(self) -> None:
        seen: list[tuple[str, list[str]]] = []
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("It is 21C."),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            _client().complete(
                [{"role": "user", "content": "weather?"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                on_message=lambda text, names: seen.append((text, names)),
            )

        self.assertEqual(seen, [("", ["get_weather"])])

    def test_a_raising_message_observer_does_not_break_the_loop(self) -> None:
        responses = [
            _tool_response(_ToolCall("call_1", "get_weather", {"city": "Lisbon"})),
            _response("It is 21C."),
        ]

        def boom(text: str, names: list[str]) -> None:
            raise RuntimeError("observer failed")

        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertLogs("client.llm_client", level="WARNING") as logs:
                result = _client().complete(
                    [{"role": "user", "content": "weather?"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    on_message=boom,
                )

        self.assertEqual(result.text, "It is 21C.")
        self.assertIn("message callback failed", "\n".join(logs.output))

    def test_on_message_is_not_forwarded_to_litellm(self) -> None:
        with mock.patch.object(
            llm_client_module, "_completion", return_value=_response("hi")
        ) as completion:
            _client().complete("hello", on_message=lambda text, names: None)

        self.assertNotIn("on_message", completion.call_args.kwargs)


class RetryPolicyTests(unittest.TestCase):
    """Deterministic provider errors must fail fast; transient ones use the budget."""

    def test_deterministic_errors_are_not_retried(self) -> None:
        client = _client(num_retries=3)
        with mock.patch.object(llm_client_module, "_DETERMINISTIC_ERRORS", (RuntimeError,)):
            with mock.patch.object(
                llm_client_module, "completion", side_effect=RuntimeError("bad request")
            ) as call:
                with self.assertRaises(LLMError):
                    client.complete([{"role": "user", "content": "yo"}])

        self.assertEqual(call.call_count, 1)

    def test_transient_errors_use_the_retry_budget(self) -> None:
        client = _client(num_retries=2)
        responses = [RuntimeError("flaky"), RuntimeError("flaky"), _response("ok")]
        with mock.patch.object(llm_client_module, "_DETERMINISTIC_ERRORS", ()):
            with mock.patch.object(
                llm_client_module, "completion", side_effect=responses
            ) as call:
                with mock.patch.object(llm_client_module.time, "sleep"):
                    result = client.complete([{"role": "user", "content": "yo"}])

        self.assertEqual(call.call_count, 3)
        self.assertEqual(result.text, "ok")

    def test_giving_up_raises_the_translated_error(self) -> None:
        client = _client(num_retries=1)
        with mock.patch.object(llm_client_module, "_DETERMINISTIC_ERRORS", ()):
            with mock.patch.object(
                llm_client_module, "completion", side_effect=RuntimeError("down")
            ):
                with mock.patch.object(llm_client_module.time, "sleep"):
                    with self.assertRaises(LLMError):
                        client.complete([{"role": "user", "content": "yo"}])


class ContextPreflightTests(unittest.TestCase):
    def test_oversized_prompt_is_rejected_before_the_request(self) -> None:
        client = _client(llm_context_tokens=1_000, llm_context_reserve_tokens=0)

        with mock.patch.object(llm_client_module, "completion") as call:
            with self.assertRaises(LLMContextLengthError):
                client.complete([{"role": "user", "content": "a" * 8_000}])

        call.assert_not_called()

    def test_the_reserve_is_subtracted_from_the_window(self) -> None:
        # Budget = 1000 - 400 = 600 tokens; 3000 chars is roughly 750 tokens.
        client = _client(llm_context_tokens=1_000, llm_context_reserve_tokens=400)

        with mock.patch.object(llm_client_module, "completion") as call:
            with self.assertRaises(LLMContextLengthError):
                client.complete([{"role": "user", "content": "a" * 3_000}])

        call.assert_not_called()

    def test_an_oversized_reserve_is_clamped_to_half_the_window(self) -> None:
        client = _client(llm_context_tokens=1_000, llm_context_reserve_tokens=900)

        self.assertEqual(client._context_budget(), 500)

    def test_a_small_prompt_is_sent(self) -> None:
        client = _client(llm_context_tokens=1_000, llm_context_reserve_tokens=0)

        with mock.patch.object(
            llm_client_module, "completion", return_value=_response("hi")
        ) as call:
            result = client.complete([{"role": "user", "content": "yo"}])

        self.assertEqual(result.text, "hi")
        call.assert_called_once()


class ToolResultContextTests(unittest.TestCase):
    def _client(self, **overrides: Any) -> LLMClient:
        values: dict[str, Any] = {
            "llm_context_tokens": 1_000_000,
            "llm_context_reserve_tokens": 0,
            "llm_context_summary": False,
        }
        values.update(overrides)
        return _client(**values)

    def test_results_are_capped_and_identical_reads_are_deduplicated(self) -> None:
        client = self._client(llm_tool_result_max_chars=100)
        reads = [0]

        def read(path: str) -> str:
            reads[0] += 1
            return "x" * 500

        responses = [
            _tool_response(_ToolCall("1", "read_file", {"path": "a.txt"})),
            _tool_response(_ToolCall("2", "read_file", {"path": "a.txt"})),
            _response("done"),
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            result = client.complete(
                [{"role": "user", "content": "read it"}],
                tools=[READ_TOOL],
                handlers={"read_file": read},
            )

        self.assertEqual(result.text, "done")
        self.assertEqual(reads[0], 1)
        self.assertEqual(result.tool_calls_made, 1)

        sent = call.call_args_list[-1].kwargs["messages"]
        tool_messages = [message for message in sent if message.get("role") == "tool"]
        self.assertIn("truncated", tool_messages[0]["content"])
        self.assertIn("duplicate", tool_messages[1]["content"])

    def test_a_mutating_tool_clears_the_dedupe_cache(self) -> None:
        client = self._client()
        reads = [0]

        def read(path: str) -> str:
            reads[0] += 1
            return f"v{reads[0]}"

        responses = [
            _tool_response(_ToolCall("1", "read_file", {"path": "a"})),
            _tool_response(_ToolCall("2", "write_file", {"path": "a", "content": "x"})),
            _tool_response(_ToolCall("3", "read_file", {"path": "a"})),
            _response("done"),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            client.complete(
                [{"role": "user", "content": "go"}],
                tools=[READ_TOOL, WRITE_TOOL],
                handlers={"read_file": read, "write_file": lambda path, content=None: "ok"},
            )

        self.assertEqual(reads[0], 2)

    def test_exec_command_clears_the_dedupe_cache(self) -> None:
        client = self._client()
        reads = [0]

        def read(path: str) -> str:
            reads[0] += 1
            return f"v{reads[0]}"

        exec_tool = {
            "type": "function",
            "function": {
                "name": "exec_command",
                "description": "Run a command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
        responses = [
            _tool_response(_ToolCall("1", "read_file", {"path": "a"})),
            _tool_response(_ToolCall("2", "exec_command", {"command": "touch a"})),
            _tool_response(_ToolCall("3", "read_file", {"path": "a"})),
            _response("done"),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            client.complete(
                [{"role": "user", "content": "go"}],
                tools=[READ_TOOL, exec_tool],
                handlers={"read_file": read, "exec_command": lambda command: "ok"},
            )

        self.assertEqual(reads[0], 2)


class CompactionWiringTests(unittest.TestCase):
    def _messages(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "the goal"},
        ]
        for index in range(20):
            messages.append({"role": "user", "content": f"step {index} " + "a" * 200})
            messages.append({"role": "assistant", "content": "ok"})
        return messages

    def _client(self, **overrides: Any) -> LLMClient:
        values: dict[str, Any] = {
            "llm_context_tokens": 2_000,
            "llm_context_reserve_tokens": 0,
            "llm_context_compact_ratio": 0.5,
            "llm_context_keep_last": 2,
        }
        values.update(overrides)
        return _client(**values)

    def test_compaction_happens_before_the_first_request(self) -> None:
        client = self._client(llm_context_summary=False)

        with mock.patch.object(
            llm_client_module, "completion", return_value=_response("done")
        ) as call:
            result = client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                context_notes=("Plan: plans/p.md",),
            )

        self.assertEqual(result.compactions, 1)
        sent = call.call_args.kwargs["messages"]
        notice = next(
            message["content"]
            for message in sent
            if "context compacted" in str(message.get("content"))
        )
        self.assertIn("Plan: plans/p.md", notice)

    def test_a_pre_loop_compaction_reaches_the_first_progress(self) -> None:
        client = self._client(llm_context_summary=False)
        seen: list[LoopProgress] = []

        with mock.patch.object(llm_client_module, "completion", return_value=_response("done")):
            result = client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                on_loop=seen.append,
            )

        self.assertEqual(result.compactions, 1)
        self.assertTrue(seen)
        info = seen[0].compaction
        self.assertIsNotNone(info)
        self.assertEqual(info.source, "estimate")
        self.assertEqual(info.limit, 2_000)
        self.assertGreater(info.before, info.after)

    def test_compaction_fires_start_and_finish_events_with_a_duration(self) -> None:
        client = self._client(llm_context_summary=False)
        events: list[Compaction] = []

        with mock.patch.object(llm_client_module, "completion", return_value=_response("done")):
            client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                on_compaction_event=events.append,
            )

        self.assertEqual([event.phase for event in events], ["start", "finish"])
        start, finish = events
        self.assertIsNone(start.after)
        self.assertGreater(start.messages_before, 0)
        self.assertIsNotNone(finish.after)
        self.assertIsNotNone(finish.elapsed_ms)
        self.assertGreaterEqual(finish.elapsed_ms, 0.0)
        self.assertFalse(finish.checkpoint)
        self.assertTrue(finish.applied)

    def test_the_summary_is_added_to_the_notice(self) -> None:
        client = self._client(
            llm_context_summary=True,
            llm_context_summary_max_words=500,
        )
        responses = [_response("RECAP OF WORK"), _response("done")]

        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            result = client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
            )

        self.assertEqual(result.text, "done")
        sent = call.call_args_list[-1].kwargs["messages"]
        notice = next(
            message["content"]
            for message in sent
            if "context compacted" in str(message.get("content"))
        )
        self.assertIn("RECAP OF WORK", notice)

    def test_checkpoint_observer_fires_before_the_context_is_replaced(self) -> None:
        client = self._client(llm_context_summary=True)
        seen: list[str] = []

        with mock.patch.object(client, "_consolidate", return_value="CHECKPOINT"), \
                mock.patch.object(llm_client_module, "completion", return_value=_response("done")):
            result = client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                on_compaction=seen.append,
            )

        self.assertEqual(result.compactions, 1)
        self.assertEqual(seen, ["CHECKPOINT"])

    def test_empty_consolidation_falls_back_to_the_prose_summary(self) -> None:
        client = self._client(llm_context_summary=True)

        with mock.patch.object(client, "_consolidate", return_value=""), \
                mock.patch.object(client, "_summarize", return_value="PROSE RECAP"), \
                mock.patch.object(
                    llm_client_module, "completion", return_value=_response("done")
                ) as call:
            client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
            )

        notice = next(
            message["content"]
            for message in call.call_args.kwargs["messages"]
            if "context compacted" in str(message.get("content"))
        )
        self.assertIn("PROSE RECAP", notice)

    def test_a_failed_checkpoint_write_does_not_stop_compaction(self) -> None:
        client = self._client(llm_context_summary=True)

        def boom(_text: str) -> None:
            raise OSError("read-only filesystem")

        with mock.patch.object(client, "_consolidate", return_value="CHECKPOINT"), \
                mock.patch.object(llm_client_module, "completion", return_value=_response("done")):
            result = client.complete(
                self._messages(),
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                on_compaction=boom,
            )

        self.assertEqual(result.compactions, 1)

    def test_parse_checkpoint_strips_fences_and_caps_words(self) -> None:
        client = self._client(llm_context_summary_max_words=500)

        text = client._parse_checkpoint("```\n" + "w " * 560 + "\n```")

        self.assertFalse(text.startswith("```"))
        self.assertLessEqual(len(text.split()), 501)  # capped words plus the ellipsis


class ElisionGatingTests(unittest.TestCase):
    def _client(self, **overrides: Any) -> LLMClient:
        values: dict[str, Any] = {
            "llm_context_tokens": 4_000,
            "llm_context_reserve_tokens": 0,
            "llm_context_compact_ratio": 0.99,
            "llm_context_summary": False,
            "llm_context_elide_ratio": 0.5,
            "llm_tool_result_keep_last": 1,
            "llm_tool_result_keep_bytes": 10,
            "llm_tool_result_max_chars": 0,
        }
        values.update(overrides)
        return _client(**values)

    def _messages(self, client: LLMClient) -> list[dict[str, Any]]:
        # The provider's count is realistic for JSON: far above the chars/4 guess.
        responses = [
            _tool_response(
                _ToolCall("a", "get_weather", {"city": "A"}),
                usage={"prompt_tokens": 3_000, "completion_tokens": 5, "total_tokens": 3_005},
            ),
            _tool_response(
                _ToolCall("b", "get_weather", {"city": "B"}),
                usage={"prompt_tokens": 9_000, "completion_tokens": 5, "total_tokens": 9_005},
            ),
            _response("done"),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses) as call:
            client.complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city, "data": "x" * 6_000}},
            )
        return call.call_args_list[-1].kwargs["messages"]

    def test_old_results_are_elided_under_pressure(self) -> None:
        messages = self._messages(self._client())

        tool_messages = [m for m in messages if m.get("role") == "tool"]
        self.assertTrue(any("[elided" in str(message.get("content")) for message in tool_messages))

    def test_no_elision_below_the_ratio(self) -> None:
        messages = self._messages(
            self._client(llm_context_tokens=1_000_000, llm_context_elide_ratio=0.9)
        )

        tool_messages = [m for m in messages if m.get("role") == "tool"]
        self.assertFalse(any("[elided" in str(message.get("content")) for message in tool_messages))


class ContextFailureAccountingTests(unittest.TestCase):
    def test_a_context_failure_carries_the_loop_progress(self) -> None:
        client = _client(
            llm_context_tokens=1_000_000,
            llm_context_reserve_tokens=0,
            llm_context_summary=False,
        )
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "A"})),
            _tool_response(_ToolCall("b", "get_weather", {"city": "B"})),
            LLMContextLengthError("too big"),
        ]

        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertRaises(LLMContextLengthError) as raised:
                client.complete(
                    [{"role": "user", "content": "go"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                )

        # Two completed turns and two executed calls, not the single-turn defaults.
        self.assertEqual(raised.exception.iterations, 3)
        self.assertEqual(raised.exception.tool_calls_made, 2)
        self.assertIsNotNone(raised.exception.elapsed_ms)


class LoopHookTests(unittest.TestCase):
    """Client-side stop conditions: ``validate_turn`` and ``final_turn``."""

    def test_validate_turn_stops_a_tool_call_turn(self) -> None:
        verdict = '{"risk": "SAFE", "justification": "ok"}'
        responses = [
            _Response(
                _Message(
                    verdict,
                    [_ToolCall("call_1", "get_weather", {"city": "Lisbon"})],
                ),
                finish_reason="tool_calls",
            )
        ]
        executed: list[str] = []
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            result = _client().complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={
                    "get_weather": lambda city: executed.append(city) or {"city": city}
                },
                validate_turn=lambda text: '"risk"' in text,
            )

        self.assertEqual(call.call_count, 1)
        self.assertEqual(executed, [])
        self.assertEqual(result.iterations, 1)
        self.assertEqual(result.tool_calls_made, 0)
        self.assertEqual(result.text, verdict)
        # The verdict turn must not leave an orphan assistant tool_calls message.
        self.assertNotIn("tool_calls", result.messages[-1])

    def test_a_raising_validator_is_logged_and_ignored(self) -> None:
        responses = [
            _tool_response(_ToolCall("a", "get_weather", {"city": "X"})),
            _response("Done."),
        ]

        def explode(text: str) -> bool:
            raise RuntimeError("bad validator")

        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            with self.assertLogs("client.llm_client", level="WARNING") as logs:
                result = _client().complete(
                    [{"role": "user", "content": "go"}],
                    tools=[WEATHER_TOOL],
                    handlers={"get_weather": lambda city: {"city": city}},
                    validate_turn=explode,
                )

        self.assertEqual(result.text, "Done.")
        self.assertIn("validator failed", "\n".join(logs.output))

    def test_final_turn_withholds_tools_and_applies_the_payload(self) -> None:
        always_tool = _tool_response(_ToolCall("a", "get_weather", {"city": "X"}))
        responses = [always_tool, always_tool, _response('{"risk": "SAFE"}')]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            result = _client(max_stagnant_rounds=10).complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                max_agent_loop=2,
                final_turn=FinalTurn(
                    payload={"response_format": {"type": "json_object"}}
                ),
            )

        self.assertEqual(call.call_count, 3)
        self.assertEqual(result.iterations, 3)
        self.assertEqual(result.tool_calls_made, 2)
        self.assertEqual(result.text, '{"risk": "SAFE"}')
        first = call.call_args_list[0].kwargs
        final = call.call_args_list[-1].kwargs
        self.assertIn("tools", first)
        self.assertNotIn("tools", final)
        self.assertNotIn("tool_choice", final)
        self.assertEqual(final["response_format"], {"type": "json_object"})
        self.assertTrue(any(message["role"] == "tool" for message in final["messages"]))

    def test_final_turn_appends_its_message_as_a_user_turn(self) -> None:
        always_tool = _tool_response(_ToolCall("a", "get_weather", {"city": "X"}))
        with mock.patch.object(
            llm_client_module,
            "completion",
            side_effect=[always_tool, _response("assessment")],
        ) as call:
            result = _client().complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                max_agent_loop=1,
                final_turn=FinalTurn(message="Budget spent; answer now."),
            )

        final = call.call_args_list[-1].kwargs
        self.assertNotIn("tools", final)
        self.assertEqual(
            final["messages"][-1],
            {"role": "user", "content": "Budget spent; answer now."},
        )
        self.assertEqual(result.text, "assessment")

    def test_final_turn_message_is_journaled(self) -> None:
        always_tool = _tool_response(_ToolCall("a", "get_weather", {"city": "X"}))
        journal: list[dict[str, object]] = []
        with mock.patch.object(
            llm_client_module,
            "completion",
            side_effect=[always_tool, _response("assessment")],
        ):
            _client().complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                max_agent_loop=1,
                final_turn=FinalTurn(message="Budget spent; answer now."),
                journal=journal.append,
            )

        self.assertIn(
            {
                "role": "user",
                "content": "Budget spent; answer now.",
                "meta": {"kind": "notice", "subtype": "final_turn", "label": "final turn"},
            },
            journal,
        )

    def test_final_turn_tool_calls_are_not_executed(self) -> None:
        always_tool = _tool_response(_ToolCall("a", "get_weather", {"city": "X"}))
        executed: list[str] = []
        with mock.patch.object(
            llm_client_module, "completion", side_effect=[always_tool, always_tool]
        ):
            result = _client().complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={
                    "get_weather": lambda city: executed.append(city) or {"city": city}
                },
                max_agent_loop=1,
                final_turn=FinalTurn(),
            )

        self.assertEqual(executed, ["X"])
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.tool_calls_made, 1)
        self.assertEqual(result.iterations, 2)

    def test_hooks_require_handlers(self) -> None:
        with self.assertRaises(ValueError):
            _client().complete(
                [{"role": "user", "content": "x"}],
                validate_turn=lambda text: True,
            )
        with self.assertRaises(ValueError):
            _client().complete(
                [{"role": "user", "content": "x"}], final_turn=FinalTurn()
            )

    def test_hooks_never_reach_the_provider_payload(self) -> None:
        responses = [_response("done"), _response('{"risk": "SAFE"}')]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            _client().complete(
                [{"role": "user", "content": "x"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                validate_turn=lambda text: False,
                final_turn=FinalTurn(
                    payload={"response_format": {"type": "json_object"}}
                ),
            )

        # The prose answer is not terminal, so a second, shaped turn follows.
        self.assertEqual(call.call_count, 2)
        kwargs = call.call_args_list[0].kwargs
        self.assertNotIn("validate_turn", kwargs)
        self.assertNotIn("final_turn", kwargs)
        self.assertNotIn("response_format", kwargs)

    def test_a_prose_answer_forces_the_final_turn(self) -> None:
        responses = [_response("It looks fine."), _response('{"risk": "SAFE"}')]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            result = _client().complete(
                [{"role": "user", "content": "go"}],
                tools=[WEATHER_TOOL],
                handlers={"get_weather": lambda city: {"city": city}},
                validate_turn=lambda text: '"risk"' in text,
                final_turn=FinalTurn(
                    payload={"response_format": {"type": "json_object"}}
                ),
            )

        self.assertEqual(call.call_count, 2)
        self.assertEqual(result.iterations, 2)
        self.assertEqual(result.text, '{"risk": "SAFE"}')
        first = call.call_args_list[0].kwargs
        final = call.call_args_list[1].kwargs
        self.assertIn("tools", first)
        self.assertNotIn("tools", final)
        self.assertNotIn("tool_choice", final)
        self.assertEqual(final["response_format"], {"type": "json_object"})


class MeasuredPromptTests(unittest.TestCase):
    """The provider's own prompt count drives compaction, not the chars/4 guess."""

    #: Dense JSON: ~2_400 tokens by the estimator, ~10x that in reality.
    _BIG = '{"a":1},' * 1_200

    def _client(self, **overrides: Any) -> LLMClient:
        values: dict[str, Any] = {
            "llm_context_tokens": 20_000,
            "llm_context_reserve_tokens": 0,
            "llm_context_compact_ratio": 0.5,  # trigger at 10_000
            "llm_context_keep_last": 1,
            "llm_context_summary": False,
            "llm_tool_result_max_chars": 0,
            # 0 disables elision, so the anchor survives the pre-compaction pass.
            "llm_tool_result_keep_bytes": 0,
        }
        values.update(overrides)
        return _client(**values)

    def _usage(self, prompt_tokens: int) -> dict[str, Any]:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 5,
            "total_tokens": prompt_tokens + 5,
        }

    def _run(self, client: LLMClient, first: int, second: int, *, on_loop=None) -> tuple[Any, mock.MagicMock]:
        responses = [
            _tool_response(
                _ToolCall("a", "read_file", {"path": "a"}), usage=self._usage(first)
            ),
            _tool_response(
                _ToolCall("b", "read_file", {"path": "b"}), usage=self._usage(second)
            ),
            _response("done"),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses) as call:
            result = client.complete(
                [{"role": "user", "content": "go"}],
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: self._BIG},
                on_loop=on_loop,
            )
        return result, call

    def test_the_provider_count_triggers_compaction_the_estimate_misses(self) -> None:
        result, call = self._run(self._client(), first=9_000, second=12_000)

        before_decision = call.call_args_list[1].kwargs["messages"]
        # The estimate alone would never fire: it is well under the 10_000 trigger.
        self.assertLess(estimate_request(before_decision, [READ_TOOL]).total, 10_000)
        self.assertEqual(result.compactions, 1)
        sent = call.call_args_list[-1].kwargs["messages"]
        self.assertTrue(
            any("context compacted" in str(message.get("content")) for message in sent)
        )

    def test_without_a_provider_count_the_estimate_still_decides(self) -> None:
        result, _ = self._run(self._client(), first=10, second=10)

        # 10 real tokens plus a ~2_400 estimate: still under the trigger.
        self.assertEqual(result.compactions, 0)

    def test_the_context_line_reports_the_provider_count(self) -> None:
        client = self._client(llm_context_tokens=200_000, llm_context_compact_ratio=0.9)

        with self.assertLogs("client.llm_client", level="INFO") as captured:
            self._run(client, first=12_000, second=20_000)

        lines = [line for line in captured.output if "context prompt=" in line]
        self.assertTrue(lines, captured.output)
        reported = int(lines[-1].split("context prompt=")[1].split()[0])
        self.assertGreaterEqual(reported, 12_000)

    def test_a_mid_loop_compaction_reaches_the_progress_observer(self) -> None:
        seen: list[LoopProgress] = []
        result, _ = self._run(self._client(), first=9_000, second=12_000, on_loop=seen.append)

        events = [progress.compaction for progress in seen if progress.compaction is not None]
        self.assertEqual(len(events), result.compactions)
        self.assertEqual(len(events), 1)
        info = events[0]
        self.assertEqual(info.source, "provider")
        self.assertGreater(info.before, 10_000)
        self.assertLess(info.after, info.before)
        self.assertEqual(info.limit, 20_000)
        self.assertAlmostEqual(info.ratio, 0.5)

    def test_loop_progress_carries_the_context_measurement(self) -> None:
        seen: list[LoopProgress] = []
        client = self._client(llm_context_tokens=200_000, llm_context_compact_ratio=0.9)
        self._run(client, first=12_000, second=20_000, on_loop=seen.append)
        self.assertTrue(seen)
        # The second tool turn is anchored on the provider's 20_000-token count.
        progress = seen[1]
        self.assertEqual(progress.context_source, "provider")
        self.assertEqual(progress.context_limit, 200_000)
        self.assertGreaterEqual(progress.context_tokens, 20_000)

    def test_loop_progress_marks_an_unmeasured_context_as_the_estimate(self) -> None:
        seen: list[LoopProgress] = []
        zero = {"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 1}
        responses = [
            _tool_response(_ToolCall("a", "read_file", {"path": "a"}), usage=zero),
            _response("done", usage=zero),
        ]
        with mock.patch.object(llm_client_module, "completion", side_effect=responses):
            self._client().complete(
                [{"role": "user", "content": "go"}],
                tools=[READ_TOOL],
                handlers={"read_file": lambda path: "x"},
                on_loop=seen.append,
            )
        self.assertTrue(seen)
        self.assertEqual(seen[0].context_source, "estimate")
        self.assertEqual(seen[0].context_limit, 20_000)


if __name__ == "__main__":
    unittest.main()

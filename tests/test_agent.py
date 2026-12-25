"""Unit tests for the agents package. LLMClient.complete is mocked; no network."""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest import mock

from agents import Agent, ChatSession, RunStatus
from client.llm_client import LLMClient, LLMResult
from core.config import Settings
from core.errors import LLMContextLengthError, LLMError, LLMToolLoopError
from tools.spec import ToolSet, ToolSpec


def _result(
    text: str | None,
    *,
    messages: list[dict[str, Any]] | None = None,
    iterations: int = 1,
    tool_calls_made: int = 0,
) -> LLMResult:
    return LLMResult(
        text=text,
        tool_calls=[],
        finish_reason="stop",
        usage={},
        model="test-model",
        latency_ms=10.0,
        messages=messages,
        iterations=iterations,
        tool_calls_made=tool_calls_made,
    )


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
    }
    values.update(overrides)
    # _cli_parse_args=[] stops Settings from consuming unittest's argv.
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = Settings(_cli_parse_args=[], _env_file=None, **values)
    return LLMClient(settings)


class ChatSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _client()
        self.agent = Agent(instructions="You are helpful.", model_kwargs={"temperature": 0.0})

    def test_chat_turn_commits_system_user_assistant(self) -> None:
        session = ChatSession(self.client, self.agent)
        with mock.patch.object(self.client, "complete", return_value=_result("hello")) as complete:
            run = session.send("hi")

        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(run.text, "hello")
        self.assertEqual(
            run.messages,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )
        complete.assert_called_once()
        messages_arg, kwargs = complete.call_args
        self.assertEqual(
            messages_arg[0],
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ],
        )
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertNotIn("tools", kwargs)
        self.assertNotIn("handlers", kwargs)

    def test_chat_turn_without_instructions_has_no_system_message(self) -> None:
        session = ChatSession(self.client, Agent(instructions=""))
        with mock.patch.object(self.client, "complete", return_value=_result("ok")):
            run = session.send("hi")

        self.assertEqual(
            run.messages,
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
            ],
        )

    def test_tool_loop_success_appends_final_assistant_answer(self) -> None:
        agent = Agent(
            instructions="You have tools.",
            tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
            handlers={"get_time": lambda: {"ok": True}},
        )
        session = ChatSession(self.client, agent)
        transcript_without_final = [
            {"role": "system", "content": "You have tools."},
            {"role": "user", "content": "what time is it?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": '{"ok": true}'},
        ]
        with mock.patch.object(
            self.client,
            "complete",
            return_value=_result("It is noon.", messages=transcript_without_final, iterations=2, tool_calls_made=1),
        ) as complete:
            run = session.send("what time is it?")

        self.assertEqual(run.status, RunStatus.COMPLETED)
        self.assertEqual(run.text, "It is noon.")
        self.assertEqual(run.iterations, 2)
        self.assertEqual(run.tool_calls_made, 1)
        self.assertEqual(
            run.messages,
            [
                *transcript_without_final,
                {"role": "assistant", "content": "It is noon."},
            ],
        )
        complete.assert_called_once()
        _, kwargs = complete.call_args
        self.assertEqual(kwargs["tools"], agent.tools)
        self.assertEqual(kwargs["handlers"], agent.handlers)

    def test_run_result_carries_elapsed_time_and_usage(self) -> None:
        session = ChatSession(self.client, self.agent)
        result = _result("done")
        result.elapsed_ms = 1234.0
        result.cumulative_usage = {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        }
        with mock.patch.object(self.client, "complete", return_value=result):
            run = session.send("hi")

        self.assertEqual(run.elapsed_ms, 1234.0)
        self.assertEqual(
            run.usage,
            {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        )

    def test_compaction_count_reaches_the_run_result(self) -> None:
        session = ChatSession(self.client, self.agent)
        result = _result("done")
        result.compactions = 2
        with mock.patch.object(self.client, "complete", return_value=result):
            run = session.send("hi")

        self.assertEqual(run.compactions, 2)

    def test_context_failure_reports_the_real_progress(self) -> None:
        session = ChatSession(self.client, self.agent)
        exc = LLMContextLengthError(
            "prompt estimate exceeds the context budget",
            iterations=7,
            tool_calls_made=12,
            elapsed_ms=4200.0,
            usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        )

        with mock.patch.object(self.client, "complete", side_effect=exc):
            run = session.send("hi")

        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(run.iterations, 7)
        self.assertEqual(run.tool_calls_made, 12)
        self.assertEqual(run.elapsed_ms, 4200.0)
        self.assertEqual(run.usage["total_tokens"], 7)

    def test_context_notes_are_forwarded_to_the_client(self) -> None:
        agent = Agent(instructions="x", context_notes=("Plan: plans/p.md",))
        session = ChatSession(self.client, agent)

        with mock.patch.object(self.client, "complete", return_value=_result("ok")) as complete:
            session.send("hi")

        self.assertEqual(complete.call_args.kwargs["context_notes"], ("Plan: plans/p.md",))

    def test_context_notes_are_omitted_when_empty(self) -> None:
        session = ChatSession(self.client, self.agent)

        with mock.patch.object(self.client, "complete", return_value=_result("ok")) as complete:
            session.send("hi")

        self.assertNotIn("context_notes", complete.call_args.kwargs)

    def test_on_loop_is_forwarded_only_when_configured(self) -> None:
        agent = Agent(
            instructions="You have tools.",
            tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
            handlers={"get_time": lambda: {"ok": True}},
        )
        seen: list[Any] = []
        verbose = ChatSession(self.client, agent, on_loop=seen.append)
        quiet = ChatSession(self.client, agent)

        with mock.patch.object(self.client, "complete", return_value=_result("ok")) as complete:
            verbose.send("hi")
            # list.append builds a fresh bound method per access, so compare, not is.
            self.assertEqual(complete.call_args.kwargs["on_loop"], seen.append)

        with mock.patch.object(self.client, "complete", return_value=_result("ok")) as complete:
            quiet.send("hi")
            self.assertNotIn("on_loop", complete.call_args.kwargs)

    def test_agent_loop_abort_commits_partial_transcript(self) -> None:
        agent = Agent(
            instructions="You have tools.",
            tools=[{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}],
            handlers={"get_time": lambda: {"ok": True}},
        )
        session = ChatSession(self.client, agent)
        partial = [
            {"role": "system", "content": "You have tools."},
            {"role": "user", "content": "loop please"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
        ]
        exc = LLMToolLoopError(
            "tool loop hit max_agent_loop",
            stop_reason="max_agent_loop",
            messages=partial,
            iterations=3,
            tool_calls_made=2,
            elapsed_ms=2500.0,
            usage={"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        )
        with mock.patch.object(self.client, "complete", side_effect=exc):
            run = session.send("loop please")

        self.assertEqual(run.status, RunStatus.ABORTED)
        self.assertEqual(run.stop_reason, "max_agent_loop")
        self.assertEqual(run.iterations, 3)
        self.assertEqual(run.tool_calls_made, 2)
        self.assertEqual(run.elapsed_ms, 2500.0)
        self.assertEqual(run.usage["total_tokens"], 9)
        self.assertEqual(run.messages, partial)
        self.assertEqual(session.history, partial)

    def test_failure_leaves_history_unchanged(self) -> None:
        session = ChatSession(self.client, self.agent)
        with mock.patch.object(self.client, "complete", return_value=_result("first")):
            session.send("one")

        before = session.history
        with mock.patch.object(self.client, "complete", side_effect=LLMError("provider blew up")):
            run = session.send("two")

        self.assertEqual(run.status, RunStatus.FAILED)
        self.assertEqual(run.error, "provider blew up")
        self.assertEqual(run.messages, [])
        self.assertEqual(session.history, before)

    def test_two_turns_accumulate_history(self) -> None:
        session = ChatSession(self.client, self.agent)
        with mock.patch.object(
            self.client,
            "complete",
            side_effect=[_result("one"), _result("two")],
        ) as complete:
            session.send("hi")
            session.send("again")

        second_messages = complete.call_args_list[1].args[0]
        self.assertEqual(
            second_messages,
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "one"},
                {"role": "user", "content": "again"},
            ],
        )

    def test_reset_clears_to_system_only(self) -> None:
        session = ChatSession(self.client, self.agent)
        with mock.patch.object(self.client, "complete", return_value=_result("hello")):
            session.send("hi")

        session.reset()
        self.assertEqual(session.history, [{"role": "system", "content": "You are helpful."}])

    def test_session_totals_accumulate_across_turns(self) -> None:
        session = ChatSession(self.client, self.agent)
        first = _result("one", iterations=2, tool_calls_made=3)
        first.cumulative_usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        second = _result("two", iterations=1, tool_calls_made=1)
        second.cumulative_usage = {"prompt_tokens": 200, "completion_tokens": 10, "total_tokens": 210}
        with mock.patch.object(self.client, "complete", side_effect=[first, second]):
            session.send("hi")
            session.send("again")

        self.assertEqual(session.totals.iterations, 3)
        self.assertEqual(session.totals.tool_calls_made, 4)
        self.assertEqual(session.totals.usage["total_tokens"], 330)

    def test_a_paused_carry_is_not_counted_twice(self) -> None:
        session = ChatSession(self.client, self.agent)
        paused = LLMToolLoopError(
            "run paused by the caller",
            stop_reason="paused",
            messages=[{"role": "user", "content": "hi"}],
            iterations=2,
            tool_calls_made=1,
            elapsed_ms=10.0,
            usage={"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
        )
        resumed = _result("done", iterations=3, tool_calls_made=2)
        resumed.cumulative_usage = {"prompt_tokens": 70, "completion_tokens": 9, "total_tokens": 79}
        with mock.patch.object(self.client, "complete", side_effect=[paused, resumed]):
            session.send("hi")
            self.assertEqual(session.totals.iterations, 2)
            session.continue_turn()

        # The resumed result carries the paused counts: only the delta is added.
        self.assertEqual(session.totals.iterations, 3)
        self.assertEqual(session.totals.tool_calls_made, 2)
        self.assertEqual(session.totals.usage["total_tokens"], 79)

    def test_replace_history_seeds_and_reset_clears_the_totals(self) -> None:
        from agents.session import SessionTotals

        session = ChatSession(self.client, self.agent)
        seeded = SessionTotals(iterations=4, tool_calls_made=6, usage={"total_tokens": 300})
        session.replace_history([{"role": "user", "content": "hi"}], totals=seeded)
        self.assertEqual(session.totals.iterations, 4)
        with mock.patch.object(self.client, "complete", return_value=_result("done")):
            session.send("next")
        self.assertEqual(session.totals.iterations, 5)
        session.reset()
        self.assertEqual(session.totals.iterations, 0)
        self.assertEqual(session.totals.usage, {})


class AgentToolsetTests(unittest.TestCase):
    """A toolset is folded into the tools/handlers pair ``complete`` expects."""

    @staticmethod
    def _spec(name: str) -> ToolSpec:
        def handler() -> dict[str, Any]:
            return {"tool": name}

        return ToolSpec.from_schema(
            {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}},
            handler,
        )

    def test_toolsets_fill_tools_and_handlers(self) -> None:
        agent = Agent(instructions="x", toolsets=(ToolSet.of(self._spec("ping")),))

        self.assertEqual([tool["function"]["name"] for tool in agent.tools or []], ["ping"])
        self.assertEqual((agent.handlers or {})["ping"](), {"tool": "ping"})

    def test_toolsets_append_to_existing_tools(self) -> None:
        agent = Agent(
            instructions="x",
            tools=[{"type": "function", "function": {"name": "raw", "parameters": {}}}],
            handlers={"raw": lambda: {}},
            toolsets=(ToolSet.of(self._spec("ping")),),
        )

        self.assertEqual(
            [tool["function"]["name"] for tool in agent.tools or []],
            ["raw", "ping"],
        )
        self.assertEqual(set(agent.handlers or {}), {"raw", "ping"})

    def test_a_tool_declared_twice_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as raised:
            Agent(
                instructions="x",
                handlers={"ping": lambda: {}},
                toolsets=(ToolSet.of(self._spec("ping")),),
            )

        self.assertIn("ping", str(raised.exception))

    def test_no_toolsets_keeps_plain_chat(self) -> None:
        agent = Agent(instructions="x")

        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)

    def test_instructions_compose_base_fragments_then_extra(self) -> None:
        agent = Agent(
            instructions="base",
            toolsets=(ToolSet.of(self._spec("ping"), self._spec("pong")),),
            tool_fragments={"pong": "pong text", "ping": "ping text", "absent": "nope"},
            extra_instructions="extra",
        )

        # Fragments follow the mapping's declaration order and skip absent tools.
        self.assertEqual(
            agent.instructions, "base\n\npong text\n\nping text\n\nextra"
        )

    def test_a_fragment_without_its_tool_is_left_out(self) -> None:
        agent = Agent(
            instructions="base",
            toolsets=(ToolSet.of(self._spec("ping")),),
            tool_fragments={"ping": "ping text", "absent": "nope"},
        )

        self.assertEqual(agent.instructions, "base\n\nping text")

    def test_no_fragments_keeps_the_instructions_verbatim(self) -> None:
        agent = Agent(
            instructions="base",
            toolsets=(ToolSet.of(self._spec("ping")),),
        )

        self.assertEqual(agent.instructions, "base")


if __name__ == "__main__":
    unittest.main()

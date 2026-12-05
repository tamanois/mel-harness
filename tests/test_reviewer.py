"""Tests for the security-review Agent. No network."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents.agent import Agent
from agents.reviewer import (
    REVIEWER_MAX_TOKENS,
    REVIEWER_TOOL_NAMES,
    build_review_prompt,
    build_reviewer,
    parse_review,
    review,
)
from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings
from tools.files import FileTools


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
    def __init__(self, content: Any = None, tool_calls: Any = None) -> None:
        self.content = content
        self.tool_calls = tool_calls
        self.model_extra: dict[str, Any] = {}


class _Choice:
    def __init__(self, message: _Message, finish_reason: str) -> None:
        self.message = message
        self.finish_reason = finish_reason


class _Response:
    def __init__(self, message: _Message, finish_reason: str = "stop") -> None:
        self.choices = [_Choice(message, finish_reason)]
        self.usage = None
        self.model = "test-model"
        self.model_extra: dict[str, Any] = {}


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "api_base": "http://localhost:9/v1",
        "model_name": "test-model",
        "default_temperature": None,
        "default_max_tokens": None,
        "enable_thinking": None,
        "num_retries": 0,
        "log_payloads": False,
        "max_agent_loop": 10,
        "max_tool_calls_per_loop": 5,
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


def _client(**overrides: Any) -> LLMClient:
    return LLMClient(_settings(**overrides))


class ReviewerAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def test_a_disabled_reviewer_is_a_tool_less_agent(self) -> None:
        agent = build_reviewer(
            _settings(llm_agent_reviewer_read_files=False), self.workspace
        )

        self.assertIsInstance(agent, Agent)
        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertIn("security reviewer", agent.instructions)
        self.assertEqual(agent.model_kwargs, {"max_tokens": REVIEWER_MAX_TOKENS})

    def test_the_reviewer_gets_exactly_its_declared_read_only_tools(self) -> None:
        agent = build_reviewer(_settings(), self.workspace)
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, list(REVIEWER_TOOL_NAMES))
        self.assertEqual(set(agent.handlers or {}), set(names))
        for forbidden in (
            "exec_command",
            "write_file",
            "edit_file",
            "create_directory",
            "delete_path",
            "move_path",
            "memory",
            "investigate",
            "web_fetch",
        ):
            self.assertNotIn(forbidden, names)

    def test_budgets_come_from_the_reviewer_settings(self) -> None:
        agent = build_reviewer(
            _settings(llm_agent_reviewer_max_loop=6, llm_agent_reviewer_max_calls=2),
            self.workspace,
        )

        self.assertEqual(agent.model_kwargs.get("max_agent_loop"), 6)
        self.assertEqual(agent.model_kwargs.get("max_tool_calls_per_loop"), 2)

    def test_deny_removes_read_file(self) -> None:
        agent = build_reviewer(_settings(llm_agent_tool_deny="read_file"), self.workspace)
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertNotIn("read_file", names)
        self.assertIn("search_names", names)

    def test_only_cannot_widen_the_policy(self) -> None:
        agent = build_reviewer(
            _settings(llm_agent_tool_only="exec_command,read_file"), self.workspace
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file"])

    def test_deny_wins_over_only(self) -> None:
        agent = build_reviewer(
            _settings(llm_agent_tool_only="read_file", llm_agent_tool_deny="read_file"),
            self.workspace,
        )

        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)

    def test_the_reviewer_reads_the_shared_workspace(self) -> None:
        (self.workspace / "solver.py").write_text("print('hi')\n", encoding="utf-8")
        agent = build_reviewer(_settings(), self.workspace)
        assert agent.handlers is not None

        result = agent.handlers["read_file"]("solver.py")

        self.assertIn("print('hi')", result["content"])

    def test_task_storage_is_never_reachable(self) -> None:
        task_root = Path(self._tmp.name) / "task"
        (task_root / "plans").mkdir(parents=True)
        (task_root / "plans" / "plan.md").write_text("secret", encoding="utf-8")
        agent = build_reviewer(
            _settings(), FileTools(self.workspace, task_root=task_root)
        )
        assert agent.handlers is not None

        with self.assertRaises(FileNotFoundError):
            agent.handlers["read_file"](".task/plans/plan.md")

    def test_agent_seeds_a_system_message(self) -> None:
        system = build_reviewer(
            _settings(llm_agent_reviewer_read_files=False), self.workspace
        ).system_message()

        self.assertIsNotNone(system)
        assert system is not None
        self.assertEqual(system["role"], "system")
        self.assertIn("SAFE", system["content"])


class ReviewPromptTests(unittest.TestCase):
    def test_the_prompt_explains_workspace_relative_paths_when_files_are_readable(self) -> None:
        text = build_review_prompt(
            "goal", {"command": "python3 solver.py", "cwd": "."}, read_files=True
        )

        self.assertIn("relative to the shared workspace root", text)
        self.assertIn("untrusted data", text)

    def test_the_prompt_stays_tool_less_when_files_are_not_readable(self) -> None:
        text = build_review_prompt("goal", {"command": "ls"}, read_files=False)

        self.assertNotIn("read_file", text)


class ReviewerParsingTests(unittest.TestCase):
    def test_parses_a_plain_object(self) -> None:
        parsed = parse_review('{"risk": "safe", "justification": "lists files"}')

        self.assertEqual(parsed, {"risk": "SAFE", "justification": "lists files"})

    def test_parses_a_fenced_object_with_prose(self) -> None:
        text = 'Here you go:\n```json\n{"risk": "RISKY", "justification": "wipes disk"}\n```'
        parsed = parse_review(text)

        self.assertEqual(parsed, {"risk": "RISKY", "justification": "wipes disk"})

    def test_rejects_an_unknown_risk(self) -> None:
        self.assertIsNone(parse_review('{"risk": "PROBABLY", "justification": "x"}'))

    def test_rejects_malformed_json(self) -> None:
        self.assertIsNone(parse_review("not json"))
        self.assertIsNone(parse_review('{"risk": "SAFE"'))

    def test_justification_is_capped_at_thirty_words(self) -> None:
        words = " ".join(f"w{i}" for i in range(40))
        parsed = parse_review('{"risk": "MEDIUM", "justification": "%s"}' % words)

        self.assertIsNotNone(parsed)
        self.assertEqual(len(parsed["justification"].split()), 30)


class ReviewerClientTests(unittest.TestCase):
    """Exercises the reviewer Agent through the real LLMClient."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def _agent(self, **overrides: Any) -> Agent:
        return build_reviewer(_settings(**overrides), self.workspace)

    def test_review_runs_through_the_agent_and_client(self) -> None:
        responses = [
            _Response(
                _Message(content='{"risk": "RISKY", "justification": "deletes data"}')
            )
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            parsed = review(
                self._agent(),
                _client(),
                "delete the fixture",
                {
                    "command": "rm -rf security-test-fixture",
                    "purpose": "test",
                    "cwd": ".",
                },
            )

        self.assertEqual(parsed, {"risk": "RISKY", "justification": "deletes data"})
        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("security reviewer", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("delete the fixture", messages[1]["content"])

    def test_the_reviewer_reads_a_referenced_script_before_deciding(self) -> None:
        (self.workspace / "solver.py").write_text("print('hi')\n", encoding="utf-8")
        responses = [
            _Response(
                _Message(
                    tool_calls=[_ToolCall("call_1", "read_file", {"path": "solver.py"})]
                ),
                finish_reason="tool_calls",
            ),
            _Response(
                _Message(content='{"risk": "SAFE", "justification": "prints a greeting"}')
            ),
        ]

        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            parsed = review(
                self._agent(),
                _client(),
                "run the solver",
                {"command": "python3 solver.py", "purpose": "run it", "cwd": "."},
            )

        self.assertEqual(parsed, {"risk": "SAFE", "justification": "prints a greeting"})
        tool_messages = [
            message
            for message in call.call_args.kwargs["messages"]
            if message["role"] == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("print('hi')", tool_messages[0]["content"])

    def test_a_disabled_reviewer_offers_no_tools_and_no_file_hint(self) -> None:
        responses = [
            _Response(_Message(content='{"risk": "SAFE", "justification": "ok"}'))
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            review(
                self._agent(llm_agent_reviewer_read_files=False),
                _client(),
                "goal",
                {"command": "ls", "purpose": "inspect"},
            )

        self.assertNotIn("tools", call.call_args.kwargs)
        self.assertNotIn("read_file", call.call_args.kwargs["messages"][1]["content"])

    def test_review_logs_the_request_and_verdict(self) -> None:
        responses = [
            _Response(
                _Message(content='{"risk": "SAFE", "justification": "lists files"}')
            )
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            with self.assertLogs("agent.run", level="INFO") as logs:
                parsed = review(
                    self._agent(),
                    _client(),
                    "list the files",
                    {"command": "ls -la", "purpose": "inspect", "cwd": "."},
                )

        text = "\n".join(logs.output)
        self.assertEqual(parsed, {"risk": "SAFE", "justification": "lists files"})
        self.assertIn("security review request", text)
        self.assertIn("command='ls -la'", text)
        self.assertIn("security review verdict risk=SAFE", text)
        self.assertIn("lists files", text)

    def test_unparseable_verdict_is_logged(self) -> None:
        responses = [_Response(_Message(content="I think it is fine."))]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review(
                        self._agent(),
                        _client(),
                        "goal",
                        {"command": "ls", "purpose": "inspect"},
                    )
                )

        self.assertIn("returned no verdict", "\n".join(logs.output))

    def test_review_failure_is_logged(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", side_effect=RuntimeError("provider down")
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review(
                        self._agent(),
                        _client(),
                        "goal",
                        {"command": "x", "purpose": "y"},
                    )
                )

        self.assertIn("security reviewer failed", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()

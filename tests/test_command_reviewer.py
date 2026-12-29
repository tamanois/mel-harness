"""Tests for the command-review Agent. No network."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents.agent import Agent
from agents.command_reviewer import (
    COMMAND_REVIEWER_TOOL_NAMES,
    build_command_review_prompt,
    build_command_reviewer,
    parse_command_review,
    review_command,
)
from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings
from tools.files import FileTools
from tests import support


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
        return support.settings(**values)


def _client(**overrides: Any) -> LLMClient:
    return LLMClient(_settings(**overrides))


class CommandReviewerAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def test_a_disabled_reviewer_is_a_tool_less_agent(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_command_reviewer_read_files=False), self.workspace
        )

        self.assertIsInstance(agent, Agent)
        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertIn("command reviewer", agent.instructions)
        self.assertEqual(
            agent.model_kwargs,
            {
                "max_tokens": 10_000,
                "response_format": {"type": "json_object"},
            },
        )

    def test_the_reviewer_gets_exactly_its_declared_read_only_tools(self) -> None:
        agent = build_command_reviewer(_settings(), self.workspace)
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, list(COMMAND_REVIEWER_TOOL_NAMES))
        self.assertEqual(set(agent.handlers or {}), set(names))
        for forbidden in (
            "exec_command",
            "write_file",
            "edit_file",
            "create_directory",
            "delete_path",
            "move_path",
            "task_working_notes",
            "global_memory_remember",
            "global_memory_recall",
            "investigate",
            "web_fetch",
        ):
            self.assertNotIn(forbidden, names)

    def test_budgets_come_from_the_reviewer_settings(self) -> None:
        agent = build_command_reviewer(
            _settings(
                llm_agent_command_reviewer_max_loop=6,
                llm_agent_command_reviewer_max_calls=2,
            ),
            self.workspace,
        )

        self.assertEqual(agent.model_kwargs.get("max_agent_loop"), 6)
        self.assertEqual(agent.model_kwargs.get("max_tool_calls_per_loop"), 2)

    def test_the_completion_cap_comes_from_the_settings(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_command_reviewer_max_tokens=1234), self.workspace
        )

        self.assertEqual(agent.model_kwargs["max_tokens"], 1234)

    def test_the_completion_cap_defaults_to_ten_thousand(self) -> None:
        agent = build_command_reviewer(_settings(), self.workspace)

        self.assertEqual(agent.model_kwargs["max_tokens"], 10_000)

    def test_deny_removes_read_file(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_tool_deny="read_file"), self.workspace
        )

        # ``read_file`` is the reviewer's only tool, so denying it leaves a plain chat agent.
        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)

    def test_a_denied_toolset_falls_back_to_one_grammar_turn(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_tool_deny="read_file"), self.workspace
        )
        self.assertNotIn("validate_turn", agent.model_kwargs)
        self.assertNotIn("final_turn", agent.model_kwargs)

        response = _Response(
            _Message(content='{"risk": "SAFE", "justification": "lists files"}')
        )
        with mock.patch.object(
            llm_client_module, "completion", return_value=response
        ) as call:
            parsed = review_command(
                agent, _client(), "goal", {"command": "ls", "purpose": "inspect"}
            )

        self.assertEqual(parsed, {"risk": "SAFE", "justification": "lists files"})
        self.assertNotIn("tools", call.call_args.kwargs)
        self.assertEqual(
            call.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    def test_disabled_removes_read_file_and_its_prompt(self) -> None:
        offered = build_command_reviewer(_settings(), self.workspace)
        self.assertIn("read_file", offered.instructions)

        agent = build_command_reviewer(
            _settings(llm_agent_tool_disabled="read_file"), self.workspace
        )

        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertNotIn("read_file", agent.instructions)

    def test_only_cannot_widen_the_policy(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_tool_only="exec_command,read_file"), self.workspace
        )
        names = [tool["function"]["name"] for tool in agent.tools or []]

        self.assertEqual(names, ["read_file"])

    def test_deny_wins_over_only(self) -> None:
        agent = build_command_reviewer(
            _settings(llm_agent_tool_only="read_file", llm_agent_tool_deny="read_file"),
            self.workspace,
        )

        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)

    def test_the_reviewer_reads_the_shared_workspace(self) -> None:
        (self.workspace / "solver.py").write_text("print('hi')\n", encoding="utf-8")
        agent = build_command_reviewer(_settings(), self.workspace)
        assert agent.handlers is not None

        result = agent.handlers["read_file"]("solver.py")

        self.assertIn("print('hi')", result)

    def test_the_reviewing_loop_installs_both_stop_conditions(self) -> None:
        agent = build_command_reviewer(_settings(), self.workspace)
        validate = agent.model_kwargs["validate_turn"]
        final = agent.model_kwargs["final_turn"]

        self.assertTrue(validate('{"risk": "SAFE", "justification": "ok"}'))
        self.assertFalse(validate("still reading"))
        self.assertTrue(final.drop_tools)
        self.assertEqual(final.payload["response_format"], {"type": "json_object"})
        # No hard-coded override: the client's configured thinking default applies.
        self.assertNotIn("thinking", final.payload)

    def test_the_json_grammar_can_be_disabled(self) -> None:
        plain = build_command_reviewer(
            _settings(
                llm_agent_command_reviewer_read_files=False,
                llm_agent_command_reviewer_json_format=False,
            ),
            self.workspace,
        )
        loop = build_command_reviewer(
            _settings(llm_agent_command_reviewer_json_format=False), self.workspace
        )

        self.assertNotIn("response_format", plain.model_kwargs)
        self.assertNotIn("response_format", loop.model_kwargs["final_turn"].payload)
        self.assertNotIn("thinking", loop.model_kwargs["final_turn"].payload)

    def test_the_final_turn_uses_the_reviewer_thinking_setting(self) -> None:
        for thinking in (True, False):
            with self.subTest(thinking=thinking):
                agent = build_command_reviewer(
                    _settings(llm_agent_command_reviewer_thinking=thinking),
                    self.workspace,
                )

                self.assertIs(
                    agent.model_kwargs["final_turn"].payload["thinking"], thinking
                )

    def test_task_storage_is_never_reachable(self) -> None:
        task_root = Path(self._tmp.name) / "task"
        (task_root / "plans").mkdir(parents=True)
        (task_root / "plans" / "plan.md").write_text("secret", encoding="utf-8")
        agent = build_command_reviewer(
            _settings(), FileTools(self.workspace, task_root=task_root)
        )
        assert agent.handlers is not None

        with self.assertRaises(FileNotFoundError):
            agent.handlers["read_file"](".task/plans/plan.md")

    def test_agent_seeds_a_system_message(self) -> None:
        system = build_command_reviewer(
            _settings(llm_agent_command_reviewer_read_files=False), self.workspace
        ).system_message()

        self.assertIsNotNone(system)
        assert system is not None
        self.assertEqual(system["role"], "system")
        self.assertIn("SAFE", system["content"])


class CommandReviewPromptTests(unittest.TestCase):
    def test_the_prompt_names_the_shell_and_adds_powershell_notes_only_for_powershell(self) -> None:
        powershell = build_command_review_prompt(
            "goal",
            {"command": "Remove-Item -Recurse x", "shell": "pwsh", "shell_dialect": "powershell"},
        )
        bash = build_command_review_prompt(
            "goal", {"command": "rm -r x", "shell": "bash", "shell_dialect": "bash"}
        )
        bare = build_command_review_prompt("goal", {"command": "ls"})

        self.assertIn("pwsh (dialect: powershell)", powershell)
        self.assertIn("PowerShell notes", powershell)
        self.assertIn("Invoke-Expression", powershell)
        self.assertIn("bash (dialect: bash)", bash)
        self.assertNotIn("PowerShell notes", bash)
        self.assertNotIn("Execution shell", bare)

    def test_the_prompt_explains_workspace_relative_paths_when_files_are_readable(self) -> None:
        text = build_command_review_prompt(
            "goal", {"command": "python3 solver.py", "cwd": "."}, read_files=True
        )

        self.assertIn("relative to the shared workspace root", text)
        self.assertIn("untrusted data", text)

    def test_the_prompt_stays_tool_less_when_files_are_not_readable(self) -> None:
        text = build_command_review_prompt("goal", {"command": "ls"}, read_files=False)

        self.assertNotIn("read_file", text)

    def test_the_prompt_states_the_output_contract(self) -> None:
        text = build_command_review_prompt("goal", {"command": "ls"}, read_files=False)

        self.assertIn("one JSON object and nothing else", text)
        self.assertIn('"SAFE" | "MEDIUM" | "RISKY"', text)

    def test_the_prompt_does_not_repeat_the_console_message(self) -> None:
        # The command reviewer judges from the required per-call purpose, not the turn's narration.
        text = build_command_review_prompt(
            "goal",
            {"command": "python3 solver.py", "narration": "The solver is written; run it."},
        )

        self.assertNotIn("The solver is written", text)
        self.assertNotIn("The agent's message", text)


class CommandReviewerParsingTests(unittest.TestCase):
    def test_parses_a_plain_object(self) -> None:
        parsed = parse_command_review('{"risk": "safe", "justification": "lists files"}')

        self.assertEqual(parsed, {"risk": "SAFE", "justification": "lists files"})

    def test_parses_a_fenced_object_with_prose(self) -> None:
        text = 'Here you go:\n```json\n{"risk": "RISKY", "justification": "wipes disk"}\n```'
        parsed = parse_command_review(text)

        self.assertEqual(parsed, {"risk": "RISKY", "justification": "wipes disk"})

    def test_skips_a_quoted_schema_before_the_real_verdict(self) -> None:
        text = (
            'Answer with {"risk": "SAFE|MEDIUM|RISKY", "justification": "..."}.\n'
            "The command runs an unknown script.\n"
            'Final: {"risk": "MEDIUM", "justification": "runs unknown code"}'
        )

        self.assertEqual(
            parse_command_review(text),
            {"risk": "MEDIUM", "justification": "runs unknown code"},
        )

    def test_the_last_valid_object_wins(self) -> None:
        text = (
            '{"risk": "SAFE", "justification": "ok"}\n'
            'On reflection: {"risk": "RISKY", "justification": "rm -rf /"}'
        )

        self.assertEqual(
            parse_command_review(text),
            {"risk": "RISKY", "justification": "rm -rf /"},
        )

    def test_finds_the_object_after_trailing_prose(self) -> None:
        text = '```json\n{"risk": "medium", "justification": "x"}\n```\nThat is my answer.'

        self.assertEqual(
            parse_command_review(text), {"risk": "MEDIUM", "justification": "x"}
        )

    def test_rejects_an_unknown_risk(self) -> None:
        self.assertIsNone(
            parse_command_review('{"risk": "PROBABLY", "justification": "x"}')
        )

    def test_rejects_malformed_json(self) -> None:
        self.assertIsNone(parse_command_review("not json"))
        self.assertIsNone(parse_command_review('{"risk": "SAFE"'))

    def test_justification_is_capped_at_thirty_words(self) -> None:
        words = " ".join(f"w{i}" for i in range(40))
        parsed = parse_command_review(
            '{"risk": "MEDIUM", "justification": "%s"}' % words
        )

        self.assertIsNotNone(parsed)
        self.assertEqual(len(parsed["justification"].split()), 30)


class CommandReviewerClientTests(unittest.TestCase):
    """Exercises the command reviewer Agent through the real LLMClient."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    def _agent(self, **overrides: Any) -> Agent:
        return build_command_reviewer(_settings(**overrides), self.workspace)

    def test_review_runs_through_the_agent_and_client(self) -> None:
        responses = [
            _Response(
                _Message(content='{"risk": "RISKY", "justification": "deletes data"}')
            )
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            parsed = review_command(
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
        self.assertIn("command reviewer", messages[0]["content"])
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
            parsed = review_command(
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

    def test_review_recovers_a_verdict_quoted_after_the_schema(self) -> None:
        responses = [
            _Response(
                _Message(
                    content=(
                        'The schema is {"risk": "SAFE|MEDIUM|RISKY", '
                        '"justification": "..."}.\n'
                        "The script is unknown.\n"
                        'Final: {"risk": "MEDIUM", "justification": "unread script"}'
                    )
                )
            )
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            parsed = review_command(
                self._agent(),
                _client(),
                "run the solver",
                {"command": "python3 solver.py", "purpose": "run it", "cwd": "."},
            )

        self.assertEqual(parsed, {"risk": "MEDIUM", "justification": "unread script"})

    def test_a_disabled_reviewer_offers_no_tools_and_no_file_hint(self) -> None:
        responses = [
            _Response(_Message(content='{"risk": "SAFE", "justification": "ok"}'))
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            review_command(
                self._agent(llm_agent_command_reviewer_read_files=False),
                _client(),
                "goal",
                {"command": "ls", "purpose": "inspect"},
            )

        self.assertNotIn("tools", call.call_args.kwargs)
        self.assertNotIn("read_file", call.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(
            call.call_args.kwargs["response_format"], {"type": "json_object"}
        )

    def test_the_loop_stops_on_a_verdict_before_reading(self) -> None:
        (self.workspace / "solver.py").write_text("print('hi')\n", encoding="utf-8")
        responses = [
            _Response(
                _Message(
                    content='{"risk": "SAFE", "justification": "prints a greeting"}',
                    tool_calls=[
                        _ToolCall("call_1", "read_file", {"path": "solver.py"})
                    ],
                ),
                finish_reason="tool_calls",
            )
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            parsed = review_command(
                self._agent(),
                _client(),
                "run the solver",
                {"command": "python3 solver.py", "purpose": "run it", "cwd": "."},
            )

        self.assertEqual(
            parsed, {"risk": "SAFE", "justification": "prints a greeting"}
        )
        self.assertEqual(call.call_count, 1)
        messages = call.call_args.kwargs["messages"]
        self.assertFalse([message for message in messages if message["role"] == "tool"])

    def test_the_loop_forces_json_when_the_budget_is_spent(self) -> None:
        responses = [
            _Response(
                _Message(
                    tool_calls=[
                        _ToolCall("call_1", "read_file", {"path": "solver.py"})
                    ]
                ),
                finish_reason="tool_calls",
            ),
            _Response(
                _Message(
                    content='{"risk": "MEDIUM", "justification": "unread script"}'
                )
            ),
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            parsed = review_command(
                self._agent(llm_agent_command_reviewer_max_loop=1),
                _client(),
                "run the solver",
                {"command": "python3 solver.py", "purpose": "run it", "cwd": "."},
            )

        self.assertEqual(parsed, {"risk": "MEDIUM", "justification": "unread script"})
        self.assertEqual(call.call_count, 2)
        final = call.call_args_list[-1].kwargs
        self.assertNotIn("tools", final)
        self.assertNotIn("tool_choice", final)
        self.assertEqual(final["response_format"], {"type": "json_object"})
        self.assertTrue(any(message["role"] == "tool" for message in final["messages"]))
        self.assertNotIn("extra_body", final)

    def test_the_loop_keeps_thinking_enabled_when_configured(self) -> None:
        responses = [
            _Response(
                _Message(
                    tool_calls=[
                        _ToolCall("call_1", "read_file", {"path": "solver.py"})
                    ]
                ),
                finish_reason="tool_calls",
            ),
            _Response(
                _Message(
                    content='{"risk": "MEDIUM", "justification": "unread script"}'
                )
            ),
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ) as call:
            review_command(
                self._agent(
                    llm_agent_command_reviewer_max_loop=1,
                    llm_agent_command_reviewer_thinking=True,
                ),
                _client(),
                "run the solver",
                {"command": "python3 solver.py", "purpose": "run it", "cwd": "."},
            )

        final = call.call_args_list[-1].kwargs
        self.assertIs(
            final["extra_body"]["chat_template_kwargs"]["enable_thinking"], True
        )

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
                parsed = review_command(
                    self._agent(),
                    _client(),
                    "list the files",
                    {"command": "ls -la", "purpose": "inspect", "cwd": "."},
                )

        text = "\n".join(logs.output)
        self.assertEqual(parsed, {"risk": "SAFE", "justification": "lists files"})
        self.assertIn("command review request", text)
        self.assertIn("command='ls -la'", text)
        self.assertIn("command review verdict risk=SAFE", text)
        self.assertIn("lists files", text)

    def test_unparseable_verdict_is_logged(self) -> None:
        responses = [
            _Response(_Message(content="I think it is fine.")),
            _Response(_Message(content="Looks fine to me.")),
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review_command(
                        self._agent(),
                        _client(),
                        "goal",
                        {"command": "ls", "purpose": "inspect"},
                    )
                )

        self.assertIn("returned no verdict", "\n".join(logs.output))

    def test_a_prose_only_final_turn_fails_closed(self) -> None:
        responses = [
            _Response(
                _Message(
                    tool_calls=[
                        _ToolCall("call_1", "read_file", {"path": "solver.py"})
                    ]
                ),
                finish_reason="tool_calls",
            ),
            _Response(_Message(content="Looks fine to me.")),
            _Response(_Message(content="Still looks fine.")),
        ]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review_command(
                        self._agent(),
                        _client(),
                        "goal",
                        {"command": "python3 solver.py", "purpose": "run it"},
                    )
                )

        self.assertIn("returned no verdict", "\n".join(logs.output))

    def test_review_failure_is_logged(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", side_effect=RuntimeError("provider down")
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review_command(
                        self._agent(),
                        _client(),
                        "goal",
                        {"command": "x", "purpose": "y"},
                    )
                )

        self.assertIn("command reviewer failed", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()

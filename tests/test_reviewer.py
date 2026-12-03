"""Tests for the security-review Agent. No network."""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest import mock

from agents.agent import Agent
from agents.reviewer import REVIEWER_MAX_TOKENS, build_reviewer, parse_review, review
from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings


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


def _client(**overrides: Any) -> LLMClient:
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
        settings = Settings(_cli_parse_args=[], _env_file=None, **values)
    return LLMClient(settings)


class ReviewerAgentTests(unittest.TestCase):
    def test_build_reviewer_is_a_tool_less_agent(self) -> None:
        agent = build_reviewer()

        self.assertIsInstance(agent, Agent)
        self.assertFalse(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertIn("security reviewer", agent.instructions)
        self.assertEqual(agent.model_kwargs.get("max_tokens"), REVIEWER_MAX_TOKENS)

    def test_agent_seeds_a_system_message(self) -> None:
        system = build_reviewer().system_message()

        self.assertIsNotNone(system)
        assert system is not None
        self.assertEqual(system["role"], "system")
        self.assertIn("SAFE", system["content"])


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
                    review(_client(), "goal", {"command": "ls", "purpose": "inspect"})
                )

        self.assertIn("returned no verdict", "\n".join(logs.output))

    def test_review_failure_is_logged(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", side_effect=RuntimeError("provider down")
        ):
            with self.assertLogs("agent.run", level="WARNING") as logs:
                self.assertIsNone(
                    review(_client(), "goal", {"command": "x", "purpose": "y"})
                )

        self.assertIn("security reviewer failed", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()

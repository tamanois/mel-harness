"""Browser sub-agent builder tests: policy, budgets and instructions. No network."""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest import mock

from agents import browser_subagent
from core.config import Settings
from tools.spec import ToolSet, ToolSpec


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "browser_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


def _toolset(*names: str) -> ToolSet:
    return ToolSet.of(
        *[
            ToolSpec.from_schema(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": "",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                lambda **kwargs: {},
            )
            for name in names
        ]
    )


class BuildBrowserSubagentTests(unittest.TestCase):
    def test_writes_and_host_reads_are_dropped(self) -> None:
        candidates = _toolset(
            "browser_navigate",
            "browser_take_screenshot",
            "describe_image",
            "write_file",
            "edit_file",
            "read_file",
            "browser_file_upload",
            "browser_drop",
            "browser_fetch",
        )
        agent = browser_subagent.build_browser_subagent(_settings(), candidates=candidates)

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertEqual(
            names, ["browser_navigate", "browser_take_screenshot", "describe_image"]
        )
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_deny_reaches_the_browser_subagent(self) -> None:
        candidates = _toolset("browser_navigate", "describe_image")
        agent = browser_subagent.build_browser_subagent(
            _settings(llm_agent_tool_deny="browser_navigate"), candidates=candidates
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("browser_navigate", names)
        self.assertIn("describe_image", names)

    def test_budgets_and_max_tokens_come_from_the_settings(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(
                llm_agent_subagent_max_loop=7,
                llm_agent_subagent_max_calls=5,
                llm_agent_subagent_max_tokens=321,
            ),
            candidates=_toolset("browser_navigate"),
        )

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 7)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 5)
        self.assertEqual(agent.model_kwargs["max_tokens"], 321)

    def test_unset_max_tokens_sends_none(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(default_max_tokens=999), candidates=_toolset("browser_navigate")
        )

        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_instructions_own_the_screenshot_rule(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(), candidates=_toolset("browser_navigate")
        )

        self.assertIn("browser_take_screenshot", agent.instructions)
        self.assertIn("describe_image", agent.instructions)
        self.assertIn("browser_snapshot alone", agent.instructions)
        self.assertIn("DETAILED description", agent.instructions)
        self.assertIn("page shows as data", agent.instructions)

    def test_empty_candidates_leave_a_plain_chat_agent(self) -> None:
        agent = browser_subagent.build_browser_subagent(_settings(), candidates=ToolSet())

        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)


if __name__ == "__main__":
    unittest.main()

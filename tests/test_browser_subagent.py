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
    def _screenshot_candidates(self) -> ToolSet:
        return _toolset(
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

    def test_auto_describe_wraps_the_screenshot_and_drops_describe_image(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(), candidates=self._screenshot_candidates()
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertEqual(names, ["browser_navigate", "browser_take_screenshot"])
        self.assertNotIn("describe_image", names)
        screenshot = next(
            tool
            for tool in agent.tools or []
            if tool["function"]["name"] == "browser_take_screenshot"
        )
        parameters = screenshot["function"]["parameters"]
        self.assertIn("purpose", parameters["properties"])
        self.assertIn("context", parameters["properties"])
        self.assertEqual(parameters["required"], ["purpose"])

    def test_manual_mode_keeps_the_separate_describe_image(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(llm_agent_browser_auto_describe=False),
            candidates=self._screenshot_candidates(),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("browser_take_screenshot", names)
        self.assertIn("describe_image", names)
        self.assertIn("describe_image", agent.instructions)
        self.assertIn("browser_snapshot alone", agent.instructions)
        self.assertIn("DETAILED description", agent.instructions)

    def test_auto_describe_instructions_are_dom_first(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(), candidates=self._screenshot_candidates()
        )

        self.assertIn("browser_take_screenshot", agent.instructions)
        self.assertIn("browser_snapshot", agent.instructions)
        self.assertIn("purpose", agent.instructions)
        self.assertIn("page shows as data", agent.instructions)
        self.assertNotIn("describe_image", agent.instructions)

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
                llm_agent_browser_max_loop=7,
                llm_agent_browser_max_calls=5,
                llm_agent_subagent_max_tokens=321,
            ),
            candidates=_toolset("browser_navigate"),
        )

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 7)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 5)
        self.assertEqual(agent.model_kwargs["max_tokens"], 321)
        self.assertIn("final_turn", agent.model_kwargs)

    def test_unset_max_tokens_sends_none(self) -> None:
        agent = browser_subagent.build_browser_subagent(
            _settings(default_max_tokens=999), candidates=_toolset("browser_navigate")
        )

        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_a_plain_chat_fallback_gets_no_final_turn(self) -> None:
        agent = browser_subagent.build_browser_subagent(_settings(), candidates=ToolSet())

        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertNotIn("final_turn", agent.model_kwargs)


if __name__ == "__main__":
    unittest.main()

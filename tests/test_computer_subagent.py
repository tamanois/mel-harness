"""Computer sub-agent builder tests: policy, budgets and instructions. No network."""

from __future__ import annotations

import os
import unittest
from typing import Any
from unittest import mock

from agents import computer_subagent
from core.config import Settings
from tools.spec import ToolSet, ToolSpec


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "computer_mcp_command": "",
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


class BuildComputerSubagentTests(unittest.TestCase):
    def _candidates(self) -> ToolSet:
        return _toolset(
            "start_session",
            "get_window_state",
            "get_desktop_state",
            "list_windows",
            "launch_app",
            "kill_app",
            "scroll",
            "type_text",
            "describe_image",
            "get_time",
            "read_file",
            "set_window_frame",
        )

    def test_allow_list_keeps_only_the_allowed_tools(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(llm_agent_computer_auto_describe=False),
            candidates=self._candidates(),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertEqual(
            set(names),
            {
                "start_session",
                "get_window_state",
                "get_desktop_state",
                "list_windows",
                "launch_app",
                "scroll",
                "type_text",
                "describe_image",
                "get_time",
            },
        )
        self.assertNotIn("kill_app", names)
        self.assertNotIn("read_file", names)
        self.assertNotIn("set_window_frame", names)

    def test_auto_describe_wraps_the_state_tool_and_drops_describe_image(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(), candidates=self._candidates()
        )

        tools = {tool["function"]["name"]: tool["function"] for tool in agent.tools or []}
        self.assertNotIn("describe_image", tools)
        parameters = tools["get_window_state"]["parameters"]
        self.assertIn("purpose", parameters["properties"])
        self.assertIn("context", parameters["properties"])
        self.assertEqual(parameters["required"], ["purpose"])
        self.assertEqual(
            agent.instructions, computer_subagent.COMPUTER_SUBAGENT_INSTRUCTIONS
        )

    def test_manual_mode_keeps_the_separate_describe_image(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(llm_agent_computer_auto_describe=False),
            candidates=self._candidates(),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertIn("get_window_state", names)
        self.assertIn("describe_image", names)
        self.assertEqual(
            agent.instructions,
            computer_subagent.COMPUTER_SUBAGENT_INSTRUCTIONS_MANUAL
            + "\n\n"
            + computer_subagent.COMPUTER_SUBAGENT_TOOL_INSTRUCTIONS_MANUAL["describe_image"],
        )

    def test_disabling_describe_image_removes_its_manual_prompt(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(
                llm_agent_computer_auto_describe=False,
                llm_agent_tool_disabled="describe_image",
            ),
            candidates=self._candidates(),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("describe_image", names)
        self.assertEqual(
            agent.instructions, computer_subagent.COMPUTER_SUBAGENT_INSTRUCTIONS_MANUAL
        )

    def test_deny_reaches_the_computer_subagent(self) -> None:
        candidates = _toolset("get_window_state", "describe_image")
        agent = computer_subagent.build_computer_subagent(
            _settings(llm_agent_tool_deny="get_window_state"),
            candidates=candidates,
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertNotIn("get_window_state", names)
        self.assertIn("describe_image", names)

    def test_budgets_come_from_the_computer_settings(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(
                llm_agent_computer_max_loop=7,
                llm_agent_computer_max_calls=5,
                llm_agent_subagent_max_tokens=321,
            ),
            candidates=_toolset("launch_app"),
        )

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 7)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 5)
        self.assertEqual(agent.model_kwargs["max_tokens"], 321)
        self.assertIn("final_turn", agent.model_kwargs)

    def test_unset_max_tokens_sends_none(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(default_max_tokens=999), candidates=_toolset("launch_app")
        )

        self.assertIsNone(agent.model_kwargs["max_tokens"])

    def test_a_plain_chat_fallback_gets_no_final_turn(self) -> None:
        agent = computer_subagent.build_computer_subagent(
            _settings(), candidates=ToolSet()
        )

        self.assertIsNone(agent.tools)
        self.assertIsNone(agent.handlers)
        self.assertNotIn("final_turn", agent.model_kwargs)


if __name__ == "__main__":
    unittest.main()
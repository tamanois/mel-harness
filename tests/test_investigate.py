"""Delegated-investigation tests: parsing and auto-persisted findings (no network)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import investigator  # noqa: E402
from agents.memory import MemoryStore  # noqa: E402
from agents.session import RunResult, RunStatus  # noqa: E402
from core.config import Settings  # noqa: E402
from tests import support  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from tools.investigate import _parse, investigate  # noqa: E402
from tools.spec import ToolSet, ToolSpec  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_sections_are_split_into_findings_and_questions(self) -> None:
        text = (
            "## Findings\n"
            "- revenue grew 12%\n"
            "- margins were flat\n"
            "## Open questions\n"
            "- why did Q3 dip?\n"
        )

        findings, questions = _parse(text)

        self.assertEqual(findings, ["revenue grew 12%", "margins were flat"])
        self.assertEqual(questions, ["why did Q3 dip?"])

    def test_free_text_without_headings_becomes_one_finding(self) -> None:
        findings, questions = _parse("The page lists adjusted closes.")

        self.assertEqual(findings, ["The page lists adjusted closes."])
        self.assertEqual(questions, [])

    def test_empty_text_yields_nothing(self) -> None:
        self.assertEqual(_parse("   "), ([], []))


class InvestigateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = MemoryStore(PathSandbox(self._tmp.name), "memory")

    def test_findings_are_persisted_and_ids_returned(self) -> None:
        answer = "## Findings\n- one\n- two\n## Open questions\n- unknown\n"
        prompts: list[str] = []

        def runner(prompt: str) -> str:
            prompts.append(prompt)
            return answer

        result = investigate(runner, self.store, "what happened?", sources=["evidence/a.md"])

        self.assertEqual(result["findings"], ["F001", "F002"])
        self.assertEqual(result["unresolved_questions"], ["Q001"])
        self.assertEqual(result["answer"], answer)
        self.assertEqual(prompts, ["what happened?\n\nSources:\n- evidence/a.md"])
        self.assertIn("one", self.store.read())

    def test_empty_objective_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            investigate(lambda prompt: "", self.store, "   ")

    def test_an_aborted_subagent_reports_truncation(self) -> None:
        def runner(prompt: str) -> RunResult:
            return RunResult(
                status=RunStatus.ABORTED,
                stop_reason="max_agent_loop",
                iterations=8,
                tool_calls_made=7,
            )

        result = investigate(runner, self.store, "broad objective")

        self.assertEqual(result["answer"], "")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["unresolved_questions"], [])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["stop_reason"], "max_agent_loop")
        self.assertEqual(result["status"], "aborted")
        self.assertEqual(result["iterations"], 8)
        self.assertEqual(result["tool_calls"], 7)
        self.assertIn("hint", result)

    def test_a_completed_subagent_is_not_truncated(self) -> None:
        def runner(prompt: str) -> RunResult:
            return RunResult(
                status=RunStatus.COMPLETED,
                text="## Findings\n- done\n",
                iterations=2,
                tool_calls_made=3,
            )

        result = investigate(runner, self.store, "objective")

        self.assertFalse(result["truncated"])
        self.assertIsNone(result["stop_reason"])
        self.assertEqual(result["findings"], ["F001"])
        self.assertNotIn("hint", result)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "browser_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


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


class InvestigatorAgentTests(unittest.TestCase):
    def test_policy_keeps_read_only_tools_only(self) -> None:
        agent = investigator.build_investigator(
            _settings(),
            candidates=_toolset("read_file", "write_file", "exec_command", "web_search"),
        )

        names = [tool["function"]["name"] for tool in agent.tools or []]
        self.assertEqual(names, ["read_file", "web_search"])
        self.assertEqual(set(agent.handlers or {}), set(names))

    def test_budgets_come_from_the_subagent_settings(self) -> None:
        agent = investigator.build_investigator(
            _settings(llm_agent_subagent_max_loop=9, llm_agent_subagent_max_calls=4),
            candidates=_toolset("read_file"),
        )

        self.assertEqual(agent.model_kwargs["max_agent_loop"], 9)
        self.assertEqual(agent.model_kwargs["max_tool_calls_per_loop"], 4)


if __name__ == "__main__":
    unittest.main()

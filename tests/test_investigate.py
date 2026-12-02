"""Delegated-investigation tests: parsing and auto-persisted findings (no network)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.memory import MemoryStore  # noqa: E402
from agents.session import RunResult, RunStatus  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from tools.investigate import _parse, investigate  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()

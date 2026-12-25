"""Tests for the completion-summary sidecar (``agents/summary.py``)."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from agents import summary
from core.config import Settings


def _settings(**values):
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


class _Result:
    def __init__(self, text: str) -> None:
        self.text = text


class CompletionSummaryTests(unittest.TestCase):
    def test_completed_run_asks_the_model_once_with_the_evidence(self) -> None:
        client = mock.Mock()
        client.return_value.complete.return_value = _Result("Built the report")
        with mock.patch.object(summary, "LLMClient", client):
            text = summary.completion_summary(
                _settings(),
                status="completed",
                goal="build it",
                final_text="done, wrote report.md",
                plan_text="# Plan\n- step one",
                progress=(1, 2),
            )
        self.assertEqual(text, "Built the report")
        client.assert_called_once()
        messages = client.return_value.complete.call_args.kwargs["messages"]
        self.assertEqual(messages[0]["role"], "system")
        prompt = messages[1]["content"]
        self.assertIn("build it", prompt)
        self.assertIn("1/2 steps", prompt)
        self.assertIn("wrote report.md", prompt)
        self.assertIn("step one", prompt)

    def test_failed_run_never_calls_the_model(self) -> None:
        client = mock.Mock()
        with mock.patch.object(summary, "LLMClient", client):
            text = summary.completion_summary(
                _settings(), status="failed", goal="build it", final_text="", error="boom"
            )
        self.assertEqual(text, "boom")
        client.assert_not_called()

    def test_model_failure_returns_the_fallback_with_a_warning(self) -> None:
        client = mock.Mock()
        client.return_value.complete.side_effect = RuntimeError("nope")
        with self.assertLogs(summary.LOGGER.name, level="WARNING"):
            with mock.patch.object(summary, "LLMClient", client):
                text = summary.completion_summary(
                    _settings(), status="completed", goal="g", final_text="final report"
                )
        self.assertEqual(text, "final report")

    def test_empty_answer_returns_the_fallback_with_a_warning(self) -> None:
        client = mock.Mock()
        client.return_value.complete.return_value = _Result("   ")
        with self.assertLogs(summary.LOGGER.name, level="WARNING"):
            with mock.patch.object(summary, "LLMClient", client):
                text = summary.completion_summary(
                    _settings(), status="completed", goal="g", final_text="final report"
                )
        self.assertEqual(text, "final report")

    def test_long_evidence_is_clipped(self) -> None:
        client = mock.Mock()
        client.return_value.complete.return_value = _Result("short")
        with mock.patch.object(summary, "LLMClient", client):
            text = summary.completion_summary(
                _settings(), status="completed", goal="g", final_text="x" * 20_000
            )
        self.assertEqual(text, "short")
        prompt = client.return_value.complete.call_args.kwargs["messages"][1]["content"]
        self.assertIn("(truncated)", prompt)
        self.assertLess(len(prompt), 10_000)

    def test_no_evidence_returns_empty_without_a_call(self) -> None:
        client = mock.Mock()
        with mock.patch.object(summary, "LLMClient", client):
            text = summary.completion_summary(
                _settings(), status="completed", goal="", final_text="", plan_text=""
            )
        self.assertEqual(text, "")
        client.assert_not_called()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

"""Rendering tests: thinking must be visually separated from the answer."""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from client.llm_client import LLMClient, LLMResult
from core.config import Settings
from demo.render import show_result


def _client(*, show_thinking: bool) -> LLMClient:
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = Settings(
            _cli_parse_args=[],
            _env_file=None,
            api_key="none",
            llm_show_thinking=show_thinking,
        )
    return LLMClient(settings)


def _result(*, thinking: str | None = None, text: str = "the answer") -> LLMResult:
    return LLMResult(
        text=text,
        tool_calls=[],
        finish_reason="stop",
        usage={},
        model="fake-model",
        latency_ms=1.0,
        thinking=thinking,
    )


class ShowResultTests(unittest.TestCase):
    def test_thinking_block_is_delimited_from_the_answer(self) -> None:
        captured = io.StringIO()
        with redirect_stdout(captured):
            show_result(_client(show_thinking=True), _result(thinking="pondering"))

        output = captured.getvalue()
        self.assertIn("--- thinking (9 chars) ---", output)
        self.assertIn("--- end thinking ---", output)
        self.assertLess(output.index("--- end thinking ---"), output.index("the answer"))

    def test_hidden_thinking_does_not_leak_the_reasoning(self) -> None:
        captured = io.StringIO()
        with redirect_stdout(captured):
            show_result(_client(show_thinking=False), _result(thinking="pondering"))

        output = captured.getvalue()
        self.assertIn("thinking hidden", output)
        self.assertNotIn("pondering", output)


if __name__ == "__main__":
    unittest.main()

"""Chat demo forwarding: overrides come from script arguments."""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from typing import Any
from unittest import mock

from cli.console import print_compaction_event
from client import llm_client as llm_client_module
from client.llm_client import LLMClient
from core.config import Settings
from demo.chat import run_chat
from demo.prompts import PROMPT, SYSTEM_PROMPT
from demo.tools import run_tools


class _Message:
    def __init__(self, content: str | None = None) -> None:
        self.content = content
        self.tool_calls: list[Any] = []
        self.model_extra: dict[str, Any] = {}


class _Choice:
    def __init__(self) -> None:
        self.message = _Message("answer")
        self.finish_reason = "stop"


class _Response:
    def __init__(self) -> None:
        self.choices = [_Choice()]
        self.usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        self.model = "fake-model"
        self.model_extra: dict[str, Any] = {}


def _client() -> LLMClient:
    with mock.patch.dict(os.environ, {}, clear=True):
        settings = Settings(
            _cli_parse_args=[],
            _env_file=None,
            api_key="none",
            api_base="http://localhost:9/v1",
            model_name="test-model",
            num_retries=0,
        )
    return LLMClient(settings)


class ChatDemoTests(unittest.TestCase):
    def test_chat_forwards_prompt_system_and_images(self) -> None:
        part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}
        with mock.patch.object(llm_client_module, "image_part", return_value=part):
            with mock.patch.object(llm_client_module, "completion", return_value=_Response()) as call:
                with redirect_stdout(io.StringIO()):
                    run_chat(_client(), prompt="hello", system="be brief", images=["photo.png"])

        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "be brief"})
        self.assertEqual(messages[1]["content"][0], {"type": "text", "text": "hello"})
        self.assertEqual(messages[1]["content"][1], part)

    def test_chat_falls_back_to_builtin_prompts(self) -> None:
        with mock.patch.object(llm_client_module, "completion", return_value=_Response()) as call:
            with redirect_stdout(io.StringIO()):
                run_chat(_client())

        messages = call.call_args.kwargs["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(messages[1], {"role": "user", "content": PROMPT})


class CompactionPrinterWiringTests(unittest.TestCase):
    def test_chat_forwards_the_compaction_printer(self) -> None:
        client = _client()
        with mock.patch.object(client, "complete", wraps=client.complete) as complete:
            with mock.patch.object(llm_client_module, "completion", return_value=_Response()):
                with redirect_stdout(io.StringIO()):
                    run_chat(client)

        self.assertIs(complete.call_args.kwargs["on_compaction_event"], print_compaction_event)

    def test_tools_forwards_the_compaction_printer(self) -> None:
        client = _client()
        with mock.patch.object(client, "complete", wraps=client.complete) as complete:
            with mock.patch.object(llm_client_module, "completion", return_value=_Response()):
                with redirect_stdout(io.StringIO()):
                    run_tools(client)

        self.assertIs(complete.call_args.kwargs["on_compaction_event"], print_compaction_event)


if __name__ == "__main__":
    unittest.main()

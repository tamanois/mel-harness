"""Chat demo forwarding: overrides come from script arguments."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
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
    def test_fresh_demo_dispatch_preserves_unicode_with_redirected_ascii_streams(self) -> None:
        script = r'''
import os
import sys
from types import SimpleNamespace
from unittest import mock

assert not sys.stdout.isatty()
assert sys.stdout.encoding == 'ascii'
assert sys.stderr.encoding == 'ascii'
assert 'LITELLM_LOCAL_MODEL_COST_MAP' not in os.environ
from cli import demo
assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == 'True'
assert sys.stdout.encoding == 'utf-8'
assert sys.stderr.encoding == 'utf-8'
from client import llm_client

answer = 'caf\u00e9 \U0001f600 \u4e2d\u6587'
response = SimpleNamespace(
    choices=[SimpleNamespace(
        message=SimpleNamespace(content=answer, tool_calls=[], model_extra={}),
        finish_reason='stop',
    )],
    usage={'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    model='fake-model',
    model_extra={},
)
with mock.patch.object(llm_client, 'completion', return_value=response) as provider:
    demo.main()
provider.assert_called_once()
assert provider.call_args.kwargs['messages'][-1]['content'] == 'offline dispatch'
print(answer, file=sys.stderr)
'''
        environment = {name: value for name, value in os.environ.items()
                       if name.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP",
                                           "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"}}
        environment.update(
            PYTHONPATH=str(Path(__file__).resolve().parent.parent),
            PYTHONIOENCODING="ascii:strict",
            PYTHONUTF8="0",
            MODEL_NAME="openai/fake-model",
            API_KEY="none",
            API_BASE="http://localhost:9/v1",
            NUM_RETRIES="0",
            LOG_DIR="",
            LOG_LEVEL="ERROR",
            LLM_PROMPT="offline dispatch",
        )
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run([sys.executable, "-c", script], cwd=root,
                                    env=environment, capture_output=True, timeout=30)

        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        answer = "caf\u00e9 \U0001f600 \u4e2d\u6587".encode("utf-8")
        self.assertIn(answer, result.stdout)
        self.assertIn(b"prompt=1", result.stdout)
        self.assertIn(b"finish=stop", result.stdout)
        self.assertIn(answer, result.stderr)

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

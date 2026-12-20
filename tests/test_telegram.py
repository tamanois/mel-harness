"""Telegram HTTP layer, notification channel, delivery tool and CLI wiring.

No network: ``core.telegram.requests.post`` is patched everywhere a call would go
out, exactly like the other transport layers in this repo.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import requests

from core import notify
from core import telegram as telegram_module
from core.config import Settings
from core.errors import TelegramError
from core.notify import EVENT_FAILURE, Notification, TelegramChannel
from core.telegram import (
    DEFAULT_TIMEOUT,
    TelegramBot,
    build_telegram_bot,
    telegram_chat_for,
    telegram_configured,
)
from tools.files import FileTools
from tools.files.paths import PathSandbox
from tools.telegram import TELEGRAM_SEND_TOOL, telegram_send_tool

TOKEN = "123456:TEST-token-value"


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


class FakeDesktopChannel:
    """A desktop-channel stand-in so unit tests never touch the real OS desktop."""

    name = "desktop"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.sent: list[Any] = []
        self.closed = False

    def send(self, notification: Any) -> None:
        self.sent.append(notification)

    def close(self, timeout: float = 2.0) -> None:
        self.closed = True


class _Response:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, payload: dict[str, Any], *, status: int = 200) -> None:
        self._payload = payload
        self._status = status

    def raise_for_status(self) -> None:
        if self._status >= 400:
            raise requests.exceptions.HTTPError(
                f"HTTP error for url: https://api.telegram.org/bot{TOKEN}/sendMessage"
            )

    def json(self) -> dict[str, Any]:
        return self._payload


class TelegramBotTest(unittest.TestCase):
    def test_blank_token_is_rejected_before_any_request(self) -> None:
        with self.assertRaises(ValueError):
            TelegramBot(token="   ")

    def test_send_message_posts_form_data_to_the_method_url(self) -> None:
        bot = TelegramBot(token=TOKEN)
        with mock.patch.object(
            telegram_module.requests,
            "post",
            return_value=_Response({"ok": True, "result": {"message_id": 1}}),
        ) as post:
            result = bot.send_message(text="hello", chat_id="42")
        self.assertEqual(result["result"]["message_id"], 1)
        url = post.call_args.args[0]
        self.assertIn(f"{TOKEN}/sendMessage", url)
        self.assertEqual(post.call_args.kwargs["data"], {"chat_id": "42", "text": "hello"})
        self.assertIsNone(post.call_args.kwargs["files"])
        self.assertEqual(post.call_args.kwargs["timeout"], DEFAULT_TIMEOUT)

    def test_send_document_rides_the_caption_in_the_same_multipart_call(self) -> None:
        bot = TelegramBot(token=TOKEN)
        with mock.patch.object(
            telegram_module.requests, "post", return_value=_Response({"ok": True})
        ) as post:
            bot.send_document(filename="r.md", payload=b"data", caption="the report", chat_id="7")
        self.assertIn("/sendDocument", post.call_args.args[0])
        self.assertEqual(
            post.call_args.kwargs["data"],
            {"chat_id": "7", "caption": "the report"},
        )
        self.assertEqual(post.call_args.kwargs["files"], {"document": ("r.md", b"data")})

    def test_caption_is_omitted_when_empty(self) -> None:
        bot = TelegramBot(token=TOKEN)
        with mock.patch.object(
            telegram_module.requests, "post", return_value=_Response({"ok": True})
        ) as post:
            bot.send_document(filename="r.md", payload=b"data", chat_id="7")
        self.assertNotIn("caption", post.call_args.kwargs["data"])

    def test_api_rejection_raises_with_the_description(self) -> None:
        bot = TelegramBot(token=TOKEN)
        with mock.patch.object(
            telegram_module.requests,
            "post",
            return_value=_Response({"ok": False, "description": "Bad Request: chat not found"}),
        ):
            with self.assertRaises(TelegramError) as ctx:
                bot.send_message(text="hi", chat_id="42")
        self.assertIn("chat not found", str(ctx.exception))

    def test_http_error_message_is_scrubbed_of_the_token(self) -> None:
        bot = TelegramBot(token=TOKEN)
        with mock.patch.object(
            telegram_module.requests, "post", return_value=_Response({}, status=500)
        ):
            with self.assertRaises(TelegramError) as ctx:
                bot.send_message(text="hi", chat_id="42")
        self.assertNotIn(TOKEN, str(ctx.exception))

    def test_connection_error_is_wrapped_without_the_url(self) -> None:
        bot = TelegramBot(token=TOKEN)

        def explodes(*args: Any, **kwargs: Any) -> Any:
            raise requests.exceptions.ConnectionError(
                f"Max retries exceeded for url {args[0]}"
            )

        with mock.patch.object(telegram_module.requests, "post", side_effect=explodes):
            with self.assertRaises(TelegramError) as ctx:
                bot.send_message(text="hi", chat_id="42")
        self.assertNotIn(TOKEN, str(ctx.exception))
        self.assertIn("***", str(ctx.exception))


class TelegramHelperTest(unittest.TestCase):
    def test_configured_needs_a_token_and_some_destination(self) -> None:
        self.assertFalse(telegram_configured(_settings()))
        self.assertFalse(telegram_configured(_settings(telegram_bot_token=TOKEN)))
        self.assertTrue(telegram_configured(_settings(telegram_bot_token=TOKEN, telegram_chat_id="1")))
        self.assertTrue(telegram_configured(_settings(telegram_bot_token=TOKEN, telegram_file_chat_id="2")))

    def test_build_bot_is_none_without_a_token_and_never_raises(self) -> None:
        self.assertIsNone(build_telegram_bot(_settings()))
        self.assertIsNotNone(build_telegram_bot(_settings(telegram_bot_token=TOKEN)))

    def test_file_chat_falls_back_to_the_message_chat(self) -> None:
        self.assertEqual(telegram_chat_for(_settings(telegram_chat_id="msg")), "msg")
        self.assertEqual(
            telegram_chat_for(_settings(telegram_chat_id="msg", telegram_file_chat_id="file")),
            "file",
        )
        self.assertEqual(telegram_chat_for(_settings()), "")


class _RecordingBot:
    def __init__(self, *, fails: int = 0) -> None:
        self.sent: list[dict[str, Any]] = []
        self._fails = fails

    def send_message(self, **kwargs: Any) -> dict[str, Any]:
        if self._fails:
            self._fails -= 1
            raise TelegramError("nope")
        self.sent.append(kwargs)
        return {"ok": True}


class TelegramChannelTest(unittest.TestCase):
    def test_delivery_joins_title_and_message_on_the_configured_chat(self) -> None:
        bot = _RecordingBot()
        channel = TelegramChannel(bot, chat_id="42")
        channel.send(Notification(event=EVENT_FAILURE, title="run failed", message="boom"))
        channel.send(Notification(event=EVENT_FAILURE, title="", message="trailing only"))
        channel.close(timeout=2)
        self.assertEqual(
            bot.sent,
            [
                {"text": "run failed\nboom", "chat_id": "42"},
                {"text": "trailing only", "chat_id": "42"},
            ],
        )

    def test_one_failure_disables_the_channel(self) -> None:
        bot = _RecordingBot(fails=1)
        channel = TelegramChannel(bot, chat_id="42")
        with self.assertLogs("core.notify", level="WARNING") as logs:
            channel.send(Notification(event=EVENT_FAILURE, title="doomed", message=""))
            channel.close(timeout=2)
        self.assertTrue(any("telegram channel disabled" in line for line in logs.output))
        after = Notification(event=EVENT_FAILURE, title="after", message="")
        with self.assertNoLogs("core.notify", level="WARNING"):
            channel.send(after)  # short-circuits on the broken flag


class BuildNotifierTelegramTest(unittest.TestCase):
    def test_telegram_channel_needs_token_and_chat(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            notify, "DesktopChannel", FakeDesktopChannel
        ):
            plain = notify.build_notifier(_settings(notify_enabled="on"))
            configured = notify.build_notifier(
                _settings(notify_enabled="on", telegram_bot_token=TOKEN, telegram_chat_id="42")
            )
        self.assertEqual([c.name for c in plain._channels], ["desktop"])
        self.assertEqual(
            [c.name for c in configured._channels], ["desktop", "telegram"]
        )
        configured.close(timeout=0.5)

    def test_off_is_the_global_kill_switch(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            n = notify.build_notifier(
                _settings(notify_enabled="off", telegram_bot_token=TOKEN, telegram_chat_id="42")
            )
        self.assertFalse(n.active)
        n.close(timeout=0.5)


class SendFileToolTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(Path(self._tmp.name) / "workspace")

    def _tool(self, send_fn: Any = None, *, max_sends: int = 5) -> Any:
        sent: list[dict[str, Any]] = []
        recording = send_fn or (lambda **kwargs: sent.append(kwargs) or {"ok": True})
        toolset = telegram_send_tool(recording, resolver=self.sandbox, max_sends=max_sends)
        self.recorded = sent
        return toolset.handlers["send_file_to_user"]

    def test_happy_path_sends_the_file_bytes(self) -> None:
        (self.sandbox.root / "report.md").write_text("# done", encoding="utf-8")
        send = self._tool()
        result = send(path="report.md", caption="the deliverable")
        self.assertEqual(result, {"sent": True, "filename": "report.md", "bytes": 6})
        sent = self.recorded[0]
        self.assertEqual(sent["filename"], "report.md")
        self.assertEqual(sent["payload"], b"# done")
        self.assertEqual(sent["caption"], "the deliverable")

    def test_caption_defaults_to_none_when_not_given(self) -> None:
        (self.sandbox.root / "a.txt").write_text("x", encoding="utf-8")
        send = self._tool()
        send(path="a.txt")
        self.assertIsNone(self.recorded[0]["caption"])

    def test_caption_is_truncated_at_the_api_limit(self) -> None:
        (self.sandbox.root / "a.txt").write_text("x", encoding="utf-8")
        send = self._tool()
        send(path="a.txt", caption="c" * 2048)
        self.assertEqual(len(self.recorded[0]["caption"]), 1024)

    def test_missing_file_is_refused_as_a_tool_error(self) -> None:
        send = self._tool()
        with self.assertRaises(ValueError):
            send(path="nope.txt")
        self.assertEqual(self.recorded, [])

    def test_limited_mode_rejects_absolute_paths(self) -> None:
        send = self._tool()
        with self.assertRaises(ValueError):
            send(path="/etc/passwd")

    def test_traversal_is_refused_by_the_sandbox(self) -> None:
        send = self._tool()
        with self.assertRaises(ValueError):
            send(path="../secret.txt")

    def test_oversize_files_are_refused_before_upload(self) -> None:
        # Patch the cap instead of allocating real megabytes; the tool module
        # holds its own reference, so patch it there.
        import tools.telegram as tool_mod

        (self.sandbox.root / "big.bin").write_bytes(b"x" * 10)
        with mock.patch.object(tool_mod, "MAX_SEND_BYTES", 4):
            send = self._tool()
            with self.assertRaises(ValueError) as ctx:
                send(path="big.bin")
        self.assertIn("too large", str(ctx.exception))
        self.assertEqual(self.recorded, [])

    def test_per_run_cap_refuses_beyond_max_sends(self) -> None:
        (self.sandbox.root / "a.txt").write_text("x", encoding="utf-8")
        send = self._tool(max_sends=2)
        send(path="a.txt")
        send(path="a.txt")
        with self.assertRaises(ValueError) as ctx:
            send(path="a.txt")
        self.assertIn("limit reached", str(ctx.exception))
        self.assertEqual(len(self.recorded), 2)


class FullAccessSendToolTest(unittest.TestCase):
    def test_absolute_host_paths_are_sent_in_full_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside.md"
            outside.write_text("hi", encoding="utf-8")
            sandbox = FileTools(tmp, access_mode="full").sandbox
            sent: list[dict[str, Any]] = []
            toolset = telegram_send_tool(
                lambda **kwargs: sent.append(kwargs), resolver=sandbox
            )
            result = toolset.handlers["send_file_to_user"](path=str(outside))
        self.assertTrue(result["sent"])
        self.assertEqual(sent[0]["payload"], b"hi")


class CliWiringTest(unittest.TestCase):
    """build_toolset offers the send tool only when Telegram is configured."""

    def setUp(self) -> None:
        from cli import run_agent

        self.run_agent = run_agent
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _candidates(self, settings: Settings, *, with_exec: bool = True) -> Any:
        from agents.evidence import EvidenceSink

        file_tools = FileTools(settings.llm_agent_dir)
        sink = EvidenceSink(
            file_tools.task_sandbox or file_tools.sandbox,
            settings.llm_agent_evidence_dir,
        )
        return self.run_agent.build_toolset(
            settings, file_tools, sink, with_exec=with_exec
        )

    def test_unconfigured_telegram_leaves_the_tool_out(self) -> None:
        names = self._candidates(_settings(llm_agent_dir=self.agent_dir)).names
        self.assertNotIn("send_file_to_user", names)

    def test_token_and_chat_offer_the_send_tool(self) -> None:
        candidates = self._candidates(
            _settings(
                llm_agent_dir=self.agent_dir,
                telegram_bot_token=TOKEN,
                telegram_chat_id="42",
            )
        )
        self.assertIn("send_file_to_user", candidates.names)
        self.assertIn("send_file_to_user", candidates.handlers)

    def test_token_without_any_chat_offers_nothing(self) -> None:
        names = self._candidates(
            _settings(llm_agent_dir=self.agent_dir, telegram_bot_token=TOKEN)
        ).names
        self.assertNotIn("send_file_to_user", names)

    def test_sub_agent_builds_never_offer_the_tool(self) -> None:
        names = self._candidates(
            _settings(
                llm_agent_dir=self.agent_dir,
                telegram_bot_token=TOKEN,
                telegram_chat_id="42",
            ),
            with_exec=False,
        ).names
        self.assertNotIn("send_file_to_user", names)

    def test_instructions_carry_the_delivery_rule_when_offered(self) -> None:
        offered = self.run_agent.build_agent(
            _settings(
                llm_agent_dir=self.agent_dir,
                telegram_bot_token=TOKEN,
                telegram_chat_id="42",
            ),
            runtime_root=Path(self._tmp.name),
        )
        plain = self.run_agent.build_agent(
            _settings(llm_agent_dir=self.agent_dir),
            runtime_root=Path(self._tmp.name),
        )
        names = [tool["function"]["name"] for tool in offered.tools or []]
        self.assertIn("send_file_to_user", names)
        self.assertIn(
            self.run_agent.TELEGRAM_DELIVERY_INSTRUCTIONS, offered.instructions
        )
        self.assertNotIn(
            self.run_agent.TELEGRAM_DELIVERY_INSTRUCTIONS, plain.instructions
        )


class SendNameInSchemaTest(unittest.TestCase):
    def test_schema_name_matches_the_handler_key(self) -> None:
        self.assertEqual(TELEGRAM_SEND_TOOL["function"]["name"], "send_file_to_user")


if __name__ == "__main__":
    unittest.main()
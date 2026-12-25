"""Notification fan-out, filtering and message builders. No desktop, no network."""

from __future__ import annotations

import os
import sys
import threading
import unittest
from typing import Any
from unittest import mock

from core import notify
from core.config import Settings
from core.notify import (
    APPROVAL_NOTICE_CAP,
    EVENT_APPROVAL,
    EVENT_APPROVAL_SILENT,
    EVENT_COMPLETION,
    EVENT_FAILURE,
    DesktopChannel,
    Notifier,
    Notification,
)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "browser_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


class RecordingChannel:
    """A Channel that keeps everything it is asked to deliver."""

    name = "recording"

    def __init__(self) -> None:
        self.sent: list[Notification] = []
        self.closed = False

    def send(self, notification: Notification) -> None:
        self.sent.append(notification)

    def close(self, timeout: float = 2.0) -> None:
        self.closed = True


class RaisingChannel:
    name = "raiser"

    def __init__(self) -> None:
        self.closed_with: list[float] = []

    def send(self, notification: Notification) -> None:
        raise RuntimeError("nope")

    def close(self, timeout: float = 2.0) -> None:
        self.closed_with.append(timeout)


class FakeDesktopChannel:
    """A desktop-channel stand-in so unit tests never touch the real OS desktop."""

    name = "desktop"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.sent: list[Notification] = []
        self.closed = False

    def send(self, notification: Notification) -> None:
        self.sent.append(notification)

    def close(self, timeout: float = 2.0) -> None:
        self.closed = True


def _note(event: str = EVENT_FAILURE, title: str = "t", message: str = "m") -> Notification:
    return Notification(event=event, title=title, message=message)


class NotifierTest(unittest.TestCase):
    def test_no_channels_is_inert_and_never_raises(self) -> None:
        n = Notifier()
        self.assertFalse(n.active)
        n.notify(_note())  # must be a silent no-op
        n.close()
        n.close()  # idempotent

    def test_event_allow_list_filters_other_events(self) -> None:
        channel = RecordingChannel()
        n = Notifier([channel], events=[EVENT_FAILURE])
        n.notify(notify.approval_message({"risk": "low", "purpose": "p"}))
        n.notify(_note())
        self.assertEqual([x.event for x in channel.sent], [EVENT_FAILURE])

    def test_min_seconds_gates_only_completion(self) -> None:
        channel = RecordingChannel()
        n = Notifier([channel], min_seconds=10_000)
        n.notify(notify.outcome_message("task-x", "completed", 5))
        self.assertEqual(channel.sent, [])  # too fast: suppressed
        n.notify(_note(event=EVENT_FAILURE))
        self.assertEqual(len(channel.sent), 1)  # failures always pass

    def test_enabled_for_respects_channels_events_and_min_seconds(self) -> None:
        channel = RecordingChannel()
        self.assertFalse(Notifier().enabled_for(EVENT_COMPLETION))
        filtered = Notifier([channel], events=[EVENT_FAILURE])
        self.assertTrue(filtered.enabled_for(EVENT_FAILURE))
        self.assertFalse(filtered.enabled_for(EVENT_COMPLETION))
        every = Notifier([channel])
        self.assertTrue(every.enabled_for(EVENT_COMPLETION))
        slow = Notifier([channel], min_seconds=10_000)
        self.assertFalse(slow.enabled_for(EVENT_COMPLETION))
        self.assertTrue(slow.enabled_for(EVENT_FAILURE))
        closed = Notifier([channel])
        closed.close()
        self.assertFalse(closed.enabled_for(EVENT_COMPLETION))

    def test_identical_notices_are_deduplicated(self) -> None:
        channel = RecordingChannel()
        n = Notifier([channel])
        note = _note(title="dup", message="same")
        n.notify(note)
        n.notify(note)
        self.assertEqual(len(channel.sent), 1)

    def test_approval_cap_stops_the_flood(self) -> None:
        channel = RecordingChannel()
        n = Notifier([channel])
        for index in range(APPROVAL_NOTICE_CAP + 3):
            note = notify.approval_message({"risk": "low", "purpose": f"step {index}"})
            n.notify(note)
        self.assertEqual(len([x for x in channel.sent if x.event == EVENT_APPROVAL]), APPROVAL_NOTICE_CAP)

    def test_thread_is_stamped_from_the_notifier_unless_per_notice(self) -> None:
        channel = RecordingChannel()
        n = Notifier([channel])
        n.thread = "task-1"
        n.notify(_note(title="a"))
        n.notify(Notification(event=EVENT_FAILURE, title="b", message="", thread="explicit"))
        self.assertEqual([x.thread for x in channel.sent], ["task-1", "explicit"])

    def test_raising_channel_is_removed_after_one_warning(self) -> None:
        good = RecordingChannel()
        n = Notifier([RaisingChannel(), good])
        with self.assertLogs("core.notify", level="WARNING") as logs:
            n.notify(_note(title="first"))
        self.assertTrue(any("removed from the notifier" in line for line in logs.output))
        self.assertTrue(n.active)  # the good channel remains
        n.notify(_note(title="second"))
        # First notice fanned out everywhere before the raiser was dropped; second only reached the survivor.
        self.assertEqual([x.title for x in good.sent], ["first", "second"])

    def test_close_drains_every_channel_once(self) -> None:
        raiser = RaisingChannel()
        recorder = RecordingChannel()
        n = Notifier([raiser, recorder])
        n.close(timeout=0.5)
        n.close(timeout=0.5)  # second call is a no-op
        self.assertEqual(raiser.closed_with, [0.5])
        self.assertTrue(recorder.closed)
        n.notify(_note())  # after close: nothing goes out
        self.assertEqual(raiser.closed_with, [0.5])


class MessageBuilderTest(unittest.TestCase):
    def test_approval_message_carries_risk_and_purpose_only(self) -> None:
        request = {
            "risk": "high",
            "purpose": "clean the build output",
            "command": "rm -rf /tmp/secrets-and-everything",
            "narration": "I will now delete things",
            "goal": "the confidential goal text",
        }
        message = notify.approval_message(request)
        self.assertEqual(message.event, EVENT_APPROVAL)
        self.assertIn("high", message.message)
        self.assertIn("clean the build output", message.message)
        self.assertNotIn("rm -rf", message.message)
        self.assertNotIn("I will now delete", message.message)
        self.assertNotIn("confidential goal", message.message)
        self.assertTrue(message.critical)

    def test_permissive_timeout_suffix_and_unknown_risk(self) -> None:
        message = notify.approval_message(
            {"purpose": "run tests", "on_timeout": "approve"}
        )
        self.assertIn("unknown · run tests", message.message)
        self.assertTrue(message.message.endswith("(auto-approves on timeout)"))

    def test_approval_without_purpose_is_just_the_risk(self) -> None:
        self.assertEqual(notify.approval_message({"risk": "medium"}).message, "medium")

    def test_silent_notice_uses_its_own_title_and_event(self) -> None:
        message = notify.approval_silent_message({"risk": "low", "purpose": "p"})
        self.assertEqual(message.event, EVENT_APPROVAL_SILENT)
        self.assertEqual(message.title, "Approved without review")

    def test_outcome_message_maps_status_to_event(self) -> None:
        done = notify.outcome_message("2026-01-01-task", "completed", 95.0)
        failed = notify.outcome_message("2026-01-01-task", "failed", 3.0)
        aborted = notify.outcome_message("t", "aborted", None)
        self.assertEqual(done.event, EVENT_COMPLETION)
        self.assertFalse(done.critical)  # a plain completion is not critical urgency
        self.assertIn("2026-01-01-task", done.message)
        self.assertEqual(failed.event, EVENT_FAILURE)
        self.assertTrue(failed.critical)
        self.assertEqual(aborted.event, EVENT_FAILURE)

    def test_outcome_message_appends_a_short_summary(self) -> None:
        done = notify.outcome_message("t", "completed", 12.0, "Wrote report.md from sales.csv")
        self.assertIn("Wrote report.md from sales.csv", done.message)
        self.assertTrue(done.message.startswith("t · "))
        plain = notify.outcome_message("t", "completed", 12.0)
        self.assertNotIn("\n", plain.message)  # no summary means no trailing blank line

    def test_outcome_message_caps_the_summary_at_300_words(self) -> None:
        long_summary = " ".join(f"word{index}" for index in range(320))
        done = notify.outcome_message("t", "completed", 12.0, long_summary)
        summary = done.message.split("\n", 1)[1]
        words = summary.split()
        self.assertEqual(len(words), 301)  # 300 words plus the ellipsis
        self.assertEqual(words[-1], "…")
        self.assertEqual(words[0], "word0")
        self.assertEqual(words[-2], "word299")
        self.assertNotIn("word300", summary)

    def test_outcome_message_keeps_summary_line_breaks(self) -> None:
        summary = "What was done.\n\n  Key steps:  \n- a\n- b"
        done = notify.outcome_message("t", "completed", 1.0, summary)
        self.assertIn("What was done.\n\nKey steps:\n- a\n- b", done.message)


class ParseEventsTest(unittest.TestCase):
    def test_empty_means_every_event_is_allowed(self) -> None:
        self.assertEqual(notify._parse_events(""), ())

    def test_unknown_names_are_dropped_with_one_warning(self) -> None:
        with self.assertLogs("core.notify", level="WARNING") as logs:
            events = notify._parse_events("approval, smoke, failure ")
        self.assertEqual(events, (EVENT_APPROVAL, EVENT_FAILURE))
        self.assertIn("smoke", " ".join(logs.output))


class BuildNotifierTest(unittest.TestCase):
    def test_off_mode_is_inert(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            n = notify.build_notifier(_settings(notify_enabled="off"))
        self.assertFalse(n.active)
        n.close()

    def test_auto_respects_ci(self) -> None:
        env = {"CI": "1", **({"DISPLAY": ":0"} if sys.platform.startswith("linux") else {})}
        with mock.patch.dict(os.environ, env, clear=True):
            n = notify.build_notifier(_settings(notify_enabled="auto"))
        self.assertFalse(n.active)

    def test_on_mode_builds_one_desktop_channel(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            notify, "DesktopChannel", FakeDesktopChannel
        ):
            n = notify.build_notifier(_settings(notify_enabled="on", notify_min_seconds=0))
        self.assertTrue(n.active)
        self.assertEqual([c.name for c in n._channels], ["desktop"])
        self.assertEqual(n._min_seconds, 0)
        n.close()
    def test_desktop_false_builds_only_the_telegram_channel(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            notify, "DesktopChannel", FakeDesktopChannel
        ):
            web = notify.build_notifier(
                _settings(notify_enabled="on", telegram_bot_token="123:abc", telegram_chat_id="42"),
                desktop=False,
            )
            off = notify.build_notifier(
                _settings(
                    notify_enabled="off", telegram_bot_token="123:abc", telegram_chat_id="42"
                ),
                desktop=False,
            )
        self.assertEqual([c.name for c in web._channels], ["telegram"])
        # The global kill switch still wins for web runs.
        self.assertFalse(off.active)
        web.close(timeout=0.5)
        off.close()


class DesktopChannelTest(unittest.TestCase):
    def test_send_drops_when_the_queue_is_full(self) -> None:
        blocker = threading.Event()
        channel = DesktopChannel(maxsize=1)
        # Keep ``_deliver`` mocked until the channel is closed: the worker may still be
        # holding a queued notice at shutdown, and a restored real ``_deliver`` would pop
        # a desktop notification during the test run.
        with mock.patch.object(
            DesktopChannel, "_deliver", side_effect=lambda n: bool(blocker.wait(5))
        ):
            try:
                channel.send(_note(title="first"))  # worker picks this up and blocks in _deliver
                with self.assertLogs("core.notify", level="WARNING") as logs:
                    for index in range(10):
                        channel.send(_note(title=f"flood {index}"))
                self.assertTrue(any("queue full" in line for line in logs.output))
            finally:
                blocker.set()
                channel.close(timeout=2)

    def test_broken_delivery_disables_the_channel(self) -> None:
        channel = DesktopChannel(maxsize=4)
        # A broken ``desktop_notifier`` module makes the lazy import fail once.
        with mock.patch.dict(sys.modules, {"desktop_notifier": None}):
            with self.assertLogs("core.notify", level="WARNING") as logs:
                channel.send(_note(title="doomed"))
                channel.close(timeout=2)
        self.assertTrue(any("desktop channel disabled" in line for line in logs.output))
        # Later sends short-circuit on the broken flag.
        with self.assertNoLogs("core.notify", level="WARNING"):
            channel.send(_note(title="after"))

    def test_close_is_idempotent(self) -> None:
        channel = DesktopChannel(maxsize=2)
        channel.close(timeout=1)
        channel.close(timeout=1)
        self.assertTrue(channel._closed)


if __name__ == "__main__":
    unittest.main()
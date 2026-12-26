"""Desktop and run-outcome notifications for agent runs.

The library surface is deliberately small: a :class:`Notification` value, the
:class:`Channel` protocol every delivery target implements, and a :class:`Notifier`
that fans one notification out to any number of channels with filtering, dedupe,
an approval flood cap and an elapsed-time gate on completion notices. The desktop
and Telegram channels exist today; email and friends are future channels that
plug into the same protocol without touching the wiring in ``cli/``.

Delivery never blocks the agent loop and never raises to the caller: channels
run behind a bounded queue with a daemon worker thread and drop (with one
WARNING) when they cannot keep up or fail outright.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from core.metrics import format_duration
from core.text import shorten

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from core.config import Settings

LOGGER = logging.getLogger(__name__)

# --- Event names -------------------------------------------------------------

EVENT_APPROVAL = "approval"
EVENT_APPROVAL_SILENT = "approval_silent"
EVENT_COMPLETION = "completion"
EVENT_FAILURE = "failure"
ALL_EVENTS = (EVENT_APPROVAL, EVENT_APPROVAL_SILENT, EVENT_COMPLETION, EVENT_FAILURE)
# Events that get the desktop's critical urgency by default; wiring only sets
# ``critical`` explicitly when it wants to override.
CRITICAL_EVENTS = frozenset({EVENT_APPROVAL, EVENT_APPROVAL_SILENT, EVENT_FAILURE})

# Hard cap on approval notices per process: a reviewer loop can propose many
# commands in a row, and flooding the desktop does not help anyone approve them.
APPROVAL_NOTICE_CAP = 5
# Notifications waiting for delivery before drops start (per channel).
QUEUE_MAXSIZE = 32


@dataclass(frozen=True)
class Notification:
    """One event to deliver over every configured channel."""

    event: str
    title: str
    message: str = ""
    critical: bool = True
    thread: str = ""


class Channel(Protocol):
    """A delivery target for :class:`Notification` values.

    Implementations must not block meaningfully and must not raise from
    ``send``; the desktop one hands off to a worker thread. ``close`` drains
    what is still queued so a final completion notice is not lost at exit.
    """

    name: str

    def send(self, notification: Notification) -> None: ...

    def close(self, timeout: float = 2.0) -> None: ...


def _stop_worker(queue_: "queue.Queue[Any]", worker: threading.Thread, timeout: float) -> None:
    """Send a channel worker its stop sentinel, even into a full queue, and join.

    A full queue must not swallow the sentinel: the worker would stay blocked in
    ``get()`` forever and ``close()`` would burn its whole timeout joining a thread
    that can never see the shutdown signal.
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            queue_.put_nowait(None)
            break
        except queue.Full:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.005)
    worker.join(max(0.0, deadline - time.monotonic()))


class DesktopChannel:
    """Deliver notifications through the OS desktop via ``desktop-notifier``.

    The synchronous ``desktop_notifier.sync.DesktopNotifierSync`` backend is
    constructed lazily inside the worker thread on first delivery, so a missing
    or broken desktop environment costs one WARNING here, never an import-time
    failure. The worker is a daemon: it never keeps the process alive.
    """

    name = "desktop"

    def __init__(self, *, app_name: str = "litellm-agent", maxsize: int = QUEUE_MAXSIZE) -> None:
        self._app_name = app_name
        self._queue: queue.Queue[Notification | None] = queue.Queue(maxsize=maxsize)
        self._worker = threading.Thread(target=self._run, name="notify-desktop", daemon=True)
        self._closed = False
        self._broken = False
        self._drop_logged = False
        self._sync: Any = None
        self._urgency: Any = None
        self._worker.start()

    # -- public API ---------------------------------------------------------

    def send(self, notification: Notification) -> None:
        if self._closed or self._broken:
            return
        try:
            self._queue.put_nowait(notification)
        except queue.Full:
            if not self._drop_logged:
                LOGGER.warning("notification queue full; dropping '%s'", notification.title)
                self._drop_logged = True
            else:
                LOGGER.debug("notification queue still full; dropped a notice")

    def close(self, timeout: float = 2.0) -> None:
        if not self._closed:
            self._closed = True
            _stop_worker(self._queue, self._worker, timeout)
        else:
            self._worker.join(timeout)

    # -- worker ---------------------------------------------------------------

    def _run(self) -> None:
        while True:
            notification = self._queue.get()
            if notification is None:
                return
            if not self._deliver(notification):
                # One failure disables the channel; keep draining so close()'s
                # sentinel is consumed and later sends short-circuit.
                self._broken = True

    def _deliver(self, notification: Notification) -> bool:
        try:
            if self._sync is None:
                from desktop_notifier import DesktopNotifierSync, Urgency

                self._urgency = Urgency
                self._sync = DesktopNotifierSync(app_name=self._app_name)
            urgency = self._urgency.Critical if notification.critical else self._urgency.Normal
            self._sync.send(
                notification.title,
                notification.message,
                urgency=urgency,
                thread=notification.thread or None,
            )
        except Exception:
            LOGGER.warning("desktop notification failed; desktop channel disabled", exc_info=True)
            return False
        return True


class TelegramChannel:
    """Deliver notifications as Telegram messages via a bot.

    Same discipline as :class:`DesktopChannel`: a bounded queue drained by one
    daemon worker so a slow network never blocks the agent loop, and one delivery
    failure disables the channel (one WARNING) instead of retry-spamming the API.
    """

    name = "telegram"

    def __init__(self, bot: Any, *, chat_id: str, maxsize: int = QUEUE_MAXSIZE) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._queue: queue.Queue[Notification | None] = queue.Queue(maxsize=maxsize)
        self._worker = threading.Thread(target=self._run, name="notify-telegram", daemon=True)
        self._closed = False
        self._broken = False
        self._drop_logged = False
        self._worker.start()

    # -- public API ---------------------------------------------------------

    def send(self, notification: Notification) -> None:
        if self._closed or self._broken:
            return
        try:
            self._queue.put_nowait(notification)
        except queue.Full:
            if not self._drop_logged:
                LOGGER.warning("telegram notification queue full; dropping '%s'", notification.title)
                self._drop_logged = True
            else:
                LOGGER.debug("telegram notification queue still full; dropped a notice")

    def close(self, timeout: float = 2.0) -> None:
        if not self._closed:
            self._closed = True
            _stop_worker(self._queue, self._worker, timeout)
        else:
            self._worker.join(timeout)

    # -- worker ---------------------------------------------------------------

    def _run(self) -> None:
        while True:
            notification = self._queue.get()
            if notification is None:
                return
            if not self._deliver(notification):
                # One failure disables the channel; keep draining so close()'s
                # sentinel is consumed and later sends short-circuit.
                self._broken = True

    def _deliver(self, notification: Notification) -> bool:
        text = f"{notification.title}\n{notification.message}".strip()
        try:
            self._bot.send_message(text=text, chat_id=self._chat_id)
        except Exception:
            LOGGER.warning("telegram notification failed; telegram channel disabled", exc_info=True)
            return False
        return True


class Notifier:
    """Fan notifications out to every channel with flood control.

    ``min_seconds`` gates only the completion event — short runs are not worth a
    pop-up, but failures always pass. Identical notices (same event, title and
    message) are delivered once per process, and approval notices stop after
    :data:`APPROVAL_NOTICE_CAP`. A channel that raises from ``send`` is dropped
    with one WARNING; the caller's run never fails because of a notification.
    """

    def __init__(
        self,
        channels: Any = (),
        *,
        events: Any = None,
        min_seconds: float = 0.0,
    ) -> None:
        self._channels = list(channels)
        # OS notification grouping label; ``cli/run_agent.py`` sets it to the task id.
        self.thread = ""
        # ``None`` means "every event"; an explicit set narrows it.
        self._allowed = frozenset(events) if events else None
        self._min_seconds = max(0.0, float(min_seconds))
        self._started = time.monotonic()
        self._seen: set[tuple[str, str, str]] = set()
        self._approvals = 0
        self._cap_logged = False
        self._closed = False

    @property
    def active(self) -> bool:
        """True when at least one channel remains."""
        return bool(self._channels)

    def enabled_for(self, event: str) -> bool:
        """True when a notice for ``event`` would pass this notifier's filters."""
        if self._closed or not self._channels:
            return False
        if self._allowed is not None and event not in self._allowed:
            return False
        if event == EVENT_COMPLETION and self.elapsed_seconds < self._min_seconds:
            return False
        return True

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._started

    def notify(self, notification: Notification) -> None:
        """Deliver ``notification`` unless a filter suppresses it. Never raises."""
        if self._closed or not self._channels:
            return
        event = notification.event
        if self._allowed is not None and event not in self._allowed:
            LOGGER.debug("notification suppressed (event '%s' not enabled)", event)
            return
        if event == EVENT_COMPLETION and self.elapsed_seconds < self._min_seconds:
            LOGGER.info(
                "completion notification suppressed after %.0fs (< notify_min_seconds=%ss)",
                self.elapsed_seconds,
                self._min_seconds,
            )
            return
        key = (event, notification.title, notification.message)
        if key in self._seen:
            LOGGER.debug("duplicate notification suppressed: %s", notification.title)
            return
        self._seen.add(key)
        if event == EVENT_APPROVAL:
            self._approvals += 1
            if self._approvals > APPROVAL_NOTICE_CAP:
                if not self._cap_logged:
                    LOGGER.info(
                        "approval notification cap (%d) reached; further approval notices suppressed",
                        APPROVAL_NOTICE_CAP,
                    )
                    self._cap_logged = True
                return
        notice = replace(notification, thread=notification.thread or self.thread)
        for channel in list(self._channels):
            try:
                channel.send(notice)
            except Exception:
                LOGGER.warning("channel %s failed; removed from the notifier", channel.name, exc_info=True)
                if channel in self._channels:
                    self._channels.remove(channel)

    def close(self, timeout: float = 2.0) -> None:
        """Drain and close every channel. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        for channel in list(self._channels):
            try:
                channel.close(timeout)
            except Exception:
                LOGGER.warning("closing channel %s failed", getattr(channel, "name", "?"), exc_info=True)


# --- Message builders (pure; unit-tested without any channel) ----------------


#: Word cap on the summary that rides a run-outcome notification.
OUTCOME_SUMMARY_MAX_WORDS = 300


def _clean(value: Any, limit: int = 300) -> str:
    """One-line, capped text: newlines and repeats of whitespace collapse."""
    return shorten(" ".join(str(value or "").split()), limit=limit)


def _clean_summary(value: Any, max_words: int = OUTCOME_SUMMARY_MAX_WORDS) -> str:
    """Normalise a run summary and cap it at ``max_words`` words.

    Line breaks are kept (one blank line between paragraphs) so the summary stays
    readable; runs of spaces collapse, and an over-long summary is cut on a word
    boundary with an ellipsis.
    """
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for raw in text.split("\n"):
        line = " ".join(raw.split())
        if line:
            lines.append(line)
        elif lines and lines[-1] != "":
            lines.append("")
    text = "\n".join(lines).strip()
    words = text.split()
    if len(words) <= max_words:
        return text
    return f"{' '.join(words[:max_words])} …"


def _approval_body(request: dict[str, Any]) -> str:
    risk = _clean(request.get("risk") or "unknown", limit=40)
    purpose = _clean(request.get("purpose"), limit=200)
    body = f"{risk} · {purpose}" if purpose else risk
    if request.get("on_timeout") == "approve":
        body += " (auto-approves on timeout)"
    return body


def approval_message(request: dict[str, Any]) -> Notification:
    """Approval prompt as a notification: risk and purpose only.

    Deliberately excludes the command text, the narration and the goal — the
    pop-up should make it possible to *find* the terminal, not replace reading
    it, and shell commands routinely contain secrets or paths worth no exposure.
    """
    return Notification(
        event=EVENT_APPROVAL,
        title="Command approval needed",
        message=_approval_body(request),
        critical=event_critical(EVENT_APPROVAL),
    )


def approval_silent_message(request: dict[str, Any]) -> Notification:
    """Rear-view notice for a permissive approval nobody saw (timeout/unavailable)."""
    return Notification(
        event=EVENT_APPROVAL_SILENT,
        title="Approved without review",
        message=_approval_body(request),
        critical=event_critical(EVENT_APPROVAL_SILENT),
    )


def outcome_message(
    task_id: str,
    status: str,
    elapsed_seconds: float | None,
    summary: str = "",
) -> Notification:
    """End-of-run notice: task id, status, duration and a short result summary."""
    event = EVENT_COMPLETION if status == "completed" else EVENT_FAILURE
    message = f"{task_id} · {format_duration(elapsed_seconds)}"
    if summary:
        message = f"{message}\n{_clean_summary(summary)}"
    return Notification(
        event=event,
        title=f"Agent run {status}",
        message=message,
        critical=event_critical(event),
    )


def event_critical(event: str) -> bool:
    """Default urgency policy for an event name."""
    return event in CRITICAL_EVENTS


# --- Factory ------------------------------------------------------------------


def _desktop_environment_available() -> bool:
    """Best-effort detection of a desktop worth notifying.

    Linux needs a notification bus or display server and is not a CI runner;
    macOS/Windows always qualify (the library itself never guarantees delivery,
    so a missing daemon just logs there). Anything else platform-wise is inert.
    """
    if os.environ.get("CI"):
        return False
    system = sys.platform
    if system.startswith("linux") or system == "os400":
        return any(
            os.environ.get(name) for name in ("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY")
        )
    return system in ("darwin", "win32", "cygwin")


def _parse_events(raw: str) -> tuple[str, ...]:
    """Comma-separated event names; empty means every event."""
    events = tuple(name.strip() for name in (raw or "").split(",") if name.strip())
    unknown = [name for name in events if name not in ALL_EVENTS]
    if unknown:
        LOGGER.warning("unknown notify_events ignored: %s", ", ".join(unknown))
    return tuple(name for name in events if name in ALL_EVENTS)


def build_notifier(settings: "Settings", *, desktop: bool = True) -> Notifier:
    """Resolve ``notify_*`` settings into a ready :class:`Notifier`.

    ``off`` and an unavailable auto environment produce an inert notifier (no
    channels, no threads); callers keep the same interface either way. ``desktop=False``
    skips the desktop channel entirely — the web UI notifies through Telegram and the
    browser instead — while Telegram stays enabled by its own token and chat settings.
    """
    events = _parse_events(settings.notify_events)
    min_seconds = settings.notify_min_seconds
    mode = settings.notify_enabled
    channels: list[Channel] = []
    if desktop and (mode == "on" or (mode == "auto" and _desktop_environment_available())):
        try:
            import desktop_notifier  # noqa: F401  (presence check only)

            channels.append(DesktopChannel())
        except Exception:
            LOGGER.warning("desktop notifications unavailable; continuing without them", exc_info=True)
    if mode != "off" and settings.telegram_bot_token.strip() and settings.telegram_chat_id.strip():
        # Presence-enabled (like the tool): a configured bot always gets the channel,
        # regardless of desktop detection. ``off`` stays the global kill switch.
        from core.telegram import build_telegram_bot

        channels.append(TelegramChannel(build_telegram_bot(settings), chat_id=settings.telegram_chat_id.strip()))  # type: ignore[arg-type]
    if not channels:
        LOGGER.info("notifications are off for this run (mode=%s)", mode)
    return Notifier(channels, events=events, min_seconds=min_seconds)
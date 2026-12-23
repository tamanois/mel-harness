"""The worker's log bridge: records become live events and a per-run log file.

One :class:`RunLogBridge` handler on the root logger turns the worker's INFO+
records into ``log`` events (rendered by the realtime logs modal) and tees the
same lines into ``<task runtime>/runs/<run_id>.log``, so a finished run's log
is still readable after the worker exits. The handler never raises and never
logs (that would recurse).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from agents.tasks import RUNS_DIR, RUNTIME_DIR, TASKS_DIR
from web import events

#: A single log line's cap, both on the event and in the file.
MAX_LINE_CHARS = 4000

_LEVELS = {
    logging.DEBUG: "debug",
    logging.INFO: "info",
    logging.WARNING: "warning",
    logging.ERROR: "error",
    logging.CRITICAL: "error",
}

_LEVEL_WORDS = {
    "DEBUG": "debug",
    "INFO": "info",
    "WARNING": "warning",
    "ERROR": "error",
    "CRITICAL": "error",
}

#: One :func:`format_record` line: ``HH:MM:SS LEVEL  logger text`` — the padded
#: level makes the whitespace around it variable, hence ``\\s+``.
_RECORD_LINE = re.compile(r"^(\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+)\s(.*)$")


def parse_record_line(line: str) -> dict[str, str]:
    """The inverse of :func:`format_record`: ``{clock, level, logger, text}``.

    A line that does not parse (a traceback continuation, a wrapped message) is
    returned whole as ``text`` with ``clock``/``logger`` empty, so the reader
    never drops content and never guesses a prefix twice.
    """
    match = _RECORD_LINE.match(line)
    if match is not None:
        clock, level_word, logger, text = match.groups()
        level = _LEVEL_WORDS.get(level_word)
        if level is not None:
            return {"clock": clock, "level": level, "logger": logger, "text": text}
    return {"clock": "", "level": "info", "logger": "", "text": line}


def format_record(record: logging.LogRecord) -> str:
    """One display line: time, level, logger and message, never a secret dump.

    The worker's own redaction (``_redact`` in the client) covers payload logs;
    this formatter adds no payload, only what the records already carry.
    """
    clock = time.strftime("%H:%M:%S", time.localtime(record.created))
    text = record.getMessage()
    if len(text) > MAX_LINE_CHARS:
        text = text[:MAX_LINE_CHARS] + " …"
    return f"{clock} {record.levelname:<7} {record.name} {text}"


class RunLogBridge(logging.Handler):
    """A logging handler that emits ``log`` events and tees to a per-run file."""

    def __init__(
        self,
        emit: Callable[[dict[str, Any]], None],
        *,
        level: int = logging.INFO,
        tasks_root: Path | None = None,
    ) -> None:
        super().__init__(level=level)
        self._emit = emit
        self._tasks_root = tasks_root
        self._lock = threading.Lock()
        self._handle: Any = None
        self.run_id = ""
        self.task_id = ""

    # ------------------------------------------------------------ run lifecycle

    def note_run(self, task_id: str, run_id: str) -> None:
        """Open the per-run file after ``run_started``; failures degrade to events only."""
        self.task_id = task_id
        self.run_id = run_id
        if self._tasks_root is None or not task_id or not run_id:
            return
        try:
            path = (
                self._tasks_root / TASKS_DIR / task_id / RUNTIME_DIR / RUNS_DIR / f"{run_id}.log"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("a", encoding="utf-8")
        except OSError:
            self._handle = None

    def close_run(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.close()
                except OSError:
                    pass
            self._handle = None

    # ------------------------------------------------------------------ logging

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name == __name__:  # never tee our own failures
                return
            line = format_record(record)
            # The event carries level, logger and ts on its own, so its text is
            # just the message; the tee file keeps the fully formatted line.
            text = record.getMessage()
            if len(text) > MAX_LINE_CHARS:
                text = text[:MAX_LINE_CHARS] + " …"
            with self._lock:
                if self._handle is not None:
                    try:
                        self._handle.write(line + "\n")
                        self._handle.flush()
                    except (OSError, ValueError):
                        self._handle = None
            self._emit(
                events.event(
                    events.KIND_LOG,
                    self.run_id,
                    level=_LEVELS.get(record.levelno, "info"),
                    text=text,
                    logger=record.name,
                )
            )
        except Exception:  # noqa: BLE001 - logging must never break the run
            pass


def install(
    emit: Callable[[dict[str, Any]], None],
    *,
    tasks_root: Path | None = None,
    level: int = logging.INFO,
) -> RunLogBridge:
    """Attach a bridge to the root logger; the worker uses this once at startup."""
    bridge = RunLogBridge(emit, level=level, tasks_root=tasks_root)
    logging.getLogger().addHandler(bridge)
    return bridge
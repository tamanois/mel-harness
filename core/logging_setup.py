"""Shared logging setup for the CLI entry points.

The library itself never configures logging; ``cli/demo.py``,
``cli/run_agent.py`` and ``cli/smoke_agent.py`` call :func:`configure_logging`
once at startup.

The console and the file have independent levels: ``LOG_LEVEL`` drives the
terminal, ``LOG_FILE_LEVEL`` (default ``INFO``) the run record. A quiet console
therefore never blanks the daily log, which is where runs are identified.

Logs go to a rotating file named after the current date
(``logs/agent-2026-11-30.log``) so several runs of one day share a file while
each run stays identifiable through the banners in :mod:`core.run_log`.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
from datetime import datetime
from pathlib import Path

from core.config import Settings

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_WINDOWS = os.name == "nt"


def log_path(settings: Settings, *, today: datetime | None = None) -> Path | None:
    """Resolve the active log file, or ``None`` when file logging is disabled."""
    exact = settings.log_file.strip()
    if exact:
        return Path(exact).expanduser()

    directory = settings.log_dir.strip()
    if not directory:
        return None

    day = (today or datetime.now()).strftime("%Y-%m-%d")
    prefix = settings.log_file_prefix.strip() or "agent"
    discriminator = f"-{os.getpid()}" if _WINDOWS else ""
    return Path(directory).expanduser() / f"{prefix}-{day}{discriminator}.log"


def _level(name: str, default: int) -> int:
    """Resolve a level name, falling back to ``default`` for junk values."""
    value = getattr(logging, name.strip().upper(), None)
    return value if isinstance(value, int) else default


def _file_handler(settings: Settings, level: int) -> logging.Handler | None:
    path = log_path(settings)
    if path is None:
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        path,
        maxBytes=settings.log_rotate_max_bytes,
        backupCount=settings.log_rotate_backups,
        encoding="utf-8",
    )
    handler.setLevel(level)
    return handler


def configure_logging(settings: Settings) -> Path | None:
    """Configure console plus optional rotating file logging from ``Settings``.

    Returns the active log file path, or ``None`` when file logging is off.
    """
    console_level = _level(settings.log_level, logging.INFO)
    file_level = _level(settings.log_file_level, logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    handlers: list[logging.Handler] = [console_handler]

    file_handler = _file_handler(settings, file_level)
    if file_handler is not None:
        handlers.append(file_handler)

    # The root must admit the lowest level any handler wants; each handler then
    # filters on its own, so --log-level warning still writes INFO to the file.
    level = min(console_level, file_level) if file_handler is not None else console_level
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        handlers=handlers,
        force=True,
    )
    if level > logging.DEBUG:
        # litellm prints its own INFO lines in a different format; keep them for DEBUG runs only.
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)

    path = log_path(settings)
    if path is not None:
        logging.getLogger(__name__).info("logging to %s", path)
    return path

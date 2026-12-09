"""Opt-in Unicode output policy for CLI launchers, never for library imports."""

from __future__ import annotations

import sys


def configure_stdio() -> None:
    """Keep model Unicode intact and escape lone surrogates on CLI output streams."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, OSError, ValueError):
            pass
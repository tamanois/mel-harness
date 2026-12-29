"""Console encoding for the CLI entry points.

A Windows console defaults to a legacy code page (cp1252/OEM) when output is
redirected, so printing a model's text or a banner containing ``→`` raises
``UnicodeEncodeError``. Entry points call :func:`use_utf8_streams` once at startup;
the library never does, so an embedding host keeps its own stream configuration.
"""

from __future__ import annotations

import os
import sys


_WINDOWS = os.name == "nt"


def use_utf8_streams() -> None:
    """Switch stdout/stderr to UTF-8 on Windows, replacing what cannot be encoded.

    A no-op elsewhere, and for streams that cannot be reconfigured (captured
    ``StringIO`` objects, wrapped hosts).
    """
    if not _WINDOWS:
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

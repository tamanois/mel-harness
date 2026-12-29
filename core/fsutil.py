"""Filesystem helpers whose Windows behavior differs from POSIX.

On POSIX these are thin wrappers (``os.replace`` and ``shutil.rmtree``) and behave
exactly like the calls they wrap. On Windows a rename onto a file that another
handle has open (a reader, an indexer, antivirus) raises ``PermissionError`` for a
moment, and ``shutil.rmtree`` refuses read-only files.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any

_WINDOWS = os.name == "nt"
_REPLACE_ATTEMPTS = 8
_REPLACE_DELAY_SECONDS = 0.02


def replace(source: str | Path, target: str | Path) -> None:
    """``os.replace``, retried briefly on Windows when the target is momentarily locked."""
    if not _WINDOWS:
        os.replace(source, target)
        return
    delay = _REPLACE_DELAY_SECONDS
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.25)


def _clear_readonly_and_retry(function: Any, path: str, *_unused: Any) -> None:
    """Remove a read-only entry that ``rmtree`` could not delete."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


def rmtree(path: str | Path, *, ignore_errors: bool = False) -> None:
    """``shutil.rmtree`` that also deletes read-only files on Windows."""
    if not _WINDOWS or ignore_errors:
        shutil.rmtree(path, ignore_errors=ignore_errors)
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_readonly_and_retry)
    else:
        shutil.rmtree(path, onerror=_clear_readonly_and_retry)

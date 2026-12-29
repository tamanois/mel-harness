"""Wait for a child's pipe to become readable, on any platform.

``select`` only accepts sockets on Windows, so pipe waits use ``PeekNamedPipe``
there. Both variants return ``True`` as soon as a ``read`` would not block, which
includes end of stream: the caller reads, sees ``b""`` and handles EOF itself.
"""

from __future__ import annotations

import os
import select
import time
from typing import Any

_WINDOWS = os.name == "nt"
#: Upper bound of the Windows polling interval; it starts near 1 ms so a reply that
#: is already on its way is picked up promptly.
_MAX_POLL_SECONDS = 0.02


def wait_readable(stream: Any, timeout: float) -> bool:
    """Whether ``stream`` has data (or EOF) within ``timeout`` seconds."""
    if not _WINDOWS:
        ready, _, _ = select.select([stream], [], [], max(0.0, timeout))
        return bool(ready)
    return _wait_windows(stream, timeout)


def _wait_windows(stream: Any, timeout: float) -> bool:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    peek.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    peek.restype = wintypes.BOOL

    handle = msvcrt.get_osfhandle(stream.fileno())
    deadline = time.monotonic() + max(0.0, timeout)
    delay = 0.001
    while True:
        available = wintypes.DWORD(0)
        if not peek(handle, None, 0, None, ctypes.byref(available), None):
            # A broken pipe means the writer is gone: the read returns EOF at once.
            # A handle that is not a pipe cannot be peeked; a read will not hang on it.
            return True
        if available.value:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, _MAX_POLL_SECONDS)

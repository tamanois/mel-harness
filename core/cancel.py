"""Run-scoped cancellation: one flag every layer reads, plus the kills to run on stop.

A run's stop has to reach work far below the assistant-turn loop that polls for
control: a foreground command blocked in a subprocess, a background job, the MCP
server that drives a browser, a nested sub-agent. :class:`CancelScope` is the one
object the whole run shares. Readers poll :attr:`cancelled`; anything that owns a
blocking resource registers a kill callback through :meth:`register` and is killed
when the scope is cancelled — whether or not its owner is polling.

The scope is thread-safe: the web worker's command thread cancels it while the
run thread is blocked inside a tool handler.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

LOGGER = logging.getLogger("core.cancel")


class CancelScope:
    """A run's cancel flag and the callbacks that kill the work it started."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._kills: dict[int, Callable[[], None]] = {}
        self._next = 0

    @property
    def cancelled(self) -> bool:
        """True once :meth:`cancel` has been called."""
        return self._cancelled.is_set()

    def register(self, kill: Callable[[], None]) -> Callable[[], None]:
        """Register ``kill`` to run when the scope is cancelled; returns an unregister.

        ``kill`` runs at most once, on the thread that called :meth:`cancel` (or
        immediately here when the scope is already cancelled, so a resource that
        starts just as the stop lands is killed instead of escaping). It must be
        fast, idempotent and safe after the resource already exited. The returned
        callable removes the registration so a finished resource is never killed
        later.
        """
        if self._cancelled.is_set():
            self._run_kill(kill)
            return _noop
        with self._lock:
            if self._cancelled.is_set():
                token = 0
            else:
                self._next += 1
                token = self._next
                self._kills[token] = kill
        if token == 0:
            self._run_kill(kill)
            return _noop

        def unregister() -> None:
            with self._lock:
                self._kills.pop(token, None)

        return unregister

    def cancel(self) -> None:
        """Set the flag and run every registered kill; safe to call more than once."""
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        with self._lock:
            kills = list(self._kills.values())
            self._kills.clear()
        for kill in kills:
            self._run_kill(kill)

    def _run_kill(self, kill: Callable[[], None]) -> None:
        try:
            kill()
        except Exception as exc:  # noqa: BLE001 - one dead resource must not stop the rest
            LOGGER.warning("cancel kill failed: %s: %s", type(exc).__name__, exc)


def _noop() -> None:
    """The unregister returned when a kill ran immediately (nothing is registered)."""
    return None

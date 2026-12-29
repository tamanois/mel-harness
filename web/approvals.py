"""Exec-approval channel for the web interface: the browser replaces the terminal prompt.

:class:`WebApprover` implements the :data:`~tools.execution.authorization.Prompter`
contract that ``tools/execution/authorization.py`` already calls: it emits an
``approval_required`` event with the command's context, blocks until the user answers
through the API (``resolve``), and returns one of the exact outcome strings ``_ask``
understands — ``"approved"``, ``"denied"`` or ``"timeout"``. A run whose decisions
fail closed in ``manual``/``review`` modes is untouched: the outcome semantics, the
privilege-escalation block and the permissive on-timeout policy all stay in
``authorize()``; only the question moves from stdin to the browser.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable

from web import events

#: The decision strings ``authorization._ask`` accepts from a prompter.
APPROVED = "approved"
DENIED = "denied"
TIMEOUT = "timeout"

#: The decisions the API accepts from a caller.
DECISIONS = frozenset({"approved", "denied"})

#: How long one approval card waits for an answer when the request carries none.
DEFAULT_TIMEOUT_SECONDS = 300


class WebApprover:
    """One run's approval cards: emit, wait, resolve.

    Thread-safe and single-use per question: ``ask`` runs on the worker's run
    thread, ``resolve`` on its command thread. A run that stops cancels whatever
    card is pending (a denial), so a stop is never left blocked on a prompt nobody
    will answer.
    """

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, list[str]]] = {}
        # Once a run stops, no card may open again (a stop can land before ``ask``
        # registers the pending nonce); a later request is denied immediately.
        self._cancelled = False
        #: Set by the Runner once the run record exists; rides every event.
        self.run_id: str = ""

    # ------------------------------------------------------------- prompter side

    def ask(self, request: dict[str, Any], timeout: int) -> str:
        """Block until the decision lands, the deadline passes, or the run stops.

        This is the ``Prompter`` injected into ``build_toolset``. The risk and
        justification come from the command reviewer already attached to the
        request; nothing is asked twice: a resolved nonce is dropped.
        """
        nonce = uuid.uuid4().hex[:12]
        answer: list[str] = []
        waited = threading.Event()
        with self._lock:
            if self._cancelled:
                return DENIED
            self._pending[nonce] = (waited, answer)
        seconds = int(timeout or DEFAULT_TIMEOUT_SECONDS)
        self._emit(
            events.event(
                events.KIND_APPROVAL_REQUIRED,
                self.run_id,
                nonce=nonce,
                command=str(request.get("command", "")),
                purpose=str(request.get("purpose", "")),
                cwd=str(request.get("cwd", ".")),
                narration=str(request.get("narration", "")).strip(),
                risk=request.get("risk") or "",
                justification=request.get("justification") or "",
                on_timeout=str(request.get("on_timeout", "deny")),
                timeout_seconds=seconds,
                # Absolute unix seconds for the card's countdown (0 = none).
                expires_at=time.time() + seconds if seconds > 0 else 0.0,
            )
        )
        answered = waited.wait(max(0, seconds))
        with self._lock:
            self._pending.pop(nonce, None)
            cancelled = self._cancelled
        if cancelled:
            return DENIED
        if not answered:
            if answer:
                # A decision raced in as the wait returned; ``resolve`` already
                # emitted its resolved event.
                return answer[0]
            # A timed-out card is resolved too, so the UI closes it immediately.
            self._emit(
                events.event(
                    events.KIND_APPROVAL_REQUIRED,
                    self.run_id,
                    nonce=nonce,
                    decision=TIMEOUT,
                    resolved=True,
                    timed_out=True,
                )
            )
            return TIMEOUT
        return answer[0] if answer else TIMEOUT

    # -------------------------------------------------------------- caller side

    def resolve(self, nonce: str, decision: str) -> bool:
        """Land one answer on a waiting card; ``False`` when the nonce is unknown."""
        if decision not in DECISIONS:
            raise ValueError(f"unknown decision: {decision!r}")
        with self._lock:
            if self._cancelled:
                return False
            entry = self._pending.get(nonce)
        if entry is None:
            return False
        waited, answer = entry
        answer.append(decision)
        # One event that the card is resolved, so the UI replaces the card with a
        # line instead of leaving it waiting on a run it cannot see.
        self._emit(
            events.event(
                events.KIND_APPROVAL_REQUIRED,
                self.run_id,
                nonce=nonce,
                decision=decision,
                resolved=True,
            )
        )
        waited.set()
        return True

    def cancel_all(self) -> int:
        """Deny every waiting card and refuse any later one (the run stopped)."""
        with self._lock:
            self._cancelled = True
            nonces = list(self._pending)
        for nonce in nonces:
            # ``resolve`` refuses after cancel, so land the denial directly.
            with self._lock:
                entry = self._pending.pop(nonce, None)
            if entry is None:
                continue
            waited, answer = entry
            answer.append(DENIED)
            self._emit(
                events.event(
                    events.KIND_APPROVAL_REQUIRED,
                    self.run_id,
                    nonce=nonce,
                    decision=DENIED,
                    resolved=True,
                )
            )
            waited.set()
        return len(nonces)


def normalize_decision(value: str) -> str:
    """Map the wire forms of a decision onto the outcomes ``_ask`` accepts."""
    lowered = str(value or "").strip().lower()
    if lowered in {"approved", "approve", "yes", "y", "allow"}:
        return APPROVED
    if lowered in {"denied", "deny", "no", "n", "reject"}:
        return DENIED
    raise ValueError("decision must be 'approved' or 'denied'")

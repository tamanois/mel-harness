"""Authorization policy for the exec tool.

Six modes map one proposed command to a decision, by increasing autonomy:

* ``disabled``   - reject (the tool should not even be offered).
* ``manual``     - ask the user, every time.
* ``review``     - a command reviewer auto-approves SAFE, asks for MEDIUM and
                   rejects RISKY; a command reviewer failure falls back to asking the user.
* ``job``        - unattended: a command reviewer auto-approves SAFE and MEDIUM and
                   rejects RISKY (and anything unclassified, or a reviewer failure).
                   It never prompts a human, so no decision can be left waiting.
* ``permissive`` - a command reviewer auto-approves SAFE and MEDIUM, asks for RISKY and
                   runs it anyway when the answer times out or nobody can be asked, so an
                   explicit refusal is the only rejection. A command reviewer failure
                   leaves the risk unknown, so it still asks when a user is reachable.
* ``dangerous``  - allow without asking.

The user prompt is synchronous and bounded by an approval timeout: it waits on
stdin through :func:`core.prompt.read_line`. When stdin is not a terminal the
decision is ``unavailable``, which ``manual`` and ``review`` treat as a rejection
(fail closed) while ``permissive`` treats it as consent, so an unattended run
fails closed in the cautious modes and never hangs in the permissive one. ``job``
never asks at all: SAFE and MEDIUM run, everything else fails closed.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from core.prompt import can_ask, read_line
from core.text import shorten

LOGGER = logging.getLogger(__name__)

#: Privilege-escalation commands the agent may never run, in any mode.
#: Best-effort word matching, not a security boundary: a shell can always try
#: something else, and the command still runs with this process's permissions.
_ESCALATION = re.compile(r"\b(?:sudo|doas|pkexec|su)\b", re.IGNORECASE)


def block_privilege_escalation(command: str) -> bool:
    """True when the command tries to switch user or gain privileges."""
    return bool(_ESCALATION.search(command or ""))

CommandReviewer = Callable[[dict[str, Any]], dict[str, Any] | None]
Prompter = Callable[[dict[str, Any], int], str]

_APPROVED = "approved"
_DENIED = "denied"
_TIMEOUT = "timeout"
_UNAVAILABLE = "unavailable"


@dataclass(slots=True)
class Decision:
    """Outcome of an authorization check."""

    approved: bool
    reason: str
    risk: str | None = None
    justification: str | None = None
    timeout_seconds: int | None = None


def authorize(
    request: dict[str, Any],
    mode: str,
    *,
    command_reviewer: CommandReviewer | None = None,
    prompt: Prompter | None = None,
    approval_timeout: int = 300,
) -> Decision:
    """Map one execution ``request`` to a :class:`Decision`."""
    if block_privilege_escalation(str(request.get("command") or "")):
        return Decision(False, "privilege_escalation_blocked")
    if mode == "dangerous":
        return Decision(True, "dangerous_mode")
    if mode == "disabled":
        return Decision(False, "execution_disabled")

    if mode in {"review", "permissive", "job"}:
        assessment = command_reviewer(request) if command_reviewer is not None else None
        if assessment is None:
            if mode == "permissive":
                # The risk is unknown: still ask when a user is reachable, but never
                # block an unattended run on a broken reviewer.
                return _ask(request, prompt, approval_timeout, on_timeout="approve")
            if mode == "job":
                # Nobody is there to answer: a broken reviewer fails closed.
                return Decision(False, "review_unavailable")
            # A broken command reviewer must never approve: fall back to asking the user,
            # and report the command reviewer failure when nobody is available to ask.
            decision = _ask(request, prompt, approval_timeout)
            if not decision.approved and decision.reason == "approval_unavailable":
                return Decision(False, "review_unavailable")
            return decision
        risk = assessment.get("risk")
        justification = assessment.get("justification")
        if mode == "job":
            if risk in {"SAFE", "MEDIUM"}:
                return Decision(True, "security_review", risk, justification)
            # RISKY, and any value the reviewer was not supposed to produce, is
            # rejected rather than asked: an unattended run has no human to ask.
            return Decision(False, "security_review", risk, justification)
        if mode == "permissive":
            if risk in {"SAFE", "MEDIUM"}:
                return Decision(True, "security_review", risk, justification)
            # RISKY, and any value the reviewer was not supposed to produce, is put to
            # the user rather than approved blind.
            return _ask(
                request,
                prompt,
                approval_timeout,
                risk=risk,
                justification=justification,
                on_timeout="approve",
            )
        if risk == "SAFE":
            return Decision(True, "security_review", risk, justification)
        if risk == "RISKY":
            return Decision(False, "security_review", risk, justification)
        # MEDIUM (and any unexpected value) needs a human decision.
        return _ask(request, prompt, approval_timeout, risk=risk, justification=justification)

    return _ask(request, prompt, approval_timeout)


def _ask(
    request: dict[str, Any],
    prompt: Prompter | None,
    timeout: int,
    *,
    risk: str | None = None,
    justification: str | None = None,
    on_timeout: str = "deny",
) -> Decision:
    """Ask the user, applying ``on_timeout`` when nobody answers.

    ``on_timeout="approve"`` is permissive mode: a timeout or a missing approval channel
    runs the command, and only an explicit refusal rejects it. An unexpected answer from
    an injected prompter still denies, so a broken prompt never becomes consent.
    """
    ask = prompt or prompt_approval
    display = {**request, "risk": risk, "justification": justification}
    if on_timeout == "approve":
        display["on_timeout"] = "approve"
    outcome = ask(display, timeout)
    if outcome == _APPROVED:
        return Decision(True, "user_approved", risk, justification)
    if outcome == _DENIED:
        return Decision(False, "user_denied", risk, justification)
    if on_timeout == "approve" and outcome in {_TIMEOUT, _UNAVAILABLE}:
        return _approved_after_silence(request, outcome, timeout, risk, justification)
    if outcome == _TIMEOUT:
        return Decision(False, "approval_timeout", risk, justification, timeout)
    if outcome == _UNAVAILABLE:
        return Decision(False, "approval_unavailable", risk, justification)
    return Decision(False, "user_denied", risk, justification)


def _approved_after_silence(
    request: dict[str, Any],
    outcome: str,
    timeout: int,
    risk: str | None,
    justification: str | None,
) -> Decision:
    """Approve a command nobody answered for, naming which silence did it."""
    timed_out = outcome == _TIMEOUT
    reason = "approval_timeout_approved" if timed_out else "approval_unavailable_approved"
    LOGGER.warning(
        "permissive auto-approved command=%r risk=%s reason=%s justification=%s",
        shorten(str(request.get("command", "")), 200),
        risk or "unknown",
        reason,
        shorten(str(justification or ""), 200),
    )
    return Decision(True, reason, risk, justification, timeout if timed_out else None)


def prompt_approval(request: dict[str, Any], timeout: int) -> str:
    """Ask on the terminal, returning ``approved``/``denied``/``timeout``/``unavailable``."""
    if not can_ask():
        return _UNAVAILABLE

    _print_request(request, timeout)
    try:
        answer = read_line(timeout)
    except (OSError, ValueError):
        return _UNAVAILABLE
    if answer is None:
        print()
        return _TIMEOUT
    if not answer:
        return _DENIED
    return _APPROVED if answer.strip().lower() in {"y", "yes"} else _DENIED


def _print_request(request: dict[str, Any], timeout: int) -> None:
    print()
    print("── Command execution approval ─────────────────────────")
    narration = str(request.get("narration") or "").strip()
    if narration:
        print(f'The agent says: "{_escape(shorten(narration, 300))}"')
    print(f"Command: {_escape(str(request.get('command', '')))}")
    print(f"Directory: {_escape(str(request.get('cwd', '.')))}")
    print(f"Purpose: {_escape(str(request.get('purpose', '')))}")
    risk = request.get("risk")
    if risk:
        print(f"Risk: {_escape(str(risk))}")
        justification = request.get("justification")
        if justification:
            print(f"Reason: {_escape(str(justification))}")
    suffix = "; no answer APPROVES" if request.get("on_timeout") == "approve" else ""
    print(f"Approve execution? [y/N] (expires in {timeout}s{suffix})")
    sys.stdout.flush()


def _escape(text: str) -> str:
    """Make untrusted text safe to print in the approval box."""
    return "".join(
        ch if ch.isprintable() or ch == " " else f"\\x{ord(ch):02x}" for ch in text
    )

"""Bounded terminal reads shared by the CLI's interactive prompts.

Two prompts wait on a human — the exec approval box and the interactive
planner's questionnaire — and neither may wait forever: an unattended run has to
be able to expire the prompt instead of hanging. :func:`read_line` is the single
implementation of that wait, so the timeout policy and the "can stdin be polled
at all" probe stay in one place.
"""

from __future__ import annotations

import os
import select
import sys
import time

_WINDOWS = os.name == "nt"


def can_time_out() -> bool:
    """Whether stdin can be polled for readiness, i.e. whether a timeout works.

    ``select`` cannot poll a Windows console, so there the console input API
    (``msvcrt``) is used instead, which needs stdin to be a console.
    """
    if _WINDOWS:
        try:
            return sys.stdin.isatty()
        except (AttributeError, ValueError):
            return False
    try:
        select.select([sys.stdin], [], [], 0)
    except (AttributeError, OSError, ValueError):
        return False
    return True


def can_ask() -> bool:
    """Whether this process is able to pose a timed approval question at all.

    That needs an interactive stdin (a TTY) **and** a pollable one; either is
    missing and the honest answer is "unavailable", not "wait forever".
    """
    try:
        interactive = sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False
    return interactive and can_time_out()


def read_line(timeout: int) -> str | None:
    """Read one line from stdin, waiting at most ``timeout`` seconds.

    Returns the line as typed (trailing newline included), ``""`` at end of
    stream, and ``None`` when the wait expired. ``timeout <= 0`` blocks until a
    line arrives: ``select`` treats 0 as "poll once", which is not the same
    thing. Raises ``OSError``/``ValueError`` when stdin cannot be waited on or
    read, so a caller can report its own "unavailable" outcome.
    """
    if timeout > 0:
        if _WINDOWS:
            return _read_console_line(timeout)
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
    return sys.stdin.readline()


def _read_console_line(timeout: int) -> str | None:
    """Windows console line read with a deadline; echoes and edits like a terminal."""
    import msvcrt

    deadline = time.monotonic() + timeout
    typed: list[str] = []
    while True:
        if not msvcrt.kbhit():
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)
            continue
        char = msvcrt.getwch()
        if char in ("\x00", "\xe0"):  # arrow/function key: consume its second code
            msvcrt.getwch()
        elif char in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(typed) + "\n"
        elif char == "\x03":
            raise KeyboardInterrupt
        elif char == "\x1a" and not typed:  # Ctrl+Z on an empty line is end of input
            return ""
        elif char == "\b":
            if typed:
                typed.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
        else:
            typed.append(char)
            sys.stdout.write(char)
            sys.stdout.flush()

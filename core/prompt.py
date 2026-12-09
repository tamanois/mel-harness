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

if os.name == "nt":
    import msvcrt
else:
    msvcrt = None

_WINDOWS = os.name == "nt"
_skip_lf = False


def _echo(text: str) -> None:
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        sys.stdout.write(text.encode(encoding, errors="backslashreplace").decode(encoding))
    sys.stdout.flush()


def _read_windows(timeout: int) -> str | None:
    global _skip_lf
    if msvcrt is None or not sys.stdin.isatty():
        raise OSError("Timed input requires a Windows console")
    deadline = time.monotonic() + timeout if timeout > 0 else None
    characters: list[str] = []
    extended = False
    while True:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        if not msvcrt.kbhit():
            time.sleep(min(0.01, max(0, deadline - time.monotonic())) if deadline else 0.01)
            continue
        if deadline is not None and time.monotonic() >= deadline:
            return None
        character = msvcrt.getwch()
        if character == "\x03":
            raise KeyboardInterrupt
        if extended:
            extended = False
            continue
        if character in {"\x00", "\xe0"}:
            extended = True
            continue
        if _skip_lf:
            _skip_lf = False
            if character == "\n":
                continue
        if character == "\x1a" or character == "":
            return ""
        if character in {"\r", "\n"}:
            _skip_lf = character == "\r"
            _echo("\n")
            text = "".join(characters).encode("utf-16", errors="surrogatepass").decode("utf-16", errors="replace")
            return text + "\n"
        if character in {"\b", "\x7f"}:
            if characters:
                removed = characters.pop()
                if "\udc00" <= removed <= "\udfff" and characters and "\ud800" <= characters[-1] <= "\udbff":
                    characters.pop()
                _echo("\b \b")
            continue
        if character.isprintable() or "\ud800" <= character <= "\udfff":
            characters.append(character)
            if not "\ud800" <= character <= "\udfff":
                _echo(character)
            elif "\udc00" <= character <= "\udfff" and len(characters) > 1 and "\ud800" <= characters[-2] <= "\udbff":
                _echo("".join(characters[-2:]).encode("utf-16", errors="surrogatepass").decode("utf-16"))


def can_time_out() -> bool:
    """Whether stdin can be polled for readiness, i.e. whether a timeout works.

    Windows consoles use nonblocking keyboard polling instead of pipe select.
    """
    if _WINDOWS:
        try:
            return msvcrt is not None and sys.stdin.isatty()
        except (AttributeError, OSError, ValueError):
            return False
    try:
        select.select([sys.stdin], [], [], 0)
    except (AttributeError, OSError, ValueError):
        return False
    return True


def read_line(timeout: int) -> str | None:
    """Read one line from stdin, waiting at most ``timeout`` seconds.

    Returns the line as typed (trailing newline included), ``""`` at end of
    stream, and ``None`` when the wait expired. ``timeout <= 0`` blocks until a
    line arrives: ``select`` treats 0 as "poll once", which is not the same
    thing. Raises ``OSError``/``ValueError`` when stdin cannot be waited on or
    read, so a caller can report its own "unavailable" outcome.
    """
    if _WINDOWS and (timeout > 0 or sys.stdin.isatty()):
        return _read_windows(timeout)
    if timeout > 0:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return None
    return sys.stdin.readline()

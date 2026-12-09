"""Console rendering shared by the CLI entry points and the demos.

Compaction is a long, silent model round trip; every entry point that can compact
wires :func:`print_compaction_event` as its ``on_compaction_event`` observer so the
pause and its duration are visible on the console, not only in the file log.
"""

from __future__ import annotations

from client.tool_loop import Compaction
from core.metrics import format_duration


def _sizes(info: Compaction) -> tuple[str, str, str]:
    """``(before, after, elapsed)`` strings; ``before`` is real when provider-counted."""
    before = str(info.before) if info.source == "provider" else f"~{info.before}"
    after = "?" if info.after is None else f"~{info.after}"
    elapsed = (
        f" in {format_duration(info.elapsed_ms / 1000)}"
        if info.elapsed_ms is not None
        else ""
    )
    return before, after, elapsed


def _compaction_line(info: Compaction) -> str:
    """The finish line for a compaction that actually shrank the context."""
    before, after, elapsed = _sizes(info)
    return (
        f"   ↳ context compacted{elapsed} {before} → {after} tokens "
        f"(source={info.source}, limit={info.limit}, ratio={info.ratio:.2f})"
    )


def print_compaction_event(event: Compaction) -> None:
    """Print a compaction's start and finish so a long consolidation is never silent."""
    if event.phase == "start":
        before = str(event.before) if event.source == "provider" else f"~{event.before}"
        print(
            f"   ↳ context compaction started: prompt {before} tokens "
            f"(source={event.source}, limit={event.limit}, ratio={event.ratio:.2f}, "
            f"messages={event.messages_before})"
        )
        return
    if event.applied is False:
        before, after, elapsed = _sizes(event)
        print(
            f"   ↳ context compaction did not shrink{elapsed}: {before} → {after} tokens "
            f"(source={event.source}, limit={event.limit}, ratio={event.ratio:.2f})"
        )
        return
    print(_compaction_line(event))

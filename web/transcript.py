"""Merged task transcript with keyset pagination.

The chat view loads the newest page first and asks for older pages as the person
scrolls up. A cursor names one message position as ``<run_id>:<index>`` where
``index`` is the message's offset inside that run's journal messages: journals are
append-only, so a cursor stays valid while a live run keeps appending at the end.

A page never starts in the middle of a display group: a leading ``tool`` result
pulls in the assistant message that requested it, and a leading ``plan_summary``
pulls in the plan document it merges onto in the chat.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from agents import checkpoint

#: The API default keeps the whole (bounded) transcript for existing callers;
#: the SPA asks for a small newest page and pages backwards explicitly.
DEFAULT_LIMIT = 2000

#: Hard ceiling for one page, also the full-export size.
MAX_LIMIT = 10_000


def _read_runs(
    runtime: Path, journal_directory: str
) -> tuple[list[dict[str, Any]], bool]:
    """Every run's journal messages, ordered by start time, plus the legacy flag."""
    journal_dir = (
        runtime / journal_directory if journal_directory.strip() else runtime / "journal"
    )
    journal_files = sorted(journal_dir.glob("journal-*.jsonl")) if journal_dir.is_dir() else []
    pointer = checkpoint.read_task_context(runtime)
    legacy = len(journal_files) > 1 and pointer is None
    collected: list[dict[str, Any]] = []
    for journal_path in journal_files:
        run_id = journal_path.stem.removeprefix("journal-")
        run_messages: list[dict[str, Any]] = []
        started_at = ""
        status = ""
        try:
            with journal_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    kind = entry.get("type")
                    if kind == "run_start":
                        started_at = str(entry.get("started_at") or entry.get("ts") or "")
                        continue
                    if kind == "run_end":
                        status = str(entry.get("status") or "")
                        continue
                    if kind:
                        continue  # any future marker is metadata, not a message
                    entry = dict(entry)
                    entry["run_id"] = run_id
                    run_messages.append(entry)
        except OSError:
            continue
        # Journals are named by run id (hex), so filename order is not run
        # order: sort by the run_start stamp, falling back to the file mtime.
        try:
            fallback = datetime.fromtimestamp(journal_path.stat().st_mtime).isoformat()
        except OSError:
            fallback = ""
        collected.append(
            {
                "run_id": run_id,
                "started_at": started_at,
                "status": status,
                "run_messages": run_messages,
                "sort_key": started_at or fallback,
            }
        )
    collected.sort(key=lambda item: (item["sort_key"], item["run_id"]))
    if legacy and collected:
        # A legacy task serves only its newest run: the last one it started.
        collected = collected[-1:]
    return collected, legacy


def _parse_cursor(value: str) -> tuple[str, int]:
    run_id, sep, raw_index = value.rpartition(":")
    if not sep or not run_id or not raw_index.isdigit():
        raise ValueError(f"invalid transcript cursor: {value!r}")
    return run_id, int(raw_index)


def _cursor_of(run_id: str, index: int) -> str:
    return f"{run_id}:{index}"


def _extend_to_group_start(flat: list[tuple[str, int, dict[str, Any]]], start: int) -> int:
    """Move ``start`` back so the page begins at a complete display group."""
    # A leading tool result belongs with the assistant turn that requested it.
    while 0 < start < len(flat) and str(flat[start][2].get("role") or "") == "tool":
        start -= 1
    if start >= len(flat):
        return start
    meta = flat[start][2].get("meta")
    if isinstance(meta, dict) and meta.get("kind") == "plan_summary":
        # A plan summary merges onto its run's plan document; keep them together.
        run_id = flat[start][0]
        for previous in range(start - 1, -1, -1):
            if flat[previous][0] != run_id:
                break
            previous_meta = flat[previous][2].get("meta")
            if (
                isinstance(previous_meta, dict)
                and str(previous_meta.get("kind") or "") == "plan"
            ):
                start = previous
                break
    return start


def read_transcript(
    runtime: Path,
    journal_directory: str = "",
    *,
    limit: int = DEFAULT_LIMIT,
    before: str = "",
) -> dict[str, Any]:
    """One page of the merged transcript, newest first.

    ``before`` is an exclusive cursor (from a previous page's ``next_before``);
    empty means the newest page. Returns ``messages``, ``runs``, ``legacy``,
    ``has_more``, ``next_before`` and ``truncated`` (the single-page API's name
    for ``has_more``).
    """
    count = max(1, min(int(limit), MAX_LIMIT))
    collected, legacy = _read_runs(runtime, journal_directory)
    runs = [
        {
            "run_id": item["run_id"],
            "started_at": item["started_at"],
            "status": item["status"],
            "messages": len(item["run_messages"]),
        }
        for item in collected
    ]
    flat: list[tuple[str, int, dict[str, Any]]] = []
    for item in collected:
        for index, entry in enumerate(item["run_messages"]):
            flat.append((item["run_id"], index, entry))
    end = len(flat)
    if before:
        run_id, index = _parse_cursor(before)
        end = 0
        for position, (entry_run, entry_index, _entry) in enumerate(flat):
            if entry_run == run_id and entry_index == index:
                end = position
                break
    start = max(0, end - count)
    start = _extend_to_group_start(flat, start)
    page = flat[start:end]
    messages = [entry for _run_id, _index, entry in page]
    has_more = start > 0
    next_before = _cursor_of(page[0][0], page[0][1]) if page and has_more else ""
    return {
        "messages": messages,
        "runs": runs,
        "legacy": legacy,
        "has_more": has_more,
        "next_before": next_before,
        "truncated": has_more,
    }

"""Append-only JSONL execution journal.

The journal records every message the tool loop appends — including ones later
elided or compacted out of the provider context — so a run stays recoverable and
auditable even after its working set shrinks.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from tools.files.paths import PathSandbox

LOGGER = logging.getLogger(__name__)


class Journal:
    """Append one JSON line per context message to a run-scoped file."""

    def __init__(self, sandbox: PathSandbox, directory: str, *, stamp: str | None = None) -> None:
        self.sandbox = sandbox
        directory = directory.strip()
        name = f"journal-{stamp or datetime.now().strftime('%Y-%m-%d-%H%M%S')}.jsonl"
        relative = f"{directory}/{name}" if directory else name
        lexical, _ = sandbox.resolve(relative)
        lexical.parent.mkdir(parents=True, exist_ok=True)
        self.path = sandbox.relative(lexical)
        self._target = lexical

    def append(self, message: Mapping[str, Any]) -> None:
        """Append ``message`` as one JSON line; a write failure never breaks the run."""
        entry: dict[str, Any] = dict(message)
        entry.setdefault("ts", datetime.now().isoformat(timespec="milliseconds"))
        line = json.dumps(entry, ensure_ascii=False, default=str)
        try:
            with self._target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:  # noqa: BLE001 - an observer must never break the run
            LOGGER.warning("journal write failed (%s): %s", self.path, exc)


def read_journal(
    sandbox: PathSandbox, directory: str, *, limit: int = 5000
) -> list[dict[str, Any]]:
    """Load every journal in ``directory`` as message dicts, oldest first.

    A task can span several runs (each writes its own ``journal-*.jsonl``), and a resumed
    audit needs all of them, not just the latest: the last run alone would look like the
    whole task. Files are read in name order (the timestamp sorts chronologically) and,
    when the total exceeds ``limit`` messages, the most recent ones are kept so the tail
    of the task — the actions that finished it — survives.

    An absent directory, an unreadable file or a torn line is skipped rather than
    raised: the reviewer can still verify the workspace on its own.
    """
    directory = directory.strip()
    if not directory:
        return []
    try:
        lexical, _ = sandbox.resolve(directory)
    except (OSError, ValueError) as exc:
        LOGGER.warning("cannot resolve journal directory %s: %s", directory, exc)
        return []
    if not lexical.is_dir():
        return []
    candidates = sorted(
        (entry for entry in lexical.glob("journal-*.jsonl") if entry.is_file()),
        key=lambda entry: entry.name,
    )

    messages: list[dict[str, Any]] = []
    for journal in candidates:
        try:
            with journal.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(entry, dict):
                        messages.append(entry)
        except OSError as exc:  # noqa: BLE001 - a read failure must not break the review
            LOGGER.warning("journal read failed (%s): %s", sandbox.relative(journal), exc)
    if limit > 0 and len(messages) > limit:
        messages = messages[-limit:]
    return messages

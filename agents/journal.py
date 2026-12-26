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

#: Marker lines that frame a run inside a journal file. They are metadata, not messages,
#: so ``read_journal`` skips them and ``journal_runs`` reads them.
RUN_START = "run_start"
RUN_END = "run_end"
_MARKER_TYPES = (RUN_START, RUN_END)

#: ``meta.scope`` on every entry the task reviewer's own turns produce. It lets the
#: transcript tag them as reviewer activity and lets the evidence/digest builders skip
#: them, so the reviewer never reads its own past turns as executor evidence.
REVIEWER_SCOPE = "task_reviewer"


class Journal:
    """Append one JSON line per context message to a run-scoped file.

    The file opens with a ``run_start`` marker carrying the run id and closes with a
    ``run_end`` marker carrying its status, so a task that spans several runs stays
    auditable without consulting the global log.
    """

    def __init__(
        self,
        sandbox: PathSandbox,
        directory: str,
        *,
        stamp: str | None = None,
        run_id: str = "",
        task_id: str = "",
        label: str = "",
    ) -> None:
        self.sandbox = sandbox
        directory = directory.strip()
        name = f"journal-{stamp or datetime.now().strftime('%Y-%m-%d-%H%M%S')}.jsonl"
        relative = f"{directory}/{name}" if directory else name
        lexical, _ = sandbox.resolve(relative)
        lexical.parent.mkdir(parents=True, exist_ok=True)
        self.path = sandbox.relative(lexical)
        self._target = lexical
        self.run_id = run_id.strip()
        self._append_entry(
            {"type": RUN_START, "run_id": self.run_id, "task_id": task_id, "label": label}
        )

    def append(self, message: Mapping[str, Any]) -> None:
        """Append ``message`` as one JSON line; a write failure never breaks the run."""
        self._append_entry(message)

    def finish(self, status: str) -> None:
        """Close the file with a ``run_end`` marker; safe to call more than once."""
        self._append_entry({"type": RUN_END, "run_id": self.run_id, "status": status})

    def _append_entry(self, entry: Mapping[str, Any]) -> None:
        payload: dict[str, Any] = dict(entry)
        payload.setdefault("ts", datetime.now().isoformat(timespec="milliseconds"))
        line = json.dumps(payload, ensure_ascii=False, default=str)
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
                    if isinstance(entry, dict) and entry.get("type") not in _MARKER_TYPES:
                        messages.append(entry)
        except OSError as exc:  # noqa: BLE001 - a read failure must not break the review
            LOGGER.warning("journal read failed (%s): %s", sandbox.relative(journal), exc)
    if limit > 0 and len(messages) > limit:
        messages = messages[-limit:]
    return messages


def journal_runs(
    sandbox: PathSandbox, directory: str, *, limit: int = 200
) -> list[dict[str, Any]]:
    """Per-run metadata from the journal markers, oldest file first.

    ``read_journal`` deliberately returns messages only; this is the companion that reads
    the ``run_start``/``run_end`` frames, so a resume can name the previous run and its
    status. A missing directory, an unreadable file or a torn line is skipped.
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

    runs: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    candidates = sorted(
        (entry for entry in lexical.glob("journal-*.jsonl") if entry.is_file()),
        key=lambda entry: entry.name,
    )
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
                    if not isinstance(entry, dict):
                        continue
                    kind = entry.get("type")
                    if kind not in _MARKER_TYPES:
                        continue
                    run_id = str(entry.get("run_id") or journal.stem)
                    record = runs.get(run_id)
                    if record is None:
                        record = {"run_id": run_id, "file": sandbox.relative(journal)}
                        runs[run_id] = record
                        order.append(run_id)
                    if kind == RUN_START:
                        record.setdefault("task_id", str(entry.get("task_id") or ""))
                        record.setdefault("label", str(entry.get("label") or ""))
                        record["started_at"] = str(entry.get("ts") or "")
                    else:
                        record["status"] = str(entry.get("status") or "")
                        record["ended_at"] = str(entry.get("ts") or "")
        except OSError as exc:  # noqa: BLE001 - a read failure must not break the review
            LOGGER.warning("journal read failed (%s): %s", sandbox.relative(journal), exc)
    result = [runs[run_id] for run_id in order]
    if limit > 0 and len(result) > limit:
        result = result[-limit:]
    return result

"""Append-only working memory: findings, decisions and open questions.

The model records what it learned; the runtime guarantees persistence and
provenance. Records are append-only, so a correction is a new record that points
at the one it supersedes rather than an overwrite that erases the history.

No vector store, no embeddings, no relevance scoring: the model decides what
matters and the store only has to not lose it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any
import uuid

from tools.files.operations import atomic_write_bytes
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox, validate_component

LOGGER = logging.getLogger(__name__)

#: Kinds the model may record, and the id prefix each uses.
KIND_PREFIX = {"finding": "F", "decision": "D", "open_question": "Q"}
RECORDS_FILE = "records.jsonl"
VIEW_FILE = "working_memory.md"
MAX_CONTENT_CHARS = 30_000


class MemoryStore:
    """A filesystem-backed, append-only record of what the agent has learned."""

    def __init__(self, sandbox: PathSandbox, directory: str) -> None:
        self.sandbox = sandbox
        self.directory = directory.strip()

    # ------------------------------------------------------------------ paths

    def _relative(self, name: str) -> str:
        return f"{self.directory}/{name}" if self.directory else name

    @property
    def records_path(self) -> str:
        return self._relative(RECORDS_FILE)

    @property
    def view_path(self) -> str:
        return self._relative(VIEW_FILE)

    def _target(self, relative: str):
        lexical, resolved = self.sandbox.resolve(relative)
        self.sandbox.require_not_root(lexical, "write")
        lexical.parent.mkdir(parents=True, exist_ok=True)
        return lexical, resolved

    # ----------------------------------------------------------------- public

    def record(
        self, kind: str, content: str, evidence: Iterable[str] = ()
    ) -> dict[str, Any]:
        """Append a finding/decision/open question and refresh the Markdown view."""
        kind = _normalize_kind(kind)
        content = _normalize_content(content)
        records = self._read_records()
        entry = {
            "id": self._next_id(records, kind),
            "kind": kind,
            "content": content,
            "evidence": _normalize_evidence(evidence),
            "supersedes": None,
            "ts": _stamp(),
        }
        self._append(entry)
        self._materialize([*records, entry])
        return entry

    def supersede(
        self, target: str, content: str, evidence: Iterable[str] = ()
    ) -> dict[str, Any]:
        """Append a replacement record that points at ``target`` and refresh the view."""
        target = str(target or "").strip()
        if not target:
            raise ValueError("supersede requires the id of the record it replaces")
        content = _normalize_content(content)
        records = self._read_records()
        original = next((record for record in records if record.get("id") == target), None)
        if original is None:
            raise ValueError(f"no memory record with id {target!r}")
        kind = _normalize_kind(str(original.get("kind") or "finding"))
        entry = {
            "id": self._next_id(records, kind),
            "kind": kind,
            "content": content,
            "evidence": _normalize_evidence(evidence),
            "supersedes": target,
            "ts": _stamp(),
        }
        self._append(entry)
        self._materialize([*records, entry])
        return entry

    def read(self) -> str:
        """Return the materialized Markdown view of all active records."""
        return self._materialize(self._read_records())

    def record_checkpoint(self, text: str, *, run_id: str = "") -> str:
        """Persist a compaction checkpoint to its own file and return its path.

        Called *before* the context is rebuilt, so a failed compaction still leaves
        the recovered knowledge on disk.
        """
        if run_id:
            validate_component(run_id, "run_id")
        body = (text or "").strip()
        if not body:
            return ""
        identifier = run_id or datetime.now().strftime("%Y-%m-%d-%H%M%S")
        name = f"checkpoint-{identifier}-{uuid.uuid4().hex}.md"
        relative = self._relative(name)
        lexical, resolved = self._target(relative)
        atomic_write_bytes(resolved, body.encode("utf-8"))
        self._append(
            {
                "id": f"C{len(self._read_records()) + 1:03d}",
                "kind": "checkpoint",
                "content": body,
                "evidence": [],
                "supersedes": None,
                "ts": _stamp(),
            }
        )
        return self.sandbox.relative(lexical)

    # ---------------------------------------------------------------- private

    def _read_records(self) -> list[dict[str, Any]]:
        relative = self.records_path
        try:
            lexical, _ = self.sandbox.resolve(relative)
        except ValueError:
            return []
        if not lexical.is_file():
            return []
        try:
            data = lexical.read_bytes()
        except OSError:
            return []
        if len(data) > MAX_WRITE_BYTES:
            LOGGER.warning("memory store is too large to read (%d bytes); ignoring it", len(data))
            return []

        records: list[dict[str, Any]] = []
        for line in data.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning("skipping malformed memory record")
                continue
            if isinstance(entry, dict) and entry.get("id"):
                records.append(entry)
        return records

    def _append(self, entry: dict[str, Any]) -> None:
        """Append one record as a JSON line (append-only, crash-safe)."""
        lexical, _ = self._target(self.records_path)
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with lexical.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _next_id(self, records: Sequence[dict[str, Any]], kind: str) -> str:
        prefix = KIND_PREFIX[kind]
        highest = 0
        for record in records:
            ident = str(record.get("id") or "")
            if ident.startswith(prefix) and ident[1:].isdigit():
                highest = max(highest, int(ident[1:]))
        return f"{prefix}{highest + 1:03d}"

    def _materialize(self, records: Sequence[dict[str, Any]]) -> str:
        """Render the active records as Markdown and write the view atomically."""
        superseded = {
            str(record.get("supersedes")) for record in records if record.get("supersedes")
        }
        sections: dict[str, list[str]] = {"finding": [], "decision": [], "open_question": []}
        for record in records:
            kind = str(record.get("kind") or "")
            ident = str(record.get("id") or "")
            if kind not in sections or ident in superseded:
                continue
            content = str(record.get("content") or "").strip().replace("\n", " ")
            evidence = record.get("evidence") or []
            suffix = f" _(evidence: {', '.join(str(item) for item in evidence)})_" if evidence else ""
            marker = f" _(supersedes {record['supersedes']})_" if record.get("supersedes") else ""
            sections[kind].append(f"- **{ident}** {content}{suffix}{marker}")

        lines = ["# Working memory", ""]
        for kind, title in (
            ("finding", "Findings"),
            ("decision", "Decisions"),
            ("open_question", "Open questions"),
        ):
            lines.append(f"## {title}")
            lines.extend(sections[kind] or ["- (none yet)"])
            lines.append("")
        text = "\n".join(lines)

        _, resolved = self._target(self.view_path)
        atomic_write_bytes(resolved, text.encode("utf-8"))
        return text


def _normalize_kind(value: str) -> str:
    kind = (value or "").strip().lower().replace(" ", "_").replace("-", "_")
    if kind not in KIND_PREFIX:
        raise ValueError(f"kind must be one of {sorted(KIND_PREFIX)} (got {value!r})")
    return kind


def _normalize_content(value: str) -> str:
    content = (value or "").strip()
    if not content:
        raise ValueError("content must not be empty")
    if len(content) > MAX_CONTENT_CHARS:
        # TODO(memory): keep the whole finding instead of dropping its middle.
        # Options: (1) split an oversized finding into several linked records;
        # (2) persist the full text under .task/evidence/ and keep a pointer plus
        # an excerpt here; (3) per-kind limits; (4) make the cap a Settings field.
        # For now keep head and tail so neither the premise nor the conclusion is lost.
        original = len(content)
        marker = " … "
        room = max(0, MAX_CONTENT_CHARS - len(marker))
        head = room // 2
        tail = room - head
        content = f"{content[:head]}{marker}{content[-tail:]}"
        LOGGER.warning(
            "memory content truncated from %d to %d chars", original, len(content)
        )
    return content


def _normalize_evidence(evidence: Iterable[str]) -> list[str]:
    return [str(item).strip() for item in evidence or () if str(item).strip()]


def _stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")

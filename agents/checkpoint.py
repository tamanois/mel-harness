"""Durable, atomic conversation checkpoints for a pausable, resumable run.

A checkpoint snapshots the conversation the tool loop built, the accounting that
says how far it got, and the recovered-knowledge summary the last compaction
produced. It is written on pause and in the run ``finally``, and it is what a
cold resume reads back to rebuild the conversation — compaction-aware, so an
over-budget transcript is collapsed around the summary instead of replayed in
full. Writes never fail the run; reads tolerate missing or corrupt files.

Everything lives under ``runtime/checkpoints/`` — a sibling of the journal and
memory records, out of the file tools' reach.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from client.context import PromptUsage, compact_history, estimate_request
from core import fsutil

LOGGER = logging.getLogger(__name__)

#: The directory (relative to a task's ``runtime/``) that holds checkpoints.
CHECKPOINTS_DIR = "checkpoints"

#: The task-level context pointer: one small JSON file naming the checkpoint the
#: conversation continues from, so a cold resume does not have to guess.
TASK_CONTEXT_FILENAME = "context.json"

#: Bumped when the checkpoint shape changes; readers ignore unknown keys.
_SCHEMA_VERSION = 1


@dataclass(slots=True)
class Checkpoint:
    """One on-disk snapshot of a run's conversation and progress."""

    run_id: str = ""
    task_id: str = ""
    status: str = ""
    summary: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    # The provider's real prompt count anchor, as ``{"real": int, "anchor": int}``.
    prompt_usage: dict[str, Any] = field(default_factory=dict)
    iterations: int = 0
    tool_calls_made: int = 0
    cumulative_usage: dict[str, int] = field(default_factory=dict)
    plan_file: str = ""
    plan_state: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "status": self.status,
            "summary": self.summary,
            "history": [dict(message) for message in self.history],
            "prompt_usage": dict(self.prompt_usage),
            "iterations": self.iterations,
            "tool_calls_made": self.tool_calls_made,
            "cumulative_usage": dict(self.cumulative_usage),
            "plan_file": self.plan_file,
            "plan_state": self.plan_state,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Checkpoint:
        """Tolerate a partial or older checkpoint: missing fields take their default."""
        history = data.get("history")
        usage = data.get("prompt_usage")
        cumulative = data.get("cumulative_usage")
        return cls(
            run_id=str(data.get("run_id") or ""),
            task_id=str(data.get("task_id") or ""),
            status=str(data.get("status") or ""),
            summary=str(data.get("summary") or ""),
            history=[dict(message) for message in history]
            if isinstance(history, list)
            else [],
            prompt_usage=dict(usage) if isinstance(usage, Mapping) else {},
            iterations=int(data.get("iterations") or 0),
            tool_calls_made=int(data.get("tool_calls_made") or 0),
            cumulative_usage=dict(cumulative) if isinstance(cumulative, Mapping) else {},
            plan_file=str(data.get("plan_file") or ""),
            plan_state=str(data.get("plan_state") or ""),
        )


def checkpoints_dir(runtime: Path) -> Path:
    return runtime / CHECKPOINTS_DIR


def checkpoint_path(runtime: Path, run_id: str) -> Path:
    return checkpoints_dir(runtime) / f"{run_id}.json"


def task_context_path(runtime: Path) -> Path:
    """The task's context pointer file (its runtime root, beside the manifest)."""
    return runtime / TASK_CONTEXT_FILENAME


def read_task_context(runtime: Path) -> dict[str, Any] | None:
    """The context pointer, or ``None`` when absent/corrupt (a legacy task).

    The pointer is the single entry point a cold resume reads: it names the run whose
    checkpoint carries the conversation. Missing fields keep their defaults so an
    older or partial pointer never breaks a resume.
    """
    try:
        data = json.loads(task_context_path(runtime).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    return {
        "run_id": str(data.get("run_id") or ""),
        "status": str(data.get("status") or ""),
        "summary": str(data.get("summary") or ""),
        "updated_at": str(data.get("updated_at") or ""),
        "schema_version": int(data.get("schema_version") or _SCHEMA_VERSION),
    }


def write_task_context(
    runtime: Path, *, run_id: str, status: str, summary: str = ""
) -> Path | None:
    """Atomically persist the task pointer; a write failure is logged, never raised."""
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "summary": summary,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = task_context_path(runtime)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
        )
        fsutil.replace(temporary, path)
        return path
    except OSError as exc:  # noqa: BLE001 - a pointer write must never kill the run
        LOGGER.warning("task context pointer write failed (%s): %s", path, exc)
        return None


def save_checkpoint(runtime: Path, checkpoint: Checkpoint) -> Path | None:
    """Atomically persist ``checkpoint``; a write failure is logged, never raised."""
    path = checkpoint_path(runtime, checkpoint.run_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(checkpoint.to_dict(), ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        fsutil.replace(temporary, path)
        return path
    except OSError as exc:  # noqa: BLE001 - a checkpoint must never kill the run
        LOGGER.warning("checkpoint write failed (%s): %s", path, exc)
        return None


def load_checkpoint(runtime: Path, run_id: str) -> Checkpoint | None:
    """Load one checkpoint; a missing or corrupt file reads as ``None``."""
    path = checkpoint_path(runtime, run_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    return Checkpoint.from_dict(data)


@dataclass(slots=True)
class ResumeResult:
    """The conversation a cold resume rebuilt from a checkpoint."""

    messages: list[dict[str, Any]]
    prompt_usage: PromptUsage | None
    compacted: bool


def rebuild_resume(
    checkpoint: Checkpoint,
    *,
    limit: int = 0,
    ratio: float = 0.75,
    keep_last: int = 6,
    notes: Sequence[str] = (),
) -> ResumeResult:
    """Rebuild a checkpointed conversation, compacting only when over budget.

    Under ``ratio`` of the budget the history is replayed whole and the
    :class:`PromptUsage` anchor is re-seeded from the checkpoint, so the next
    compaction decision uses the provider's real count again. Over budget — or
    with no limit — the conversation is collapsed around the checkpoint summary
    (a ``limit <= 0`` always replays: compaction needs a budget to measure).
    """
    messages = [dict(message) for message in checkpoint.history]
    if not messages:
        return ResumeResult([], None, False)

    estimate = estimate_request(messages).total
    if limit <= 0 or estimate < int(limit * ratio):
        usage = PromptUsage()
        real = int(checkpoint.prompt_usage.get("real") or 0)
        anchor = int(checkpoint.prompt_usage.get("anchor") or 0)
        if real > 0 and 0 < anchor <= len(messages):
            usage.real = real
            usage.anchor = anchor
        return ResumeResult(messages, usage, False)

    compacted = compact_history(
        messages,
        keep_last=keep_last,
        summary=checkpoint.summary or None,
        notes=notes,
    )
    return ResumeResult(compacted, None, True)


class RunCheckpoint:
    """The live handle one run keeps: feeds its summary and saves snapshots."""

    def __init__(self, runtime: Path, *, run_id: str = "", task_id: str = "") -> None:
        self.runtime = runtime
        self.run_id = run_id
        self.task_id = task_id
        self.summary = ""
        self.plan_file = ""
        self.plan_state = ""

    def observer(self) -> Callable[[str], None]:
        """A compaction observer that remembers the recovered-knowledge text."""

        def record(text: str) -> None:
            self.summary = (text or "").strip() or self.summary

        return record

    def save(self, session: Any, status: str) -> Checkpoint:
        """Snapshot the session's conversation and accounting at ``status``.

        The accounting comes from the session's own turn totals, so a normally
        completed run persists its real iterations, tool calls and tokens (the
        paused-loop carry is only a fallback for a session without totals).
        """
        history = list(getattr(session, "history", []) or [])
        totals = getattr(session, "totals", None)
        pending = getattr(session, "pending_loop", None)
        usage = getattr(session, "prompt_usage", None)
        if totals is not None:
            iterations = int(getattr(totals, "iterations", 0) or 0)
            tool_calls_made = int(getattr(totals, "tool_calls_made", 0) or 0)
            cumulative_usage = dict(getattr(totals, "usage", {}) or {})
        else:
            iterations = int(getattr(pending, "iterations", 0) or 0)
            tool_calls_made = int(getattr(pending, "tool_calls_made", 0) or 0)
            cumulative_usage = dict(getattr(pending, "cumulative_usage", {}) or {})
        checkpoint = Checkpoint(
            run_id=self.run_id,
            task_id=self.task_id,
            status=status,
            summary=self.summary,
            history=[dict(message) for message in history],
            prompt_usage={
                "real": getattr(usage, "real", 0) or 0,
                "anchor": getattr(usage, "anchor", 0) or 0,
            }
            if usage is not None
            else {},
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            cumulative_usage=cumulative_usage,
            plan_file=self.plan_file,
            plan_state=self.plan_state,
        )
        save_checkpoint(self.runtime, checkpoint)
        return checkpoint

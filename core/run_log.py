"""Run-boundary banners that keep several runs inside one daily log file apart."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from core import fsutil
from core.metrics import format_duration

RUN_LOGGER = "agent.run"
LOGGER = logging.getLogger(__name__)
_SCHEMA_VERSION = 1
_BANNER_WIDTH = 100


@dataclass(slots=True)
class RunBanner:
    """Identity of one run, matched between its header and its footer."""

    run_id: str
    label: str
    started: float


@dataclass(slots=True)
class RunRecord:
    """The machine-readable record of one CLI invocation, written under the task runtime.

    ``phases`` receives one entry per banner (plan, goal, reconcile, review, fix), so the
    record describes the whole run rather than only its last turn. The record is written
    as ``running`` at start and replaced atomically at the end; a process that dies leaves
    a ``running`` record behind, which readers report as ``aborted``.
    """

    run_id: str
    path: Path
    started: float
    started_at: str
    task_id: str = ""
    label: str = ""
    prompt: str = ""
    status: str = "running"
    finished_at: str = ""
    elapsed_ms: float | None = None
    fields: dict[str, Any] = field(default_factory=dict)
    phases: list[dict[str, Any]] = field(default_factory=list)


#: The record the current process is filling in. One CLI process runs one invocation, so
#: a module-level handle lets every existing ``start_run``/``finish_run`` contribute a
#: phase without threading a parameter through the planner and reviewer helpers.
_ACTIVE: RunRecord | None = None


def new_run_id() -> str:
    """A short id shared by every banner and the record of one process invocation."""
    return uuid.uuid4().hex[:6]


def _banner(text: str, char: str = "=") -> str:
    padding = max(0, _BANNER_WIDTH - len(text) - 2)
    left = padding // 2
    return f"{char * left} {text} {char * (padding - left)}"


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_render(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}={_render(item)}" for key, item in value.items()) + "}"
    return str(value)


def _field_line(fields: Mapping[str, Any] | None) -> str | None:
    if not fields:
        return None
    return " ".join(f"{key}={_render(value)}" for key, value in fields.items())


def start_run(
    logger: logging.Logger,
    *,
    label: str,
    prompt: str | None = None,
    fields: Mapping[str, Any] | None = None,
    run_id: str | None = None,
) -> RunBanner:
    """Log a run header — including the initial prompt — and return its banner."""
    active = _ACTIVE
    banner = RunBanner(
        run_id=run_id or (active.run_id if active is not None else new_run_id()),
        label=label,
        started=time.perf_counter(),
    )
    stamp = datetime.now().isoformat(timespec="seconds")
    logger.info(_banner(f"RUN {stamp} run_id={banner.run_id} label={label}"))
    if prompt:
        logger.info("prompt: %s", prompt.strip())
    line = _field_line(fields)
    if line:
        logger.info(line)
    return banner


def finish_run(
    logger: logging.Logger,
    banner: RunBanner,
    *,
    status: str,
    fields: Mapping[str, Any] | None = None,
) -> None:
    """Log the footer matching ``banner`` with the elapsed wall-clock time."""
    elapsed = time.perf_counter() - banner.started
    logger.info(
        _banner(f"RUN {banner.run_id} END status={status} elapsed={format_duration(elapsed)}", "-")
    )
    line = _field_line(fields)
    if line:
        logger.info(line)
    record = _ACTIVE
    if record is not None and record.run_id == banner.run_id:
        record.phases.append(
            {
                "name": banner.label,
                "status": status,
                "elapsed_ms": round(elapsed * 1000, 1),
                "fields": dict(fields or {}),
            }
        )
        _persist(record)


def elapsed_ms(banner: RunBanner) -> float:
    """Wall-clock milliseconds since the banner was created."""
    return (time.perf_counter() - banner.started) * 1000


def start_record(
    directory: str | Path,
    *,
    run_id: str | None = None,
    task_id: str = "",
    label: str = "",
    prompt: str | None = None,
    fields: Mapping[str, Any] | None = None,
) -> RunRecord:
    """Begin the invocation record, writing a ``running`` snapshot before the first turn."""
    global _ACTIVE
    identifier = run_id or new_run_id()
    record = RunRecord(
        run_id=identifier,
        path=Path(directory) / f"{identifier}.json",
        started=time.perf_counter(),
        started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        task_id=task_id,
        label=label,
        prompt=(prompt or "").strip(),
        fields=dict(fields or {}),
    )
    _ACTIVE = record
    _persist(record)
    return record


def finish_record(
    record: RunRecord | None = None,
    *,
    status: str,
    fields: Mapping[str, Any] | None = None,
) -> Path | None:
    """Close the invocation record with its overall status and the values it accumulated."""
    global _ACTIVE
    target = record or _ACTIVE
    if target is None:
        return None
    target.status = status
    target.finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
    target.elapsed_ms = round((time.perf_counter() - target.started) * 1000, 1)
    if fields:
        target.fields.update(dict(fields))
    _persist(target)
    if _ACTIVE is target:
        _ACTIVE = None
    return target.path


def read_record(path: str | Path) -> dict[str, Any] | None:
    """Load one record, or ``None`` when it is missing or unparseable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def latest_record(directory: str | Path) -> dict[str, Any] | None:
    """The most recently written record in ``directory``, with a dead ``running`` mapped to aborted."""
    root = Path(directory)
    try:
        candidates = sorted(
            (entry for entry in root.glob("*.json") if entry.is_file()),
            key=lambda entry: (entry.stat().st_mtime, entry.name),
        )
    except OSError:
        return None
    if not candidates:
        return None
    data = read_record(candidates[-1])
    if data is None:
        return None
    if data.get("status") == "running":
        # The writing process is gone (a live one would have finished or still hold it),
        # so report the run honestly instead of leaving it pending forever.
        data = {**data, "status": "aborted"}
    return data


def _payload(record: RunRecord) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "run_id": record.run_id,
        "task_id": record.task_id,
        "label": record.label,
        "prompt": record.prompt,
        "status": record.status,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "elapsed_ms": record.elapsed_ms,
        "fields": dict(record.fields),
        "phases": [dict(phase) for phase in record.phases],
    }


def _persist(record: RunRecord) -> None:
    """Write the record atomically; a failure is logged and never breaks the run."""
    try:
        record.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = record.path.with_name(f".{record.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(_payload(record), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        fsutil.replace(temporary, record.path)
    except OSError as exc:  # noqa: BLE001 - bookkeeping must not kill the run
        LOGGER.warning("run record write failed (%s): %s", record.path, exc)

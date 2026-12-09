"""Task identity: a shared workspace plus per-task harness storage.

The workspace belongs to the user and is shared by every run; a task is the unit
of work a goal represents. Each task owns *storage* (plans and evidence the agent
may reach through the reserved ``.task/`` namespace) and *runtime* (journal,
memory and checkpoints the file tools never see). A new run starts a new task
unless the caller resumes one.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import Settings
from core.text import slug
from tools.files.operations import atomic_write_bytes
from tools.files.paths import is_link, path_is_within, validate_component

LOGGER = logging.getLogger(__name__)

#: Top-level directory under ``llm_agent_dir`` holding one entry per task.
TASKS_DIR = "tasks"
#: Subdirectory of a task exposed to the agent as ``.task/``.
STORAGE_DIR = "storage"
#: Subdirectory of a task holding harness state, outside the agent's reach.
RUNTIME_DIR = "runtime"
#: Identity manifest written once per task under its runtime directory.
TASK_MANIFEST_FILENAME = "task.json"
#: Per-invocation run records, named ``<run_id>.json``.
RUNS_DIR = "runs"
#: Bumped when the manifest shape changes; readers ignore unknown keys.
MANIFEST_SCHEMA_VERSION = 1
_TASK_TIMESTAMP_FORMAT = "%Y-%m-%d-%H%M%S"
#: ``len("YYYY-MM-DD-HHMMSS")`` and that plus the separator before the slug.
_TASK_STAMP_LENGTH = 17
_TASK_PREFIX_LENGTH = _TASK_STAMP_LENGTH + 1


@dataclass(frozen=True, slots=True)
class TaskLayout:
    """Resolved on-disk locations for one task and its shared workspace."""

    task_id: str
    container: Path
    workspace: Path
    storage: Path
    runtime: Path


@dataclass(frozen=True, slots=True)
class TaskManifest:
    """The stable identity of one task, persisted so a run is not just a folder name.

    ``goal`` and ``created_at`` never change once recorded; a later run that supplies a
    different goal appends it to ``goal_amendments`` instead of overwriting the original.
    The plan paths and ``latest_run`` are the only fields a later run rebinds.
    """

    task_id: str
    slug: str
    created_at: str
    updated_at: str
    goal: str = ""
    goal_source: str = ""
    workspace: str = ""
    goal_file: str = ""
    goal_amendments: tuple[str, ...] = ()
    plan_file: str = ""
    plan_state: str = ""
    latest_run: str = ""
    backfilled: bool = False
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready payload; unknown readers can ignore ``schema_version``."""
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "slug": self.slug,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "goal": self.goal,
            "goal_source": self.goal_source,
            "workspace": self.workspace,
            "goal_file": self.goal_file,
            "goal_amendments": list(self.goal_amendments),
            "plan_file": self.plan_file,
            "plan_state": self.plan_state,
            "latest_run": self.latest_run,
            "backfilled": self.backfilled,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskManifest:
        """Tolerate a partial or older manifest: missing fields take their default."""
        amendments = data.get("goal_amendments") or ()
        if isinstance(amendments, str):
            amendments = (amendments,)
        return cls(
            task_id=str(data.get("task_id") or ""),
            slug=str(data.get("slug") or ""),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            goal=str(data.get("goal") or ""),
            goal_source=str(data.get("goal_source") or ""),
            workspace=str(data.get("workspace") or ""),
            goal_file=str(data.get("goal_file") or ""),
            plan_file=str(data.get("plan_file") or ""),
            plan_state=str(data.get("plan_state") or ""),
            latest_run=str(data.get("latest_run") or ""),
            backfilled=bool(data.get("backfilled", False)),
            goal_amendments=tuple(str(item) for item in amendments),
            schema_version=int(data.get("schema_version") or MANIFEST_SCHEMA_VERSION),
        )


def task_id_for(goal: str, *, now: datetime | None = None) -> str:
    """``<YYYY-MM-DD-HHMMSS>-<slug>`` — timestamp first, so the name sorts chronologically."""
    stamp = (now or datetime.now()).strftime(_TASK_TIMESTAMP_FORMAT)
    return f"{stamp}-{slug(goal) or 'task'}"


def resolve_workspace(settings: Settings) -> Path:
    """The shared workspace root.

    An explicit ``llm_agent_workspace`` is honoured (absolute as given, else relative
    to ``llm_agent_dir``). When it is unset, the default depends on the access mode:
    ``llm_agent_dir/shared-workspace`` in limited mode and ``~/mel-workspace`` in full
    mode, so a full-access run starts outside the sandbox container.
    """
    if settings.llm_agent_workspace is None:
        if settings.llm_agent_access_mode == "full":
            return Path("~/mel-workspace").expanduser().resolve()
        return (settings.llm_agent_dir / "shared-workspace").resolve()

    raw = Path(str(settings.llm_agent_workspace)).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    return (settings.llm_agent_dir / raw).resolve()


def resolve_task(
    settings: Settings,
    goal: str,
    *,
    resume: bool = False,
    task_id: str = "",
    now: datetime | None = None,
    goal_source: str = "",
) -> TaskLayout:
    """Return the layout for this run, creating the task and shared workspace.

    ``resume`` continues an existing task; ``task_id`` narrows that to a specific
    one and is ignored unless ``resume`` is also set. Otherwise a fresh task is
    created. Resuming a missing task is an error so a typo never silently starts
    an empty workspace.
    """
    container = settings.llm_agent_dir
    tasks_root = container / TASKS_DIR
    workspace = resolve_workspace(settings)

    # ``task_id`` only selects a task together with ``resume``; on its own it is ignored.
    chosen = task_id if resume else ""
    if chosen:
        validate_component(chosen, "task_id")
        task_dir = tasks_root / chosen
        if not path_is_within(task_dir, tasks_root):
            raise ValueError("task path escapes the tasks root")
        if not task_dir.is_dir():
            raise ValueError(f"no task with id {chosen!r} under {tasks_root}")
    elif resume:
        chosen = _latest_task_id(tasks_root)
        if chosen is None:
            raise ValueError(
                f"no previous task under {tasks_root}; run once without --resume first"
            )
        task_dir = tasks_root / chosen
    else:
        base = task_id_for(goal, now=now)
        chosen = base
        suffix = 2
        # Two runs in the same second with the same goal must not share a task: append
        # a counter rather than silently writing into an existing task's identity.
        while (tasks_root / chosen).exists():
            chosen = f"{base}-{suffix}"
            suffix += 1
        task_dir = tasks_root / chosen

    storage = task_dir / STORAGE_DIR
    runtime = task_dir / RUNTIME_DIR
    for target in (task_dir, storage, runtime):
        if not path_is_within(target, tasks_root):
            raise ValueError("task path escapes the tasks root")
    storage.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    layout = TaskLayout(
        task_id=chosen,
        container=container,
        workspace=workspace,
        storage=storage,
        runtime=runtime,
    )
    _record_identity(layout, goal, goal_source, resume=resume)
    return layout


def _record_identity(
    layout: TaskLayout, goal: str, goal_source: str, *, resume: bool
) -> None:
    """Write the task manifest, creating it on a fresh task or backfilling a legacy one.

    The goal is immutable: a resumed run with no goal keeps the recorded one, and a
    different goal is appended to ``goal_amendments`` rather than replacing it.
    """
    manifest = read_task_manifest(layout)
    if manifest is None:
        manifest = _seed_manifest(
            layout, goal, goal_source, backfilled=resume
        )
    else:
        manifest = _merge_manifest(layout, manifest, goal, goal_source)
    write_task_manifest(layout, manifest)


def _seed_manifest(
    layout: TaskLayout, goal: str, goal_source: str, *, backfilled: bool
) -> TaskManifest:
    stamp = _now_iso()
    return TaskManifest(
        task_id=layout.task_id,
        slug=_slug_from_task_id(layout.task_id),
        created_at=_stamp_from_task_id(layout.task_id) if backfilled else stamp,
        updated_at=stamp,
        goal=goal,
        goal_source=goal_source or ("resume" if backfilled else "unknown"),
        workspace=str(layout.workspace),
        backfilled=backfilled,
    )


def _merge_manifest(
    layout: TaskLayout, manifest: TaskManifest, goal: str, goal_source: str
) -> TaskManifest:
    updates: dict[str, Any] = {
        "updated_at": _now_iso(),
        "workspace": str(layout.workspace),
    }
    if goal and goal != manifest.goal:
        if not manifest.goal:
            # A legacy task that never recorded its goal: the supplied goal is the best
            # recovery available, so adopt it instead of appending an amendment.
            updates["goal"] = goal
            updates["goal_source"] = goal_source or manifest.goal_source
        else:
            updates["goal_amendments"] = (*manifest.goal_amendments, goal)
    return dataclasses.replace(manifest, **updates)


def manifest_path(layout: TaskLayout) -> Path:
    """The identity manifest for ``layout`` (inside its runtime, out of tool reach)."""
    return layout.runtime / TASK_MANIFEST_FILENAME


def runs_dir(layout: TaskLayout) -> Path:
    """Directory holding this task's per-invocation run records."""
    return layout.runtime / RUNS_DIR


def read_task_manifest(layout: TaskLayout) -> TaskManifest | None:
    """Load the manifest, or ``None`` when the task predates it or it is corrupt."""
    return _read_manifest_file(manifest_path(layout))


def write_task_manifest(layout: TaskLayout, manifest: TaskManifest) -> Path | None:
    """Atomically persist ``manifest``; a write failure is logged, never raised."""
    return _write_json(manifest_path(layout), manifest.to_dict())


def update_task_manifest(layout: TaskLayout, **changes: Any) -> TaskManifest | None:
    """Re-read, apply ``changes``, bump ``updated_at`` and persist atomically."""
    manifest = read_task_manifest(layout) or _seed_manifest(
        layout, "", "", backfilled=True
    )
    updated = dataclasses.replace(manifest, updated_at=_now_iso(), **changes)
    write_task_manifest(layout, updated)
    return updated


def bind_plan_to_manifest(
    layout: TaskLayout, plan_file: str, plan_state: str
) -> TaskManifest | None:
    """Record the plan this task bound to, so a resume finds it without globbing."""
    return update_task_manifest(layout, plan_file=plan_file, plan_state=plan_state)


def _read_manifest_file(path: Path) -> TaskManifest | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    return TaskManifest.from_dict(data)


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path | None:
    """Write JSON through a same-directory temp file plus ``os.replace``."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    except OSError as exc:  # noqa: BLE001 - identity bookkeeping must not kill a run
        LOGGER.warning("task record write failed (%s): %s", path, exc)
        return None
    return path


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _stamp_from_task_id(task_id: str) -> str:
    """Recover the creation timestamp encoded in the directory name, if any."""
    try:
        parsed = datetime.strptime(task_id[:_TASK_STAMP_LENGTH], _TASK_TIMESTAMP_FORMAT)
    except ValueError:
        return ""
    return parsed.astimezone().isoformat(timespec="seconds")


def _slug_from_task_id(task_id: str) -> str:
    return task_id[_TASK_PREFIX_LENGTH:] if len(task_id) > _TASK_PREFIX_LENGTH else task_id


def _latest_task_id(tasks_root: Path) -> str | None:
    """Most recently updated task, by manifest ``updated_at`` (directory name as fallback).

    Sorting by the directory name alone picks the newest *created* task, so resuming a
    task that was worked on later would still pick a different one. The manifest fixes
    that; a legacy directory falls back to the timestamp it encodes.
    """
    if not tasks_root.is_dir():
        return None
    best: tuple[str, str] | None = None
    for entry in tasks_root.iterdir():
        if is_link(entry) or not entry.is_dir():
            continue
        try:
            validate_component(entry.name, "task_id")
        except ValueError:
            continue
        manifest = _read_manifest_file(entry / RUNTIME_DIR / TASK_MANIFEST_FILENAME)
        stamp = manifest.updated_at if manifest and manifest.updated_at else ""
        key = (stamp or _stamp_from_task_id(entry.name) or entry.name, entry.name)
        if best is None or key > best:
            best = key
    return best[1] if best else None


def bind_workspace(settings: Settings, layout: TaskLayout) -> Settings:
    """A settings copy whose ``llm_agent_dir`` is the shared workspace.

    File tools and plan helpers key off ``llm_agent_dir``, so rebinding it moves
    the agent's default file view onto the shared workspace while the client and
    guard settings stay identical. Task storage is reached through the ``.task/``
    routing layer, not through this binding.
    """
    return settings.model_copy(update={"llm_agent_dir": layout.workspace})


def runtime_relative(layout: TaskLayout, *parts: str) -> str:
    """Container-relative path under the task runtime (for stores built on the container sandbox)."""
    suffix = "/".join(part for part in parts if part)
    base = f"{TASKS_DIR}/{layout.task_id}/{RUNTIME_DIR}"
    return f"{base}/{suffix}" if suffix else base

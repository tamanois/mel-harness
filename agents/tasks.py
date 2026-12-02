"""Task identity: a shared workspace plus per-task harness storage.

The workspace belongs to the user and is shared by every run; a task is the unit
of work a goal represents. Each task owns *storage* (plans and evidence the agent
may reach through the reserved ``.task/`` namespace) and *runtime* (journal,
memory and checkpoints the file tools never see). A new run starts a new task
unless the caller resumes one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.config import Settings
from core.text import slug

#: Top-level directory under ``llm_agent_dir`` holding one entry per task.
TASKS_DIR = "tasks"
#: Subdirectory of a task exposed to the agent as ``.task/``.
STORAGE_DIR = "storage"
#: Subdirectory of a task holding harness state, outside the agent's reach.
RUNTIME_DIR = "runtime"
_TASK_TIMESTAMP_FORMAT = "%Y-%m-%d-%H%M%S"


@dataclass(frozen=True, slots=True)
class TaskLayout:
    """Resolved on-disk locations for one task and its shared workspace."""

    task_id: str
    container: Path
    workspace: Path
    storage: Path
    runtime: Path


def task_id_for(goal: str, *, now: datetime | None = None) -> str:
    """``<YYYY-MM-DD-HHMMSS>-<slug>`` — timestamp first, so the name sorts chronologically."""
    stamp = (now or datetime.now()).strftime(_TASK_TIMESTAMP_FORMAT)
    return f"{stamp}-{slug(goal) or 'task'}"


def resolve_workspace(settings: Settings) -> Path:
    """The shared workspace root: absolute as given, else relative to ``llm_agent_dir``."""
    raw = Path(str(settings.llm_agent_workspace).strip() or "shared_workspace").expanduser()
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
    chosen = task_id.strip() if resume else ""
    if chosen:
        task_dir = tasks_root / chosen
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
        chosen = task_id_for(goal, now=now)
        task_dir = tasks_root / chosen

    storage = task_dir / STORAGE_DIR
    runtime = task_dir / RUNTIME_DIR
    storage.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    return TaskLayout(
        task_id=chosen,
        container=container,
        workspace=workspace,
        storage=storage,
        runtime=runtime,
    )


def _latest_task_id(tasks_root: Path) -> str | None:
    """Newest task directory name, by the sortable timestamp in the id."""
    if not tasks_root.is_dir():
        return None
    names = [entry.name for entry in tasks_root.iterdir() if entry.is_dir()]
    return max(names) if names else None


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

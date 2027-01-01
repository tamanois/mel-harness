"""Route file-tool paths between the shared workspace and the active task storage.

Ordinary paths resolve inside the shared workspace; the reserved ``.task/``
prefix resolves inside the active task's storage (its ``plans``, ``evidence``
and ``uploads`` directories). An absolute path that resolves inside that task
storage root is accepted too (in limited mode as well), because shell commands
are given the real storage path through ``LLM_AGENT_TASK_STORAGE``. Both sides
keep their own :class:`PathSandbox`, so confinement checks -- no ordinary
absolute paths, no ``..``, no symlink escape -- apply as before, and listings
render task paths back with the logical ``.task/`` prefix.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.files.paths import FullSandbox, PathSandbox

#: Reserved logical prefix that addresses the active task's storage.
TASK_PREFIX = ".task"


class RoutedSandbox:
    """A ``PathSandbox``-compatible view over two roots.

    ``.task`` and ``.task/...`` resolve against ``task``; every other path
    resolves against ``workspace``. ``relative`` renders task paths back with the
    ``.task/`` prefix so the model never needs to know the task id.
    """

    def __init__(
        self, workspace: str | Path, task: str | Path, *, access_mode: str = "limited"
    ) -> None:
        self.workspace: PathSandbox = (
            FullSandbox(workspace) if access_mode == "full" else PathSandbox(workspace)
        )
        # Task storage stays confined even in full mode: .task/ is the harness's own
        # namespace, and absolute paths reach the rest of the system regardless.
        self.task = PathSandbox(task)

    @property
    def root(self) -> Path:
        """The default root (the shared workspace)."""
        return self.workspace.root

    # -------------------------------------------------------------- resolve

    def _route(self, raw_path: str) -> tuple[PathSandbox, str]:
        """Pick the sandbox and the path to hand it, validating shared input first."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        if "\x00" in raw_path:
            raise ValueError("path must not contain NUL bytes")
        if raw_path == TASK_PREFIX or raw_path.startswith(TASK_PREFIX + "/"):
            sub = raw_path[len(TASK_PREFIX):].lstrip("/")
            return self.task, (sub or ".")
        supplied = Path(raw_path).expanduser()
        if supplied.is_absolute():
            try:
                relative = supplied.resolve(strict=False).relative_to(self.task.root)
            except (OSError, RuntimeError, ValueError):
                pass
            else:
                return self.task, ("." if not relative.parts else relative.as_posix())
        return self.workspace, raw_path

    def resolve(self, raw_path: str) -> tuple[Path, Path]:
        """Return ``(lexical_path, resolved_target)`` after confinement checks."""
        sandbox, sub = self._route(raw_path)
        return sandbox.resolve(sub)

    def relative(self, path: Path) -> str:
        """Render ``path`` in the logical namespace (``.task/…`` or workspace-relative)."""
        try:
            relative = path.relative_to(self.task.root)
        except ValueError:
            pass
        else:
            return TASK_PREFIX if not relative.parts else f"{TASK_PREFIX}/{relative.as_posix()}"
        return self.workspace.relative(path)

    def require_not_root(self, path: Path, action: str) -> None:
        """Reject an operation that would act on either root itself."""
        if path in (self.workspace.root, self.task.root):
            raise ValueError(f"cannot {action} the agent workspace root")

    def require_same_namespace(self, first: Path, second: Path) -> None:
        """Reject moving an entry between the shared workspace and ``.task/`` storage."""
        if self._namespace(first) is not self._namespace(second):
            raise ValueError("cannot move between the shared workspace and .task/ storage")

    def _namespace(self, path: Path) -> PathSandbox:
        try:
            path.relative_to(self.task.root)
        except ValueError:
            return self.workspace
        return self.task

    def entry(self, path: Path) -> dict[str, Any]:
        """Describe one directory entry without following symlinks."""
        relative = self.relative(path)
        if path.is_symlink():
            entry_type = "symlink"
        elif path.is_dir():
            entry_type = "directory"
        elif path.is_file():
            entry_type = "file"
        else:
            entry_type = "other"

        entry: dict[str, Any] = {"path": relative, "type": entry_type}
        try:
            stat = path.lstat() if path.is_symlink() else path.stat()
        except OSError:
            return entry

        if entry_type in {"file", "symlink"}:
            entry["size"] = stat.st_size
        entry["modified"] = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        return entry

    @staticmethod
    def require_bool(value: Any, name: str) -> None:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")

    @staticmethod
    def require_int(value: Any, name: str, minimum: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

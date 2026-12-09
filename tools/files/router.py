"""Route file-tool paths between the shared workspace and the active task storage.

Ordinary paths resolve inside the shared workspace; the reserved ``.task/``
prefix resolves inside the active task's storage (its ``plans`` and ``evidence``
directories). Both sides keep their own :class:`PathSandbox`, so confinement
checks -- no absolute paths, no ``..``, no symlink escape -- apply exactly as
before, and the model only ever sees logical paths.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

from tools.files.paths import (
    FullSandbox, PathSandbox, confined_parts, is_link, path_is_within, same_path,
)

#: Reserved logical prefix that addresses the active task's storage.
TASK_PREFIX = ".task"


def task_path(raw_path: str) -> str:
    """Validate a configured task subpath before adding its logical namespace."""
    parts = confined_parts(raw_path)
    if parts and (parts[0].casefold() == TASK_PREFIX if os.name == "nt" else parts[0] == TASK_PREFIX):
        parts = parts[1:]
    return "/".join((TASK_PREFIX, *parts))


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
        supplied = Path(raw_path)
        parts = supplied.parts
        if not supplied.anchor and parts and (
            parts[0].casefold() == TASK_PREFIX if os.name == "nt" else parts[0] == TASK_PREFIX
        ):
            parts = confined_parts(raw_path)
            return self.task, ("/".join(parts[1:]) or ".")
        return self.workspace, raw_path

    def resolve(self, raw_path: str) -> tuple[Path, Path]:
        """Return ``(lexical_path, resolved_target)`` after confinement checks."""
        sandbox, sub = self._route(raw_path)
        return sandbox.resolve(sub)

    def relative(self, path: Path) -> str:
        """Render ``path`` in the logical namespace (``.task/…`` or workspace-relative)."""
        path = Path(os.path.abspath(path))
        try:
            relative = path.relative_to(self.task.root)
        except ValueError:
            pass
        else:
            return TASK_PREFIX if not relative.parts else f"{TASK_PREFIX}/{relative.as_posix()}"
        return self.workspace.relative(path)

    def require_not_root(self, path: Path, action: str) -> None:
        """Reject an operation that would act on either root itself."""
        if any(
            same_path(path, root) or (
                action in ("delete", "move") and not is_link(path) and path_is_within(root, path)
            )
            for root in (self.workspace.root, self.task.root)
        ):
            raise ValueError(f"cannot {action} the agent workspace root")

    def require_same_namespace(self, first: Path, second: Path) -> None:
        """Reject moving an entry between the shared workspace and ``.task/`` storage."""
        first_logical = Path(os.path.abspath(first)).is_relative_to(self.task.root)
        second_logical = Path(os.path.abspath(second)).is_relative_to(self.task.root)
        if first_logical != second_logical or self._namespace(first) is not self._namespace(second):
            raise ValueError("cannot move between the shared workspace and .task/ storage")

    def _namespace(self, path: Path) -> PathSandbox:
        return self.task if path_is_within(path, self.task.root) else self.workspace

    def entry(self, path: Path) -> dict[str, Any]:
        """Describe one directory entry without following symlinks."""
        relative = self.relative(path)
        if is_link(path):
            entry_type = "symlink"
        elif path.is_dir():
            entry_type = "directory"
        elif path.is_file():
            entry_type = "file"
        else:
            entry_type = "other"

        entry: dict[str, Any] = {"path": relative, "type": entry_type}
        try:
            stat = path.lstat()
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

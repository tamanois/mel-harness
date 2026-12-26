"""Path confinement and resource limits for the file tools.

Every path accepted by a file handler is resolved relative to one workspace
root. Absolute paths, ``..`` components and symlinks whose target escapes the
root are rejected. Symlinks that resolve inside the root are allowed; for
delete/move the link itself is the target, never the file it points at.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_READ_BYTES = 512 * 1024
MAX_WRITE_BYTES = 1024 * 1024
#: Byte-for-byte downloads (the web download endpoint) get a larger ceiling than
#: a model-facing ``read_file``, which would blow its own context window.
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_LIST_ENTRIES = 500
MAX_SEARCH_RESULTS = 200
MAX_SEARCH_ENTRIES = 2000
MAX_SEARCH_FILES = 500
MAX_SEARCH_BYTES = 8 * 1024 * 1024
MAX_SEARCH_SNIPPET = 200


class PathSandbox:
    """Resolve and validate every path against one workspace root."""

    def __init__(self, root: str | Path) -> None:
        raw_root = str(root).strip()
        if not raw_root:
            raise ValueError("agent file root must be a non-empty path")

        try:
            self.root = Path(raw_root).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"cannot resolve agent file root: {exc}") from exc

        try:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise ValueError(f"cannot create agent file root {self.root}: {exc}") from exc
        if not self.root.is_dir():
            raise ValueError(f"agent file root is not a directory: {self.root}")

    def resolve(self, raw_path: str) -> tuple[Path, Path]:
        """Return ``(lexical_path, resolved_target)`` after confinement checks."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        if "\x00" in raw_path:
            raise ValueError("path must not contain NUL bytes")

        supplied = Path(raw_path)
        if supplied.is_absolute():
            raise ValueError("path must be relative to the agent workspace")
        if any(part == ".." for part in supplied.parts):
            raise ValueError("path must not contain '..'")

        lexical = self.root.joinpath(*supplied.parts)
        try:
            resolved = lexical.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"cannot resolve path: {exc}") from exc

        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("path escapes the agent workspace") from exc
        return lexical, resolved

    def relative(self, path: Path) -> str:
        """Render ``path`` relative to the root, using ``.`` for the root itself."""
        relative = path.relative_to(self.root)
        return "." if not relative.parts else relative.as_posix()

    def require_not_root(self, path: Path, action: str) -> None:
        """Reject an operation that would act on the workspace root itself."""
        if path == self.root:
            raise ValueError(f"cannot {action} the agent workspace root")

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


class FullSandbox(PathSandbox):
    """Unrestricted counterpart of :class:`PathSandbox` for full-access mode.

    It keeps the same public API, so every file handler works unchanged, but the
    confinement checks are gone: absolute paths, ``..`` components and symlinks that
    leave the root are all accepted. Relative paths still resolve under ``root`` and
    ``relative`` renders a path back relative to it when possible (an absolute string
    otherwise). ``require_not_root`` still protects the workspace root itself.
    """

    def resolve(self, raw_path: str) -> tuple[Path, Path]:
        """Return ``(lexical_path, resolved_target)`` without confinement checks."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        if "\x00" in raw_path:
            raise ValueError("path must not contain NUL bytes")

        supplied = Path(raw_path).expanduser()
        lexical = supplied if supplied.is_absolute() else self.root.joinpath(*supplied.parts)
        try:
            resolved = lexical.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"cannot resolve path: {exc}") from exc
        return lexical, resolved

    def relative(self, path: Path) -> str:
        """Render ``path`` relative to the root, or absolute when it lies outside it."""
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            return str(path)
        return "." if not relative.parts else relative.as_posix()

"""Path confinement and resource limits for the file tools.

Every path accepted by a file handler is resolved relative to one workspace
root. Absolute paths, ``..`` components and symlinks whose target escapes the
root are rejected. Symlinks that resolve inside the root are allowed; for
delete/move the link itself is the target, never the file it points at.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from typing import Any

MAX_READ_BYTES = 512 * 1024
MAX_WRITE_BYTES = 1024 * 1024
MAX_LIST_ENTRIES = 500
MAX_SEARCH_RESULTS = 200
MAX_SEARCH_ENTRIES = 2000
MAX_SEARCH_FILES = 500
MAX_SEARCH_BYTES = 8 * 1024 * 1024
MAX_SEARCH_SNIPPET = 200


def validate_windows_parts(parts: tuple[str, ...]) -> None:
    for part in parts:
        if part in (".", ".."):
            continue
        if part.endswith((".", " ")) or any(ord(char) < 32 or char in '<>:"|?*' for char in part):
            raise ValueError("path contains an unsafe Windows filename")
        stem = part.split(".", 1)[0].rstrip(" ").upper()
        if stem in {"CON", "PRN", "AUX", "NUL", "CLOCK$", "CONIN$", "CONOUT$"} or re.fullmatch(
            r"(?:COM|LPT)[1-9\u00b9\u00b2\u00b3]", stem
        ):
            raise ValueError("path contains a reserved Windows device name")


def validate_component(value: str, name: str = "identifier") -> str:
    if not isinstance(value, str) or not value or value in (".", "..") or any(
        char in value for char in "/\\\x00"
    ):
        raise ValueError(f"{name} must be a single safe path component")
    validate_windows_parts((value,))
    return value


def confined_parts(raw_path: str) -> tuple[str, ...]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path must be a non-empty string")
    if "\x00" in raw_path:
        raise ValueError("path must not contain NUL bytes")
    supplied = PureWindowsPath(raw_path) if os.name == "nt" else Path(raw_path)
    if supplied.anchor:
        raise ValueError("path must be relative to the agent workspace")
    if ".." in supplied.parts:
        raise ValueError("path must not contain '..'")
    if os.name == "nt":
        validate_windows_parts(supplied.parts)
    return supplied.parts


def same_path(first: Path, second: Path) -> bool:
    """Compare resolved names and existing filesystem identities, including hardlinks."""
    if first.resolve() == second.resolve():
        return True
    try:
        return first.samefile(second)
    except OSError:
        return False


def path_is_within(path: Path, root: Path) -> bool:
    """Include the root and resolve ancestor aliases for existing and future paths."""
    resolved = path.resolve()
    resolved_root = root.resolve()
    return any(same_path(ancestor, resolved_root) for ancestor in (resolved, *resolved.parents))


def is_link(path: Path) -> bool:
    """Detect symlinks and name-surrogate reparse points on Python 3.10 too."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & 0x400
        and getattr(info, "st_reparse_tag", 0) & 0x20000000
    )


def unlink_link(path: Path) -> None:
    """Remove the link object, including dangling Windows directory links."""
    info = path.lstat()
    if os.name == "nt" and getattr(info, "st_file_attributes", 0) & 0x10:
        path.rmdir()
    else:
        path.unlink()


def cleanup_temp(path: Path) -> None:
    """Best-effort cleanup must not replace the original write failure."""
    try:
        if os.name == "nt":
            path.chmod(stat.S_IWRITE | stat.S_IREAD)
        path.unlink(missing_ok=True)
    except OSError:
        pass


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
        parts = confined_parts(raw_path)
        lexical = self.root.joinpath(*parts)
        try:
            resolved = lexical.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"cannot resolve path: {exc}") from exc

        if not path_is_within(resolved, self.root):
            raise ValueError("path escapes the agent workspace")
        return lexical, resolved

    def relative(self, path: Path) -> str:
        """Render ``path`` relative to the root, using ``.`` for the root itself."""
        relative = path.relative_to(self.root)
        return "." if not relative.parts else relative.as_posix()

    def require_not_root(self, path: Path, action: str) -> None:
        """Reject an operation that would act on the workspace root itself."""
        if same_path(path, self.root) or (
            action in ("delete", "move") and not is_link(path) and path_is_within(self.root, path)
        ):
            raise ValueError(f"cannot {action} the agent workspace root")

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
        if os.name == "nt":
            if raw_path.replace("/", "\\").startswith(("\\\\?\\", "\\\\.\\")):
                raise ValueError("device paths are not supported")
            if supplied.anchor and not supplied.is_absolute():
                raise ValueError("path must not use an ambiguous drive or root anchor")
            validate_windows_parts(tuple(part for part in supplied.parts if part != supplied.anchor))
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

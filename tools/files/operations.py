"""File and directory operations confined to a sandboxed workspace."""

from __future__ import annotations

import errno
import os
import re
import tempfile
from pathlib import Path
from stat import S_IMODE
from typing import TYPE_CHECKING, Any

from core import fsutil
from tools.files.paths import (
    MAX_DOWNLOAD_BYTES,
    MAX_LIST_ENTRIES,
    MAX_READ_BYTES,
    MAX_WRITE_BYTES,
    PathSandbox,
    is_link,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tools.files.router import RoutedSandbox


def atomic_write_bytes(target: Path, data: bytes, mode: int | None = None) -> None:
    """Replace ``target`` via a same-directory temp file, preserving ``mode`` when given.

    Used by append-only stores that must not leave a half-written file behind.
    """
    fd, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".atomic-", suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if mode is not None:
            os.chmod(temp_path, S_IMODE(mode))
        fsutil.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def list_files(sandbox: PathSandbox, path: str = ".", recursive: bool = False) -> dict[str, Any]:
    """List entries under ``path`` without escaping symlinked directories."""
    sandbox.require_bool(recursive, "recursive")
    lexical, _ = sandbox.resolve(path)
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"path not found: {sandbox.relative(lexical)}")
    if not lexical.is_dir():
        raise NotADirectoryError(f"not a directory: {sandbox.relative(lexical)}")

    entries: list[dict[str, Any]] = []
    truncated = False
    skipped_directories = 0

    def walk(directory: Path, *, top: bool = False) -> None:
        nonlocal truncated, skipped_directories
        if len(entries) >= MAX_LIST_ENTRIES:
            truncated = True
            return
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            if top:
                raise OSError(f"cannot list {sandbox.relative(directory)}: {exc}") from exc
            skipped_directories += 1
            return

        for child in children:
            if len(entries) >= MAX_LIST_ENTRIES:
                truncated = True
                return
            entries.append(sandbox.entry(child))
            if recursive and child.is_dir() and not is_link(child):
                walk(child)

    walk(lexical, top=True)
    return {
        "path": sandbox.relative(lexical),
        "entries": entries,
        "truncated": truncated,
        "skipped_directories": skipped_directories,
    }


def _resolve_regular_file(sandbox: PathSandbox, path: str, action: str):
    """Resolve ``path`` inside the sandbox and require an existing regular file.

    Shared by ``read_file`` and ``read_file_bytes`` so both fail the same way on
    missing, dangling, directory and non-regular entries.
    """
    lexical, _ = sandbox.resolve(path)
    sandbox.require_not_root(lexical, action)
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"file not found: {sandbox.relative(lexical)}")
    if lexical.is_symlink() and not lexical.exists():
        raise FileNotFoundError(f"dangling symlink: {sandbox.relative(lexical)}")
    if lexical.is_dir():
        raise IsADirectoryError(f"not a file: {sandbox.relative(lexical)}")
    if not lexical.is_file():
        raise ValueError(f"not a regular file: {sandbox.relative(lexical)}")
    return lexical


def read_file(sandbox: PathSandbox, path: str, start_line: int = 1, max_lines: int = 200) -> dict[str, Any]:
    """Read a bounded line window from a file of any type.

    Text is decoded as UTF-8. Bytes that are not valid UTF-8 (and content holding a
    NUL) are still returned, with replacement characters, and flagged with
    ``binary=True`` so the caller knows the read was lossy.
    """
    if (
        not isinstance(start_line, int)
        or isinstance(start_line, bool)
        or start_line < 1
        or not isinstance(max_lines, int)
        or isinstance(max_lines, bool)
        or max_lines < 1
    ):
        raise ValueError("start_line and max_lines must be positive integers")

    lexical = _resolve_regular_file(sandbox, path, "read")

    with lexical.open("rb") as handle:
        data = handle.read(MAX_READ_BYTES + 1)
    if len(data) > MAX_READ_BYTES:
        raise ValueError(
            f"file is too large to read ({lexical.stat().st_size} bytes; limit {MAX_READ_BYTES}): "
            f"{sandbox.relative(lexical)}"
        )
    try:
        text = data.decode("utf-8")
        binary = "\x00" in text
    except UnicodeDecodeError:
        # Any file is readable: undecodable bytes become U+FFFD and the result
        # says so, so the model sees the content instead of a dead end.
        text = data.decode("utf-8", errors="replace")
        binary = True

    size = len(data)
    lines = text.splitlines()
    total_lines = len(lines)
    if start_line > total_lines:
        selected: list[str] = []
        end_line = start_line - 1
    else:
        end_line = min(start_line - 1 + max_lines, total_lines)
        selected = lines[start_line - 1 : end_line]
    line_ending = "crlf" if "\r\n" in text else "cr" if "\r" in text else "lf"

    return {
        "path": sandbox.relative(lexical),
        "content": "\n".join(selected),
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "truncated": end_line < total_lines,
        "size_bytes": size,
        "binary": binary,
        "line_ending": line_ending,
        "ends_with_newline": text.endswith(("\n", "\r")),
    }


def read_file_bytes(
    sandbox: PathSandbox, path: str, *, max_bytes: int | None = None
) -> dict[str, Any]:
    """Read a regular file byte-for-byte, bounded by ``max_bytes``.

    No decoding: this backs the web download endpoint, which serves files
    (including binary ones) exactly as stored. Over-limit files raise ``ValueError``
    like the other size-cap refusals. The limit is read at call time from
    ``MAX_DOWNLOAD_BYTES`` when not given, so tests can patch it.
    """
    limit = MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    lexical = _resolve_regular_file(sandbox, path, "download")
    with lexical.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(
            f"file is too large to download ({lexical.stat().st_size} bytes; limit {limit}): "
            f"{sandbox.relative(lexical)}"
        )
    return {
        "path": sandbox.relative(lexical),
        "data": data,
        "size_bytes": len(data),
    }


def _overwrite_refusal(relative: str) -> str:
    """Explain the three ways forward instead of silently losing a file."""
    return (
        f"file already exists: {relative}. write_file does not replace an existing file "
        "unless overwrite=true. Read it first and use edit_file for a targeted change, "
        "pass overwrite=true if replacing the whole file is intended, or choose a "
        "different path. Delete it first only when you know it is obsolete."
    )


def write_file(
    sandbox: PathSandbox | RoutedSandbox,
    path: str,
    content: str,
    append: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create, append to, or replace a UTF-8 text file.

    An existing file is only replaced when ``overwrite`` is true, so a wrong path
    cannot destroy user content; the replacement is atomic and keeps the file mode.
    """
    sandbox.require_bool(append, "append")
    sandbox.require_bool(overwrite, "overwrite")
    lexical, resolved = sandbox.resolve(path)
    sandbox.require_not_root(lexical, "write")
    if not isinstance(content, str):
        raise ValueError("content must be a string")

    data = content.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        raise ValueError(f"content is too large to write ({len(data)} bytes; limit {MAX_WRITE_BYTES})")
    if lexical.is_symlink() and not lexical.exists():
        raise ValueError(f"dangling symlink: {sandbox.relative(lexical)}")
    exists = lexical.exists()
    if exists:
        if lexical.is_dir():
            raise IsADirectoryError(f"not a file: {sandbox.relative(lexical)}")
        if not lexical.is_file():
            raise ValueError(f"not a regular file: {sandbox.relative(lexical)}")

    relative = sandbox.relative(lexical)
    created = not exists and not lexical.is_symlink()
    lexical.parent.mkdir(parents=True, exist_ok=True)

    if append:
        with lexical.open("a", encoding="utf-8", newline="") as handle:
            handle.write(content)
    elif not exists:
        # Exclusive create: it fails instead of clobbering, with no check-then-write race.
        try:
            with lexical.open("x", encoding="utf-8", newline="") as handle:
                handle.write(content)
        except FileExistsError as exc:
            raise ValueError(_overwrite_refusal(relative)) from exc
    elif not overwrite:
        raise ValueError(_overwrite_refusal(relative))
    else:
        # Write through the resolved target so a symlink stays a symlink.
        atomic_write_bytes(resolved, data, mode=resolved.stat().st_mode)

    return {
        "path": relative,
        "bytes_written": len(data),
        "created": created,
        "append": bool(append),
        "overwritten": exists and not append,
    }


def _load_editable_text(sandbox: PathSandbox, path: str) -> tuple[Path, Path, str]:
    """Resolve and decode an editable UTF-8 text file, shared by both edit tools."""
    lexical, resolved = sandbox.resolve(path)
    sandbox.require_not_root(lexical, "edit")
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"file not found: {sandbox.relative(lexical)}")
    if lexical.is_symlink() and not lexical.exists():
        raise FileNotFoundError(f"dangling symlink: {sandbox.relative(lexical)}")
    if lexical.is_dir():
        raise IsADirectoryError(f"not a file: {sandbox.relative(lexical)}")
    if not resolved.is_file():
        raise ValueError(f"not a regular file: {sandbox.relative(lexical)}")

    with resolved.open("rb") as handle:
        data = handle.read(MAX_READ_BYTES + 1)
    if len(data) > MAX_READ_BYTES:
        raise ValueError(
            f"file is too large to edit ({resolved.stat().st_size} bytes; limit {MAX_READ_BYTES}): "
            f"{sandbox.relative(lexical)}"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("file is not valid UTF-8 text; binary files are not supported") from exc
    if "\x00" in text:
        raise ValueError("binary files are not supported")
    return lexical, resolved, text


def _write_edited_text(resolved: Path, text: str, new_text: str) -> tuple[bool, bytes]:
    """Encode and atomically replace an edited file, preserving its mode."""
    new_data = new_text.encode("utf-8")
    if len(new_data) > MAX_WRITE_BYTES:
        raise ValueError(
            f"edited file is too large ({len(new_data)} bytes; limit {MAX_WRITE_BYTES})"
        )

    changed = new_text != text
    if changed:
        mode = resolved.stat().st_mode
        fd, temp_name = tempfile.mkstemp(
            dir=str(resolved.parent),
            prefix=".edit-",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(new_data)
            os.chmod(temp_path, S_IMODE(mode))
            fsutil.replace(temp_path, resolved)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            temp_path.unlink(missing_ok=True)
            raise
    return changed, new_data


def _newline_style(text: str) -> str:
    match = re.search(r"\r\n|\r|\n", text)
    return match.group(0) if match else "\n"


def _normalize_newlines(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n")


def _line_of_offset(text: str, offset: int) -> int:
    return len(re.findall(r"\r\n|\r|\n", text[:offset])) + 1


def _anchor_pattern(old_string: str) -> re.Pattern[str]:
    """Match ``old_string`` in a file whose newlines may follow another style."""
    parts = old_string.split("\n")
    return re.compile(r"(?:\r\n|\r|\n)".join(re.escape(part) for part in parts))


def _preview_snippet(text: str, limit: int = 120) -> str:
    single = " ".join(text.split())
    return single if len(single) <= limit else single[:limit] + "…"


_GUTTER_LINE = re.compile(r"^\s*\d+\s*[|:]\s?")


def _closest_excerpt(text: str, normalized_old: str) -> str:
    """Show the closest matching region so the next call can copy exact text."""
    lines = _normalize_newlines(text).splitlines()
    wanted = [line.strip() for line in normalized_old.splitlines() if line.strip()]
    if not lines or not wanted:
        return ""
    found: int | None = None
    for probe in (wanted[0], wanted[-1]):
        found = next((index for index, line in enumerate(lines) if probe in line), None)
        if found is not None:
            break
    if found is None:
        return ""
    start = max(0, found - 1)
    end = min(len(lines), found + len(wanted) + 1, start + 24)
    width = max(4, len(str(end)))
    block = "\n".join(f"{index + 1:>{width}} | {lines[index]}" for index in range(start, end))
    return f"Closest region (lines {start + 1}-{end}):\n{block}"


def _not_found_message(relative: str, text: str, old_string: str, normalized_old: str) -> str:
    parts = [
        f"old_string was not found in {relative}. Read the file again with read_file and copy "
        "the exact text, including indentation and blank lines."
    ]
    if any(_GUTTER_LINE.match(line) for line in old_string.splitlines() if line.strip()):
        parts.append(
            "old_string looks like it includes read_file's 'N | ' line-number gutter; those "
            "numbers are display-only and are not part of the file — remove them."
        )
    excerpt = _closest_excerpt(text, normalized_old)
    if excerpt:
        parts.append(excerpt)
    return "\n".join(parts)


def _ambiguous_message(relative: str, text: str, matches: list[re.Match[str]]) -> str:
    line_numbers = [_line_of_offset(text, match.start()) for match in matches]
    shown = ", ".join(str(number) for number in line_numbers[:5])
    if len(line_numbers) > 5:
        shown += ", …"
    details = []
    for match, line_number in zip(matches[:5], line_numbers[:5]):
        first_line = _normalize_newlines(match.group(0)).splitlines()
        snippet = _preview_snippet(first_line[0] if first_line else "")
        details.append(f"  line {line_number}: {snippet}")
    return (
        f"old_string occurs {len(matches)} times in {relative} (lines {shown}). Add surrounding "
        "lines to make it unique, or pass replace_all=true to replace every occurrence.\n"
        + "\n".join(details)
    )


def edit_file(
    sandbox: PathSandbox,
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> dict[str, Any]:
    """Replace an exact text slice in an existing text file.

    The match is anchored in content, not in line numbers: ``old_string`` must
    occur exactly once unless ``replace_all`` is true. Newline styles are
    normalized for matching, so text copied from a numbered ``read_file`` window
    matches CRLF files too, and the file's own newline style is preserved.
    """
    sandbox.require_bool(replace_all, "replace_all")
    if not isinstance(old_string, str) or not isinstance(new_string, str):
        raise ValueError("old_string and new_string must be strings")
    if not old_string:
        raise ValueError(
            "old_string must not be empty; use write_file to create a file or fill an empty one"
        )
    if "\x00" in old_string or "\x00" in new_string:
        raise ValueError("old_string and new_string must not contain NUL bytes")

    lexical, resolved, text = _load_editable_text(sandbox, path)
    relative = sandbox.relative(lexical)
    style = _newline_style(text)
    normalized_old = _normalize_newlines(old_string)
    replacement = _normalize_newlines(new_string)
    if style != "\n":
        replacement = replacement.replace("\n", style)

    pattern = _anchor_pattern(normalized_old)
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(_not_found_message(relative, text, old_string, normalized_old))
    if len(matches) > 1 and not replace_all:
        raise ValueError(_ambiguous_message(relative, text, matches))

    spans = [
        (match.start(), match.end())
        for match in (matches if replace_all else matches[:1])
    ]
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(text[cursor:start])
        pieces.append(replacement)
        cursor = end
    pieces.append(text[cursor:])
    new_text = "".join(pieces)
    if text.endswith(("\n", "\r")) and new_text and not new_text.endswith(("\n", "\r")):
        new_text += style

    changed, new_data = _write_edited_text(resolved, text, new_text)
    lines = new_text.splitlines()
    total_lines = len(lines)
    start_line = min(_line_of_offset(new_text, spans[0][0]), max(total_lines, 1))
    inserted_lines = len(replacement.splitlines())
    if inserted_lines:
        end_line = min(total_lines, start_line + inserted_lines - 1)
    else:
        end_line = start_line
    preview_start = max(1, start_line - 2)
    preview_end = min(total_lines, max(end_line, start_line) + 2)
    preview_lines = lines[preview_start - 1 : preview_end] if total_lines else []

    return {
        "path": relative,
        "changed": changed,
        "replacements": len(spans),
        "replace_all": bool(replace_all),
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "bytes_written": len(new_data),
        "preview_start": preview_start,
        "preview_lines": preview_lines,
    }


def create_directory(sandbox: PathSandbox, path: str) -> dict[str, Any]:
    """Create a directory and any missing parents."""
    lexical, _ = sandbox.resolve(path)
    if lexical.is_dir():
        return {"path": sandbox.relative(lexical), "created": False}
    if lexical.exists() or lexical.is_symlink():
        raise FileExistsError(f"path already exists and is not a directory: {sandbox.relative(lexical)}")

    lexical.mkdir(parents=True, exist_ok=True)
    return {"path": sandbox.relative(lexical), "created": True}


def delete_path(sandbox: PathSandbox, path: str, recursive: bool = False) -> dict[str, Any]:
    """Delete a file, symlink or directory inside the workspace."""
    sandbox.require_bool(recursive, "recursive")
    lexical, _ = sandbox.resolve(path)
    sandbox.require_not_root(lexical, "delete")
    relative = sandbox.relative(lexical)

    if lexical.is_symlink():
        lexical.unlink()
        return {"path": relative, "deleted": True, "type": "symlink"}
    if is_link(lexical):
        # A Windows junction: removing the directory entry leaves its target alone.
        lexical.rmdir()
        return {"path": relative, "deleted": True, "type": "symlink"}
    if lexical.is_dir():
        if recursive:
            fsutil.rmtree(lexical)
        else:
            try:
                lexical.rmdir()
            except OSError as exc:
                raise ValueError(
                    f"directory is not empty; set recursive=true to delete it: {relative}"
                ) from exc
        return {"path": relative, "deleted": True, "type": "directory"}
    if lexical.exists():
        lexical.unlink()
        return {"path": relative, "deleted": True, "type": "file"}

    raise FileNotFoundError(f"path not found: {relative}")


def move_path(sandbox: PathSandbox, source: str, destination: str) -> dict[str, Any]:
    """Move or rename an entry, preserving symlinks without following them."""
    lexical_source, resolved_source = sandbox.resolve(source)
    lexical_destination, resolved_destination = sandbox.resolve(destination)
    sandbox.require_not_root(lexical_source, "move")
    sandbox.require_not_root(lexical_destination, "move")
    require_same_namespace = getattr(sandbox, "require_same_namespace", None)
    if require_same_namespace is not None:
        # A routed sandbox has two roots: never move an entry across the
        # shared-workspace / .task boundary.
        require_same_namespace(lexical_source, lexical_destination)

    source_label = sandbox.relative(lexical_source)
    destination_label = sandbox.relative(lexical_destination)

    if not lexical_source.exists() and not lexical_source.is_symlink():
        raise FileNotFoundError(f"source not found: {source_label}")
    if lexical_destination.exists() or lexical_destination.is_symlink():
        raise FileExistsError(f"destination already exists: {destination_label}")

    if lexical_source.is_dir() and not lexical_source.is_symlink():
        try:
            resolved_destination.relative_to(resolved_source)
        except ValueError:
            pass
        else:
            raise ValueError("cannot move a directory into itself")

    lexical_destination.parent.mkdir(parents=True, exist_ok=True)
    if lexical_source.is_symlink():
        # Recreate the link with an absolute in-root target so moving it does
        # not change what a relative link resolves to.
        os.symlink(str(resolved_source), lexical_destination)
        lexical_source.unlink()
    else:
        try:
            os.rename(lexical_source, lexical_destination)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                raise ValueError("cannot move across filesystems; keep source and destination on the same device") from exc
            raise

    return {"source": source_label, "destination": destination_label}

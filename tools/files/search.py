"""Name and content search over a sandboxed workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.files.paths import (
    MAX_READ_BYTES,
    MAX_SEARCH_BYTES,
    MAX_SEARCH_ENTRIES,
    MAX_SEARCH_FILES,
    MAX_SEARCH_RESULTS,
    MAX_SEARCH_SNIPPET,
    PathSandbox,
)


def search_names(
    sandbox: PathSandbox,
    query: str,
    path: str = ".",
    max_results: int = 50,
) -> dict[str, Any]:
    """Search file and directory names with a case-insensitive substring."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    sandbox.require_int(max_results, "max_results", 1)
    result_limit = min(max_results, MAX_SEARCH_RESULTS)

    lexical, _ = sandbox.resolve(path)
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"path not found: {sandbox.relative(lexical)}")
    if not lexical.is_dir():
        raise NotADirectoryError(f"not a directory: {sandbox.relative(lexical)}")

    needle = query.casefold()
    results: list[dict[str, Any]] = []
    entries_scanned = 0
    truncated = False

    def walk(directory: Path) -> None:
        nonlocal entries_scanned, truncated
        if truncated or len(results) >= result_limit or entries_scanned >= MAX_SEARCH_ENTRIES:
            truncated = True
            return
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            raise OSError(f"cannot search {sandbox.relative(directory)}: {exc}") from exc

        for child in children:
            if truncated or entries_scanned >= MAX_SEARCH_ENTRIES or len(results) >= result_limit:
                truncated = True
                return
            entries_scanned += 1
            if needle in child.name.casefold():
                results.append(sandbox.entry(child))
                if len(results) >= result_limit:
                    truncated = True
                    return
            if child.is_dir() and not child.is_symlink():
                walk(child)

    walk(lexical)
    return {
        "query": query,
        "path": sandbox.relative(lexical),
        "results": results,
        "truncated": truncated,
        "entries_scanned": entries_scanned,
    }


def search_content(
    sandbox: PathSandbox,
    query: str,
    path: str = ".",
    max_results: int = 20,
) -> dict[str, Any]:
    """Search inside UTF-8 text files with a case-insensitive substring."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    sandbox.require_int(max_results, "max_results", 1)
    result_limit = min(max_results, MAX_SEARCH_RESULTS)

    lexical, resolved = sandbox.resolve(path)
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"path not found: {sandbox.relative(lexical)}")
    if lexical.is_symlink() and not lexical.exists():
        raise FileNotFoundError(f"dangling symlink: {sandbox.relative(lexical)}")

    needle = query.casefold()
    results: list[dict[str, Any]] = []
    files_scanned = 0
    files_skipped = 0
    bytes_scanned = 0
    truncated = False

    def scan_file(display_path: Path, target: Path) -> bool:
        nonlocal files_scanned, files_skipped, bytes_scanned, truncated
        if (
            truncated
            or len(results) >= result_limit
            or files_scanned >= MAX_SEARCH_FILES
            or bytes_scanned >= MAX_SEARCH_BYTES
        ):
            truncated = True
            return False
        try:
            size = target.stat().st_size
        except OSError:
            files_skipped += 1
            return True
        if size > MAX_READ_BYTES:
            files_skipped += 1
            return True
        if bytes_scanned + size > MAX_SEARCH_BYTES:
            truncated = True
            return False
        try:
            with target.open("rb") as handle:
                data = handle.read(MAX_READ_BYTES + 1)
        except OSError:
            files_skipped += 1
            return True
        if len(data) > MAX_READ_BYTES:
            files_skipped += 1
            return True
        bytes_scanned += len(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            files_skipped += 1
            return True
        if "\x00" in text:
            files_skipped += 1
            return True

        files_scanned += 1
        for line_number, line in enumerate(text.splitlines(), 1):
            if needle not in line.casefold():
                continue
            snippet = line.strip()
            if len(snippet) > MAX_SEARCH_SNIPPET:
                snippet = snippet[:MAX_SEARCH_SNIPPET].rstrip() + "..."
            results.append(
                {
                    "path": sandbox.relative(display_path),
                    "line": line_number,
                    "snippet": snippet,
                }
            )
            if len(results) >= result_limit:
                truncated = True
                return False
        return True

    def walk(directory: Path) -> None:
        nonlocal files_skipped, truncated
        if truncated:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            raise OSError(f"cannot search {sandbox.relative(directory)}: {exc}") from exc

        for child in children:
            if truncated:
                return
            if child.is_symlink():
                files_skipped += 1
                continue
            if child.is_dir():
                walk(child)
            elif child.is_file():
                if not scan_file(child, child):
                    return
            else:
                files_skipped += 1

    if lexical.is_file():
        scan_file(lexical, resolved)
    elif lexical.is_dir():
        walk(lexical)
    else:
        raise ValueError(f"not a file or directory: {sandbox.relative(lexical)}")

    return {
        "query": query,
        "path": sandbox.relative(lexical),
        "results": results,
        "truncated": truncated,
        "files_scanned": files_scanned,
        "files_skipped": files_skipped,
    }

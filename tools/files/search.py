"""Name and content search over a sandboxed workspace."""

from __future__ import annotations

import fnmatch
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
    is_link,
)


def search_names(
    sandbox: PathSandbox,
    query: str,
    path: str = ".",
    max_results: int = 50,
    match: str = "substring",
) -> dict[str, Any]:
    """Search file and directory names, by substring or by shell-style glob.

    ``glob`` matching is case-insensitive and applies to the entry name, so
    ``*.md`` finds ``Notes.md`` at any depth. A glob aims the search at a known
    file type, which is both cheaper and easier to state than a substring.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    mode = match.strip().lower() if isinstance(match, str) else ""
    if mode not in {"substring", "glob"}:
        raise ValueError("match must be 'substring' or 'glob'")
    sandbox.require_int(max_results, "max_results", 1)
    result_limit = min(max_results, MAX_SEARCH_RESULTS)

    lexical, _ = sandbox.resolve(path)
    if not lexical.exists() and not lexical.is_symlink():
        raise FileNotFoundError(f"path not found: {sandbox.relative(lexical)}")
    if not lexical.is_dir():
        raise NotADirectoryError(f"not a directory: {sandbox.relative(lexical)}")

    needle = query.casefold()
    use_glob = mode == "glob"
    results: list[dict[str, Any]] = []
    entries_scanned = 0
    truncated = False
    skipped_directories = 0

    def walk(directory: Path, *, top: bool = False) -> None:
        nonlocal entries_scanned, truncated, skipped_directories
        if truncated or len(results) >= result_limit or entries_scanned >= MAX_SEARCH_ENTRIES:
            truncated = True
            return
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            if top:
                raise OSError(f"cannot search {sandbox.relative(directory)}: {exc}") from exc
            skipped_directories += 1
            return

        for child in children:
            if truncated or entries_scanned >= MAX_SEARCH_ENTRIES or len(results) >= result_limit:
                truncated = True
                return
            entries_scanned += 1
            folded = child.name.casefold()
            matched = fnmatch.fnmatchcase(folded, needle) if use_glob else needle in folded
            if matched:
                results.append(sandbox.entry(child))
                if len(results) >= result_limit:
                    truncated = True
                    return
            if child.is_dir() and not is_link(child):
                walk(child)

    walk(lexical, top=True)
    return {
        "query": query,
        "path": sandbox.relative(lexical),
        "match": mode,
        "results": results,
        "truncated": truncated,
        "entries_scanned": entries_scanned,
        "skipped_directories": skipped_directories,
    }


def search_content(
    sandbox: PathSandbox,
    query: str,
    path: str = ".",
    max_results: int = 20,
    include: str = "",
) -> dict[str, Any]:
    """Search inside text files with a case-insensitive substring.

    ``include`` is an optional shell-style glob matched against each file's path
    relative to the searched root, so ``*.md`` or ``docs/*.md`` limits the scan
    before a file is read. Matching is case-insensitive and ``*`` also matches
    ``/``, so ``*.md`` covers every depth.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(include, str):
        raise ValueError("include must be a string")
    pattern = include.strip().casefold()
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
    files_filtered = 0
    bytes_scanned = 0
    truncated = False
    skipped_directories = 0

    def included(relative: str) -> bool:
        return not pattern or fnmatch.fnmatchcase(relative.casefold(), pattern)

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

    def walk(directory: Path, *, top: bool = False) -> None:
        nonlocal files_filtered, files_skipped, truncated, skipped_directories
        if truncated:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except OSError as exc:
            if top:
                raise OSError(f"cannot search {sandbox.relative(directory)}: {exc}") from exc
            skipped_directories += 1
            return

        for child in children:
            if truncated:
                return
            if is_link(child):
                files_skipped += 1
                continue
            if child.is_dir():
                walk(child)
            elif child.is_file():
                if not included(child.relative_to(lexical).as_posix()):
                    files_filtered += 1
                    continue
                if not scan_file(child, child):
                    return
            else:
                files_skipped += 1

    if lexical.is_file():
        if included(lexical.name):
            scan_file(lexical, resolved)
        else:
            files_filtered += 1
    elif lexical.is_dir():
        walk(lexical, top=True)
    else:
        raise ValueError(f"not a file or directory: {sandbox.relative(lexical)}")

    return {
        "query": query,
        "path": sandbox.relative(lexical),
        "include": include.strip(),
        "results": results,
        "truncated": truncated,
        "files_scanned": files_scanned,
        "files_skipped": files_skipped,
        "files_filtered": files_filtered,
        "skipped_directories": skipped_directories,
    }

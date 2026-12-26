"""Model-facing text renderings for the file tools.

The tool handlers return plain text rather than JSON so the model sees one line
per numbered line instead of escaped newlines. The structured values stay in
``operations`` for the web API and the skills store.
"""

from __future__ import annotations

from typing import Any

#: Longer lines are truncated in the display only; the stored file is untouched.
MAX_DISPLAY_LINE_CHARS = 2000


def _gutter_width(line_number: int) -> int:
    return max(4, len(str(max(line_number, 1))))


def _numbered_line(number: int, text: str, width: int) -> str:
    if len(text) > MAX_DISPLAY_LINE_CHARS:
        original = len(text)
        text = text[:MAX_DISPLAY_LINE_CHARS] + (
            f" … [line {number} truncated, {original} chars]"
        )
    return f"{number:>{width}} | {text}"


def _line_block(lines: list[str], start_line: int) -> list[str]:
    width = _gutter_width(start_line + len(lines) - 1)
    return [_numbered_line(start_line + index, line, width) for index, line in enumerate(lines)]


def _entry_line(entry: dict[str, Any]) -> str:
    kind = str(entry.get("type") or "other")
    label = {"directory": "dir", "file": "file", "symlink": "link"}.get(kind, kind)
    path = str(entry.get("path") or "")
    details: list[str] = []
    if kind in {"file", "symlink"} and "size" in entry:
        details.append(f"{entry['size']} bytes")
    if entry.get("modified"):
        details.append(f"modified {entry['modified']}")
    suffix = f" ({', '.join(details)})" if details else ""
    return f"[{label}] {path}{suffix}"


def _lower_flag(value: Any) -> str:
    return "true" if value else "false"


def render_list_files(result: dict[str, Any]) -> str:
    """Render a ``list_files`` result as compact text."""
    entries = list(result.get("entries") or [])
    path = str(result.get("path") or ".")
    lines = [
        f"Directory: {path} | entries: {len(entries)} | truncated: {_lower_flag(result.get('truncated'))}"
    ]
    skipped = int(result.get("skipped_directories") or 0)
    if skipped:
        lines.append(f"Skipped {skipped} unreadable subdirectories.")
    if entries:
        lines.extend(_entry_line(entry) for entry in entries)
    else:
        lines.append("(empty directory)")
    if result.get("truncated"):
        lines.append("More entries may exist: list a narrower path or a subdirectory.")
    return "\n".join(lines)


def render_search_names(result: dict[str, Any]) -> str:
    """Render a ``search_names`` result as compact text."""
    results = list(result.get("results") or [])
    query = result.get("query") or ""
    path = str(result.get("path") or ".")
    lines = [
        f"Search names: query={query!r} match={result.get('match') or 'substring'} path={path} | "
        f"results: {len(results)} | truncated: {_lower_flag(result.get('truncated'))} | "
        f"entries_scanned: {int(result.get('entries_scanned') or 0)}"
    ]
    skipped = int(result.get("skipped_directories") or 0)
    if skipped:
        lines.append(f"Skipped {skipped} unreadable subdirectories.")
    if results:
        lines.extend(_entry_line(entry) for entry in results)
    else:
        lines.append("No matching names.")
    if result.get("truncated"):
        lines.append(
            "More results may exist: use a more specific query, narrow path, or raise max_results."
        )
    return "\n".join(lines)


def render_search_content(result: dict[str, Any]) -> str:
    """Render a ``search_content`` result as grep-like text."""
    results = list(result.get("results") or [])
    query = result.get("query") or ""
    path = str(result.get("path") or ".")
    include = str(result.get("include") or "") or "(any)"
    lines = [
        f"Search content: query={query!r} path={path} include={include} | results: {len(results)} | "
        f"truncated: {_lower_flag(result.get('truncated'))} | "
        f"files_scanned: {int(result.get('files_scanned') or 0)} | "
        f"files_skipped: {int(result.get('files_skipped') or 0)} | "
        f"files_filtered: {int(result.get('files_filtered') or 0)}"
    ]
    skipped = int(result.get("skipped_directories") or 0)
    if skipped:
        lines.append(f"Skipped {skipped} unreadable subdirectories.")
    if results:
        for match in results:
            lines.append(f"{match.get('path')}:{match.get('line')}: {match.get('snippet')}")
    else:
        lines.append("No matches.")
        if result.get("files_skipped"):
            lines.append("Some files were skipped (binary, oversized, or unreadable).")
    if result.get("truncated"):
        lines.append("More matches may exist: narrow path/include or raise max_results.")
    return "\n".join(lines)


def render_read_window(result: dict[str, Any]) -> str:
    """Render one ``operations.read_file`` window as readable numbered text."""
    path = str(result.get("path") or "")
    total = int(result.get("total_lines") or 0)
    start = int(result.get("start_line") or 1)
    end = int(result.get("end_line") or 0)
    size = int(result.get("size_bytes") or 0)
    line_ending = str(result.get("line_ending") or "lf")
    ends_with_newline = "yes" if result.get("ends_with_newline") else "no"
    binary = bool(result.get("binary"))

    header = (
        f"Path: {path} | total_lines: {total} | size_bytes: {size} | "
        f"line_endings: {line_ending} | ends_with_newline: {ends_with_newline}"
    )
    parts = [header]

    if binary:
        parts.append(
            "Note: binary or non-UTF-8 content was decoded with replacement characters "
            "(U+FFFD); edit_file refuses files that are not valid UTF-8 text."
        )

    content = str(result.get("content") or "")

    if total == 0:
        parts.append(
            "Showing lines: none (the file is empty). Use write_file with overwrite=true "
            "to add content; edit_file needs existing text to anchor on."
        )
        return "\n".join(parts)

    if start > total:
        parts.append(
            f"Showing lines: none (start_line={start} is past the end, total_lines={total}). "
            "Call read_file with start_line=1 to see the file."
        )
        return "\n".join(parts)

    count = max(0, end - start + 1)
    if count:
        selected = content.split("\n") if content else [""] * count
        view = f"Showing lines {start}-{end} of {total}."
        lines = _line_block(selected, start)
    else:
        view = f"Showing lines: none (requested {start}-{end} of {total})."
        lines = []

    if result.get("truncated"):
        view += f" More lines follow: call read_file with start_line={end + 1}."
    else:
        view += " End of file."
    parts.append(view)
    parts.extend(lines)
    return "\n".join(parts)


def render_edit_receipt(result: dict[str, Any]) -> str:
    """Render an anchored-edit receipt so the caller need not re-read the file."""
    path = str(result.get("path") or "")
    total = int(result.get("total_lines") or 0)
    replacements = int(result.get("replacements") or 0)
    start = int(result.get("start_line") or 1)
    end = int(result.get("end_line") or start)
    changed = bool(result.get("changed"))

    if not changed:
        header = f"Path: {path} | no change (new_string equals the matched text) | total_lines: {total}"
    elif replacements > 1:
        header = (
            f"Path: {path} | replaced {replacements} matches (first at lines {start}-{end}) | "
            f"total_lines: {total}"
        )
    else:
        header = f"Path: {path} | replaced 1 match (lines {start}-{end}) | total_lines: {total}"

    parts = [header]
    preview = [str(line) for line in result.get("preview_lines") or []]
    preview_start = int(result.get("preview_start") or 1)
    if preview:
        parts.extend(_line_block(preview, preview_start))
    return "\n".join(parts)

"""File attachments for the web conversation UI: staged uploads, task binding, pointer notes.

An upload arrives as raw bytes (``POST /api/uploads``), is written under a
staging directory inside ``llm_agent_dir``, and is later bound into the task's
storage (``tasks/<id>/storage/uploads``, addressed as ``.task/uploads/<name>``)
when the run that mentions it resolves its task. The model never receives the
bytes: the user turn carries a deterministic text block naming each saved file,
and the agent reads it with the existing file tools. Content is never logged.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core import fsutil
from tools.files.paths import check_windows_component

_WINDOWS = os.name == "nt"

LOGGER = logging.getLogger("web.uploads")

#: Staging directory under ``llm_agent_dir``: one sub-directory per upload id.
STAGING_DIR_NAME = "uploads-staging"
#: Directory inside a task's storage (its ``.task/`` root) holding bound files.
UPLOADS_DIR_NAME = "uploads"
#: Logical prefix every bound file is addressed by.
TASK_PREFIX = ".task"
#: Logical directory the agent is told about in the attachment note.
UPLOADS_LOGICAL_PREFIX = f"{TASK_PREFIX}/{UPLOADS_DIR_NAME}"
#: Seconds an unbound staged upload survives before the opportunistic cleanup removes it.
STAGING_TTL_SECONDS = 3600
#: Longest preserved file name (extension kept; the rest is truncated).
MAX_NAME_CHARS = 120
#: Suffixes classified as images (the note may name the vision tool for these).
IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
)
#: Suffixes classified as text; everything else is an opaque binary.
TEXT_SUFFIXES = frozenset(
    {
        ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl",
        ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".log", ".xml", ".html",
        ".htm", ".css", ".scss", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".py", ".rb",
        ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".java", ".kt", ".swift",
        ".php", ".sh", ".bash", ".zsh", ".bat", ".ps1", ".sql", ".graphql", ".gql",
        ".dockerfile", ".makefile", ".env", ".gitignore", ".diff", ".patch", ".tex",
    }
)
#: Per-kind hint sentence in the attachment note (image may name the vision tool).
_KIND_HINTS = {
    "image": "inspect with describe_image.",
    "text": "read it as needed.",
    "binary": "inspect it as needed.",
}
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_NAME_STRIP_RE = re.compile(r'["\\/:*?<>|]')


class UploadTooLarge(ValueError):
    """The streamed upload exceeded the configured byte cap."""


@dataclass(frozen=True, slots=True)
class Attachment:
    """One bound attachment as the note and the journal describe it."""

    name: str
    size: int
    kind: str
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "path": self.path, "size": self.size, "kind": self.kind}


def staging_root(container: str | Path) -> Path:
    """The directory holding one sub-directory per staged upload."""
    return Path(container) / STAGING_DIR_NAME


def new_upload_id() -> str:
    """A fresh staged-upload id (hex, short, safe in a path segment)."""
    return uuid.uuid4().hex[:12]


def sanitize_filename(raw: str) -> str:
    """Reduce a client-supplied name to a safe basename (``file`` when nothing remains)."""
    name = str(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL_RE.sub("", name)
    name = _NAME_STRIP_RE.sub("", name).strip().lstrip(".").strip()
    if not name:
        return "file"
    if len(name) > MAX_NAME_CHARS:
        stem, dot, suffix = name.rpartition(".")
        if dot and stem and 0 < len(suffix) <= 16:
            keep = MAX_NAME_CHARS - len(suffix) - 1
            name = f"{stem[:keep].rstrip('.')}.{suffix}"
        else:
            name = name[:MAX_NAME_CHARS].rstrip(".")
        name = name or "file"
    if _WINDOWS:
        name = name.rstrip(" .") or "file"
        try:
            check_windows_component(name)
        except ValueError:
            name = f"_{name}"  # a device name (CON, NUL.txt) would otherwise reach the device
    return name


def classify(name: str) -> str:
    """Classify a file by suffix: ``image``, ``text`` or ``binary``."""
    suffix = Path(str(name)).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in TEXT_SUFFIXES:
        return "text"
    return "binary"


class StagedWriter:
    """Stream one upload into its staging directory with a strict byte cap.

    The directory is unique per upload, so the file is written directly under its
    sanitized name; ``abort`` removes the partial directory, ``finish`` returns the
    descriptor the API hands to the client.
    """

    def __init__(self, container: str | Path, name: str, *, max_bytes: int) -> None:
        clean = sanitize_filename(name)
        self.name = clean
        self.max_bytes = max(0, int(max_bytes))
        self.upload_id = new_upload_id()
        self.size = 0
        self._directory = staging_root(container) / self.upload_id
        self._directory.mkdir(parents=True, exist_ok=True)
        self._path = self._directory / clean
        self._handle = self._path.open("wb")

    def write(self, chunk: bytes) -> None:
        """Write one chunk; raises :class:`UploadTooLarge` past the cap."""
        if not chunk:
            return
        if self.size + len(chunk) > self.max_bytes:
            raise UploadTooLarge(
                f"upload exceeds the {self.max_bytes}-byte limit: {self.name}"
            )
        self._handle.write(chunk)
        self.size += len(chunk)

    def finish(self) -> dict[str, Any]:
        """Close the file and return its descriptor (``upload_id``, name, size, kind)."""
        self._handle.close()
        return {
            "upload_id": self.upload_id,
            "name": self.name,
            "size": self.size,
            "kind": classify(self.name),
        }

    def abort(self) -> None:
        """Close and remove whatever was written for this upload."""
        try:
            self._handle.close()
        except OSError:
            pass
        shutil.rmtree(self._directory, ignore_errors=True)


def _staging_dir(container: str | Path, upload_id: str) -> Path | None:
    """The staging directory for one id, or ``None`` when the id is not well-formed."""
    value = str(upload_id or "")
    if not _UPLOAD_ID_RE.fullmatch(value):
        return None
    return staging_root(container) / value


def _staged_file(directory: Path) -> Path | None:
    try:
        entries = sorted(
            entry for entry in directory.iterdir() if entry.is_file() and not entry.is_symlink()
        )
    except OSError:
        return None
    return entries[0] if entries else None


def staged_upload(container: str | Path, upload_id: str) -> dict[str, Any] | None:
    """Describe one staged upload (or ``None`` when it is unknown/expired)."""
    directory = _staging_dir(container, upload_id)
    if directory is None or not directory.is_dir():
        return None
    file = _staged_file(directory)
    if file is None:
        return None
    try:
        size = file.stat().st_size
    except OSError:
        return None
    return {
        "upload_id": str(upload_id),
        "name": file.name,
        "size": size,
        "kind": classify(file.name),
    }


def _claim_name(directory: Path, name: str) -> Path:
    """Reserve a free file name inside ``directory`` (``name``, ``name-2``, …), exclusively."""
    stem, dot, suffix = name.rpartition(".")
    if not dot or not stem:
        stem, suffix, separator = name, "", ""
    else:
        separator = "."
    index = 1
    while True:
        candidate = f"{stem}{separator}{suffix}" if index == 1 else f"{stem}-{index}{separator}{suffix}"
        target = directory / candidate
        try:
            descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            index += 1
            continue
        os.close(descriptor)
        return target


def bind_uploads(
    container: str | Path, storage_dir: str | Path, upload_ids: Sequence[str]
) -> list[Attachment]:
    """Move staged uploads into ``storage_dir/uploads`` and return the bound files.

    Each staged file is consumed (its staging directory is removed) so one upload
    id can be bound once. A name already present in the task's ``uploads/`` gains a
    ``-2``/``-3`` suffix. Raises ``ValueError`` when an id is unknown or expired.
    """
    uploads_dir = Path(storage_dir) / UPLOADS_DIR_NAME
    bound: list[Attachment] = []
    for raw in upload_ids:
        upload_id = str(raw or "")
        staged = staged_upload(container, upload_id)
        directory = _staging_dir(container, upload_id)
        if staged is None or directory is None:
            raise ValueError(f"unknown or expired upload: {upload_id!r}")
        source = directory / staged["name"]
        uploads_dir.mkdir(parents=True, exist_ok=True)
        target = _claim_name(uploads_dir, staged["name"])
        try:
            fsutil.replace(source, target)
        except OSError:
            # A custom staging location can sit on another filesystem.
            shutil.copyfile(source, target)
            source.unlink(missing_ok=True)
        shutil.rmtree(directory, ignore_errors=True)
        bound.append(
            Attachment(
                name=target.name,
                size=int(staged["size"]),
                kind=str(staged["kind"]),
                path=f"{UPLOADS_LOGICAL_PREFIX}/{target.name}",
            )
        )
    return bound


def _human_size(size: int) -> str:
    """Render a byte count compactly (``4.0 KB``, ``1.2 MB``)."""
    value = float(max(0, int(size)))
    if value < 1024:
        return f"{int(value)} B"
    for unit in ("KB", "MB", "GB"):
        value /= 1024.0
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
    return f"{value:.1f} GB"


def attachment_note(attachments: Iterable[Mapping[str, Any] | Attachment]) -> str:
    """The deterministic pointer block appended to the user's message text."""
    items = list(attachments)
    if not items:
        return ""
    lines = ["Attached files (saved inside the workspace):"]
    for item in items:
        data = item.to_dict() if isinstance(item, Attachment) else dict(item)
        path = str(data.get("path") or "")
        if not path:
            continue
        size = int(data.get("size") or 0)
        kind = str(data.get("kind") or "binary")
        hint = _KIND_HINTS.get(kind, _KIND_HINTS["binary"])
        lines.append(f"- `{path}` ({_human_size(size)}, {kind}) — {hint}")
    return "\n".join(lines) if len(lines) > 1 else ""


def attachment_meta(
    attachments: Iterable[Mapping[str, Any] | Attachment], text: str
) -> dict[str, Any]:
    """The journal meta a user turn carries when its text names attached files.

    ``content`` stays the model-facing text (typed text plus the pointer note);
    ``user_text`` is what the person actually typed (``""`` for an attachment-only
    turn) and ``attachments`` the bound descriptors, so the chat bubble can show
    the typed text and chips without the note.
    """
    items = [
        item.to_dict() if isinstance(item, Attachment) else dict(item)
        for item in attachments
    ]
    if not items:
        return {}
    return {"user_text": text, "attachments": items}


def cleanup_stale(
    container: str | Path, *, max_age: float = STAGING_TTL_SECONDS
) -> int:
    """Remove staged uploads older than ``max_age`` seconds; returns the count removed.

    Never raises: a cleanup failure must not fail the request that triggered it.
    """
    root = staging_root(container)
    if not root.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age))
    removed = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_dir() and not entry.is_symlink() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    if removed:
        LOGGER.info("stale staged uploads removed: %d", removed)
    return removed

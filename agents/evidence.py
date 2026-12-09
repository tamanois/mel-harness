"""Persist fetched payloads inside the workspace so they survive context loss.

Context elision and compaction drop text from the conversation; an evidence file
keeps the full payload on disk, addressed by a content hash, so the model can
re-read it later instead of paying for the page again.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from tools.files.operations import atomic_write_bytes
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tools.files.router import RoutedSandbox


class EvidenceSink:
    """Write tool payloads into a directory under the agent workspace root."""

    def __init__(
        self,
        sandbox: PathSandbox | RoutedSandbox,
        directory: str,
        *,
        logical_prefix: str = "",
    ) -> None:
        self.sandbox = sandbox
        self.directory = directory.strip()
        # Prefix added to the returned path so the model sees the logical location
        # (e.g. ``.task/``) while the file is written through the task sandbox.
        self.logical_prefix = logical_prefix

    def persist(self, kind: str, text: str) -> str:
        """Store ``text`` as a content-addressed markdown file and return its path."""
        return self.persist_bytes(kind, text.encode("utf-8"), "md")

    def persist_bytes(self, kind: str, data: bytes, ext: str) -> str:
        """Store binary ``data`` as a content-addressed file with extension ``ext``.

        Identical payloads collapse onto the same file; the returned path is
        workspace-relative so the model can reach it with ``read_file`` / ``describe_image``.
        """
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError(
                f"evidence payload is too large ({len(data)} bytes; limit {MAX_WRITE_BYTES})"
            )

        digest = hashlib.sha256(data).hexdigest()[:16]
        name = f"{kind}-{digest}.{ext}"
        relative = f"{self.directory}/{name}" if self.directory else name
        lexical, resolved = self.sandbox.resolve(relative)
        self.sandbox.require_not_root(lexical, "write")

        lexical.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(resolved, data)
        return f"{self.logical_prefix}{self.sandbox.relative(lexical)}"

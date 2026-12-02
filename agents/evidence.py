"""Persist fetched payloads inside the workspace so they survive context loss.

Context elision and compaction drop text from the conversation; an evidence file
keeps the full payload on disk, addressed by a content hash, so the model can
re-read it later instead of paying for the page again.
"""

from __future__ import annotations

import hashlib

from tools.files.operations import atomic_write_bytes
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox


class EvidenceSink:
    """Write tool payloads into a directory under the agent workspace root."""

    def __init__(self, sandbox: PathSandbox, directory: str, *, logical_prefix: str = "") -> None:
        self.sandbox = sandbox
        self.directory = directory.strip()
        # Prefix added to the returned path so the model sees the logical location
        # (e.g. ``.task/``) while the file is written through the task sandbox.
        self.logical_prefix = logical_prefix

    def persist(self, kind: str, text: str) -> str:
        """Store ``text`` as ``<directory>/<kind>-<sha16>.md`` and return its path.

        The path is workspace-relative, so the model can read it with ``read_file``.
        Identical payloads collapse onto the same file.
        """
        data = text.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            raise ValueError(f"evidence payload is too large ({len(data)} bytes; limit {MAX_WRITE_BYTES})")

        digest = hashlib.sha256(data).hexdigest()[:16]
        name = f"{kind}-{digest}.md"
        relative = f"{self.directory}/{name}" if self.directory else name
        lexical, resolved = self.sandbox.resolve(relative)
        self.sandbox.require_not_root(lexical, "write")

        lexical.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(resolved, data)
        return f"{self.logical_prefix}{self.sandbox.relative(lexical)}"

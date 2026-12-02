"""Append-only JSONL execution journal.

The journal records every message the tool loop appends — including ones later
elided or compacted out of the provider context — so a run stays recoverable and
auditable even after its working set shrinks.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from tools.files.paths import PathSandbox

LOGGER = logging.getLogger(__name__)


class Journal:
    """Append one JSON line per context message to a run-scoped file."""

    def __init__(self, sandbox: PathSandbox, directory: str, *, stamp: str | None = None) -> None:
        self.sandbox = sandbox
        directory = directory.strip()
        name = f"journal-{stamp or datetime.now().strftime('%Y-%m-%d-%H%M%S')}.jsonl"
        relative = f"{directory}/{name}" if directory else name
        lexical, _ = sandbox.resolve(relative)
        lexical.parent.mkdir(parents=True, exist_ok=True)
        self.path = sandbox.relative(lexical)
        self._target = lexical

    def append(self, message: Mapping[str, Any]) -> None:
        """Append ``message`` as one JSON line; a write failure never breaks the run."""
        entry: dict[str, Any] = dict(message)
        entry.setdefault("ts", datetime.now().isoformat(timespec="milliseconds"))
        line = json.dumps(entry, ensure_ascii=False, default=str)
        try:
            with self._target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:  # noqa: BLE001 - an observer must never break the run
            LOGGER.warning("journal write failed (%s): %s", self.path, exc)

"""Small text helpers shared by the client and the tool loop."""

from __future__ import annotations

import json
import re
from typing import Any

DEBUG_PREVIEW = 200

_SLUG_SEPARATOR = re.compile(r"[^a-z0-9]+")


def stringify(value: Any) -> str:
    """Render a tool result as text the model can read."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except TypeError:  # pragma: no cover - defensive
        return str(value)


def shorten(value: Any, limit: int = DEBUG_PREVIEW) -> str:
    """Render a value for a log line, appending the omitted size when truncated."""
    text = value if isinstance(value, str) else stringify(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… (+{len(text) - limit} chars)"


def canonical_json(raw: str) -> str:
    """Stable representation of tool arguments, used for repeat detection."""
    try:
        return json.dumps(json.loads(raw), sort_keys=True, default=str)
    except (ValueError, TypeError):
        return raw


def slug(text: str, *, words: int = 4, limit: int = 40) -> str:
    """Short lowercase identifier built from the first ``words`` tokens of ``text``.

    Used to name run artifacts such as plan files, so it favours readability over
    uniqueness: ``"Create a simple product CRUD api"`` becomes
    ``"create-a-simple-product"``. Returns ``"goal"`` when nothing usable is left.
    """
    parts = [part for part in _SLUG_SEPARATOR.split(text.lower()) if part]
    value = "-".join(parts[: max(1, words)])[: max(1, limit)].strip("-")
    return value or "goal"

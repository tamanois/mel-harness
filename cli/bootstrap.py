"""Explicit CLI startup policy; importing this module has no side effects."""

from __future__ import annotations

import os


def bootstrap_cli() -> None:
    """Use bundled provider metadata unless the caller selected another policy."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
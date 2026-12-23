"""The versioned event schema the web interface streams over SSE.

This module is the single source of truth for both sides: the server builds every
payload with :func:`event`, and the SPA validates against :func:`is_event`. Each
event is a flat JSON object:

``{"v": 1, "type": "<kind>", "run_id": "...", "ts": <unix seconds>, ...fields}``

Kinds are deliberately small and stable; adding a field is not a schema change,
adding a kind is (``SCHEMA_VERSION`` is bumped by the SPA's tolerance check, not
here). Runners emit through this schema instead of ``print()``; the existing
client-side observers (``on_loop``, ``on_message``, ``on_compaction_event``) are
the event source.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

#: Bump when the shape of an event changes in a way an older reader cannot ignore.
#: 2 adds the ``transcript`` kind (live message appends for the chat view);
#: 3 adds the ``plan_questions`` kind (interactive planner clarifying questions).
SCHEMA_VERSION = 3

KIND_RUN_STARTED = "run_started"
KIND_PHASE = "phase"
KIND_MESSAGE = "message"
KIND_TRANSCRIPT = "transcript"
KIND_LOOP = "loop"
KIND_CHECKLIST_TICK = "checklist_tick"
KIND_COMPACTION_START = "compaction_start"
KIND_COMPACTION_FINISH = "compaction_finish"
KIND_APPROVAL_REQUIRED = "approval_required"
KIND_PLAN_QUESTIONS = "plan_questions"
KIND_RUN_PAUSED = "run_paused"
KIND_RUN_STOPPED = "run_stopped"
KIND_RUN_FINISHED = "run_finished"
KIND_LOG = "log"

#: Every kind a server may emit; an unknown kind is a programming error, not a
#: wire-format disagreement.
ALL_KINDS = frozenset(
    {
        KIND_RUN_STARTED,
        KIND_PHASE,
        KIND_MESSAGE,
        KIND_TRANSCRIPT,
        KIND_LOOP,
        KIND_CHECKLIST_TICK,
        KIND_COMPACTION_START,
        KIND_COMPACTION_FINISH,
        KIND_APPROVAL_REQUIRED,
        KIND_PLAN_QUESTIONS,
        KIND_RUN_PAUSED,
        KIND_RUN_STOPPED,
        KIND_RUN_FINISHED,
        KIND_LOG,
    }
)

#: Fields every event carries regardless of kind.
_COMMON_FIELDS = ("v", "type", "run_id", "ts")


def event(kind: str, run_id: str = "", **fields: Any) -> dict[str, Any]:
    """Build one versioned event payload; unknown kinds raise ``ValueError``."""
    if kind not in ALL_KINDS:
        raise ValueError(f"unknown event kind: {kind!r}")
    payload: dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "type": kind,
        "run_id": run_id,
        "ts": time.time(),
    }
    payload.update(fields)
    return payload


def is_event(data: Any) -> bool:
    """True when ``data`` is a well-formed event: current schema, known kind."""
    if not isinstance(data, Mapping):
        return False
    if data.get("v") != SCHEMA_VERSION:
        return False
    if data.get("type") not in ALL_KINDS:
        return False
    if not all(field in data for field in _COMMON_FIELDS):
        return False
    try:
        float(data["ts"])
    except (TypeError, ValueError):
        return False
    return isinstance(data.get("run_id"), str)

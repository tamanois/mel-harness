"""Declarative agent definition: instructions, tools and handlers.

An :class:`Agent` describes *what* a turn may do; it carries no conversation
state. :class:`agents.session.ChatSession` pairs an agent with an
:class:`models.llm_client.LLMClient` and runs one agent turn per user message.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tools.spec import ToolSet


def _declared(schemas: list[dict[str, Any]] | None) -> set[str]:
    """The names declared by a raw schema list (empty when there is none)."""
    return {
        str((schema.get("function") or {}).get("name"))
        for schema in schemas or []
        if (schema.get("function") or {}).get("name")
    }


@dataclass(slots=True)
class Agent:
    """A stateless, reusable description of one agentic turn.

    ``tools`` and ``handlers`` map directly onto ``LLMClient.complete``. When
    ``handlers`` is ``None`` the turn is plain chat and ``tools`` are not sent;
    supplying ``handlers`` enables the guarded tool loop and requires matching
    tool schemas.

    ``toolsets`` is the preferred way to supply tools: each set is merged into
    ``tools`` and ``handlers`` here, so a caller never keeps two structures in step.

    The model is intentionally not a field: ``LLMClient`` owns ``model_name``
    (which must carry a provider prefix), so the agent defers to the client.
    """

    instructions: str
    tools: list[dict[str, Any]] | None = None
    handlers: dict[str, Callable[..., Any]] | None = None
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    # Client-side context hints (plan and state paths) added to a compaction notice.
    # Like ``on_loop`` they never enter the provider payload.
    context_notes: tuple[str, ...] = ()
    toolsets: tuple[ToolSet, ...] = ()

    def __post_init__(self) -> None:
        """Fold ``toolsets`` into the ``tools``/``handlers`` pair ``complete`` takes."""
        if not self.toolsets:
            return
        merged = ToolSet().merge(*self.toolsets)
        clash = (_declared(self.tools) | set(self.handlers or {})) & set(merged.names)
        if clash:
            raise ValueError(f"toolset tools are already declared on this agent: {sorted(clash)}")
        self.tools = [*(self.tools or []), *merged.schemas]
        self.handlers = {**(self.handlers or {}), **merged.handlers}

    def system_message(self) -> dict[str, Any] | None:
        """The system message seeding the conversation, or ``None`` if empty."""
        if self.instructions:
            return {"role": "system", "content": self.instructions}
        return None

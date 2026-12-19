"""Declarative agent definition: instructions, tools and handlers.

An :class:`Agent` describes *what* a turn may do; it carries no conversation
state. :class:`agents.session.ChatSession` pairs an agent with an
:class:`models.llm_client.LLMClient` and runs one agent turn per user message.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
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


def _compose_instructions(
    base: str,
    tools: list[dict[str, Any]] | None,
    fragments: Mapping[str, str],
    extra: str,
) -> str:
    """Base instructions + the prompt text of offered tools + extra turn guidance.

    A fragment is included only when its key names a tool present in ``tools``
    (the resolved toolset: policy has already removed disabled/denied tools), so a
    tool's prompt can never reach the model without the tool itself. Fragments keep
    the mapping's declaration order; ``extra`` (the plan addendum) stays last.
    """
    parts = [base.strip()] if base.strip() else []
    if fragments and tools:
        offered = _declared(tools)
        for name, text in fragments.items():
            if name in offered and text.strip():
                parts.append(text.strip())
    if extra.strip():
        parts.append(extra.strip())
    return "\n\n".join(parts)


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
    # Prompt text of individual tools, keyed by tool name. Included in the system
    # message only while that tool is offered, so disabling a tool removes its
    # prompt too.
    tool_fragments: Mapping[str, str] = field(default_factory=dict)
    # Per-turn guidance appended after the tool fragments (e.g. the plan addendum).
    extra_instructions: str = ""

    def __post_init__(self) -> None:
        """Fold ``toolsets`` into ``tools``/``handlers`` and compose instructions."""
        if self.toolsets:
            merged = ToolSet().merge(*self.toolsets)
            clash = (_declared(self.tools) | set(self.handlers or {})) & set(merged.names)
            if clash:
                raise ValueError(
                    f"toolset tools are already declared on this agent: {sorted(clash)}"
                )
            self.tools = [*(self.tools or []), *merged.schemas]
            self.handlers = {**(self.handlers or {}), **merged.handlers}
        self.instructions = _compose_instructions(
            self.instructions, self.tools, self.tool_fragments, self.extra_instructions
        )

    def system_message(self) -> dict[str, Any] | None:
        """The system message seeding the conversation, or ``None`` if empty."""
        if self.instructions:
            return {"role": "system", "content": self.instructions}
        return None

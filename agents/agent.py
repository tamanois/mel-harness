"""Declarative agent definition: instructions, tools and handlers.

An :class:`Agent` describes *what* a turn may do; it carries no conversation
state. :class:`agents.session.ChatSession` pairs an agent with an
:class:`models.llm_client.LLMClient` and runs one agent turn per user message.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Agent:
    """A stateless, reusable description of one agentic turn.

    ``tools`` and ``handlers`` map directly onto ``LLMClient.complete``. When
    ``handlers`` is ``None`` the turn is plain chat and ``tools`` are not sent;
    supplying ``handlers`` enables the guarded tool loop and requires matching
    tool schemas.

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

    def system_message(self) -> dict[str, Any] | None:
        """The system message seeding the conversation, or ``None`` if empty."""
        if self.instructions:
            return {"role": "system", "content": self.instructions}
        return None

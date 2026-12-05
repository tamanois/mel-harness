"""Which tools an agent may use, expressed as data instead of hand-built filters.

Each agent declares a :class:`ToolPolicy` next to its instructions, the CLI layers
the per-run ``--llm-agent-tool-only`` / ``--llm-agent-tool-deny`` settings on top,
and :func:`resolve` turns the candidate tool set into the one actually offered.
Resolution logs what was dropped and why, so a mistyped name or a silent capability
loss shows up in the run log instead of in a confusing failure later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from tools.spec import ToolSet

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """An allow-list and a deny-list; ``allow=None`` means "every tool available"."""

    allow: frozenset[str] | None = None
    deny: frozenset[str] = frozenset()

    def only(self, *names: str) -> "ToolPolicy":
        """Narrow the allow-list; it can never add a tool the base policy excluded."""
        wanted = frozenset(names)
        if self.allow is None:
            return ToolPolicy(allow=wanted, deny=self.deny)
        return ToolPolicy(allow=self.allow & wanted, deny=self.deny)

    def without(self, *names: str) -> "ToolPolicy":
        """Remove tools; the deny-list always wins over the allow-list."""
        return ToolPolicy(allow=self.allow, deny=self.deny | frozenset(names))


def parse_tool_names(value: str) -> frozenset[str]:
    """Turn a comma-separated setting into names; blanks and stray spaces are ignored."""
    return frozenset(part.strip() for part in (value or "").split(",") if part.strip())


def apply_overrides(policy: ToolPolicy, *, only: str = "", deny: str = "") -> ToolPolicy:
    """Layer the per-run ``only``/``deny`` settings on an agent's own policy."""
    narrowed = policy
    wanted = parse_tool_names(only)
    if wanted:
        narrowed = narrowed.only(*wanted)
    refused = parse_tool_names(deny)
    if refused:
        narrowed = narrowed.without(*refused)
    return narrowed


def resolve(toolset: ToolSet, policy: ToolPolicy, *, label: str) -> ToolSet:
    """The tools ``label`` may actually use, logging what was dropped and why.

    Allowed names that were never built (an unset endpoint, a disabled mode) are
    reported as ``unbuilt`` rather than warned about: that state is normal, and a
    genuinely misspelled policy constant is caught by the snapshot test that
    compares each agent's resolved tool names with its declared list.
    """
    kept = []
    dropped: list[str] = []
    for spec in toolset.specs:
        if policy.allow is not None and spec.name not in policy.allow:
            dropped.append(f"{spec.name}:not_allowed")
        elif spec.name in policy.deny:
            dropped.append(f"{spec.name}:denied")
        else:
            kept.append(spec)

    unbuilt = sorted(policy.allow - set(toolset.names)) if policy.allow is not None else []
    LOGGER.info(
        "tools resolved label=%s kept=%d dropped=%s unbuilt=%s",
        label,
        len(kept),
        ",".join(dropped) if dropped else "none",
        ",".join(unbuilt) if unbuilt else "none",
    )
    return ToolSet(specs=tuple(kept))

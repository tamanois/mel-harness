"""Which tools an agent may use, expressed as data instead of hand-built filters.

Each agent declares a :class:`ToolPolicy` next to its instructions, the settings
layer the ``LLM_AGENT_TOOL_ONLY`` / ``LLM_AGENT_TOOL_DENY`` (per run) and
``LLM_AGENT_TOOL_DISABLED`` (all runs) lists on top through :func:`apply_settings`,
and :func:`resolve` turns the candidate tool set into the one actually offered.
Resolution logs what was dropped and why, so a mistyped name or a silent capability
loss shows up in the run log instead of in a confusing failure later.

:class:`ToolGate` covers the other half: the wiring asks it whether any tool of a
family could still survive, so a family whose tools are all disabled/denied is not
built at all (no MCP server spawned, no store opened). ``resolve`` remains the
authority on what is offered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from tools.spec import ToolSet

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """An allow-list, a per-run deny-list and a persistent disabled list.

    ``allow=None`` means "every tool available"; both removal sets always win over
    it. ``disabled`` is the all-runs setting, ``deny`` the per-run one; they are kept
    apart so the resolve log says which one removed a tool.
    """

    allow: frozenset[str] | None = None
    deny: frozenset[str] = frozenset()
    disabled: frozenset[str] = frozenset()

    def only(self, *names: str) -> "ToolPolicy":
        """Narrow the allow-list; it can never add a tool the base policy excluded."""
        wanted = frozenset(names)
        if self.allow is None:
            return ToolPolicy(allow=wanted, deny=self.deny, disabled=self.disabled)
        return ToolPolicy(allow=self.allow & wanted, deny=self.deny, disabled=self.disabled)

    def without(self, *names: str) -> "ToolPolicy":
        """Remove tools for this run; the deny-list always wins over the allow-list."""
        return ToolPolicy(
            allow=self.allow, deny=self.deny | frozenset(names), disabled=self.disabled
        )

    def disable(self, *names: str) -> "ToolPolicy":
        """Remove tools on every run; disabled always wins over the allow-list."""
        return ToolPolicy(
            allow=self.allow, deny=self.deny, disabled=self.disabled | frozenset(names)
        )


def parse_tool_names(value: str) -> frozenset[str]:
    """Turn a comma-separated setting into names; blanks and stray spaces are ignored."""
    return frozenset(part.strip() for part in (value or "").split(",") if part.strip())


def apply_overrides(
    policy: ToolPolicy, *, only: str = "", deny: str = "", disabled: str = ""
) -> ToolPolicy:
    """Layer the ``only``/``deny``/``disabled`` settings on an agent's own policy."""
    narrowed = policy
    wanted = parse_tool_names(only)
    if wanted:
        narrowed = narrowed.only(*wanted)
    refused = parse_tool_names(deny)
    if refused:
        narrowed = narrowed.without(*refused)
    stopped = parse_tool_names(disabled)
    if stopped:
        narrowed = narrowed.disable(*stopped)
    return narrowed


def apply_settings(policy: ToolPolicy, settings: Any) -> ToolPolicy:
    """Layer every tool-exclusion setting from ``settings`` on the agent's policy.

    One call site shape for every agent builder, so a new exclusion setting is read
    everywhere instead of being remembered per builder.
    """
    return apply_overrides(
        policy,
        only=settings.llm_agent_tool_only,
        deny=settings.llm_agent_tool_deny,
        disabled=settings.llm_agent_tool_disabled,
    )


@dataclass(frozen=True, slots=True)
class ToolGate:
    """The per-run exclusions, answering whether building a family is worthwhile.

    ``may_build`` is a construction-time optimisation, not the policy: it lets the
    wiring skip spawning an MCP server or opening a store when none of the family's
    tools could survive anyway. :func:`resolve` still decides what reaches the model.
    """

    only: frozenset[str] = frozenset()
    deny: frozenset[str] = frozenset()
    disabled: frozenset[str] = frozenset()

    @classmethod
    def from_settings(cls, settings: Any) -> "ToolGate":
        return cls(
            only=parse_tool_names(settings.llm_agent_tool_only),
            deny=parse_tool_names(settings.llm_agent_tool_deny),
            disabled=parse_tool_names(settings.llm_agent_tool_disabled),
        )

    @property
    def excluded(self) -> frozenset[str]:
        """Names removed outright (disabled or denied for this run)."""
        return self.deny | self.disabled

    def may_build(self, *names: str) -> bool:
        """Whether any of ``names`` could still be offered by policy."""
        if not any(name not in self.excluded for name in names):
            return False
        if self.only and not any(name in self.only for name in names):
            return False
        return True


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
        elif spec.name in policy.disabled:
            dropped.append(f"{spec.name}:disabled")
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

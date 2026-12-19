"""The investigator: a fresh read-only sub-agent for one delegated objective.

``investigate`` runs this agent in its own :class:`agents.session.ChatSession`, so
the parent keeps a small transcript while the findings it persists stay available
through the memory store and the evidence directory.
"""

from __future__ import annotations

from typing import Any

from agents.agent import Agent
from core.config import Settings
from tools.policy import ToolPolicy, apply_settings, resolve
from tools.spec import ToolSet

#: Read-only file and web tools a delegated investigation may use.
INVESTIGATOR_TOOL_NAMES: tuple[str, ...] = (
    "get_time",
    "web_search",
    "web_fetch",
    "browser_fetch",
    "list_files",
    "search_names",
    "search_content",
    "read_file",
)

#: A delegated investigation is read-only: no writes, no shell, no recursion.
INVESTIGATOR_POLICY = ToolPolicy(allow=frozenset(INVESTIGATOR_TOOL_NAMES))

#: Read-only investigation prompt; the offered tools are described by their
#: fragments in :data:`INVESTIGATOR_TOOL_INSTRUCTIONS`.
INVESTIGATOR_INSTRUCTIONS = (
    "You are an investigation sub-agent. Answer the objective using only the read-only tools "
    "offered to you. "
    "Read the sources you need instead of guessing. Reply in short sections: '## Findings' as "
    "bullets, and '## Open questions' as bullets when something is unresolved. Cite the file path "
    "or evidence id for each finding. "
    "If you approach your turn budget, stop calling tools and reply with the findings so far. "
    "Do not edit or create files."
)

#: Tool-specific prompt text, included only while the tool is offered.
INVESTIGATOR_TOOL_INSTRUCTIONS: dict[str, str] = {
    "list_files": (
        "Use list_files to see what a directory contains before opening files. Evidence ids "
        "are exact filenames under .task/evidence/; never guess one — list that directory if "
        "unsure."
    ),
    "search_names": (
        "Use search_names to locate files by name; match='glob' accepts a shell-style pattern."
    ),
    "search_content": (
        "Use search_content to find information inside text files; include narrows the scan "
        "to matching paths."
    ),
    "read_file": "Use read_file to read a bounded window of a file.",
    "web_search": "Use web_search for facts you cannot verify locally.",
    "web_fetch": "Fetch retrieved pages with web_fetch before relying on their content.",
    "browser_fetch": "Use browser_fetch for pages that need a real browser to render.",
}


def build_investigator(settings: Settings, *, candidates: ToolSet) -> Agent:
    """A fresh read-only agent for one delegated investigation.

    The caller supplies ``candidates`` (the tools this run built without exec), so
    the sub-agent can reach read-only web and file tools but never the CLI wiring.
    """
    policy = apply_settings(INVESTIGATOR_POLICY, settings)
    toolset = resolve(candidates, policy, label="subagent")

    model_kwargs: dict[str, Any] = {
        "max_agent_loop": settings.llm_agent_subagent_max_loop,
        "max_tool_calls_per_loop": settings.llm_agent_subagent_max_calls,
    }
    if settings.default_temperature is not None:
        model_kwargs["temperature"] = settings.default_temperature
    max_tokens = settings.llm_agent_subagent_max_tokens
    # 0 means "send no max_tokens at all": an explicit None overrides any global
    # DEFAULT_MAX_TOKENS and is dropped from the request by the client.
    model_kwargs["max_tokens"] = max_tokens if max_tokens > 0 else None
    return Agent(
        instructions=INVESTIGATOR_INSTRUCTIONS,
        toolsets=(toolset,) if toolset else (),
        model_kwargs=model_kwargs,
        tool_fragments=INVESTIGATOR_TOOL_INSTRUCTIONS,
    )

"""The skill author: a fresh sub-agent that turns one procedure into a reusable skill.

``save_skill`` runs this agent in its own :class:`agents.session.ChatSession` with
file tools rooted at the skills library and ``exec_command`` confined there, so it can
write the skill folder, run and test any bundled script in place, and report back —
without ever seeing the executor's transcript or the rest of the workspace. It holds
the read-only ``skills`` tool (to search for an existing skill first) but never
``save_skill`` itself: there is no recursion.
"""

from __future__ import annotations

from typing import Any

from agents.agent import Agent
from core.config import Settings
from tools.policy import ToolPolicy, apply_settings, resolve
from tools.spec import ToolSet

#: Every tool the skill author may use, scoped by the wiring to the skills directory.
SKILL_AUTHOR_TOOL_NAMES: tuple[str, ...] = (
    "list_files",
    "search_names",
    "search_content",
    "read_file",
    "write_file",
    "edit_file",
    "create_directory",
    "delete_path",
    "move_path",
    "exec_command",
    "skills",
)

#: Writes and shell only inside the skills library; no save_skill, no delegation.
SKILL_AUTHOR_POLICY = ToolPolicy(allow=frozenset(SKILL_AUTHOR_TOOL_NAMES))

#: Authoring prompt; ``exec_command`` follows the run's exec mode like any other command.
SKILL_AUTHOR_INSTRUCTIONS = """\
You are a skill-authoring sub-agent. Turn the procedure the executor just completed into \
one reusable skill: a folder with SKILL.md plus optional scripts/ and references/.

**Your file tools' root IS the skills library itself.** Write `<skill>/SKILL.md` at that \
root (a skill named sales-report is sales-report/SKILL.md + sales-report/scripts/...), never \
prefix paths with skills/, .agent-dir/ or any other wrapper, and never touch anything outside \
the library. Any dot-prefixed directory is internal state: never list, read, write or leave \
files inside one, and remove temp files your script tests create.

Look for an existing skill first (skills action='search', then 'list'): UPDATE one that \
covers the procedure instead of creating a near-duplicate. An empty listing means an empty \
library — write at its root.

To create or update a skill:
- One sub-directory per skill, directly at the library root, named after the skill.
- SKILL.md starts with a YAML frontmatter block:

  ---
  name: <skill name>
  description: <one or two sentences saying when to use this skill>
  ---

  The description alone must let an agent decide whether to use the skill; the name must \
equal the folder name.
- SKILL.md documents the REUSABLE method: when to use it, the exact steps and commands, \
the file layout, and the pitfalls discovered the hard way — not a log of this one task.
- Put helper scripts under scripts/ and reference material under references/.
- If the skill ships a script, test it with exec_command and fix it until it runs correctly \
(--help, --dry-run or sample input when safer). A rejected command is a decision: do not retry \
it; report the script as untested.
- Document run commands as `python3 <skill_dir>/scripts/<name>.py` (or paths relative to the \
skill folder); note that `<skill_dir>` is the skill's folder reported by skills read; never \
hardcode this machine's absolute library path, so the skill stays portable.
- Before finishing, call skills(action='list') and confirm your skill appears at the top \
level, with the right name and files; fix its location if not.

Finish with a short report: the skill's name and folder, created or updated, what it \
captures, and the result of any script test.
"""

#: Tool-specific prompt text, included only while the tool is offered.
SKILL_AUTHOR_TOOL_INSTRUCTIONS: dict[str, str] = {
    "skills": (
        "Use skills (action='search'/'list') BEFORE writing anything: updating an existing "
        "skill beats a near-duplicate."
    ),
    "exec_command": (
        "Test the scripts you ship with exec_command, one short purpose per command; "
        "respect a rejection and report the script as untested."
    ),
    "write_file": (
        "write_file never replaces an existing file: update a skill's SKILL.md with "
        "edit_file, or pass overwrite=true only when replacing it whole is intended."
    ),
}


def build_skill_author(settings: Settings, *, candidates: ToolSet) -> Agent:
    """A fresh skill-author agent for one authored skill.

    The caller supplies ``candidates``: file tools and ``exec_command`` rooted at the
    skills library plus the read-only ``skills`` tool. Its turn budget is its own
    (``llm_agent_skill_author_max_loop``); per-turn call and token caps reuse the
    generic sub-agent settings.
    """
    policy = apply_settings(SKILL_AUTHOR_POLICY, settings)
    toolset = resolve(candidates, policy, label="skill-author")

    model_kwargs: dict[str, Any] = {
        "max_agent_loop": settings.llm_agent_skill_author_max_loop,
        "max_tool_calls_per_loop": settings.llm_agent_subagent_max_calls,
    }
    if settings.default_temperature is not None:
        model_kwargs["temperature"] = settings.default_temperature
    max_tokens = settings.llm_agent_subagent_max_tokens
    # 0 means "send no max_tokens at all": an explicit None overrides any global
    # DEFAULT_MAX_TOKENS and is dropped from the request by the client.
    model_kwargs["max_tokens"] = max_tokens if max_tokens > 0 else None
    return Agent(
        instructions=SKILL_AUTHOR_INSTRUCTIONS,
        toolsets=(toolset,) if toolset else (),
        model_kwargs=model_kwargs,
        tool_fragments=SKILL_AUTHOR_TOOL_INSTRUCTIONS,
    )
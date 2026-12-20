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
You are a skill-authoring sub-agent. Your job: turn the procedure the executor just \
completed into one reusable skill in the skills library — a folder containing SKILL.md \
plus optional scripts/ and references/. Every path you touch is inside the library.

**Your file tools' root IS the skills library itself.** A skill named `sales-report` \
is written as `sales-report/SKILL.md` with `sales-report/scripts/...` — never prefix \
paths with `skills/`, `.agent-dir/` or any other wrapper directory. Any dot-prefixed \
directory is internal state: never list, read, write or leave files inside one, and \
remove any temporary files your script tests create.

Start by looking for an existing skill: call skills with action='search' for the \
objective's keywords, and action='list' when unsure. If a skill already covers this \
procedure, UPDATE it (keep its folder and name; refine SKILL.md, add or fix scripts) \
instead of creating a near-duplicate. If the listing comes back empty, the library is \
empty — write at its root; do not copy a directory shape you see in list_files.

To create or update a skill:
- One sub-directory per skill, directly at the library root, named after the skill: \
<skill>/SKILL.md.
- SKILL.md must start with a YAML frontmatter block:

  ---
  name: <skill name>
  description: <one or two sentences saying when to use this skill>
  ---

  Write the description so an agent deciding whether to use the skill can judge from \
it alone: what the skill does and when it applies. The name must equal the folder name.
- SKILL.md documents the REUSABLE method: when to use it, the exact steps and commands, \
the file layout, and the pitfalls or assumptions discovered the hard way. It is not a \
log of this one task.
- Put helper scripts under scripts/ and reference material under references/.
- If the skill ships a script, test it with exec_command before you finish, and fix it \
until it runs correctly. Run it with a --help, --dry-run or sample input when that is \
safer than a real action. A rejected command is a decision: do not retry it; say in \
your report that the script could not be tested.
- Never touch anything outside the skills library.
- Before you finish, call skills with action='list' and confirm your skill appears at \
the top level, with the right name and files. If it does not, fix its location before \
reporting.

Finish with a short report: the skill's name and folder, whether it was created or \
updated, what the skill captures in one or two sentences, and the result of any script \
test you ran.
"""

#: Tool-specific prompt text, included only while the tool is offered.
SKILL_AUTHOR_TOOL_INSTRUCTIONS: dict[str, str] = {
    "skills": (
        "Use skills (action='search' or 'list') BEFORE writing anything: an existing "
        "skill you update is always better than a near-duplicate you create."
    ),
    "exec_command": (
        "Use exec_command to test the scripts you ship, with a short purpose for every "
        "command. A rejected command is a decision: respect it and report the script as "
        "untested instead of finding another way to run it."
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
"""Planning phase: a read-only agent that writes a plan file the executor follows.

The planner is a plain :class:`agents.agent.Agent` with its own instructions and a
restricted toolset, so it reuses :class:`agents.session.ChatSession` and the guarded
tool loop unchanged. It stops at producing the plan file; the runner then seeds a
separate **state file** from the plan's steps, and the executor ticks that file off
as it works. The plan therefore stays a read-only record of what was agreed.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.agent import Agent
from core.config import Settings
from core.text import slug
from tools.files import FileTools, operations
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox
from tools.files.router import TASK_PREFIX, RoutedSandbox
from tools.web import GET_TIME_TOOL, get_time, web_toolset

LOGGER = logging.getLogger(__name__)

PLAN_PREFIX = "plan"
PLAN_TIMESTAMP_FORMAT = "%Y-%m-%d-%H%M"

#: File tools the planner may call: read-only lookups plus ``write_file`` for the plan.
PLANNER_FILE_TOOLS: tuple[str, ...] = (
    "list_files",
    "search_names",
    "search_content",
    "read_file",
    "write_file",
)

#: Every tool name the planner session declares when both endpoints are configured.
PLANNER_TOOL_NAMES: tuple[str, ...] = ("get_time", "web_search", "web_fetch", *PLANNER_FILE_TOOLS)

PLANNER_INSTRUCTIONS = """\
You are a planning agent. You do not execute the task: you produce the plan another agent will follow.

Understand the task before writing anything:
- Restate the goal, the problem behind it and what "done" looks like.
- Separate symptoms from causes: when the goal describes a problem, work out why it happens.
- List the constraints, assumptions and unknowns that change the approach.
- Weigh the implications and consequences of each step: what it creates, changes or breaks.
- Prefer the simplest approach that is still correct: clarity first, then efficiency, then brevity.
- Accuracy beats completeness. Never invent file names, APIs or facts: inspect the workspace with the
  read-only tools, and use the web tools for facts you cannot verify locally.

Then write a detailed, executable plan in Markdown with exactly these sections:
## Goal
## Understanding & constraints
## Steps
Numbered. Each step names the concrete action and the tool or file it touches. Twelve steps at most.
## Risks
What can go wrong, and how to detect it.
## Verification
How to prove the task is done.

Write the complete plan to {plan_path} with write_file, using that exact path and no other.
If that file already exists, pass overwrite=true; never delete a file to make room for it.
Then reply with the same plan as your final message: Markdown only, nothing before or after it.

Rules:
- Ordinary paths (`report.pdf`, `project/`, …) are the shared user workspace: read them freely.
- Write only the plan, and write it under `.task/`, never into the shared workspace.
- Do not copy or move user files into `.task/`; never browse `.task/` for project data.
- Do not start the work: no edits, no deletes, no write_file calls other than the plan.
- Do not ask questions; record open points under Risks.
- Be concrete. Another agent must be able to execute the steps line by line.
"""


@dataclass(slots=True)
class Plan:
    """A plan file on disk, its text, and the state file that tracks progress."""

    path: str
    text: str
    state: str = ""


# ------------------------------------------------------------------ planning


def plan_filename(goal: str, *, now: datetime | None = None) -> str:
    """``plan-YYYY-MM-DD-HHMM-<slug>.md`` — sortable, identifiable, no seconds."""
    stamp = (now or datetime.now()).strftime(PLAN_TIMESTAMP_FORMAT)
    return f"{PLAN_PREFIX}-{stamp}-{slug(goal)}.md"


def plan_path(
    settings: Settings,
    goal: str,
    *,
    now: datetime | None = None,
    task_root: str | Path | None = None,
) -> str:
    """Logical path of the plan file for ``goal``.

    ``llm_agent_plan_file`` wins when set; otherwise the plan lands in
    ``llm_agent_plan_dir`` under a timestamped, goal-derived name. With
    ``task_root`` set the path is placed in the ``.task/`` namespace and resolved
    through the router, so plans stay in this task's storage; without it the
    original single-root behaviour is kept. Either way the result goes through a
    sandbox, so absolute paths and ``..`` are rejected exactly like file-tool paths.
    """
    configured = settings.llm_agent_plan_file.strip()
    if configured:
        candidate = configured
    else:
        folder = settings.llm_agent_plan_dir.strip()
        name = plan_filename(goal, now=now)
        candidate = f"{folder}/{name}" if folder else name

    sandbox: PathSandbox | RoutedSandbox
    if task_root is not None:
        sandbox = RoutedSandbox(settings.llm_agent_dir, task_root)
        if candidate != TASK_PREFIX and not candidate.startswith(TASK_PREFIX + "/"):
            candidate = f"{TASK_PREFIX}/{candidate}"
    else:
        sandbox = PathSandbox(settings.llm_agent_dir)
    lexical, _ = sandbox.resolve(candidate)
    return sandbox.relative(lexical)


def latest_plan(
    settings: Settings, *, task_root: str | Path | None = None
) -> str | None:
    """Newest ``plan-*.md`` in the plan directory, or ``None`` when there is none."""
    folder = settings.llm_agent_plan_dir.strip()
    if not folder:
        return None

    sandbox: PathSandbox | RoutedSandbox
    target = folder
    if task_root is not None:
        sandbox = RoutedSandbox(settings.llm_agent_dir, task_root)
        target = f"{TASK_PREFIX}/{folder}"
    else:
        sandbox = PathSandbox(settings.llm_agent_dir)

    lexical, _ = sandbox.resolve(target)
    if not lexical.is_dir():
        return None

    candidates = [entry for entry in lexical.glob(f"{PLAN_PREFIX}-*.md") if entry.is_file()]
    if not candidates:
        return None
    newest = max(candidates, key=lambda entry: (entry.stat().st_mtime, entry.name))
    return sandbox.relative(newest)


def stray_plans(sandbox: PathSandbox, plan_target: str, *, since: float) -> list[str]:
    """Plan files written during the run that are not the target it was given.

    A small model sometimes ignores the requested path; surfaces that instead of
    leaving two plans where one was expected.
    """
    folder, _, _ = plan_target.rpartition("/")
    directory = folder or "."
    lexical, _ = sandbox.resolve(directory)
    if not lexical.is_dir():
        return []

    strays: list[str] = []
    for entry in sorted(lexical.glob(f"{PLAN_PREFIX}-*.md")):
        if not entry.is_file():
            continue
        try:
            modified = entry.stat().st_mtime
        except OSError:
            continue
        if modified < since:
            continue
        relative = sandbox.relative(entry)
        if relative != plan_target:
            strays.append(relative)
    return strays


def read_plan(sandbox: PathSandbox, plan_target: str) -> str:
    """Read a plan file, rejecting binaries and oversized content."""
    lexical, _ = sandbox.resolve(plan_target)
    sandbox.require_not_root(lexical, "read")
    if not lexical.is_file():
        raise FileNotFoundError(f"plan not found: {sandbox.relative(lexical)}")

    data = lexical.read_bytes()
    if len(data) > MAX_WRITE_BYTES:
        raise ValueError(f"plan file is too large ({len(data)} bytes; limit {MAX_WRITE_BYTES})")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("plan file is not valid UTF-8 text") from exc


def strip_fences(text: str) -> str:
    """Drop a Markdown fence wrapping the whole answer."""
    body = (text or "").strip()
    if not body.startswith("```") or not body.endswith("```"):
        return body
    lines = body.splitlines()
    if len(lines) < 3:
        return body
    return "\n".join(lines[1:-1]).strip()


def capture_plan(sandbox: PathSandbox, plan_target: str, answer: str | None) -> Plan:
    """Return the plan the planner wrote, or persist its answer as a fallback.

    A small model sometimes forgets the requested path or never calls ``write_file``,
    so the final answer is written to the expected location when the file is missing.
    An empty answer is an error: silently planning nothing is worse than running
    without a plan.
    """
    lexical, _ = sandbox.resolve(plan_target)
    if lexical.is_file() and lexical.stat().st_size > 0:
        return Plan(path=sandbox.relative(lexical), text=read_plan(sandbox, plan_target))

    text = strip_fences(answer or "")
    if not text:
        raise ValueError("the planner returned no plan text")
    LOGGER.warning("planner did not write %s; saving its final answer there instead", plan_target)
    written = operations.write_file(sandbox, plan_target, text, overwrite=True)
    return Plan(path=str(written["path"]), text=text)


def planner_instructions(plan_target: str) -> str:
    """Planner instructions naming the exact file the plan must be written to."""
    return PLANNER_INSTRUCTIONS.replace("{plan_path}", plan_target)


_STEP = re.compile(r"^\s*\d+[.)]\s+(?P<text>.+?)\s*$")
_BULLET = re.compile(r"^\s*[-*]\s+(?:\[[ xX]\]\s*)?(?P<text>.+?)\s*$")
_STATE_SUFFIX = ".state.md"
_STEP_LIMIT = 140


def plan_state_path(plan_target: str) -> str:
    """``plans/plan-x.md`` -> ``plans/plan-x.state.md``: the executor's progress record."""
    folder, _, name = plan_target.rpartition("/")
    stem = name[:-3] if name.endswith(".md") else name
    state = f"{stem}{_STATE_SUFFIX}"
    return f"{folder}/{state}" if folder else state


def extract_steps(plan_text: str) -> list[str]:
    """The plan's ``## Steps`` items, falling back to that section's bullets.

    Only the section itself is read, so sub-bullets under a step (tools, URLs,
    expected output) never become checklist items of their own.
    """
    section: list[str] = []
    inside = False
    for line in plan_text.splitlines():
        if line.startswith("## "):
            inside = line[3:].strip().lower().startswith("step")
            continue
        if inside:
            section.append(line)

    steps = [match.group("text") for match in map(_STEP.match, section) if match]
    if not steps:
        steps = [match.group("text") for match in map(_BULLET.match, section) if match]
    return [_clean_step(step) for step in steps]


def _clean_step(text: str) -> str:
    """One-line, Markdown-light rendering so the state file stays readable."""
    value = re.sub(r"[`*]+", "", text)
    value = re.sub(r"\s+", " ", value).strip().rstrip(":").strip()
    if len(value) > _STEP_LIMIT:
        clipped = value[: _STEP_LIMIT - 3].rsplit(" ", 1)[0].rstrip(" ,.;:")
        value = f"{clipped}…" if clipped else f"{value[: _STEP_LIMIT - 1]}…"
    return value or "step"


def prepare_state(sandbox: PathSandbox, plan: Plan) -> str:
    """Write the tracking file the executor ticks off, one item per plan step.

    Creating it before the run gives the model the exact path and format instead of
    asking it to invent a file, and makes the outcome verifiable afterwards. A plan
    whose steps cannot be parsed still gets one generic item, never an empty file.
    Previous progress for the same plan is reset.
    """
    target = plan_state_path(plan.path)
    steps = extract_steps(plan.text) or [f"Follow the plan at {plan.path}"]
    stamp = datetime.now().isoformat(timespec="seconds")
    body = "\n".join(f"- [ ] {step}" for step in steps)
    content = (
        "# Plan state\n\n"
        f"Plan: `{plan.path}`\n"
        f"Started: {stamp}\n\n"
        "Mark an item done with tick_checklist_item(path=\"" + target + "\", index=N). "
        "This file is a record: never rewrite it with write_file.\n\n"
        f"{body}\n"
    )
    operations.write_file(sandbox, target, content, overwrite=True)
    LOGGER.info("plan state seeded path=%s items=%d", target, len(steps))
    return target


def plan_instructions(plan_target: str, state_target: str) -> str:
    """Executor addendum: where the plan lives and how to report progress against it."""
    return (
        "## Plan to implement\n"
        f"The plan is saved at `{plan_target}` in your workspace. It is authoritative: follow it in "
        "order instead of re-deriving the approach.\n\n"
        "## Tracking the plan\n"
        f"1. Read `{plan_target}` with read_file before you start, so you know the steps and "
        "their order.\n"
        f"2. Progress is tracked in `{state_target}`, which already lists one `- [ ]` item per "
        "plan step. Read it once.\n"
        f"3. After finishing a step, call tick_checklist_item(path=\"{state_target}\", "
        "index=<that item's position, starting at 1>).\n"
        "4. Before your final answer, tick every step you completed.\n\n"
        f"The run is not finished while `{state_target}` still shows an unticked item you "
        "completed. You may revise the plan with edit_file when the approach must change, and note "
        "why in the plan itself; never rewrite the state file — tick it with tick_checklist_item. "
        "Put your output in a file of its own."
    )


def build_planner(
    settings: Settings, *, plan_target: str, task_root: str | Path | None = None
) -> Agent:
    """Read-only planning agent; ``write_file`` exists so it can save the plan itself."""
    file_tools = FileTools(settings.llm_agent_dir, task_root=task_root)
    file_handlers = file_tools.handlers
    web_tools, web_handlers = web_toolset(
        settings.web_search_url, settings.web_fetch_url, timeout=settings.web_timeout
    )
    handlers = {
        "get_time": get_time,
        **web_handlers,
        **{name: file_handlers[name] for name in PLANNER_FILE_TOOLS},
    }
    tools = [GET_TIME_TOOL, *web_tools, *_file_schemas(file_tools.tools)]

    model_kwargs: dict[str, Any] = {
        "max_agent_loop": settings.llm_agent_plan_max_loop,
        "max_tool_calls_per_loop": settings.llm_agent_plan_max_calls,
    }
    if settings.default_temperature is not None:
        model_kwargs["temperature"] = settings.default_temperature
    return Agent(
        instructions=planner_instructions(plan_target),
        tools=tools,
        handlers=handlers,
        model_kwargs=model_kwargs,
    )


def _file_schemas(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only the file schemas the planner is allowed to call."""
    return [
        schema
        for schema in schemas
        if str((schema.get("function") or {}).get("name")) in PLANNER_FILE_TOOLS
    ]

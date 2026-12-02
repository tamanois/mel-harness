"""Command-line entry point for the ``agents`` layer.

Runs a goal to completion with the guarded tool loop, or an interactive
multi-turn session. Configuration and CLI flags come from :class:`core.config.Settings`
only (no separate argument parser).

Usage:
    .venv/bin/python cli/run_agent.py --llm-agent-goal "What's the weather in Lisbon, and the time?"
    .venv/bin/python cli/run_agent.py --llm-agent-goal "Create notes.txt containing hello, then read it back."
    .venv/bin/python cli/run_agent.py --llm-agent-goal "Summarise Hamlet" --llm-agent-tools false
    .venv/bin/python cli/run_agent.py --llm-agent-interactive true
    .venv/bin/python cli/run_agent.py --llm-agent-goal "..." --llm-agent-verbose-loop true
    .venv/bin/python cli/run_agent.py --llm-agent-goal "..." --llm-agent-plan-mode only
    .venv/bin/python cli/run_agent.py --llm-agent-goal "..." --llm-agent-plan-mode auto
    .venv/bin/python cli/run_agent.py --llm-agent-goal "..." --llm-agent-plan-mode existing
"""

from __future__ import annotations

import logging
import posixpath
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import Agent, ChatSession, RunResult, RunStatus  # noqa: E402
from agents import planner  # noqa: E402
from agents.evidence import EvidenceSink  # noqa: E402
from agents.journal import Journal  # noqa: E402
from agents.memory import MemoryStore  # noqa: E402
from client.llm_client import LLMClient  # noqa: E402
from client.tool_loop import LoopProgress  # noqa: E402
from core import run_log  # noqa: E402
from core.config import Settings, planner_settings  # noqa: E402
from core.logging_setup import configure_logging  # noqa: E402
from core.metrics import format_duration, format_usage  # noqa: E402
from tools.files import FileTools  # noqa: E402
from tools.files.checklist import CHECKLIST_TOOL, checklist_status, tick_checklist_item  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from tools.investigate import INVESTIGATE_TOOL, investigate  # noqa: E402
from tools.memory import MEMORY_TOOL, memory  # noqa: E402
from tools.web import (
    GET_TIME_TOOL, get_time,
    WEB_FETCH_TOOL, web_fetch,
    WEB_SEARCH_TOOL, web_search,
)  # noqa: E402

DEFAULT_INSTRUCTIONS = (
    "You are an autonomous agent. Use the available tools to accomplish the task, "
    "adapt when a tool fails, and stop only when the task is done. "
    "When asked for actual information or that you may not know, look on the web using the web_search and web_fetch tools. "
    "When getting result from web search, never answer directly from the search results, fetch the content of the at least top two results before summarizing. "
    "File tools operate only on paths relative to the agent workspace; never attempt absolute paths or paths outside it. "
    "Use search_names/search_content to locate files or information before opening files. "
    "Use read_file before edit_file, and prefer edit_file for targeted line changes instead of rewriting the whole file. "
    "Record durable findings, decisions and open questions with the memory tool as you learn them, "
    "and read the working memory back when you need context you may have lost. "
    "Finish with a concise report of the result."
)

TOOLS: list[dict[str, Any]] = [GET_TIME_TOOL, WEB_SEARCH_TOOL, WEB_FETCH_TOOL]
HANDLERS: dict[str, Any] = {"get_time": get_time, "web_search": web_search, "web_fetch": web_fetch}

#: Read-only file tools a delegated investigation may use.
SUBAGENT_FILE_TOOLS: tuple[str, ...] = ("list_files", "search_names", "search_content", "read_file")

SUBAGENT_INSTRUCTIONS = (
    "You are an investigation sub-agent. Answer the objective using only read-only tools: "
    "list_files, search_names, search_content, read_file, web_search and web_fetch. "
    "Read the sources you need instead of guessing. Reply in short sections: '## Findings' as "
    "bullets, and '## Open questions' as bullets when something is unresolved. Cite the file path "
    "or evidence id for each finding. Do not edit or create files."
)

LOGGER = logging.getLogger(run_log.RUN_LOGGER)


# --------------------------------------------------------------------- wiring


def _investigator(
    settings: Settings, file_tools: FileTools, evidence: EvidenceSink
) -> Callable[[str], str]:
    """A runner that answers an objective with a fresh, read-only sub-agent."""
    tools = [
        schema
        for schema in file_tools.tools
        if str((schema.get("function") or {}).get("name")) in SUBAGENT_FILE_TOOLS
    ]
    tools.extend([WEB_SEARCH_TOOL, WEB_FETCH_TOOL])
    handlers: dict[str, Any] = {name: file_tools.handlers[name] for name in SUBAGENT_FILE_TOOLS}
    handlers["web_search"] = web_search
    handlers["web_fetch"] = partial(web_fetch, _sink=evidence.persist)

    model_kwargs: dict[str, Any] = {
        "max_agent_loop": settings.llm_agent_subagent_max_loop,
        "max_tool_calls_per_loop": settings.llm_agent_subagent_max_calls,
    }
    if settings.default_temperature is not None:
        model_kwargs["temperature"] = settings.default_temperature
    agent = Agent(
        instructions=SUBAGENT_INSTRUCTIONS,
        tools=tools,
        handlers=handlers,
        model_kwargs=model_kwargs,
    )

    def run(prompt: str) -> str:
        # A fresh session per investigation keeps the parent context isolated.
        return ChatSession(LLMClient(settings), agent).send(prompt).text or ""

    return run


def build_agent(
    settings: Settings,
    tools: list | None,
    *,
    extra_instructions: str = "",
    protected_paths: tuple[str, ...] = (),
    context_notes: tuple[str, ...] = (),
    memory_store: MemoryStore | None = None,
) -> Agent:
    """Build the :class:`Agent` from :class:`Settings` and the enabled tool schemas.

    ``extra_instructions`` is appended to the resolved instructions; the planning
    phase uses it to inject the plan workflow. ``protected_paths`` are files the
    executor must never rewrite (the plan and its state file).
    """
    all_tools = None
    handlers = None
    if tools:
        file_tools = FileTools(settings.llm_agent_dir)
        evidence = EvidenceSink(file_tools.sandbox, settings.llm_agent_evidence_dir)
        all_tools = [*tools, *file_tools.tools]
        handlers = {**HANDLERS, **file_tools.handlers}
        # Persist every fetched payload and return a bounded preview plus its path,
        # so a page survives context elision and can be re-read with read_file.
        handlers["web_fetch"] = partial(web_fetch, _sink=evidence.persist)
        if memory_store is not None:
            all_tools.append(MEMORY_TOOL)
            handlers["memory"] = partial(memory, memory_store)
            runner = _investigator(settings, file_tools, evidence)
            all_tools.append(INVESTIGATE_TOOL)
            handlers["investigate"] = partial(investigate, runner, memory_store)
        if extra_instructions:
            # A plan is in play: offer the deterministic checklist tool instead of
            # making the model compute edit_file line numbers by hand.
            all_tools.append(CHECKLIST_TOOL)
            handlers["tick_checklist_item"] = partial(tick_checklist_item, file_tools.sandbox)
        for name in ("write_file", "edit_file"):
            handlers[name] = _protect(handlers[name], name, protected_paths)

    instructions = settings.llm_agent_instructions or DEFAULT_INSTRUCTIONS
    if extra_instructions:
        instructions = f"{instructions}\n\n{extra_instructions}"

    model_kwargs: dict[str, Any] = {
        "max_agent_loop": settings.max_agent_loop,
        "max_tool_calls_per_loop": settings.max_tool_calls_per_loop,
    }
    if settings.llm_agent_max_seconds is not None:
        model_kwargs["max_seconds"] = settings.llm_agent_max_seconds
    if settings.default_temperature is not None:
        model_kwargs["temperature"] = settings.default_temperature
    return Agent(
        instructions=instructions,
        tools=all_tools,
        handlers=handlers,
        model_kwargs=model_kwargs,
        context_notes=context_notes,
    )


def build_session(
    settings: Settings,
    *,
    verbose_loop: bool | None = None,
    extra_instructions: str = "",
    protected_paths: tuple[str, ...] = (),
    context_notes: tuple[str, ...] = (),
    journal: Callable[[dict[str, Any]], None] | None = None,
    memory_store: MemoryStore | None = None,
    on_compaction: Callable[[str], None] | None = None,
) -> ChatSession:
    """Build the client, agent and session, wiring per-loop output when enabled."""
    show_loop = settings.llm_agent_verbose_loop if verbose_loop is None else verbose_loop
    tools = TOOLS if settings.llm_agent_tools else None
    return ChatSession(
        LLMClient(settings),
        build_agent(
            settings,
            tools,
            extra_instructions=extra_instructions,
            protected_paths=protected_paths,
            context_notes=context_notes,
            memory_store=memory_store,
        ),
        on_loop=_print_loop if show_loop else None,
        journal=journal,
        on_compaction=on_compaction,
    )


def build_planner_session(
    settings: Settings,
    plan_target: str,
    *,
    verbose_loop: bool | None = None,
) -> ChatSession:
    """Planner session: its own client (own model/base/key) over a read-only toolset."""
    show_loop = settings.llm_agent_verbose_loop if verbose_loop is None else verbose_loop
    return ChatSession(
        LLMClient(planner_settings(settings)),
        planner.build_planner(settings, plan_target=plan_target),
        on_loop=_print_loop if show_loop else None,
    )


# ------------------------------------------------------------------- reporting


def _loop_header(progress: LoopProgress) -> str:
    """One aligned line: loop position, duration, tokens and the tools it used."""
    usage = progress.usage
    tools = ", ".join(progress.tool_names) if progress.tool_names else "none"
    return (
        f"── loop {progress.iteration}/{progress.limit}"
        f" ── {format_duration(progress.elapsed_ms / 1000)}"
        f" (total {format_duration(progress.total_elapsed_ms / 1000)})"
        f" ── {usage.get('total_tokens', '?')} tokens"
        f" ({usage.get('prompt_tokens', '?')} in / {usage.get('completion_tokens', '?')} out)"
        f" ── tools: {tools}"
    )


def _print_loop(progress: LoopProgress) -> None:
    """Print one loop block: a metrics header, its message, then a blank line.

    The final turn carries the answer, which :func:`_report` prints once the run
    finishes; repeating it here would show the same text twice.
    """
    print(_loop_header(progress))
    if progress.tool_names:
        text = (progress.text or "").strip()
        if text:
            print("\n".join(f"   {line}".rstrip() for line in text.splitlines()))
        else:
            print("   (no message — the model only called a tool)")
    print()


def _elapsed_label(run: RunResult) -> str:
    if run.elapsed_ms is None:
        return "?"
    return format_duration(run.elapsed_ms / 1000)


def _report(run: RunResult, *, show_text: bool = True) -> None:
    """Print the end-of-run metrics, then the answer and any stop reason."""
    parts = [
        f"[{run.status.value}]",
        f"iterations={run.iterations}",
        f"tool_calls={run.tool_calls_made}",
        f"elapsed={_elapsed_label(run)}",
    ]
    if run.usage:
        parts.append(f"tokens({format_usage(run.usage)})")
    if run.compactions:
        parts.append(f"compactions={run.compactions}")
    print(" ".join(parts))
    if show_text and run.text:
        print(run.text)
    if run.stop_reason:
        print(f"stop_reason={run.stop_reason}")
    if run.error:
        print(f"error={run.error}")


def _result_fields(run: RunResult) -> dict[str, Any]:
    """Footer fields for the log: the same numbers the console report shows."""
    fields: dict[str, Any] = {
        "iterations": run.iterations,
        "tool_calls": run.tool_calls_made,
        "elapsed": _elapsed_label(run),
    }
    if run.usage:
        fields["tokens"] = format_usage(run.usage)
    if run.compactions:
        fields["compactions"] = run.compactions
    if run.stop_reason:
        fields["stop_reason"] = run.stop_reason
    if run.error:
        fields["error"] = run.error
    return fields


def _run_fields(
    settings: Settings,
    *,
    model: str | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    return {
        "model": model or settings.model_name,
        "api_base": api_base or settings.api_base or settings.llm_host,
        "tools": settings.llm_agent_tools,
        "max_agent_loop": settings.max_agent_loop,
        "max_tool_calls_per_loop": settings.max_tool_calls_per_loop,
    }


def _plan_fields(settings: Settings) -> dict[str, Any]:
    """Plan banner fields: the planner's model plus its own, separate budgets."""
    planner_config = planner_settings(settings)
    return {
        "model": planner_config.model_name,
        "api_base": planner_config.api_base or planner_config.llm_host,
        "tools": True,
        "max_agent_loop": settings.llm_agent_plan_max_loop,
        "max_tool_calls_per_loop": settings.llm_agent_plan_max_calls,
    }


def _same_path(path: str, protected: tuple[str, ...]) -> bool:
    """Compare workspace-relative paths after normalising ``.`` and ``..``."""
    candidate = posixpath.normpath(path.strip())
    return any(candidate == posixpath.normpath(item.strip()) for item in protected)


def _protect(handler: Any, tool: str, protected: tuple[str, ...]) -> Any:
    """Refuse to let ``tool`` rewrite the plan or its state file.

    A small model does not reliably follow a "do not overwrite this file" rule, and
    losing the plan mid-run kills the checklist, so the rule is enforced here and
    returned to the model as a normal tool error.
    """
    if not protected:
        return handler

    def guarded(**arguments: Any) -> Any:
        path = arguments.get("path")
        if isinstance(path, str) and _same_path(path, protected):
            raise ValueError(
                f"{tool} may not modify {path!r}: it is this run's plan or state record. "
                "Report progress with tick_checklist_item instead, and put your output in its "
                "own file."
            )
        return handler(**arguments)

    return guarded


def _turn(
    session: ChatSession,
    text: str,
    *,
    label: str,
    fields: dict[str, Any],
) -> RunResult:
    """Run one turn bracketed by a log header and footer, returning its result."""
    banner = run_log.start_run(LOGGER, label=label, prompt=text, fields=fields)
    run = session.send(text)
    run_log.finish_run(LOGGER, banner, status=run.status.value, fields=_result_fields(run))
    return run


# -------------------------------------------------------------------- planning


def _plan_phase(
    settings: Settings,
    goal: str,
    *,
    report_text: bool,
) -> tuple[RunResult | None, planner.Plan | None]:
    """Run the planner and resolve its plan file.

    The plan is ``None`` when planning failed or produced nothing usable: a broken
    plan phase must not fail an otherwise viable run, so the caller continues
    without one and logs the degradation.
    """
    try:
        target = planner.plan_path(settings, goal)
    except ValueError as exc:
        print(f"error: invalid plan path: {exc}", file=sys.stderr)
        return None, None

    sandbox = PathSandbox(settings.llm_agent_dir)
    session = build_planner_session(settings, target)
    started = time.time()
    run = _turn(session, goal, label="plan", fields=_plan_fields(settings))
    _report(run, show_text=report_text)

    if run.status is not RunStatus.COMPLETED:
        LOGGER.warning("plan phase ended status=%s; continuing without a plan", run.status.value)
        print("warning: planning failed, continuing without a plan")
        return run, None

    try:
        plan = planner.capture_plan(sandbox, target, run.text)
    except (OSError, ValueError) as exc:
        LOGGER.warning("plan phase produced no usable plan: %s", exc)
        print(f"warning: no usable plan ({exc}); continuing without one")
        return run, None

    strays = planner.stray_plans(sandbox, target, since=started)
    if strays:
        LOGGER.warning("plan phase wrote unexpected plan file(s): %s", strays)
        print(f"warning: the planner also wrote {', '.join(strays)}")

    print(f"plan saved to {plan.path}")
    return run, plan


def _load_existing_plan(settings: Settings) -> planner.Plan | None:
    """Load the plan named by ``llm_agent_plan_file``, else the newest one on disk."""
    sandbox = PathSandbox(settings.llm_agent_dir)
    target = settings.llm_agent_plan_file.strip() or planner.latest_plan(settings)
    if not target:
        print(
            f"error: no plan file found in {settings.llm_agent_plan_dir!r}; "
            "run once with --llm-agent-plan-mode only",
            file=sys.stderr,
        )
        return None

    try:
        text = planner.read_plan(sandbox, target)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read plan {target!r}: {exc}", file=sys.stderr)
        return None
    if not text.strip():
        print(f"error: plan file {target!r} is empty", file=sys.stderr)
        return None

    LOGGER.info("using existing plan %s", target)
    print(f"using existing plan {target}")
    return planner.Plan(path=target, text=text)


def _report_plan_status(settings: Settings, plan: planner.Plan) -> None:
    """Report progress read from the state file, so a lazy model cannot fake it."""
    if not plan.state:
        return
    done, total = checklist_status(PathSandbox(settings.llm_agent_dir), plan.state)
    if not total:
        return
    line = f"plan status: {done}/{total} steps ticked ({plan.state})"
    print(line)
    LOGGER.info("%s", line)


def _report_total(phases: list[tuple[str, RunResult]]) -> None:
    """One line for the whole multi-phase run; each phase already reported its own."""
    elapsed = 0.0
    parts: list[str] = []
    for name, phase_run in phases:
        parts.append(f"{name}={_elapsed_label(phase_run)}")
        if phase_run.elapsed_ms is None:
            print(f"total elapsed=? ({' '.join(parts)})")
            return
        elapsed += phase_run.elapsed_ms

    line = f"total elapsed={format_duration(elapsed / 1000)} ({' '.join(parts)})"
    print(line)
    LOGGER.info("%s", line)


def _journal_observer(
    settings: Settings, sandbox: PathSandbox
) -> Callable[[dict[str, Any]], None] | None:
    """One append-only journal per run; disabled when the directory is empty."""
    directory = settings.llm_agent_journal_dir.strip()
    if not directory:
        return None
    journal = Journal(sandbox, directory)
    LOGGER.info("journal %s", journal.path)
    return journal.append


def _run_goal(settings: Settings, fields: dict[str, Any]) -> int:
    """Run the configured goal, honouring the planning mode."""
    goal = settings.llm_agent_goal or ""
    mode = settings.llm_agent_plan_mode
    sandbox = PathSandbox(settings.llm_agent_dir)
    journal = _journal_observer(settings, sandbox)
    memory_store = MemoryStore(sandbox, settings.llm_agent_memory_dir) if settings.llm_agent_tools else None
    compaction = memory_store.record_checkpoint if memory_store is not None else None
    notes: list[str] = ["Re-read files rather than reasoning from memory."]
    if memory_store is not None:
        notes.append(f"Working memory: {memory_store.view_path}")
        notes.append(f"Evidence: {settings.llm_agent_evidence_dir}/")

    if mode == "off":
        run = _turn(
            build_session(
                settings,
                journal=journal,
                memory_store=memory_store,
                on_compaction=compaction,
                context_notes=tuple(notes),
            ),
            goal,
            label="goal",
            fields=fields,
        )
        _report(run)
        return 0 if run.status is RunStatus.COMPLETED else 1

    plan: planner.Plan | None
    plan_run: RunResult | None = None
    if mode == "existing":
        plan = _load_existing_plan(settings)
        if plan is None:
            return 2
    else:
        plan_run, plan = _plan_phase(settings, goal, report_text=mode == "only")
        if mode == "only":
            if plan is None:
                return 1
            print(
                "reuse it with: --llm-agent-plan-mode existing "
                f"--llm-agent-plan-file {plan.path}"
            )
            return 0

    protected: tuple[str, ...] = ()
    extra = ""
    if plan is not None:
        sandbox = PathSandbox(settings.llm_agent_dir)
        plan.state = planner.prepare_state(sandbox, plan)
        print(f"plan state {plan.state}")
        extra = planner.plan_instructions(plan.path, plan.state)
        # The plan may be revised; only the append-only state record is protected.
        protected = (plan.state,)
        notes.extend([f"Authoritative plan: {plan.path}", f"Live progress: {plan.state}"])

    run = _turn(
        build_session(
            settings,
            extra_instructions=extra,
            protected_paths=protected,
            context_notes=tuple(notes),
            journal=journal,
            memory_store=memory_store,
            on_compaction=compaction,
        ),
        goal,
        label="goal",
        fields=fields,
    )
    _report(run)

    if plan is not None:
        _report_plan_status(settings, plan)

    phases: list[tuple[str, RunResult]] = []
    if plan_run is not None:
        phases.append(("plan", plan_run))
    phases.append(("goal", run))
    if len(phases) > 1:
        _report_total(phases)

    return 0 if run.status is RunStatus.COMPLETED else 1


def _interactive(
    session: ChatSession,
    *,
    fields: dict[str, Any],
    initial: str | None = None,
) -> int:
    if initial:
        _report(_turn(session, initial, label="interactive", fields=fields))
    print("Interactive agent. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            line = input("You: ")
        except EOFError:
            print()
            return 0
        if line.strip().lower() in {"exit", "quit"}:
            return 0
        _report(_turn(session, line, label="interactive", fields=fields))


def main() -> int:
    settings = Settings()
    configure_logging(settings)
    fields = _run_fields(settings)

    if settings.llm_agent_interactive:
        if settings.llm_agent_plan_mode != "off":
            LOGGER.warning(
                "llm_agent_plan_mode=%s is ignored in interactive mode",
                settings.llm_agent_plan_mode,
            )
        sandbox = PathSandbox(settings.llm_agent_dir)
        journal = _journal_observer(settings, sandbox)
        memory_store = (
            MemoryStore(sandbox, settings.llm_agent_memory_dir) if settings.llm_agent_tools else None
        )
        return _interactive(
            build_session(
                settings,
                journal=journal,
                memory_store=memory_store,
                on_compaction=memory_store.record_checkpoint if memory_store else None,
            ),
            fields=fields,
            initial=settings.llm_agent_goal,
        )

    if settings.llm_agent_goal is None:
        print("error: set --llm-agent-goal or --llm-agent-interactive true", file=sys.stderr)
        return 2

    return _run_goal(settings, fields)


if __name__ == "__main__":
    sys.exit(main())

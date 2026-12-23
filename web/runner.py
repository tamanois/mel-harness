"""The event-emitting run of one agent task, driven from the web server.

:class:`Runner` is the web-shaped lifecycle of a CLI goal run: it reuses the same
building blocks — ``build_agent`` for the executor, ``resolve_task`` for the task
layout, ``_plan_phase`` for the planner, ``_reconcile``/``_task_review`` for the
closing audit, ``run_log`` for the invocation record, ``agents.checkpoint`` for the
durable snapshot and ``agents.journal`` for the per-run transcript — but emits
:mod:`web.events` instead of printing, and takes run control from thread-safe
commands (pause / resume / inject / stop) instead of a ``RunControl`` on stdin.

The phase sequence mirrors :func:`cli.run_agent._run_goal`: plan (fresh per plan
mode, or reused/replanned on resume), the executor goal turn, then the closing
reconcile or task review; ``review_only`` runs just the audit of an existing task.
Exec approvals ride :class:`web.approvals.WebApprover`, so a command the agent
wants to run appears as an approval card in the browser instead of a terminal
prompt. The CLI helpers print to stdout (phase banners, ``_report`` lines);
:mod:`web.worker` redirects that stdout into the worker log, so the event stream
on the real stdout stays clean.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import ChatSession, RunResult, RunStatus  # noqa: E402
from agents import checkpoint, planner  # noqa: E402
from agents.journal import Journal, read_journal  # noqa: E402
from agents.memory import MemoryStore  # noqa: E402
from agents.tasks import (  # noqa: E402
    bind_plan_to_manifest,
    bind_workspace,
    read_task_manifest,
    resolve_task,
    runs_dir,
    runtime_relative,
    update_task_manifest,
)
from client.llm_client import LLMClient  # noqa: E402
from client.tool_loop import Compaction, LoopProgress, TurnControl  # noqa: E402
# The CLI owns the phase machinery and the executor builder; the Runner imports
# them so there is exactly one way a plan or an executor gets assembled.
from cli.run_agent import (  # noqa: E402
    CONTINUE_PROMPT,
    _checkpoint_observer,
    _first_turn,
    _global_memory,
    _load_existing_plan,
    _plan_phase,
    _plan_sandbox,
    _reconcile,
    _skills,
    _task_review,
    _with_checkpoint_summary,
    build_agent,
)
from core import run_log  # noqa: E402
from core.config import Settings  # noqa: E402
from tools.files.checklist import checklist_progress  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from web import events  # noqa: E402
from web.approvals import WebApprover, normalize_decision  # noqa: E402

LOGGER = logging.getLogger("web.runner")

#: The goal source the task manifest records for web-initiated runs.
GOAL_SOURCE = "web"

#: The plan modes that plan before executing (``off`` runs the goal directly).
_PLANNING_MODES = ("only", "auto")

#: Content cap for a single ``transcript`` event's text; the full message stays in
#: the journal and the merged task transcript serves it.
TRANSCRIPT_EVENT_MAX_CHARS = 20_000


class Runner:
    """Runs one task's goal turn to completion or a stop, emitting events as it goes.

    ``pause`` checkpoints and ends the current loop honestly; ``resume``
    continues it with its real accounting (the tool loop's ``carry``);
    ``inject`` adds user direction at the next assistant-turn boundary;
    ``stop`` cancels at the next boundary, wakes a paused run immediately and
    denies any approval card still waiting. The plan and audit phases run under
    their own bounded budgets and are not pausable mid-phase.
    """

    def __init__(self, settings: Settings, emit: Callable[[dict[str, Any]], None]) -> None:
        self._settings = settings
        self._emit = emit
        self._lock = threading.Lock()
        self._pending: list[str] = []
        self._paused = False
        self._stop = False
        self._resumed = threading.Event()
        self._approvals = WebApprover(emit)
        #: The sandbox and state target that read this run's plan checklist.
        self._plan_sandbox: Any = None
        self._plan_state = ""
        # The last checklist snapshot emitted, so a tick event carries changes only.
        self._last_checklist = (-1, -1)
        # The run's own objects, for the always-emitted finish event.
        self._session: ChatSession | None = None
        self._run: RunResult | None = None
        # True when this run's first user turn carries the resume orientation prefix
        # (the legacy fallback), so the journal entry is tagged for the UI to fold.
        self._orientation_tag = False
        self.task_id = ""
        self.run_id = ""

    # ---------------------------------------------------------------- wire commands

    def pause(self) -> None:
        """Ask the run to checkpoint and stop at the next turn boundary."""
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        """Clear the pause and wake a paused run."""
        with self._lock:
            self._paused = False
        self._resumed.set()

    def stop(self) -> None:
        """Cancel at the next boundary, or wake a paused run to cancel now."""
        with self._lock:
            self._stop = True
        self._resumed.set()
        # A stop is an explicit no: never leave a card waiting on a stopping run.
        self._approvals.cancel_all()

    def inject(self, text: str) -> None:
        """Queue user direction; it lands as a user turn at the next boundary.

        A user message on a paused run is the instruction to continue, so an
        injection also clears the pause (auto-resume) and wakes the loop.
        """
        if text.strip():
            with self._lock:
                self._pending.append(text)
                was_paused = self._paused
                self._paused = False
            if was_paused:
                self._resumed.set()

    def resolve_approval(self, nonce: str, decision: str) -> bool:
        """Land one approval decision on a waiting card; ``False`` when unknown."""
        return self._approvals.resolve(nonce, normalize_decision(decision))

    def _control(self) -> TurnControl | None:
        """One control poll, made at every assistant-turn boundary by the loop."""
        with self._lock:
            if self._stop:
                return TurnControl(action="stop")
            if self._paused:
                # Injected messages stay queued until the run resumes.
                return TurnControl(action="pause")
            if self._pending:
                messages = tuple(self._pending)
                self._pending.clear()
                return TurnControl(action="continue", messages=messages)
        return None

    # ---------------------------------------------------------------------- run

    def run(
        self,
        goal: str,
        *,
        task_id: str = "",
        resume: bool = False,
        replan: bool = False,
        review_only: bool = False,
    ) -> str:
        """Run the goal (or continuation) to completion or a stop; returns the status.

        The status is ``completed``, ``stopped``, ``failed`` or ``aborted``; a
        :class:`web.events` ``run_finished`` event always closes the run, even
        when the task could not be resolved.
        """
        settings = self._settings
        try:
            layout = resolve_task(
                settings,
                goal,
                resume=resume or review_only,
                task_id=task_id.strip(),
                goal_source=GOAL_SOURCE,
            )
        except ValueError as exc:
            self._emit(
                events.event(events.KIND_RUN_FINISHED, "", status="failed", error=str(exc))
            )
            return "failed"
        self.task_id = layout.task_id
        workspace_settings = bind_workspace(settings, layout)
        # A resumed run gets the same orientation the CLI gives it: the manifest
        # keeps the verbatim goal, prior runs' journals say what already happened,
        # and the prior run record names how the last run ended. Read before this
        # run's own record and journal exist, so the orientation never describes
        # the one that is starting.
        manifest = read_task_manifest(layout) if (resume or review_only) else None
        container_sandbox = PathSandbox(settings.llm_agent_dir)
        journal_directory = (
            runtime_relative(layout, settings.llm_agent_journal_dir)
            if settings.llm_agent_journal_dir.strip()
            else ""
        )
        prior_messages = (
            read_journal(container_sandbox, journal_directory)
            if (resume or review_only)
            else []
        )
        prior_run = run_log.latest_record(runs_dir(layout)) if (resume or review_only) else None
        goal_text = goal.strip() or (
            (manifest.goal if manifest is not None and manifest.goal else "")
            if (resume or review_only)
            else ""
        )
        # Cold resume: the task's context pointer names the checkpoint this run
        # continues from. When it carries a conversation, the checkpoint IS the
        # context — no journal-orientation intro is prepended.
        resume_checkpoint: checkpoint.Checkpoint | None = None
        if resume and not review_only:
            context = checkpoint.read_task_context(layout.runtime)
            if context and context.get("run_id"):
                loaded = checkpoint.load_checkpoint(layout.runtime, context["run_id"])
                if loaded is not None and loaded.history:
                    resume_checkpoint = loaded
        if resume_checkpoint is not None:
            # The stored conversation already contains the original goal, so a
            # goal-empty resume means "continue", not "re-issue the goal".
            first_turn = goal.strip() or CONTINUE_PROMPT
            self._orientation_tag = False
        else:
            self._orientation_tag = bool(resume and not review_only)
            first_turn = _first_turn(
                goal_text or CONTINUE_PROMPT,
                resume=resume,
                task_id=layout.task_id,
                prior_messages=prior_messages,
                has_plan=bool(manifest and manifest.plan_file),
                goal=manifest.goal if resume and manifest is not None else "",
                last_run=prior_run,
            )
        record = run_log.start_record(
            runs_dir(layout),
            task_id=layout.task_id,
            label="web",
            prompt=goal_text,
            fields={
                "resume": resume,
                "replan": replan,
                "review_only": review_only,
                "plan_mode": str(settings.llm_agent_plan_mode),
                "task_reviewer_mode": str(settings.llm_agent_task_reviewer_mode),
                "goal_source": GOAL_SOURCE,
            },
        )
        self.run_id = record.run_id
        self._approvals.run_id = record.run_id
        self._emit(
            events.event(
                events.KIND_RUN_STARTED,
                self.run_id,
                task_id=layout.task_id,
                goal=goal_text,
            )
        )
        # The durable checkpoint outlives the worker: a paused run's snapshot is
        # what a cold web resume reads back.
        run_checkpoint = checkpoint.RunCheckpoint(
            layout.runtime, run_id=record.run_id, task_id=layout.task_id
        )
        if resume_checkpoint is not None:
            # A later compaction keeps the recovered knowledge of the previous run.
            run_checkpoint.summary = resume_checkpoint.summary
            run_checkpoint.plan_file = resume_checkpoint.plan_file
            run_checkpoint.plan_state = resume_checkpoint.plan_state
        # The per-run transcript is the journal, keyed by run id so the server can
        # serve a session's full conversation after the worker has exited.
        journal = (
            Journal(
                container_sandbox,
                journal_directory,
                stamp=record.run_id,
                run_id=record.run_id,
                task_id=layout.task_id,
            )
            if journal_directory
            else None
        )
        memory_store: MemoryStore | None = None
        notes = ["Re-read files rather than reasoning from memory."]
        global_memory = None
        skills = None
        if settings.llm_agent_tools:
            memory_store = MemoryStore(
                container_sandbox,
                runtime_relative(layout, settings.llm_agent_task_memory_dir),
            )
            notes.append(f"Evidence: .task/{settings.llm_agent_evidence_dir}/")
            global_memory = _global_memory(settings)
            skills = _skills(settings)
        compaction = _with_checkpoint_summary(
            _checkpoint_observer(memory_store), run_checkpoint.observer()
        )
        record_fields: dict[str, Any] = {}
        status = "failed"
        error = ""
        started = time.monotonic()
        try:
            status = self._execute(
                workspace_settings,
                layout,
                goal_text,
                resume=resume,
                replan=replan,
                review_only=review_only,
                resume_checkpoint=resume_checkpoint,
                manifest=manifest,
                journal=journal,
                journal_directory=journal_directory,
                container_sandbox=container_sandbox,
                memory_store=memory_store,
                global_memory=global_memory,
                skills=skills,
                compaction=compaction,
                run_checkpoint=run_checkpoint,
                record_fields=record_fields,
                first_turn=first_turn,
                notes=notes,
            )
            if status == "failed" and not error and self._run is not None:
                # The loop reported a failed turn instead of raising: surface its
                # own message in the run_finished event.
                error = str(self._run.error or self._run.text or "")
        except Exception as exc:  # noqa: BLE001 - the run must always report honestly
            status = "failed"
            error = str(exc)
            LOGGER.exception("web run crashed")
        finally:
            if journal is not None:
                journal.finish(status)
            run_log.finish_record(record, status=status, fields=record_fields)
            update_task_manifest(layout, latest_run=record.run_id)
            if self._session is not None:
                # Whatever ended the run, its last conversation snapshot is on disk.
                run_checkpoint.save(self._session, status)
                # The pointer is written last, so a crash mid-save leaves the
                # previous run's checkpoint as the resume point, never a torn one.
                checkpoint.write_task_context(
                    layout.runtime,
                    run_id=record.run_id,
                    status=status,
                    summary=run_checkpoint.summary,
                )
            self._emit(
                events.event(
                    events.KIND_RUN_FINISHED,
                    self.run_id,
                    task_id=layout.task_id,
                    status=status,
                    error=error,
                    text=(self._run.text or "") if self._run is not None else "",
                    iterations=self._run.iterations if self._run is not None else 0,
                    tool_calls_made=self._run.tool_calls_made if self._run is not None else 0,
                    elapsed_ms=self._run.elapsed_ms
                    if self._run is not None and self._run.elapsed_ms is not None
                    else (time.monotonic() - started) * 1000,
                    usage=dict(self._run.usage) if self._run is not None else {},
                    prefill_tokens_per_second=(
                        self._run.prefill_tokens_per_second if self._run is not None else None
                    ),
                    decode_tokens_per_second=(
                        self._run.decode_tokens_per_second if self._run is not None else None
                    ),
                )
            )
        return status

    # -------------------------------------------------------------------- phases

    def _execute(
        self,
        settings: Settings,
        layout: Any,
        goal: str,
        *,
        resume: bool,
        replan: bool,
        review_only: bool,
        resume_checkpoint: checkpoint.Checkpoint | None = None,
        manifest: Any,
        journal: Journal | None,
        journal_directory: str,
        container_sandbox: PathSandbox,
        memory_store: MemoryStore | None,
        global_memory: Any,
        skills: Any,
        compaction: Callable[[str], None],
        run_checkpoint: Any,
        record_fields: dict[str, Any],
        first_turn: str,
        notes: list[str],
    ) -> str:
        """The CLI's phase sequence, web-shaped; returns the run status."""
        mode = str(settings.llm_agent_plan_mode)
        plan: planner.Plan | None = None

        # --- plan resolution (resume and review-only reuse the task's plan, never invent one)
        if resume or review_only:
            plan = _load_existing_plan(
                settings,
                task_root=layout.storage,
                target=manifest.plan_file if manifest is not None else "",
            )
            if plan is not None:
                plan.state = planner.plan_state_path(plan.path)
                if resume and replan:
                    base = plan
                    _, plan = self._run_plan_phase(
                        settings,
                        goal,
                        task_root=layout.storage,
                        target=base.path,
                        base=base,
                        global_memory=global_memory,
                        skills=skills,
                    )
                    if plan is None:
                        LOGGER.warning("replan failed; continuing with the existing plan")
                        plan = base
                elif resume and mode in _PLANNING_MODES:
                    LOGGER.warning(
                        "plan mode %s ignored while resuming: reusing the existing plan", mode
                    )
            elif mode == "existing" and resume:
                self._fail("this task has no plan to continue")
                return "failed"
        if plan is None and not (resume or review_only) and mode == "existing":
            plan = _load_existing_plan(
                settings,
                task_root=layout.storage,
                target=manifest.plan_file if manifest is not None else "",
            )
            if plan is None:
                self._fail("no plan file found; start with plan mode auto or only")
                return "failed"
        plan_run: RunResult | None = None
        if plan is None and not (resume or review_only) and mode in _PLANNING_MODES and goal.strip():
            plan_run, plan = self._run_plan_phase(
                settings,
                goal,
                task_root=layout.storage,
                global_memory=global_memory,
                skills=skills,
            )
            if plan is None and mode == "only":
                self._fail("the plan phase produced no usable plan")
                return "failed"

        # --- plan-only run: the plan is the whole job (parity with mode=only)
        if plan is not None and mode == "only" and not (resume or review_only):
            # Seed the progress file here too: the manifest binds its path, so the
            # plan panel reads real steps instead of a missing state file.
            self._bind_plan_state(settings, layout, plan)
            bind_plan_to_manifest(layout, plan.path, plan.state)
            record_fields.update(plan_file=plan.path, plan_state=plan.state)
            # The planner's own run is what the finished event reports.
            self._run = plan_run
            return "completed"

        if plan is not None:
            self._bind_plan_state(settings, layout, plan)
            bind_plan_to_manifest(layout, plan.path, plan.state)
            record_fields.update(plan_file=plan.path, plan_state=plan.state)

        # --- review-only: the audit is the whole job, without a goal turn
        if review_only:
            if plan is None:
                self._fail("nothing to review: this task has no plan")
                return "failed"
            self._emit(
                events.event(
                    events.KIND_LOG,
                    self.run_id,
                    level="info",
                    text="review-only run: verifying the plan without a new goal turn",
                )
            )
            review_session: ChatSession | None = None
            if str(settings.llm_agent_task_reviewer_mode) == "fix":
                # Fix mode needs an executor to continue the work: build one without the
                # goal turn, so the reviewer's feedback lands on a session with the plan
                # in view (CLI parity).
                review_session = self._executor_session(
                    settings,
                    layout,
                    plan,
                    goal=goal,
                    notes=notes,
                    memory_store=memory_store,
                    global_memory=global_memory,
                    skills=skills,
                    journal_append=self._journal_sink(journal),
                    compaction=compaction,
                )
                self._session = review_session
            return self._closing_audit(
                review_session,
                settings,
                plan,
                task_root=layout.storage,
                goal=goal,
                memory_store=memory_store,
                global_memory=global_memory,
                skills=skills,
                evidence_messages=journal_directory
                and read_journal(container_sandbox, journal_directory)
                or [],
                journal_append=self._journal_sink(journal),
            )

        # --- executor session (the pausable, injectable core)
        append_entry = self._journal_sink(journal)
        session = self._executor_session(
            settings,
            layout,
            plan,
            goal=goal,
            notes=notes,
            memory_store=memory_store,
            global_memory=global_memory,
            skills=skills,
            journal_append=append_entry,
            compaction=compaction,
        )
        self._session = session
        if resume_checkpoint is not None:
            self._restore_context(session, settings, resume_checkpoint, notes=notes)
        run_checkpoint.save(session, "running")
        if append_entry is not None:
            entry: dict[str, Any] = {"role": "user", "content": first_turn}
            if self._orientation_tag:
                entry["meta"] = {"kind": "orientation"}
            append_entry(entry)
        self._emit_phase("goal", "started")
        run = session.send(first_turn)
        self._run = run
        interrupted = False
        while run.stop_reason == "paused":
            run_checkpoint.save(session, "paused")
            self._emit(
                events.event(
                    events.KIND_RUN_PAUSED,
                    self.run_id,
                    task_id=layout.task_id,
                    iterations=run.iterations,
                    tool_calls_made=run.tool_calls_made,
                )
            )
            self._resumed.wait()
            self._resumed.clear()
            if self._stop:
                # The stop woke the paused run: cancel now, never continue.
                interrupted = True
                break
            continued = session.continue_turn()
            if continued is None:
                # Nothing pending to continue: the pause raced completion.
                break
            run = continued
        if append_entry is not None and run.text is not None:
            append_entry({"role": "assistant", "content": run.text})
        if append_entry is not None and run.status is RunStatus.FAILED and run.error:
            # A failed turn explains itself in the transcript so the reason
            # survives a reload instead of a bare red status pill.
            append_entry(
                {
                    "role": "assistant",
                    "content": str(run.error),
                    "meta": {"kind": "run_error"},
                }
            )
        if interrupted or run.stop_reason == "cancelled":
            self._emit_phase("goal", "stopped")
            status = "stopped"
            self._emit(
                events.event(events.KIND_RUN_STOPPED, self.run_id, task_id=layout.task_id)
            )
        elif run.status is RunStatus.COMPLETED:
            self._emit_phase("goal", "completed")
            status = "completed"
            if not self._stop:
                # --- closing audit: reconcile, or the task reviewer when configured
                status = self._closing_audit(
                    session,
                    settings,
                    plan,
                    task_root=layout.storage,
                    goal=goal,
                    memory_store=memory_store,
                    global_memory=global_memory,
                    skills=skills,
                    journal_append=append_entry,
                )
        else:
            self._emit_phase("goal", run.status.value)
            status = run.status.value
        return status

    def _run_plan_phase(
        self,
        settings: Settings,
        goal: str,
        *,
        task_root: Any,
        target: str | None = None,
        base: planner.Plan | None = None,
        global_memory: Any = None,
        skills: Any = None,
    ) -> tuple[RunResult | None, planner.Plan | None]:
        """One ``phase``-branded planner run, streaming its turns as events."""
        self._emit_phase("plan", "started")
        try:
            result, plan = _plan_phase(
                settings,
                goal,
                report_text=False,
                task_root=task_root,
                target=target,
                base=base,
                global_memory=global_memory,
                skills=skills,
                on_loop=self._on_loop,
                on_message=self._on_message,
            )
        except Exception as exc:  # noqa: BLE001 - a broken plan phase degrades, never fails
            LOGGER.exception("plan phase crashed")
            self._emit_phase("plan", "failed", error=str(exc))
            return None, None
        self._emit_phase(
            "plan",
            "completed" if result is not None and result.status is RunStatus.COMPLETED else "failed",
            text=(result.text or "") if result is not None else "",
        )
        return result, plan

    def _closing_audit(
        self,
        session: ChatSession | None,
        settings: Settings,
        plan: planner.Plan | None,
        *,
        task_root: Any,
        goal: str = "",
        memory_store: MemoryStore | None = None,
        global_memory: Any = None,
        skills: Any = None,
        evidence_messages: list[Mapping[str, Any]] | None = None,
        journal_append: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        """Reconcile or task-review a completed plan run; never changes ``completed``.

        The closing audit reports honestly but does not fail the run: a broken
        reviewer falls back to the deterministic reconciliation exactly like the
        CLI, so the status the goal turn earned is the status the run reports.
        """
        if plan is None:
            return "completed"
        reviewer_mode = str(settings.llm_agent_task_reviewer_mode)
        fields = {
            "task_id": self.task_id,
            "tools": True,
            "max_agent_loop": settings.max_agent_loop,
            "max_tool_calls_per_loop": settings.max_tool_calls_per_loop,
        }
        try:
            if reviewer_mode == "off":
                if session is None:
                    self._emit(
                        events.event(
                            events.KIND_LOG,
                            self.run_id,
                            level="warning",
                            text="closing audit skipped: the task reviewer is off",
                        )
                    )
                    return "completed"
                self._emit_phase("reconcile", "started")
                reconciled = _reconcile(
                    session,
                    settings,
                    plan,
                    task_root=task_root,
                    fields=fields,
                )
                self._journal_audit(
                    journal_append, reconciled, kind="reconcile", label="Reconciliation"
                )
                self._emit_phase("reconcile", "completed")
            else:
                if session is None and reviewer_mode == "fix":
                    # Fix mode feeds findings back to an executor: with no session
                    # there is nothing to remediate, so it degrades to a plain review.
                    reviewer_mode = "review"
                self._emit_phase("task-review", "started")
                audit_runs = _task_review(
                    session,
                    settings,
                    plan,
                    task_root=task_root,
                    fields=fields,
                    memory_store=memory_store,
                    global_memory=global_memory,
                    skills=skills,
                    evidence_messages=evidence_messages,
                    goal=goal,
                    on_loop=self._on_loop,
                    on_message=self._on_message,
                )
                self._emit_phase("task-review", "completed")
                for review_label, review in audit_runs:
                    self._journal_audit(
                        journal_append, review, kind="task_review", label=review_label
                    )
                if session is None and audit_runs:
                    # A review-only audit is the whole run: report its own accounting.
                    self._run = audit_runs[-1][1]
        except Exception as exc:  # noqa: BLE001 - the audit reports, never fails the run
            LOGGER.exception("closing audit failed")
            self._emit(
                events.event(
                    events.KIND_LOG,
                    self.run_id,
                    level="warning",
                    text=f"closing audit failed: {exc}",
                )
            )
        self._emit_checklist_tick(force=True)
        return "completed"

    # --------------------------------------------------------- journal → stream

    def _journal_sink(
        self, journal: Journal | None
    ) -> Callable[[dict[str, Any]], None] | None:
        """The journal's append, plus a live ``transcript`` event per entry.

        The journal stays the durable record; the event is what the chat view
        renders while the run is live. Oversized content is truncated for the
        event only — the journal always keeps the full entry.
        """
        if journal is None:
            return None

        def append(entry: dict[str, Any]) -> None:
            journal.append(entry)
            content = str(entry.get("content") or "")
            truncated = len(content) > TRANSCRIPT_EVENT_MAX_CHARS
            self._emit(
                events.event(
                    events.KIND_TRANSCRIPT,
                    self.run_id,
                    role=str(entry.get("role") or "assistant"),
                    content=(
                        content[:TRANSCRIPT_EVENT_MAX_CHARS] if truncated else content
                    ),
                    tool_calls=entry.get("tool_calls"),
                    tool_call_id=entry.get("tool_call_id") or "",
                    meta=entry.get("meta") or {},
                    truncated=truncated,
                )
            )

        return append

    def _journal_audit(
        self,
        journal_append: Callable[[dict[str, Any]], None] | None,
        run: RunResult | None,
        *,
        kind: str,
        label: str,
    ) -> None:
        """Mirror a reconciliation/review answer into the transcript, honestly labelled."""
        if journal_append is None or run is None or not (run.text or "").strip():
            return
        journal_append(
            {
                "role": "assistant",
                "content": run.text or "",
                "meta": {"kind": kind, "label": label},
            }
        )

    # ------------------------------------------------------------- cold resume

    def _restore_context(
        self,
        session: ChatSession,
        settings: Settings,
        stored: checkpoint.Checkpoint,
        *,
        notes: list[str],
    ) -> None:
        """Adopt a stored checkpoint's conversation into this run's session.

        Compaction-aware: an over-budget transcript is collapsed around the
        checkpoint summary instead of replayed in full. A failure here degrades
        to a fresh turn (the orientation path the CLI knows) rather than killing
        the run — the journal and manifest still carry the task's identity.
        """
        try:
            result = checkpoint.rebuild_resume(
                stored,
                limit=int(settings.llm_context_tokens),
                ratio=float(settings.llm_context_compact_ratio),
                keep_last=int(settings.llm_context_keep_last),
                notes=tuple(notes),
            )
        except Exception as exc:  # noqa: BLE001 - a broken snapshot must never fail the run
            LOGGER.exception("cold resume: checkpoint rebuild failed")
            self._emit(
                events.event(
                    events.KIND_LOG,
                    self.run_id,
                    level="warning",
                    text=f"cold resume failed, starting fresh: {exc}",
                )
            )
            return
        session.replace_history(result.messages, usage=result.prompt_usage)
        self._emit(
            events.event(
                events.KIND_LOG,
                self.run_id,
                level="info",
                text=(
                    f"restored conversation from checkpoint run={stored.run_id} "
                    f"({len(result.messages)} messages"
                    f"{', compacted' if result.compacted else ''})"
                ),
            )
        )

    def _bind_plan_state(self, settings: Settings, layout: Any, plan: planner.Plan) -> None:
        """Seed the plan state file and remember the sandbox that reads it."""
        sandbox = _plan_sandbox(settings, layout.storage)
        plan.state = planner.prepare_state(sandbox, plan)
        self._plan_sandbox = sandbox
        self._plan_state = plan.state
        self._last_checklist = (-1, -1)

    def _executor_session(
        self,
        settings: Settings,
        layout: Any,
        plan: planner.Plan | None,
        *,
        goal: str,
        notes: list[str],
        memory_store: MemoryStore | None,
        global_memory: Any,
        skills: Any,
        journal_append: Callable[[dict[str, Any]], None] | None,
        compaction: Callable[[str], None],
    ) -> ChatSession:
        """Build the executor's session, with the plan addendum when a plan exists."""
        protected: tuple[str, ...] = ()
        extra = ""
        state_target = ""
        if plan is not None:
            done, total, next_step = planner.plan_progress(self._plan_sandbox, plan.state)
            extra = planner.plan_instructions(
                plan.path, plan.state, done=done, total=total, next_step=next_step
            )
            state_target = plan.state
            # The plan may be revised; only the append-only state record is protected.
            protected = (plan.state,)
            notes.extend([f"Authoritative plan: {plan.path}", f"Live progress: {plan.state}"])
            self._emit_checklist_tick(force=True)
        return ChatSession(
            LLMClient(settings),
            build_agent(
                settings,
                extra_instructions=extra,
                protected_paths=protected,
                state_target=state_target,
                context_notes=tuple(notes),
                memory_store=memory_store,
                global_memory=global_memory,
                skills=skills,
                task_root=layout.storage,
                runtime_root=layout.runtime,
                goal=goal,
                prompt=self._approvals.ask,
            ),
            on_loop=self._on_loop,
            on_message=self._on_message,
            on_compaction=compaction,
            on_compaction_event=self._on_compaction_event,
            control=self._control,
            journal=journal_append,
        )

    def _fail(self, message: str) -> None:
        """Report one failure reason; the single run_finished event closes the run."""
        LOGGER.warning("web run failed: %s", message)
        self._emit(
            events.event(
                events.KIND_LOG,
                self.run_id,
                level="warning",
                text=message,
            )
        )

    # ---------------------------------------------------------------- observers

    def _emit_phase(self, label: str, status: str, **fields: Any) -> None:
        self._emit(
            events.event(
                events.KIND_PHASE,
                self.run_id,
                label=label,
                status=status,
                **fields,
            )
        )

    def _emit_checklist_tick(self, *, force: bool = False) -> bool:
        """Re-read the plan state file and emit one tick event when it changed."""
        if not self._plan_state or self._plan_sandbox is None:
            return False
        try:
            progress = checklist_progress(self._plan_sandbox, self._plan_state)
        except (OSError, ValueError):
            return False
        done = int(progress.get("checked", 0))
        total = int(progress.get("items", 0))
        if not total:
            # No steps to report: a zero-count tick would only confuse the panel.
            return False
        if not force and (done, total) == self._last_checklist:
            return False
        self._last_checklist = (done, total)
        self._emit(
            events.event(
                events.KIND_CHECKLIST_TICK,
                self.run_id,
                steps_total=total,
                steps_done=done,
                next_text=progress.get("next_text") or "",
            )
        )
        return True

    def _on_loop(self, progress: LoopProgress) -> None:
        self._emit(
            events.event(
                events.KIND_LOOP,
                self.run_id,
                iteration=progress.iteration,
                limit=progress.limit,
                elapsed_ms=progress.elapsed_ms,
                total_elapsed_ms=progress.total_elapsed_ms,
                usage=progress.usage,
                cumulative_usage=progress.cumulative_usage,
                tool_names=list(progress.tool_names),
                text=progress.text,
                context_tokens=progress.context_tokens,
                context_source=progress.context_source,
                context_limit=progress.context_limit,
            )
        )
        self._emit_checklist_tick()

    def _on_message(self, text: str, tool_names: Any) -> None:
        self._emit(
            events.event(
                events.KIND_MESSAGE,
                self.run_id,
                text=text,
                tool_names=list(tool_names),
            )
        )

    def _on_compaction_event(self, compaction: Compaction) -> None:
        kind = (
            events.KIND_COMPACTION_START
            if compaction.phase == "start"
            else events.KIND_COMPACTION_FINISH
        )
        self._emit(
            events.event(
                kind,
                self.run_id,
                before=compaction.before,
                after=compaction.after,
                source=compaction.source,
                limit=compaction.limit,
                ratio=compaction.ratio,
                elapsed_ms=compaction.elapsed_ms,
                messages_before=compaction.messages_before,
                messages_after=compaction.messages_after,
                checkpoint=compaction.checkpoint,
                applied=compaction.applied,
            )
        )


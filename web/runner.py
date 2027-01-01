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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import ChatSession, RunResult, RunStatus  # noqa: E402
from agents import checkpoint, planner  # noqa: E402
from agents import summary as summary_agent  # noqa: E402
from agents.journal import Journal, REVIEWER_SCOPE, read_journal  # noqa: E402
from agents.jobs import JobStore  # noqa: E402
from agents.memory import MemoryStore  # noqa: E402
from agents.session import SessionTotals  # noqa: E402
from agents.tasks import (  # noqa: E402
    bind_plan_to_manifest,
    bind_workspace,
    read_task_manifest,
    resolve_task,
    runs_dir,
    runtime_relative,
    update_task_manifest,
    STORAGE_DIR,
    TASKS_DIR,
)
from client.llm_client import LLMClient  # noqa: E402
from client.tool_loop import (  # noqa: E402
    Compaction,
    LoopProgress,
    TurnControl,
    TurnMessage,
    stop_control,
)
# The CLI owns the phase machinery and the executor builder; the Runner imports
# them so there is exactly one way a plan or an executor gets assembled.
from cli.run_agent import (  # noqa: E402
    CONTINUE_PROMPT,
    _checkpoint_observer,
    _first_turn,
    _generate_plan_questions,
    _generate_plan_summary,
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
from core import notify, run_log  # noqa: E402
from core.cancel import CancelScope  # noqa: E402
from core.config import Settings  # noqa: E402
from core.metrics import token_totals  # noqa: E402
from tools.files.checklist import checklist_progress  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from web import events, uploads  # noqa: E402
from web.approvals import WebApprover, normalize_decision  # noqa: E402
from web.plan_questions import PlanQuestioner  # noqa: E402

LOGGER = logging.getLogger("web.runner")

#: The goal source the task manifest records for web-initiated runs.
GOAL_SOURCE = "web"

#: The plan modes that plan before executing (``off`` runs the goal directly).
_PLANNING_MODES = ("only", "auto")

#: Content cap for a single ``transcript`` event's text; the full message stays in
#: the journal and the merged task transcript serves it.
TRANSCRIPT_EVENT_MAX_CHARS = 20_000

#: The wire log vocabulary mapped to logging levels for :meth:`Runner._log`.
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _with_note(text: str, note: str) -> str:
    """Join the user's text and an attachment pointer note, dropping empty parts."""
    parts = [part.strip() for part in (text, note) if part and part.strip()]
    return "\n\n".join(parts)


class _PlanDocumentHold:
    """Buffers the planner's final plan document until the plan stops changing.

    Planner tool turns and guard notices stream straight through; only the entry
    tagged ``meta.kind == "plan"`` with ``meta.final`` — the document the chat
    renders as the plan card — is held. The shell releases the winning entry after
    interactive refinement and the summary call, so the browser never shows a
    draft revision or an un-summarized full plan before the final one is ready.
    """

    def __init__(self, sink: Callable[[Mapping[str, Any]], None]) -> None:
        self._sink = sink
        self._held: list[dict[str, Any]] = []

    def __call__(self, entry: Mapping[str, Any]) -> None:
        meta = entry.get("meta")
        if isinstance(meta, Mapping) and meta.get("kind") == "plan" and meta.get("final"):
            self._held.append(dict(entry))
            return
        self._sink(entry)

    def take(self, attempts: Sequence[str]) -> Mapping[str, Any] | None:
        """Drop the held documents and return the newest from ``attempts``."""
        wanted = set(attempts)
        chosen: Mapping[str, Any] | None = None
        for entry in reversed(self._held):
            meta = entry.get("meta")
            attempt = str(meta.get("attempt") or "") if isinstance(meta, Mapping) else ""
            if attempt in wanted:
                chosen = entry
                break
        self._held.clear()
        return chosen

    def release(self, entry: Mapping[str, Any] | None) -> None:
        """Emit a taken plan document (if any) to the real sink."""
        if entry is not None:
            self._sink(entry)

    def drop(self) -> None:
        self._held.clear()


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
        self._pending: list[tuple[str, tuple[str, ...]]] = []
        self._paused = False
        self._cancel = CancelScope()
        # The side-effect-free control the planner, reviewer and sub-agents poll.
        self._stop_control = stop_control(lambda: self._cancel.cancelled)
        self._resumed = threading.Event()
        self._approvals = WebApprover(emit)
        self._plan_questions = PlanQuestioner(emit)
        #: The sandbox and state target that read this run's plan checklist.
        self._plan_sandbox: Any = None
        self._plan_state = ""
        #: The plan this run resolved (for the completion summary's step context).
        self._plan: planner.Plan | None = None
        # The last checklist snapshot emitted, so a tick event carries changes only.
        self._last_checklist = (-1, -1)
        # Run-wide accounting: one clock and one token total across every phase
        # (plan + goal + reconcile/review), so the top bar never resets per phase.
        self._started = 0.0
        self._usage_total: dict[str, int] = {}
        self._usage_base: dict[str, int] = {}
        self._last_iteration = 0
        self._calls_total = 0
        self._calls_base = 0
        self._goal = ""
        # The run's own objects, for the always-emitted finish event.
        self._session: ChatSession | None = None
        self._run: RunResult | None = None
        # True when this run's first user turn carries the resume orientation prefix
        # (the legacy fallback), so the journal entry is tagged for the UI to fold.
        self._orientation_tag = False
        #: The current run record's fields (updated by phase events for hydration).
        self._record_fields: dict[str, Any] = {}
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
        """Cancel the run now: flag, live work and cards; wake a paused run too."""
        self._cancel.cancel()
        self._resumed.set()
        # A stop is an explicit no: never leave a card waiting on a stopping run.
        self._approvals.cancel_all()
        self._plan_questions.cancel_all()

    def _stop_only(self) -> TurnControl | None:
        """A side-effect-free control for phases that honor a stop but not pause/inject."""
        return self._stop_control()

    def _run_elapsed_ms(self) -> float:
        """Whole-run wall clock from the moment :meth:`run` started."""
        if not self._started:
            return 0.0
        return (time.monotonic() - self._started) * 1000.0

    def _combine_usage(self, progress: LoopProgress) -> dict[str, int]:
        """The run-wide token total: everything before this loop plus this loop so far.

        Each tool loop restarts its own ``cumulative_usage`` at zero, so a fresh loop
        (iteration 1) freezes the accumulated total as the new base; iterations of the
        same loop (and a pause/resume carry, which continues the iteration count) add
        onto that base.
        """
        if progress.iteration <= 1:
            self._usage_base = dict(self._usage_total)
        combined = dict(self._usage_base)
        for key, value in token_totals(progress.cumulative_usage).items():
            combined[key] = combined.get(key, 0) + value
        self._usage_total = combined
        return dict(combined)

    def _combine_calls(self, progress: LoopProgress) -> int:
        """The run-wide tool-call total: everything before this loop plus this loop."""
        if progress.iteration <= 1:
            self._calls_base = self._calls_total
        self._calls_total = self._calls_base + max(0, int(progress.tool_calls_made or 0))
        return self._calls_total

    def inject(self, text: str, attachments: Sequence[str] = ()) -> None:
        """Queue user direction; it lands as a user turn at the next boundary.

        ``attachments`` are staged upload ids: they are bound into the task's
        storage and named in a pointer block when the turn lands. A user message
        on a paused run is the instruction to continue, so an injection also
        clears the pause (auto-resume) and wakes the loop.
        """
        ids = tuple(str(item).strip() for item in attachments if str(item).strip())
        if text.strip() or ids:
            with self._lock:
                self._pending.append((text, ids))
                was_paused = self._paused
                self._paused = False
            if was_paused:
                self._resumed.set()

    def resolve_approval(self, nonce: str, decision: str) -> bool:
        """Land one approval decision on a waiting card; ``False`` when unknown."""
        return self._approvals.resolve(nonce, normalize_decision(decision))

    def resolve_plan_answers(
        self, nonce: str, answers: Sequence[Mapping[str, Any]]
    ) -> bool:
        """Land the user's answers on a waiting plan-question card."""
        return self._plan_questions.resolve(nonce, answers)

    def _control(self) -> TurnControl | None:
        """One control poll, made at every assistant-turn boundary by the loop."""
        pending: list[tuple[str, tuple[str, ...]]] = []
        with self._lock:
            if self._cancel.cancelled:
                return TurnControl(action="stop")
            if self._paused:
                # Injected messages stay queued until the run resumes.
                return TurnControl(action="pause")
            if self._pending:
                pending = list(self._pending)
                self._pending.clear()
        if not pending:
            return None
        return TurnControl(
            action="continue",
            messages=tuple(self._injected_turn(text, ids) for text, ids in pending),
        )

    def _task_storage(self) -> Path:
        """This task's storage root (the directory addressed as ``.task/``)."""
        return Path(self._settings.llm_agent_dir) / TASKS_DIR / self.task_id / STORAGE_DIR

    def _bind_uploads(self, storage: Path, upload_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Move staged uploads into ``storage/uploads`` and describe the bound files."""
        if not upload_ids:
            return []
        bound = uploads.bind_uploads(self._settings.llm_agent_dir, storage, upload_ids)
        LOGGER.info(
            "attachments bound task=%s count=%d files=%s",
            self.task_id,
            len(bound),
            ", ".join(item.name for item in bound),
        )
        return [item.to_dict() for item in bound]

    def _injected_turn(self, text: str, upload_ids: Sequence[str]) -> TurnMessage:
        """Bind any injected attachments, compose the turn and describe how to show it."""
        bound: list[dict[str, Any]] = []
        if upload_ids:
            try:
                bound = self._bind_uploads(self._task_storage(), upload_ids)
            except Exception as exc:  # noqa: BLE001 - a lost attachment must not kill the run
                LOGGER.warning("injected attachments could not be saved: %s", exc)
        composed = _with_note(text, uploads.attachment_note(bound))
        if composed:
            return TurnMessage(composed, uploads.attachment_meta(bound, text) or None)
        return TurnMessage("(attachment could not be saved)" if upload_ids else text)

    # ---------------------------------------------------------------------- run

    def run(
        self,
        goal: str,
        *,
        task_id: str = "",
        resume: bool = False,
        replan: bool = False,
        review_only: bool = False,
        attachments: Sequence[str] = (),
    ) -> str:
        """Run the goal (or continuation) to completion or a stop; returns the status.

        ``attachments`` are staged upload ids bound into this task's storage once
        the task is resolved; the user turn then names the saved files. The status
        is ``completed``, ``stopped``, ``failed`` or ``aborted``; a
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
        bound: list[dict[str, Any]] = []
        if attachments:
            try:
                bound = self._bind_uploads(layout.storage, attachments)
            except Exception as exc:  # noqa: BLE001 - a lost attachment must not kill the run
                LOGGER.warning("attachments could not be saved: %s", exc)
        note = uploads.attachment_note(bound)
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
        # The planner and the executor's memory query see the attached files too;
        # the manifest keeps the verbatim human goal.
        plan_goal = _with_note(goal_text, note)
        # What the person typed for THIS turn (the manifest goal can be an earlier
        # run's): the chat bubble renders this beside the attachment chips.
        typed_goal = goal.strip()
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
            # goal-empty resume means "continue", not "re-issue the goal" — unless
            # the turn carries an attachment note, which is the turn itself.
            base_turn = goal.strip() or ("" if note else CONTINUE_PROMPT)
            first_turn = _with_note(base_turn, note)
            self._orientation_tag = False
        else:
            self._orientation_tag = bool(resume and not review_only)
            first_turn = _with_note(
                _first_turn(
                    goal_text or ("" if note else CONTINUE_PROMPT),
                    resume=resume,
                    task_id=layout.task_id,
                    prior_messages=prior_messages,
                    has_plan=bool(manifest and manifest.plan_file),
                    goal=manifest.goal if resume and manifest is not None else "",
                    last_run=prior_run,
                ),
                note,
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
        schedule_store = JobStore(settings)
        schedule_origin = {"task_id": layout.task_id, "run_id": record.run_id}
        self._approvals.run_id = record.run_id
        self._plan_questions.run_id = record.run_id
        # A web run notifies through Telegram and the browser — never the desktop
        # channel (the browser tab is the local surface). Off stays a kill switch.
        notifier = notify.build_notifier(settings, desktop=False)
        notifier.thread = layout.task_id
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
        self._started = started
        self._goal = goal_text
        try:
            status = self._execute(
                workspace_settings,
                layout,
                plan_goal,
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
                attachments=bound,
                user_text=typed_goal,
                notes=notes,
                prior_messages=prior_messages,
                schedule_store=schedule_store,
                schedule_origin=schedule_origin,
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
            total_elapsed_ms = (time.monotonic() - started) * 1000.0
            usage_total = dict(self._usage_total) or (
                dict(self._run.usage) if self._run is not None else {}
            )
            iterations_total = self._last_iteration or (
                self._run.iterations if self._run is not None else 0
            )
            tool_calls_total = self._calls_total or (
                self._run.tool_calls_made if self._run is not None else 0
            )
            # The record carries the run-wide totals, so a reload hydrates the same
            # numbers the live run showed (tokens and turn position).
            record_fields.update(
                usage=usage_total,
                iterations=iterations_total,
                tool_calls_made=tool_calls_total,
            )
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
                    iterations=iterations_total,
                    tool_calls_made=tool_calls_total,
                    elapsed_ms=total_elapsed_ms,
                    usage=usage_total,
                    prefill_tokens_per_second=(
                        self._run.prefill_tokens_per_second if self._run is not None else None
                    ),
                    decode_tokens_per_second=(
                        self._run.decode_tokens_per_second if self._run is not None else None
                    ),
                )
            )
            self._notify_outcome(
                notifier, settings, layout.task_id, status, error, total_elapsed_ms
            )
        return status

    def _notify_outcome(
        self,
        notifier: notify.Notifier,
        settings: Settings,
        task_id: str,
        status: str,
        error: str,
        elapsed_ms: float,
    ) -> None:
        """Send the run's outcome notice (completion summary or failure text) and drain it."""
        try:
            final_text = (self._run.text or "") if self._run is not None else ""
            if status == "completed" and notifier.enabled_for(notify.EVENT_COMPLETION):
                summary = summary_agent.completion_summary(
                    settings,
                    status=status,
                    goal=self._goal,
                    final_text=final_text,
                    plan_text=self._plan.text if self._plan is not None else "",
                    progress=self._plan_progress(),
                    error=error,
                )
            else:
                summary = (final_text or error or "").strip()
            notifier.notify(
                notify.outcome_message(task_id, status, elapsed_ms / 1000.0, summary)
            )
            # The worker exits right after the run: drain the queued send first.
            notifier.close()
        except Exception:  # noqa: BLE001 - a notice must never change the run's outcome
            LOGGER.warning("outcome notification failed", exc_info=True)

    def _plan_progress(self) -> tuple[int, int] | None:
        """``(done, total)`` checklist counts of this run's plan, for the summary."""
        if self._plan is None or self._plan_sandbox is None:
            return None
        try:
            progress = checklist_progress(self._plan_sandbox, self._plan.state)
        except (OSError, ValueError):
            return None
        total = int(progress.get("items", 0))
        return (int(progress.get("checked", 0)), total) if total else None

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
        compaction: Callable[[str], None] | None,
        run_checkpoint: Any,
        record_fields: dict[str, Any],
        first_turn: str,
        attachments: Sequence[Mapping[str, Any]] = (),
        user_text: str = "",
        notes: list[str],
        prior_messages: Sequence[Mapping[str, Any]] | None = None,
        schedule_store: Any = None,
        schedule_origin: Mapping[str, Any] | None = None,
    ) -> str:
        """The CLI's phase sequence, web-shaped; returns the run status."""
        append_entry = self._journal_sink(journal)
        self._record_fields = record_fields
        # The user's goal is journaled before planning so the transcript renders the
        # request first, then the planner's activity, the summary and the execution.
        if append_entry is not None and not review_only:
            entry: dict[str, Any] = {"role": "user", "content": first_turn}
            meta: dict[str, Any] = {}
            if self._orientation_tag:
                meta["kind"] = "orientation"
            if attachments:
                # typed text + bound files, so the bubble needs no note parsing;
                # the content itself keeps the pointer note for the model.
                meta.update(uploads.attachment_meta(attachments, user_text))
            if meta:
                entry["meta"] = meta
            append_entry(entry)
        mode = str(settings.llm_agent_plan_mode)
        plan: planner.Plan | None = None
        plan_run: RunResult | None = None
        plan_history = planner.conversation_digest(
            prior_messages or [],
            total_chars=settings.llm_agent_plan_history_chars,
        )

        # --- plan resolution: resume/review-only load the task's plan. A resume picks
        # only/auto (or --replan): the existing plan is revised in place from the plan,
        # the prior conversation and the new goal; otherwise the plan is reused as-is.
        if resume or review_only:
            plan = _load_existing_plan(
                settings,
                task_root=layout.storage,
                target=manifest.plan_file if manifest is not None else "",
            )
            if plan is not None:
                plan.state = planner.plan_state_path(plan.path)
                if resume and (replan or mode in _PLANNING_MODES):
                    base = plan
                    hold = _PlanDocumentHold(append_entry) if append_entry is not None else None
                    plan_sink = hold if hold is not None else None
                    plan_run, revised = self._run_plan_phase(
                        settings,
                        goal,
                        task_root=layout.storage,
                        target=base.path,
                        base=base,
                        history=plan_history,
                        global_memory=global_memory,
                        skills=skills,
                        append_entry=plan_sink,
                    )
                    if self._cancel.cancelled:
                        if hold is not None:
                            hold.release(hold.take(["revise"]))
                        return self._stopped(layout, "plan")
                    if revised is None:
                        LOGGER.warning("plan revision failed; continuing with the existing plan")
                        if hold is not None:
                            hold.drop()
                        plan = base
                    else:
                        plan, refined_again = self._interactive_refine(
                            settings,
                            goal,
                            revised,
                            task_root=layout.storage,
                            global_memory=global_memory,
                            skills=skills,
                            append_entry=plan_sink,
                        )
                        if self._cancel.cancelled:
                            if hold is not None:
                                hold.release(
                                    hold.take(
                                        ["refine", "revise"] if refined_again else ["revise"]
                                    )
                                )
                            return self._stopped(layout, "plan")
                        self._emit_plan_summary(
                            settings,
                            goal,
                            plan,
                            append_entry,
                            revised=True,
                            history=plan_history,
                            previous_plan=base.text,
                            hold=hold,
                            release_attempts=("refine", "revise") if refined_again else ("revise",),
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
        if plan is None and not review_only and mode in _PLANNING_MODES and goal.strip():
            hold = _PlanDocumentHold(append_entry) if append_entry is not None else None
            plan_sink = hold if hold is not None else None
            plan_run, plan = self._run_plan_phase(
                settings,
                goal,
                task_root=layout.storage,
                history=plan_history,
                global_memory=global_memory,
                skills=skills,
                append_entry=plan_sink,
            )
            if self._cancel.cancelled:
                if hold is not None:
                    hold.release(hold.take(["draft"]))
                return self._stopped(layout, "plan")
            if plan is None and mode == "only":
                if hold is not None:
                    hold.drop()
                self._fail("the plan phase produced no usable plan")
                return "failed"
            if plan is not None:
                draft_plan = plan
                plan, refined = self._interactive_refine(
                    settings,
                    goal,
                    plan,
                    task_root=layout.storage,
                    global_memory=global_memory,
                    skills=skills,
                    append_entry=plan_sink,
                )
                if self._cancel.cancelled:
                    if hold is not None:
                        hold.release(hold.take(["refine", "draft"] if refined else ["draft"]))
                    return self._stopped(layout, "plan")
                self._emit_plan_summary(
                    settings,
                    goal,
                    plan,
                    append_entry,
                    revised=refined,
                    history=plan_history,
                    previous_plan=draft_plan.text if refined else "",
                    hold=hold,
                    release_attempts=("refine",) if refined else ("draft",),
                )
            elif hold is not None:
                hold.drop()

        # A stop that landed during the summary call must still end the run here,
        # before the executor (or a plan-only completion) starts more work.
        if self._cancel.cancelled:
            return self._stopped(layout, "plan" if plan is None else None)

        # --- plan-only run: the plan is the whole job (parity with mode=only)
        if plan is not None and mode == "only" and not review_only:
            # Seed the progress file here too: the manifest binds its path, so the
            # plan panel reads real steps instead of a missing state file.
            self._bind_plan_state(settings, layout, plan)
            bind_plan_to_manifest(layout, plan.path, plan.state)
            record_fields.update(plan_file=plan.path, plan_state=plan.state)
            # The planner's own run is what the finished event reports.
            if plan_run is not None:
                self._run = plan_run
            return "completed"

        if plan is not None:
            self._bind_plan_state(settings, layout, plan)
            bind_plan_to_manifest(layout, plan.path, plan.state)
            record_fields.update(plan_file=plan.path, plan_state=plan.state)

        # --- review-only: the audit is the whole job, without a goal turn
        if review_only:
            if plan is None:
                self._log("info", "review-only run: no plan found; reviewing against the goal")
            else:
                self._log("info", "review-only run: verifying the plan without a new goal turn")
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
                    schedule_store=schedule_store,
                    schedule_origin=schedule_origin,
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
            schedule_store=schedule_store,
            schedule_origin=schedule_origin,
        )
        self._session = session
        if resume_checkpoint is not None:
            self._restore_context(session, settings, resume_checkpoint, notes=notes)
        run_checkpoint.save(session, "running")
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
            if self._cancel.cancelled:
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
        if interrupted or run.stop_reason == "cancelled" or self._cancel.cancelled:
            self._emit_phase("goal", "stopped")
            status = "stopped"
            self._emit(
                events.event(events.KIND_RUN_STOPPED, self.run_id, task_id=layout.task_id)
            )
        elif run.status is RunStatus.COMPLETED:
            self._emit_phase("goal", "completed")
            status = "completed"
            if not self._cancel.cancelled:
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
        history: str = "",
        global_memory: Any = None,
        skills: Any = None,
        append_entry: Callable[[Mapping[str, Any]], None] | None = None,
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
                history=history,
                global_memory=global_memory,
                skills=skills,
                on_loop=self._on_loop,
                on_message=self._on_message,
                journal=append_entry,
                control=self._stop_only,
                cancel=self._cancel,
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

    def _interactive_refine(
        self,
        settings: Settings,
        goal: str,
        plan: planner.Plan,
        *,
        task_root: Any,
        global_memory: Any = None,
        skills: Any = None,
        append_entry: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> tuple[planner.Plan, bool]:
        """Ask the planner's clarifying questions through the web card, then revise.

        Returns ``(plan, refined)`` where ``refined`` is true only when the planner
        actually rewrote the draft. The questionnaire is client-side: the JSON batch
        and the answers never enter the planner's transcript or the executor's payload.
        Any failure (no questions, no answers, a stopped run, a failed refinement) keeps
        the draft, so interactive mode can never fail an otherwise viable plan.
        """
        if not settings.llm_agent_plan_interactive:
            return plan, False
        if self._cancel.cancelled:
            return plan, False
        try:
            questions = _generate_plan_questions(settings, goal, plan)
        except Exception as exc:  # noqa: BLE001 - the questionnaire never fails the plan
            LOGGER.warning(
                "interactive plan: no questions generated (%s); keeping the draft", exc
            )
            return plan, False
        if not questions:
            LOGGER.info("interactive plan: no questions; draft is final")
            return plan, False
        if self._cancel.cancelled:
            # The stop landed while the questions were generated: never open a card.
            LOGGER.info("interactive plan: stopped before asking; draft is final")
            return plan, False
        LOGGER.info(
            "interactive plan: asking up to %d questions",
            settings.llm_agent_plan_max_questions,
        )
        self._emit_phase("plan", "started", text="waiting for your answers")
        answers = self._plan_questions.ask(
            questions, settings.llm_agent_plan_answer_timeout
        )
        if not answers:
            LOGGER.info("interactive plan: no answers collected; draft is final")
            if not self._cancel.cancelled:
                self._emit_phase("plan", "completed", text="keeping the draft plan")
            return plan, False
        if self._cancel.cancelled:
            # A stop can win the race against a timeout's recommended answers: never
            # start an LLM refinement for a run the user already stopped.
            LOGGER.info("interactive plan: stopped after answers; draft is final")
            return plan, False
        LOGGER.info(
            "interactive plan: refining the draft with %d answers (%d non-recommended)",
            len(answers),
            sum(1 for answer in answers if answer.changed),
        )
        self._emit_phase("plan", "started", text="refining the plan with your answers")
        try:
            _run, refined = _plan_phase(
                settings,
                goal,
                report_text=False,
                task_root=task_root,
                target=plan.path,
                base=plan,
                answers=answers,
                global_memory=global_memory,
                skills=skills,
                on_loop=self._on_loop,
                on_message=self._on_message,
                journal=append_entry,
                control=self._stop_only,
                cancel=self._cancel,
            )
        except Exception as exc:  # noqa: BLE001 - refinement never fails the plan
            LOGGER.warning("interactive plan: plan refinement failed (%s); keeping the draft", exc)
            refined = None
        self._emit_phase(
            "plan",
            "completed" if refined is not None else "failed",
            text=(refined.text or "") if refined is not None else "",
        )
        if refined is None:
            LOGGER.warning("interactive plan: plan refinement failed; keeping the draft plan")
            return plan, False
        return refined, True

    def _emit_plan_summary(
        self,
        settings: Settings,
        goal: str,
        plan: planner.Plan,
        append_entry: Callable[[Mapping[str, Any]], None] | None,
        *,
        revised: bool = False,
        history: str = "",
        previous_plan: str = "",
        hold: "_PlanDocumentHold | None" = None,
        release_attempts: Sequence[str] = (),
    ) -> None:
        """Release the final plan document, then journal/stream its summary card.

        The winning plan document is held back until here so the chat never shows a
        draft plan or an un-summarized full plan while the summary call runs. Both
        entries are appended back to back — plan first, then summary — keeping the
        journal order the merged-plan view expects on reload.
        """
        if append_entry is None:
            return
        summary_entry: dict[str, Any] | None = None
        if settings.llm_agent_plan_summary:
            self._emit_phase("plan", "started", text="summarizing the plan")
            text = ""
            try:
                text = _generate_plan_summary(
                    settings,
                    goal,
                    plan,
                    revised=revised,
                    history=history,
                    previous_plan=previous_plan,
                )
            except Exception as exc:  # noqa: BLE001 - the summary must never fail the run
                LOGGER.warning("planning summary unavailable: %s", exc)
            else:
                text = text.strip()
                if not text:
                    LOGGER.warning(
                        "planning summary unavailable: the planner returned no summary"
                    )
            self._emit_phase(
                "plan",
                "completed",
                text="plan summary ready" if text else "keeping the plan as written",
            )
            if text:
                summary_entry = {
                    "role": "assistant",
                    "content": text,
                    "meta": {
                        "kind": "plan_summary",
                        "label": "planning summary",
                        "plan_file": plan.path,
                        "revised": revised,
                    },
                }
        if hold is not None:
            hold.release(hold.take(release_attempts))
        if summary_entry is not None:
            append_entry(summary_entry)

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
        evidence_messages: Sequence[Mapping[str, Any]] | None = None,
        journal_append: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> str:
        """Reconcile or task-review a completed plan run; never changes ``completed``.

        The closing audit reports honestly but does not fail the run: a broken
        reviewer falls back to the deterministic reconciliation exactly like the
        CLI, so the status the goal turn earned is the status the run reports.
        """
        reviewer_mode = str(settings.llm_agent_task_reviewer_mode)
        if plan is None and reviewer_mode == "off":
            if session is not None:
                self._log("warning", "closing audit skipped: the task reviewer is off")
            return "completed"
        fields = {
            "task_id": self.task_id,
            "tools": True,
            "max_agent_loop": settings.max_agent_loop,
            "max_tool_calls_per_loop": settings.max_tool_calls_per_loop,
        }
        try:
            if reviewer_mode == "off":
                if session is None or plan is None:
                    self._log("warning", "closing audit skipped: the task reviewer is off")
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
                    journal=journal_append,
                    control=self._stop_only,
                )
                self._emit_phase("task-review", "completed")
                for review_label, review in audit_runs or []:
                    self._journal_audit(
                        journal_append, review, kind="task_review", label=review_label
                    )
                if session is None and audit_runs:
                    # A review-only audit is the whole run: report its own accounting.
                    self._run = audit_runs[-1][1]
        except Exception as exc:  # noqa: BLE001 - the audit reports, never fails the run
            # One recovered-path channel: the record is the live event AND the
            # tee'd file line, with the exception text on the message itself.
            LOGGER.warning("closing audit failed: %s", exc, exc_info=True)
        self._emit_checklist_tick(force=True)
        return "completed"

    # --------------------------------------------------------- journal → stream

    def _journal_sink(
        self, journal: Journal | None
    ) -> Callable[[Mapping[str, Any]], None] | None:
        """The journal's append, plus a live ``transcript`` event per entry.

        The journal stays the durable record; the event is what the chat view
        renders while the run is live. Oversized content is truncated for the
        event only — the journal always keeps the full entry.
        """
        if journal is None:
            return None

        def append(entry: Mapping[str, Any]) -> None:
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
        journal_append: Callable[[Mapping[str, Any]], None] | None,
        run: RunResult | None,
        *,
        kind: str,
        label: str,
    ) -> None:
        """Mirror a reconciliation/review answer into the transcript, honestly labelled."""
        if journal_append is None or run is None or not (run.text or "").strip():
            return
        meta: dict[str, Any] = {"kind": kind, "label": label}
        if kind == "task_review":
            # The reviewer's own turns and its verdict carry one scope, so the UI
            # groups them and the evidence builders skip them.
            meta["scope"] = REVIEWER_SCOPE
        journal_append(
            {
                "role": "assistant",
                "content": run.text or "",
                "meta": meta,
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
            LOGGER.warning(
                "cold resume failed, starting fresh: %s", exc, exc_info=True
            )
            return
        session.replace_history(
            result.messages,
            usage=result.prompt_usage,
            totals=SessionTotals(
                iterations=int(stored.iterations or 0),
                tool_calls_made=int(stored.tool_calls_made or 0),
                usage=dict(stored.cumulative_usage or {}),
            ),
        )
        self._log(
            "info",
            f"restored conversation from checkpoint run={stored.run_id} "
            f"({len(result.messages)} messages"
            f"{', compacted' if result.compacted else ''})",
        )

    def _bind_plan_state(self, settings: Settings, layout: Any, plan: planner.Plan) -> None:
        """Seed the plan state file and remember the sandbox that reads it."""
        sandbox = _plan_sandbox(settings, layout.storage)
        plan.state = planner.prepare_state(sandbox, plan)
        self._plan = plan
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
        journal_append: Callable[[Mapping[str, Any]], None] | None,
        compaction: Callable[[str], None] | None,
        schedule_store: Any = None,
        schedule_origin: Mapping[str, Any] | None = None,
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
                cancel=self._cancel,
                schedule_store=schedule_store,
                schedule_origin=schedule_origin,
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
        self._log("warning", message)

    def _stopped(self, layout: Any, phase: str | None = None) -> str:
        """Close a run that was stopped between phases (before the goal loop)."""
        if phase:
            self._emit_phase(phase, "stopped")
        self._emit(
            events.event(events.KIND_RUN_STOPPED, self.run_id, task_id=layout.task_id)
        )
        return "stopped"

    # ---------------------------------------------------------------- observers

    def _log(self, level: str, text: str) -> None:
        """One run-level log line: a logging record, not a direct event.

        The worker's :class:`web.log_stream.RunLogBridge` sits on the root
        logger, so this single record becomes the live ``log`` event AND tees
        the identical formatted line into the run's ``runtime/runs/<run_id>.log``
        — exactly one channel per message (never emitted twice, never event-only).
        """
        LOGGER.log(_LOG_LEVELS.get(level, logging.INFO), "%s", text)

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
        if self._record_fields is not None:
            phase: dict[str, Any] = {"label": label, "status": status}
            if status == "started" and fields.get("text"):
                phase["text"] = str(fields["text"])[:200]
            self._record_fields["phase"] = phase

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
        usage_total = self._combine_usage(progress)
        calls_total = self._combine_calls(progress)
        self._last_iteration = progress.iteration
        self._emit(
            events.event(
                events.KIND_LOOP,
                self.run_id,
                iteration=progress.iteration,
                limit=progress.limit,
                elapsed_ms=progress.elapsed_ms,
                total_elapsed_ms=progress.total_elapsed_ms,
                run_elapsed_ms=self._run_elapsed_ms(),
                usage=progress.usage,
                cumulative_usage=usage_total,
                tool_names=list(progress.tool_names),
                tool_calls_made=progress.tool_calls_made,
                run_tool_calls_made=calls_total,
                text=progress.text,
                context_tokens=progress.context_tokens,
                context_source=progress.context_source,
                context_limit=progress.context_limit,
                context_messages=progress.messages,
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


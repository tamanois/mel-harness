"""Run one scheduled job: an isolated ephemeral agent turn, no task artifacts.

A job run is deliberately not a :mod:`web.runner` task run: no task manifest,
journal, checkpoint, planner, task reviewer, interactive plan questions or
approval cards. It builds the executor agent through the shared CLI builder,
sends the job's goal as a single turn, and writes the outcome as a
:class:`agents.jobs.JobRun` record (the expected result plus an execution
report) alongside a formatted ``.log`` file under ``jobs/<id>/runs/``. Nothing
is written under ``tasks/`` and nothing appears in the conversation UI.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import summary as summary_agent  # noqa: E402
from agents.jobs import (  # noqa: E402
    Job,
    JobRun,
    JobStore,
    new_run_id,
    prune_runs,
)
from agents.session import ChatSession, RunResult, RunStatus  # noqa: E402
from agents.tasks import bind_workspace  # noqa: E402
from cli.run_agent import _global_memory, _skills, build_agent  # noqa: E402
from client.llm_client import LLMClient  # noqa: E402
from client.tool_loop import LoopProgress, stop_control  # noqa: E402
from core import notify  # noqa: E402
from core.cancel import CancelScope  # noqa: E402
from core.config import Settings  # noqa: E402
from core.metrics import format_duration, token_totals  # noqa: E402
from core.text import shorten  # noqa: E402
from web import log_stream  # noqa: E402

LOGGER = logging.getLogger("web.job_runner")

#: Cap on the report summary carried into the notification text.
NOTIFY_SUMMARY_MAX_CHARS = 600


class JobLogCapture(logging.Handler):
    """Tee the run's records into ``runs/<run_id>.log`` in the shared log format."""

    def __init__(self, path: Path, *, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self.path = path
        self._lock = threading.Lock()
        self._handle: Any = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("a", encoding="utf-8")
        except OSError as exc:
            LOGGER.warning("job run log unavailable (%s)", exc)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = log_stream.format_record(record)
            with self._lock:
                if self._handle is None:
                    return
                try:
                    self._handle.write(line + "\n")
                    self._handle.flush()
                except (OSError, ValueError):
                    self._handle = None
        except Exception:  # noqa: BLE001 - logging must never break the run
            pass

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.close()
                except OSError:
                    pass
                self._handle = None
        super().close()


def job_settings(settings: Settings, job: Job) -> Settings:
    """The run's settings: the job's exec mode and no plan/reviewer/interactive phases."""
    return settings.model_copy(
        update={
            "llm_agent_exec_mode": job.options.exec_mode,
            "llm_agent_plan_mode": "off",
            "llm_agent_task_reviewer_mode": "off",
            "llm_agent_plan_interactive": False,
        }
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _status_for(result: RunResult | None, scope: CancelScope) -> str:
    if result is None:
        return "failed"
    if result.status == RunStatus.COMPLETED:
        return "completed"
    if scope.cancelled or result.stop_reason in {"cancelled", "paused"}:
        return "cancelled"
    return "failed"


def _notify_outcome(job: Job, run: JobRun, settings: Settings) -> None:
    """Send one outcome notice (completion summary or failure text); never raises."""
    if not job.options.notify:
        return
    try:
        notifier = notify.build_notifier(settings)
        event = (
            notify.EVENT_COMPLETION if run.status == "completed" else notify.EVENT_FAILURE
        )
        if not notifier.enabled_for(event):
            notifier.close()
            return
        summary = str(run.report.get("summary") or "")
        message = f"{job.name} · {format_duration((run.elapsed_ms or 0.0) / 1000.0)}"
        if summary:
            message = f"{message}\n{shorten(summary, NOTIFY_SUMMARY_MAX_CHARS)}"
        notifier.notify(
            notify.Notification(
                event=event,
                title=f"Scheduled job {run.status}: {job.name}",
                message=message,
                critical=notify.event_critical(event),
            )
        )
        # The worker exits after the run: drain the queued send first.
        notifier.close()
    except Exception:  # noqa: BLE001 - a notice must never change the run's outcome
        LOGGER.warning("job outcome notification failed", exc_info=True)


def run_job(
    job: Job,
    *,
    settings: Settings,
    store: JobStore | None = None,
    run_id: str = "",
    trigger: str = "schedule",
    cancel: CancelScope | None = None,
) -> JobRun:
    """Execute one job turn and persist its run record, log, report and notification."""
    store = store or JobStore(settings)
    run_id = run_id or new_run_id()
    layout = store.layout(job.id)
    layout.storage.mkdir(parents=True, exist_ok=True)
    layout.runs.mkdir(parents=True, exist_ok=True)
    started_at = _now_iso()
    run = JobRun(
        run_id=run_id,
        job_id=job.id,
        trigger=trigger,
        status="running",
        started_at=started_at,
    )
    store.write_run(job.id, run)
    effective = job_settings(settings, job)
    scope = cancel if cancel is not None else CancelScope()
    capture = JobLogCapture(store.run_log_path(job.id, run_id))
    root = logging.getLogger()
    previous_level = root.level
    root.addHandler(capture)
    if root.level > logging.INFO:
        root.setLevel(logging.INFO)

    started = time.monotonic()
    result: RunResult | None = None
    final_text = ""
    error = ""
    tools_used: dict[str, int] = {}
    loops = 0

    def on_loop(progress: LoopProgress) -> None:
        nonlocal loops
        loops = max(loops, int(progress.iteration or 0))
        for name in progress.tool_names:
            label = str(name or "").strip()
            if label:
                tools_used[label] = tools_used.get(label, 0) + 1
        LOGGER.info(
            "job loop iteration=%d/%d tools=%s elapsed_ms=%.0f",
            progress.iteration,
            progress.limit,
            ",".join(progress.tool_names) or "-",
            progress.total_elapsed_ms,
        )

    try:
        LOGGER.info(
            "job run started id=%s name=%s trigger=%s exec_mode=%s",
            job.id,
            job.name,
            trigger,
            job.options.exec_mode,
        )
        workspace_settings = bind_workspace(effective, layout)
        # The durable stores live in the real agent container (LLM_AGENT_DIR), not
        # under the shared workspace the file tools are bound to.
        global_memory = _global_memory(effective)
        skills = _skills(effective)
        agent = build_agent(
            workspace_settings,
            memory_store=None,
            global_memory=global_memory,
            skills=skills,
            task_root=layout.storage,
            runtime_root=None,
            goal=job.goal,
            cancel=scope,
            with_schedule=False,
            with_skill_creation=bool(effective.llm_agent_job_skill_creation),
        )
        session = ChatSession(
            LLMClient(workspace_settings),
            agent,
            on_loop=on_loop,
            control=stop_control(lambda: scope.cancelled),
        )
        result = session.send(job.goal)
        final_text = (result.text or "").strip()
        error = (result.error or "").strip()
    except Exception as exc:  # noqa: BLE001 - a crashed job must still write its record
        error = str(exc)
        LOGGER.exception("job run crashed id=%s", job.id)
    finally:
        elapsed_ms = (
            result.elapsed_ms
            if result is not None and result.elapsed_ms is not None
            else (time.monotonic() - started) * 1000.0
        )
        status = _status_for(result, scope)
        if status != "completed" and not error:
            error = (result.stop_reason if result is not None else "") or "run failed"
        iterations = int(result.iterations) if result is not None else loops
        iterations = max(iterations, loops)
        tool_calls = int(result.tool_calls_made) if result is not None else 0
        usage = dict(token_totals(result.usage)) if result is not None else {}
        summary = summary_agent.job_report_summary(
            effective,
            job_name=job.name,
            status=status,
            goal=job.goal,
            final_text=final_text,
            elapsed_ms=elapsed_ms,
            iterations=iterations,
            tool_calls=tool_calls,
            tools_used=tools_used,
            error=error,
        )
        finished_at = _now_iso()
        run = JobRun(
            run_id=run_id,
            job_id=job.id,
            trigger=trigger,
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            elapsed_ms=round(elapsed_ms, 2),
            iterations=iterations,
            tool_calls=tool_calls,
            tools_used=dict(tools_used),
            usage=usage,
            model=effective.model_name,
            error=error,
            result={"text": final_text},
            report={
                "summary": summary,
                "elapsed_ms": round(elapsed_ms, 2),
                "iterations": iterations,
                "tool_calls": tool_calls,
                "tools_used": dict(tools_used),
                "usage": usage,
                "model": effective.model_name,
                "error": error,
            },
        )
        LOGGER.info(
            "job run finished id=%s status=%s elapsed_ms=%.0f iterations=%d tool_calls=%d",
            job.id,
            status,
            elapsed_ms,
            iterations,
            tool_calls,
        )
        try:
            store.write_run(job.id, run)
        except OSError as exc:
            LOGGER.warning("could not write job run record (%s)", exc)
        try:
            store.update(
                job.id,
                last_run_at=started_at,
                last_status=status,
                last_run_id=run_id,
                runs_count=job.runs_count + 1,
            )
        except Exception as exc:  # noqa: BLE001 - runtime pointers must not fail the run
            LOGGER.warning("could not update job runtime fields (%s)", exc)
        try:
            prune_runs(layout, job.options, keep_run_id=run_id)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("job run pruning failed (%s)", exc)
        _notify_outcome(job, run, effective)
        root.removeHandler(capture)
        capture.close()
        if root.level != previous_level:
            root.setLevel(previous_level)
    return run


__all__ = [
    "JobLogCapture",
    "job_settings",
    "run_job",
]

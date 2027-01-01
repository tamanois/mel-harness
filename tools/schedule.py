"""Agent-facing scheduled jobs: create, list, update, pause, resume and cancel.

A scheduled job is a self-contained prompt fired on a cron schedule (or once at a
timestamp), run unattended in the ``job`` exec mode. Jobs are stored by
:class:`agents.jobs.JobStore` and never appear as tasks or in the chat; the Jobs
page shows their configs, runs, logs and results.

The tool is bound by the wiring with the store (built from the unbound settings
so it always lands under the real ``LLM_AGENT_DIR``), the creating run's task/run
origin, and the creating run's exec mode. It never widens autonomy: a job runs
``disabled`` when the creating run had exec disabled and ``job`` otherwise, and
never ``dangerous``. A scheduled job run cannot create or change jobs
(``allow_create=False`` is also enforced by not offering the tool there).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone as datetime_timezone
from functools import partial
from typing import Any

from agents.jobs import (
    AGENT_DEFAULT_EXPIRES_DAYS,
    Job,
    JobOptions,
    JobSchedule,
    JobStore,
    ScheduleError,
    human_schedule,
    next_fire,
    next_runs,
    parse_run_at,
    resolve_timezone,
    schedule_error,
)
from core.config import Settings
from tools.spec import ToolSet, ToolSpec

LOGGER = logging.getLogger("tools.schedule")

#: Prompt fragment for the executor's schedule_job tool (tool_fragments keyed by name).
SCHEDULE_INSTRUCTIONS = (
    "Use schedule_job only when the user asks for recurring or delayed work. A scheduled "
    "job runs later without this conversation, so write `goal` as a complete, "
    "self-contained prompt. Create with a `cron` expression (minute hour day month "
    "weekday; optional IANA timezone) for a recurring job, or an ISO `run_at` timestamp "
    "(e.g. 2026-12-30T09:00:00+01:00) for a one-shot; prefer the longest interval that "
    "satisfies the request and check the returned next_runs. Jobs run unattended in the "
    "'job' exec mode: safe and medium-risk shell commands are auto-approved and risky "
    "ones are rejected; it never asks for approval (a run created with exec disabled "
    "gets 'disabled' instead). Always tell the user in your reply that the job is "
    "unattended, when it will run, and which exec policy applies. Never create schedules "
    "to retry a failed call in a loop or from a scheduled job run."
)

#: Human explanation of the exec policy a job will run under (echoed to the model).
EXEC_MODE_NOTES: dict[str, str] = {
    "job": (
        "This job runs unattended: safe and medium-risk shell commands are auto-approved "
        "and risky ones are rejected. It never asks for approval."
    ),
    "disabled": "This job runs unattended without shell access: commands are disabled.",
    "dangerous": (
        "This job runs unattended with every shell command allowed without review."
    ),
}

SCHEDULE_JOB_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "schedule_job",
        "description": (
            "Create and manage scheduled jobs (a self-contained prompt fired on a cron "
            "schedule or once at a timestamp). Jobs run unattended in the 'job' exec mode "
            "and never appear in the chat; the user sees them on the Jobs page with their "
            "runs, result, report and logs. Actions: create (needs name, goal, and cron or "
            "run_at), list, update (change name/goal/schedule/limits by job_id), pause, "
            "resume, cancel (deletes the job). Only use when the user asks for scheduled "
            "or delayed work; always tell the user the job is unattended and its exec "
            "policy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "list", "update", "pause", "resume", "cancel"],
                    "description": "What to do with the job.",
                },
                "job_id": {
                    "type": "string",
                    "description": "Job id for update, pause, resume and cancel.",
                },
                "name": {
                    "type": "string",
                    "description": "Short job name shown on the Jobs page (create/update).",
                },
                "goal": {
                    "type": "string",
                    "description": (
                        "The full prompt each run executes. It must be self-contained: a "
                        "job run does not see this conversation (create/update)."
                    ),
                },
                "cron": {
                    "type": "string",
                    "description": (
                        "5-field cron expression (minute hour day-of-month month "
                        "day-of-week) for a recurring job, e.g. '0 8 * * 1-5'."
                    ),
                },
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone name like UTC or Europe/Berlin; empty uses the server's local timezone.",
                },
                "run_at": {
                    "type": "string",
                    "description": (
                        "ISO timestamp for a one-shot job (e.g. 2026-12-30T09:00:00+01:00). "
                        "Set either cron or run_at, never both."
                    ),
                },
                "expires_at": {
                    "type": "string",
                    "description": "Optional ISO timestamp after which the job stops firing.",
                },
                "max_runs": {
                    "type": "integer",
                    "description": "Maximum number of runs before the job expires (0 = unlimited).",
                },
                "notify": {
                    "type": "boolean",
                    "description": "Send a completion/failure notification for each run (default true).",
                },
            },
            "required": ["action"],
        },
    },
}


def schedule_job_tool(
    settings: Settings,
    store: JobStore,
    *,
    origin: Mapping[str, Any] | None = None,
    creator_exec_mode: str = "",
    allow_create: bool = True,
    clock: Callable[[], datetime] | None = None,
) -> ToolSet:
    """The ``schedule_job`` tool bound to one store and creating-run context."""
    return ToolSet.of(
        ToolSpec.from_schema(
            SCHEDULE_JOB_TOOL,
            partial(
                schedule_job,
                _settings=settings,
                _store=store,
                _origin=dict(origin or {}),
                _creator_exec_mode=creator_exec_mode or "job",
                _allow_create=allow_create,
                _clock=clock,
            ),
        )
    )


def _as_int(value: Any, field: str) -> int:
    if value is None or value == "":
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if number < 0:
        raise ValueError(f"{field} must be 0 or more")
    return number


def _schedule_from_args(cron: str, timezone_name: str, run_at: str) -> JobSchedule:
    cron_text = str(cron or "").strip()
    run_text = str(run_at or "").strip()
    zone = str(timezone_name or "").strip()
    if cron_text and run_text:
        raise ValueError("set either cron (recurring) or run_at (one-shot), not both")
    if not cron_text and not run_text:
        raise ValueError("set cron for a recurring job or run_at for a one-shot job")
    return JobSchedule(
        kind="once" if run_text else "cron",
        cron=cron_text,
        timezone=zone,
        run_at=run_text,
    )


def _same_schedule(left: JobSchedule, right: JobSchedule) -> bool:
    if left.kind != right.kind:
        return False
    if " ".join(left.cron.split()) != " ".join(right.cron.split()):
        return False
    if left.timezone.strip() != right.timezone.strip():
        return False
    if left.kind == "once":
        try:
            tz = resolve_timezone(left.timezone)
            one = parse_run_at(left.run_at, tz).astimezone(datetime_timezone.utc)
            two = parse_run_at(right.run_at, tz).astimezone(datetime_timezone.utc)
            return one == two
        except ScheduleError:
            return left.run_at.strip() == right.run_at.strip()
    return True


def _require_job(store: JobStore, job_id: str) -> Job:
    key = str(job_id or "").strip()
    if not key:
        raise ValueError("job_id is required")
    job = store.get(key)
    if job is None:
        raise ValueError(f"unknown job {key!r}; use action='list' to see existing jobs")
    return job


def _job_summary(job: Job, store: JobStore, now: datetime) -> dict[str, Any]:
    upcoming: list[str] = []
    if job.enabled and job.status == "active":
        try:
            upcoming = [moment.isoformat() for moment in next_runs(job.schedule, now, 3)]
        except ValueError:
            upcoming = []
    return {
        "ok": True,
        "job_id": job.id,
        "name": job.name,
        "goal": job.goal,
        "schedule": human_schedule(job.schedule),
        "status": "paused" if not job.enabled else job.status,
        "next_runs": upcoming,
        "exec_mode": job.options.exec_mode,
        "exec_mode_note": EXEC_MODE_NOTES.get(job.options.exec_mode, ""),
        "expires_at": job.expires_at,
        "max_runs": job.max_runs,
        "notify": job.options.notify,
        "source": job.source,
    }


def _create(
    *,
    settings: Settings,
    store: JobStore,
    origin: Mapping[str, Any],
    creator_exec_mode: str,
    name: str,
    goal: str,
    cron: str,
    timezone_name: str,
    run_at: str,
    expires_at: str,
    max_runs: Any,
    notify: Any,
    now: datetime,
) -> dict[str, Any]:
    name_text = str(name or "").strip()
    goal_text = str(goal or "").strip()
    if not name_text:
        raise ValueError("name is required")
    name_text = name_text[:120]
    if not goal_text:
        raise ValueError(
            "goal is required: write the full self-contained prompt the job will run"
        )
    schedule = _schedule_from_args(cron, timezone_name, run_at)
    min_interval = int(settings.llm_agent_schedule_min_interval_minutes)
    error = schedule_error(schedule, now=now, min_interval_minutes=min_interval)
    if error:
        raise ValueError(error)

    active_agent_jobs = [
        job for job in store.list_jobs() if job.source == "agent" and job.status == "active"
    ]
    limit = int(settings.llm_agent_schedule_max_jobs)
    if len(active_agent_jobs) >= limit:
        raise ValueError(
            f"the limit of {limit} agent-created jobs is reached; cancel one first"
        )

    normalized_goal = " ".join(goal_text.split())
    for existing in store.list_jobs():
        if existing.status != "active":
            continue
        if " ".join(existing.goal.split()) != normalized_goal:
            continue
        if not _same_schedule(existing.schedule, schedule):
            continue
        LOGGER.info("schedule_job create deduped to existing job %s", existing.id)
        return {
            **_job_summary(existing, store, now),
            "action": "create",
            "deduped": True,
            "note": "An identical existing job was returned instead of creating a duplicate.",
        }

    zone = resolve_timezone(schedule.timezone)
    if str(expires_at or "").strip():
        try:
            expires_moment = parse_run_at(str(expires_at), zone)
        except ScheduleError as exc:
            raise ValueError(f"expires_at: {exc}") from exc
        if expires_moment.astimezone(datetime_timezone.utc) <= now:
            raise ValueError("expires_at must be in the future")
        expires_iso = expires_moment.isoformat()
    else:
        expires_iso = (now + timedelta(days=AGENT_DEFAULT_EXPIRES_DAYS)).isoformat()

    exec_mode = "disabled" if str(creator_exec_mode or "") == "disabled" else "job"
    options_payload = store.default_options().to_dict()
    options_payload.update(
        {
            "exec_mode": exec_mode,
            "notify": True if notify is None else bool(notify),
            "overlap": "skip",
            "catch_up": "skip",
        }
    )
    origin_payload = dict(origin or {})
    origin_payload.setdefault("created_at", now.isoformat())
    job = store.create(
        name=name_text,
        goal=goal_text,
        schedule=schedule,
        options=JobOptions.from_dict(options_payload),
        enabled=True,
        source="agent",
        origin=origin_payload,
        expires_at=expires_iso,
        max_runs=_as_int(max_runs, "max_runs"),
        now=now,
    )
    LOGGER.info(
        "agent created scheduled job id=%s schedule=%s exec_mode=%s",
        job.id,
        human_schedule(job.schedule),
        job.options.exec_mode,
    )
    return {**_job_summary(job, store, now), "action": "create", "deduped": False}


def _list(store: JobStore) -> dict[str, Any]:
    jobs = store.list_jobs()
    limit = 50
    items = [
        {
            "job_id": job.id,
            "name": job.name,
            "goal": job.goal[:300],
            "schedule": human_schedule(job.schedule),
            "status": "paused" if not job.enabled else job.status,
            "next_run_at": job.next_run_at,
            "last_status": job.last_status,
            "exec_mode": job.options.exec_mode,
            "source": job.source,
            "expires_at": job.expires_at,
            "max_runs": job.max_runs,
        }
        for job in jobs[:limit]
    ]
    return {"ok": True, "jobs": items, "total": len(jobs), "truncated": len(jobs) > limit}


def _update(
    *,
    settings: Settings,
    store: JobStore,
    job_id: str,
    name: str,
    goal: str,
    cron: str,
    timezone_name: str,
    run_at: str,
    expires_at: str,
    max_runs: Any,
    notify: Any,
    now: datetime,
) -> dict[str, Any]:
    job = _require_job(store, job_id)
    changes: dict[str, Any] = {}
    if str(name or "").strip():
        changes["name"] = str(name).strip()[:120]
    if str(goal or "").strip():
        changes["goal"] = str(goal).strip()
    schedule_changed = False
    if str(cron or "").strip() or str(run_at or "").strip() or str(timezone_name or "").strip():
        new_schedule = _merged_schedule(job.schedule, cron, timezone_name, run_at)
        min_interval = int(settings.llm_agent_schedule_min_interval_minutes)
        error = schedule_error(new_schedule, now=now, min_interval_minutes=min_interval)
        if error:
            raise ValueError(error)
        changes["schedule"] = new_schedule
        schedule_changed = True
    if str(expires_at or "").strip():
        try:
            moment = parse_run_at(
                str(expires_at), resolve_timezone(job.schedule.timezone)
            )
        except ScheduleError as exc:
            raise ValueError(f"expires_at: {exc}") from exc
        if moment.astimezone(datetime_timezone.utc) <= now:
            raise ValueError("expires_at must be in the future")
        changes["expires_at"] = moment.isoformat()
    if max_runs not in (None, ""):
        changes["max_runs"] = _as_int(max_runs, "max_runs")
    if notify is not None:
        options_payload = job.options.to_dict()
        options_payload["notify"] = bool(notify)
        changes["options"] = JobOptions.from_dict(options_payload)
    if not changes:
        raise ValueError(
            "nothing to update: pass name, goal, cron/timezone/run_at, expires_at, "
            "max_runs or notify"
        )
    if schedule_changed:
        new_schedule = changes["schedule"]
        first = next_fire(new_schedule, now)
        if job.enabled:
            changes["status"] = "active"
            changes["next_run_at"] = first.isoformat() if first is not None else ""
        else:
            changes["next_run_at"] = ""
    updated = store.update(job.id, now=now, **changes)
    if updated is None:  # pragma: no cover - the job existed a moment ago
        raise ValueError(f"unknown job {job_id!r}")
    return {
        **_job_summary(updated, store, now),
        "action": "update",
        "updated": sorted(changes.keys()),
    }


def _merged_schedule(
    existing: JobSchedule, cron: str, timezone_name: str, run_at: str
) -> JobSchedule:
    cron_text = str(cron or "").strip()
    run_text = str(run_at or "").strip()
    zone_text = str(timezone_name or "").strip()
    if cron_text and run_text:
        raise ValueError("set either cron (recurring) or run_at (one-shot), not both")
    zone = zone_text or existing.timezone
    if run_text:
        return JobSchedule(kind="once", cron="", timezone=zone, run_at=run_text)
    if cron_text:
        return JobSchedule(kind="cron", cron=cron_text, timezone=zone, run_at="")
    return JobSchedule(
        kind=existing.kind,
        cron=existing.cron,
        timezone=zone,
        run_at=existing.run_at,
    )


def _pause(store: JobStore, job_id: str, now: datetime) -> dict[str, Any]:
    job = _require_job(store, job_id)
    updated = store.update(job.id, enabled=False, next_run_at="", now=now)
    if updated is None:  # pragma: no cover
        raise ValueError(f"unknown job {job_id!r}")
    return {**_job_summary(updated, store, now), "action": "pause"}


def _resume(
    settings: Settings, store: JobStore, job_id: str, now: datetime
) -> dict[str, Any]:
    job = _require_job(store, job_id)
    if job.max_runs > 0 and job.runs_count >= job.max_runs:
        raise ValueError("job reached its max_runs limit; raise max_runs before resuming")
    error = schedule_error(
        job.schedule,
        now=now,
        min_interval_minutes=int(settings.llm_agent_schedule_min_interval_minutes),
    )
    if error:
        raise ValueError(f"cannot resume: {error}")
    first = next_fire(job.schedule, now)
    updated = store.update(
        job.id,
        enabled=True,
        status="active",
        next_run_at=first.isoformat() if first is not None else "",
        now=now,
    )
    if updated is None:  # pragma: no cover
        raise ValueError(f"unknown job {job_id!r}")
    return {**_job_summary(updated, store, now), "action": "resume"}


def _cancel(store: JobStore, job_id: str) -> dict[str, Any]:
    job = _require_job(store, job_id)
    deleted = store.delete(job.id)
    return {
        "ok": True,
        "action": "cancel",
        "job_id": job.id,
        "name": job.name,
        "deleted": deleted,
    }


def schedule_job(
    *,
    action: str = "",
    job_id: str = "",
    name: str = "",
    goal: str = "",
    cron: str = "",
    timezone: str = "",
    run_at: str = "",
    expires_at: str = "",
    max_runs: Any = None,
    notify: Any = None,
    _settings: Settings | None = None,
    _store: JobStore | None = None,
    _origin: Mapping[str, Any] | None = None,
    _creator_exec_mode: str = "job",
    _allow_create: bool = True,
    _clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Dispatch one ``schedule_job`` action against the bound job store."""
    act = str(action or "").strip().lower()
    if act not in {"create", "list", "update", "pause", "resume", "cancel"}:
        raise ValueError(
            "action must be one of: create, list, update, pause, resume, cancel"
        )
    if _settings is None or _store is None:  # pragma: no cover - wiring bug
        raise ValueError("schedule_job is not wired to a job store")
    if act != "list" and not _allow_create:
        raise ValueError(
            "scheduled job runs cannot create or change schedules; ask the user to do it"
        )
    now = _clock() if _clock is not None else datetime.now(datetime_timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime_timezone.utc)
    now = now.astimezone(datetime_timezone.utc)
    # The tool argument is called ``timezone``; keep it away from the module name.
    zone_arg = timezone
    if act == "create":
        return _create(
            settings=_settings,
            store=_store,
            origin=_origin or {},
            creator_exec_mode=_creator_exec_mode,
            name=name,
            goal=goal,
            cron=cron,
            timezone_name=zone_arg,
            run_at=run_at,
            expires_at=expires_at,
            max_runs=max_runs,
            notify=notify,
            now=now,
        )
    if act == "list":
        return _list(_store)
    if act == "update":
        return _update(
            settings=_settings,
            store=_store,
            job_id=job_id,
            name=name,
            goal=goal,
            cron=cron,
            timezone_name=zone_arg,
            run_at=run_at,
            expires_at=expires_at,
            max_runs=max_runs,
            notify=notify,
            now=now,
        )
    if act == "pause":
        return _pause(_store, job_id, now)
    if act == "resume":
        return _resume(_settings, _store, job_id, now)
    return _cancel(_store, job_id)


__all__ = [
    "EXEC_MODE_NOTES",
    "SCHEDULE_INSTRUCTIONS",
    "SCHEDULE_JOB_TOOL",
    "schedule_job",
    "schedule_job_tool",
]

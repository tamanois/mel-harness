"""Scheduled jobs: persistent job configs, run records, cron math and retention.

A job is a self-contained prompt (``goal``) plus a schedule, independent from the
task system: nothing here writes under ``tasks/`` and job runs never enter the
conversation UI. Each job lives in ``LLM_AGENT_DIR/jobs/<job_id>/``:

- ``job.json``        the config and runtime pointers (next_run_at, last_run_id…)
- ``storage/``        the job's ``.task/`` storage (evidence, reachable via the router)
- ``runs/<run_id>.json``  one execution record (result + report)
- ``runs/<run_id>.log``   the formatted log of that execution

All writes are atomic (same-directory temp file plus ``os.replace``) so a crash
never leaves a half-written job. Cron expressions are parsed in-house (5 fields,
``*``, lists, ranges and steps) and evaluated with ``zoneinfo`` so no extra
dependency is needed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agents.tasks import STORAGE_DIR, resolve_workspace
from core.config import Settings

LOGGER = logging.getLogger(__name__)

#: Top-level directory under ``llm_agent_dir`` holding one entry per job.
JOBS_DIR = "jobs"
#: The job config file inside a job's directory.
JOB_FILENAME = "job.json"
#: Per-run records and logs, named ``<run_id>.json`` / ``<run_id>.log``.
RUNS_DIR = "runs"
#: Exec modes a job may use: the non-interactive ones, never a mode that asks.
JOB_EXEC_MODES = ("disabled", "job", "dangerous")
#: Lifecycle statuses written in ``job.json`` (pausing is the ``enabled`` flag).
JOB_STATUSES = ("active", "completed", "expired")
#: Default agent-created job lifetime and cap (applied when the tool omits them).
AGENT_DEFAULT_EXPIRES_DAYS = 90
#: How many days ahead ``next_fire`` searches for a cron match.
_MAX_SEARCH_DAYS = 366 * 5
_CRON_LOW_HIGH = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class ScheduleError(ValueError):
    """A schedule is malformed or cannot fire; the message is model/user-facing."""


# --------------------------------------------------------------------- schedule


@dataclass(slots=True)
class JobSchedule:
    """When a job fires: a cron expression or a single future timestamp."""

    kind: str = "cron"
    cron: str = ""
    timezone: str = ""
    run_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "cron": self.cron,
            "timezone": self.timezone,
            "run_at": self.run_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "JobSchedule" | None) -> "JobSchedule":
        if isinstance(data, JobSchedule):
            return data
        source = data if isinstance(data, Mapping) else {}
        return cls(
            kind=str(source.get("kind") or "cron"),
            cron=str(source.get("cron") or ""),
            timezone=str(source.get("timezone") or ""),
            run_at=str(source.get("run_at") or ""),
        )


@dataclass(slots=True)
class JobOptions:
    """Per-job execution and retention settings."""

    exec_mode: str = "job"
    notify: bool = True
    overlap: str = "skip"
    catch_up: str = "skip"
    retention_runs: int = 20
    retention_days: int = 30

    def to_dict(self) -> dict[str, Any]:
        return {
            "exec_mode": self.exec_mode,
            "notify": self.notify,
            "overlap": self.overlap,
            "catch_up": self.catch_up,
            "retention_runs": self.retention_runs,
            "retention_days": self.retention_days,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | "JobOptions" | None) -> "JobOptions":
        if isinstance(data, JobOptions):
            return data
        source = data if isinstance(data, Mapping) else {}
        return cls(
            exec_mode=str(source.get("exec_mode") or "job"),
            notify=bool(source.get("notify", True)),
            overlap=str(source.get("overlap") or "skip"),
            catch_up=str(source.get("catch_up") or "skip"),
            retention_runs=max(1, int(source.get("retention_runs") or 20)),
            retention_days=max(0, int(source.get("retention_days") or 0)),
        )


@dataclass(slots=True)
class Job:
    """One scheduled job: its prompt, schedule, status and runtime pointers."""

    id: str
    name: str
    goal: str
    schedule: JobSchedule = field(default_factory=JobSchedule)
    options: JobOptions = field(default_factory=JobOptions)
    enabled: bool = True
    status: str = "active"
    source: str = "user"
    origin: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    next_run_at: str = ""
    last_run_at: str = ""
    last_status: str = ""
    last_run_id: str = ""
    expires_at: str = ""
    max_runs: int = 0
    runs_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "schedule": self.schedule.to_dict(),
            "options": self.options.to_dict(),
            "enabled": self.enabled,
            "status": self.status,
            "source": self.source,
            "origin": dict(self.origin),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "next_run_at": self.next_run_at,
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_run_id": self.last_run_id,
            "expires_at": self.expires_at,
            "max_runs": self.max_runs,
            "runs_count": self.runs_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Job":
        origin = data.get("origin")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            goal=str(data.get("goal") or ""),
            schedule=JobSchedule.from_dict(data.get("schedule")),
            options=JobOptions.from_dict(data.get("options")),
            enabled=bool(data.get("enabled", True)),
            status=str(data.get("status") or "active"),
            source=str(data.get("source") or "user"),
            origin=dict(origin) if isinstance(origin, Mapping) else {},
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            next_run_at=str(data.get("next_run_at") or ""),
            last_run_at=str(data.get("last_run_at") or ""),
            last_status=str(data.get("last_status") or ""),
            last_run_id=str(data.get("last_run_id") or ""),
            expires_at=str(data.get("expires_at") or ""),
            max_runs=int(data.get("max_runs") or 0),
            runs_count=int(data.get("runs_count") or 0),
        )


@dataclass(slots=True)
class JobRun:
    """One execution of a job: status, the expected result and the execution report."""

    run_id: str
    job_id: str
    trigger: str = "schedule"
    status: str = "running"
    started_at: str = ""
    finished_at: str = ""
    elapsed_ms: float | None = None
    iterations: int = 0
    tool_calls: int = 0
    tools_used: dict[str, int] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    error: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "job_id": self.job_id,
            "trigger": self.trigger,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_ms": self.elapsed_ms,
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "tools_used": dict(self.tools_used),
            "usage": dict(self.usage),
            "model": self.model,
            "error": self.error,
            "result": dict(self.result),
            "report": dict(self.report),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JobRun":
        usage = data.get("usage")
        return cls(
            run_id=str(data.get("run_id") or ""),
            job_id=str(data.get("job_id") or ""),
            trigger=str(data.get("trigger") or "schedule"),
            status=str(data.get("status") or "unknown"),
            started_at=str(data.get("started_at") or ""),
            finished_at=str(data.get("finished_at") or ""),
            elapsed_ms=(
                float(data["elapsed_ms"]) if data.get("elapsed_ms") is not None else None
            ),
            iterations=int(data.get("iterations") or 0),
            tool_calls=int(data.get("tool_calls") or 0),
            tools_used={
                str(k): int(v) for k, v in (data.get("tools_used") or {}).items()
            }
            if isinstance(data.get("tools_used"), Mapping)
            else {},
            usage=dict(usage) if isinstance(usage, Mapping) else {},
            model=str(data.get("model") or ""),
            error=str(data.get("error") or ""),
            result=dict(data.get("result") or {})
            if isinstance(data.get("result"), Mapping)
            else {},
            report=dict(data.get("report") or {})
            if isinstance(data.get("report"), Mapping)
            else {},
        )


@dataclass(frozen=True, slots=True)
class JobLayout:
    """Resolved on-disk locations for one job and the shared workspace."""

    job_id: str
    container: Path
    root: Path
    workspace: Path
    storage: Path
    runs: Path


# ------------------------------------------------------------------------- cron


@dataclass(frozen=True, slots=True)
class CronSpec:
    """A parsed 5-field cron expression."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    day_any: bool
    weekday_any: bool


def _parse_int(text: str, *, field_name: str) -> int:
    try:
        return int(text)
    except (TypeError, ValueError) as exc:
        raise ScheduleError(f"{field_name}: {text!r} is not a number") from exc


def _parse_cron_field(
    field_text: str, low: int, high: int, *, name: str, weekday: bool = False
) -> tuple[tuple[int, ...], bool]:
    text = field_text.strip()
    if not text:
        raise ScheduleError(f"cron {name} field is empty")
    any_value = text == "*"
    values: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ScheduleError(f"cron {name} field has an empty item")
        base, _, step_text = part.partition("/")
        step = 1
        if step_text:
            step = _parse_int(step_text, field_name=f"cron {name} step")
            if step <= 0:
                raise ScheduleError(f"cron {name} step must be positive")
        if base == "*":
            start, end = low, high
        elif "-" in base:
            left, _, right = base.partition("-")
            start = _parse_int(left, field_name=f"cron {name}")
            end = _parse_int(right, field_name=f"cron {name}")
        else:
            start = _parse_int(base, field_name=f"cron {name}")
            end = high if step_text else start
        if start < low or end > high or start > end:
            raise ScheduleError(
                f"cron {name} value {part!r} is outside {low}-{high}"
            )
        for value in range(start, end + 1, step):
            values.add(0 if weekday and value == 7 else value)
    if not values:
        raise ScheduleError(f"cron {name} field matches nothing")
    return tuple(sorted(values)), any_value


def parse_cron(expression: str) -> CronSpec:
    """Parse a standard 5-field cron expression (minute hour day month weekday)."""
    fields = (expression or "").strip().split()
    if len(fields) != 5:
        raise ScheduleError(
            "cron must have 5 fields (minute hour day-of-month month day-of-week)"
        )
    minutes, _ = _parse_cron_field(fields[0], *_CRON_LOW_HIGH[0], name="minute")
    hours, _ = _parse_cron_field(fields[1], *_CRON_LOW_HIGH[1], name="hour")
    days, day_any = _parse_cron_field(fields[2], *_CRON_LOW_HIGH[2], name="day-of-month")
    months, _ = _parse_cron_field(fields[3], *_CRON_LOW_HIGH[3], name="month")
    weekdays, weekday_any = _parse_cron_field(
        fields[4], *_CRON_LOW_HIGH[4], name="day-of-week", weekday=True
    )
    return CronSpec(
        minutes=minutes,
        hours=hours,
        days=frozenset(days),
        months=frozenset(months),
        weekdays=frozenset(weekdays),
        day_any=day_any,
        weekday_any=weekday_any,
    )


def resolve_timezone(name: str) -> Any:
    """The tzinfo for a schedule: an IANA name, or the server's local zone when empty."""
    text = (name or "").strip()
    if not text:
        return datetime.now().astimezone().tzinfo or timezone.utc
    if text.upper() == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ScheduleError(f"unknown timezone {text!r}") from exc


def parse_run_at(value: str, tz: Any) -> datetime:
    """Parse an ISO timestamp into an aware datetime (naive values use ``tz``)."""
    text = (value or "").strip()
    if not text:
        raise ScheduleError("run_at is required for a one-shot job")
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ScheduleError(
            f"run_at {text!r} is not an ISO timestamp (e.g. 2026-12-30T09:00:00+01:00)"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=tz)
    return moment


def _day_matches(spec: CronSpec, day: date) -> bool:
    dom_ok = day.day in spec.days
    # cron day-of-week: 0 (and 7) is Sunday, Python weekday() is Monday=0.
    dow_ok = ((day.weekday() + 1) % 7) in spec.weekdays
    if spec.day_any and spec.weekday_any:
        return True
    if spec.day_any:
        return dow_ok
    if spec.weekday_any:
        return dom_ok
    # Both restricted: standard cron ORs them.
    return dom_ok or dow_ok


def next_fire(schedule: JobSchedule, after: datetime) -> datetime | None:
    """The next moment strictly after ``after`` when ``schedule`` fires, or ``None``."""
    tz = resolve_timezone(schedule.timezone)
    if after.tzinfo is None:
        after = after.replace(tzinfo=tz)
    after_utc = after.astimezone(timezone.utc)
    if schedule.kind == "once":
        moment = parse_run_at(schedule.run_at, tz)
        return moment if moment.astimezone(timezone.utc) > after_utc else None
    if schedule.kind != "cron":
        raise ScheduleError("schedule kind must be 'cron' or 'once'")
    spec = parse_cron(schedule.cron)
    local = after.astimezone(tz)
    start = local.replace(second=0, microsecond=0, tzinfo=None) + timedelta(minutes=1)
    day0 = start.date()
    for offset in range(0, _MAX_SEARCH_DAYS + 1):
        current = day0 + timedelta(days=offset)
        if current.month not in spec.months:
            continue
        if not _day_matches(spec, current):
            continue
        for hour in spec.hours:
            for minute in spec.minutes:
                if offset == 0 and (
                    hour < start.hour or (hour == start.hour and minute < start.minute)
                ):
                    continue
                naive = datetime(current.year, current.month, current.day, hour, minute)
                candidate = naive.replace(tzinfo=tz, fold=0)
                if candidate.astimezone(timezone.utc) > after_utc:
                    return candidate
    return None


def next_runs(schedule: JobSchedule, after: datetime, count: int = 3) -> list[datetime]:
    """Up to ``count`` upcoming fire times strictly after ``after``."""
    moments: list[datetime] = []
    cursor = after
    for _ in range(max(0, count)):
        moment = next_fire(schedule, cursor)
        if moment is None:
            break
        moments.append(moment)
        cursor = moment
    return moments


def minimum_gap_minutes(schedule: JobSchedule, after: datetime) -> float | None:
    """Minutes between the first two upcoming fires, or ``None`` when fewer than two."""
    if schedule.kind == "once":
        return None
    moments = next_runs(schedule, after, 2)
    if len(moments) < 2:
        return None
    return (moments[1] - moments[0]).total_seconds() / 60.0


def schedule_error(
    schedule: JobSchedule, *, now: datetime, min_interval_minutes: int = 0
) -> str:
    """Empty when the schedule is valid and will fire; otherwise a readable reason."""
    try:
        if schedule.kind == "once":
            if schedule.cron.strip():
                return "a one-shot job must not also set cron"
            tz = resolve_timezone(schedule.timezone)
            moment = parse_run_at(schedule.run_at, tz)
            if moment.astimezone(timezone.utc) <= now.astimezone(timezone.utc):
                return (
                    f"run_at {moment.isoformat()} is in the past "
                    f"(now is {now.astimezone(moment.tzinfo).isoformat()})"
                )
            return ""
        if schedule.kind != "cron":
            return "schedule kind must be 'cron' or 'once'"
        if not schedule.cron.strip():
            return "cron is required for a recurring job"
        if schedule.run_at.strip():
            return "a recurring job must not also set run_at"
        first = next_fire(schedule, now)
        if first is None:
            return "this cron expression never fires"
        if min_interval_minutes > 0:
            gap = minimum_gap_minutes(schedule, now)
            if gap is not None and gap < min_interval_minutes - 1e-6:
                return (
                    f"runs are {gap:.0f} minutes apart; the minimum interval is "
                    f"{min_interval_minutes} minutes"
                )
        return ""
    except ScheduleError as exc:
        return str(exc)


def human_schedule(schedule: JobSchedule) -> str:
    """A short readable description of a schedule for the UI and tool results."""
    zone = f" ({schedule.timezone})" if schedule.timezone.strip() else ""
    if schedule.kind == "once":
        try:
            tz = resolve_timezone(schedule.timezone)
            moment = parse_run_at(schedule.run_at, tz)
        except ScheduleError:
            return f"Once at {schedule.run_at}{zone}"
        return f"Once at {moment:%Y-%m-%d %H:%M}{zone}"
    expr = " ".join((schedule.cron or "").split())
    parts = expr.split()
    if len(parts) == 5:
        minute, hour, dom, month, dow = parts
        when = ""
        if minute.startswith("*/") and hour == dom == month == dow == "*":
            when = f"Every {minute[2:]} minutes"
        elif minute.isdigit() and hour == "*" and dom == month == dow == "*":
            when = "Hourly" if minute == "0" else f"Hourly at :{int(minute):02d}"
        elif minute.isdigit() and hour.isdigit() and dom == month == "*":
            clock = f"{int(hour):02d}:{int(minute):02d}"
            if dow == "*":
                when = f"Daily at {clock}"
            elif dow == "1-5":
                when = f"Weekdays at {clock}"
            elif dow in {"0", "7"}:
                when = f"Sundays at {clock}"
            elif dow == "6":
                when = f"Saturdays at {clock}"
        if when:
            return f"{when}{zone}"
    return f"Cron {expr or '(empty)'}{zone}"


# ------------------------------------------------------------------------ store


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomic JSON write: same-directory temp file, then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, path)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass
        raise
    return path


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _iso(moment: datetime) -> str:
    """Store timestamps as ISO-8601 in UTC with an explicit offset."""
    return moment.astimezone(timezone.utc).isoformat()


def parse_iso(value: str) -> datetime | None:
    """Parse a stored ISO timestamp to an aware UTC datetime, or ``None``."""
    text = (value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def new_job_id() -> str:
    return f"job_{secrets.token_hex(4)}"


def new_run_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime(
        "%Y%m%d-%H%M%S"
    )
    return f"run_{stamp}_{secrets.token_hex(3)}"


def job_layout(settings: Settings, job_id: str) -> JobLayout:
    """Resolve the on-disk locations for one job and the shared workspace."""
    if not _ID_PATTERN.match(job_id or ""):
        raise ValueError(f"invalid job id {job_id!r}")
    container = Path(settings.llm_agent_dir)
    root = container / JOBS_DIR / job_id
    return JobLayout(
        job_id=job_id,
        container=container,
        root=root,
        workspace=resolve_workspace(settings),
        storage=root / STORAGE_DIR,
        runs=root / RUNS_DIR,
    )


class JobStore:
    """Reads and writes job configs and run records under ``llm_agent_dir/jobs``."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def root(self) -> Path:
        return Path(self.settings.llm_agent_dir) / JOBS_DIR

    def layout(self, job_id: str) -> JobLayout:
        return job_layout(self.settings, job_id)

    def default_options(self) -> JobOptions:
        return JobOptions(
            exec_mode="job",
            retention_runs=max(1, int(self.settings.web_jobs_default_retention_runs)),
            retention_days=max(0, int(self.settings.web_jobs_default_retention_days)),
        )

    def list_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(path.name for path in self.root.iterdir() if path.is_dir())

    def list_jobs(self) -> list[Job]:
        jobs: list[Job] = []
        for job_id in self.list_ids():
            job = self.get(job_id)
            if job is not None:
                jobs.append(job)
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        return jobs

    def get(self, job_id: str) -> Job | None:
        try:
            path = self.layout(job_id).root / JOB_FILENAME
        except ValueError:
            return None
        data = _read_json(path)
        if data is None:
            return None
        job = Job.from_dict(data)
        if not job.id:
            job.id = job_id
        return job

    def save(self, job: Job, *, now: datetime | None = None) -> Job:
        job.updated_at = _iso(now or datetime.now(timezone.utc))
        _write_json(self.layout(job.id).root / JOB_FILENAME, job.to_dict())
        return job

    def create(
        self,
        *,
        name: str,
        goal: str,
        schedule: JobSchedule,
        options: JobOptions | Mapping[str, Any] | None = None,
        enabled: bool = True,
        status: str = "",
        source: str = "user",
        origin: Mapping[str, Any] | None = None,
        expires_at: str = "",
        max_runs: int = 0,
        now: datetime | None = None,
    ) -> Job:
        moment = now or datetime.now(timezone.utc)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if isinstance(options, JobOptions):
            resolved_options = options
        elif isinstance(options, Mapping):
            defaults = self.default_options().to_dict()
            defaults.update(options)
            resolved_options = JobOptions.from_dict(defaults)
        else:
            resolved_options = self.default_options()
        job_id = new_job_id()
        while (self.root / job_id).exists():
            job_id = new_job_id()
        first = next_fire(JobSchedule.from_dict(schedule), moment)
        job = Job(
            id=job_id,
            name=name.strip(),
            goal=goal,
            schedule=JobSchedule.from_dict(schedule),
            options=resolved_options,
            enabled=bool(enabled),
            status=status or "active",
            source=source,
            origin=dict(origin or {}),
            created_at=_iso(moment),
            updated_at=_iso(moment),
            next_run_at=_iso(first) if first is not None and enabled else "",
            expires_at=expires_at,
            max_runs=max(0, int(max_runs)),
        )
        self.save(job, now=moment)
        LOGGER.info("job created id=%s name=%s source=%s", job.id, job.name, job.source)
        return job

    def update(
        self,
        job_id: str,
        *,
        name: Any = None,
        goal: Any = None,
        schedule: Any = None,
        options: Any = None,
        enabled: Any = None,
        status: Any = None,
        expires_at: Any = None,
        max_runs: Any = None,
        last_run_at: Any = None,
        last_status: Any = None,
        last_run_id: Any = None,
        next_run_at: Any = None,
        runs_count: Any = None,
        now: datetime | None = None,
    ) -> Job | None:
        """Patch the given fields; recomputes ``next_run_at`` when timing changes."""
        job = self.get(job_id)
        if job is None:
            return None
        moment = now or datetime.now(timezone.utc)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        timing_changed = False
        if name is not None:
            job.name = str(name)
        if goal is not None:
            job.goal = str(goal)
        if schedule is not None:
            job.schedule = JobSchedule.from_dict(schedule)
            timing_changed = True
        if options is not None:
            job.options = JobOptions.from_dict(options)
        if enabled is not None:
            job.enabled = bool(enabled)
            timing_changed = True
        if status is not None:
            job.status = str(status)
        if expires_at is not None:
            job.expires_at = str(expires_at)
        if max_runs is not None:
            job.max_runs = max(0, int(max_runs))
        if last_run_at is not None:
            job.last_run_at = str(last_run_at)
        if last_status is not None:
            job.last_status = str(last_status)
        if last_run_id is not None:
            job.last_run_id = str(last_run_id)
        if runs_count is not None:
            job.runs_count = max(0, int(runs_count))
        if next_run_at is not None:
            job.next_run_at = str(next_run_at)
        elif timing_changed:
            first = (
                next_fire(job.schedule, moment)
                if job.enabled and job.status == "active"
                else None
            )
            job.next_run_at = _iso(first) if first is not None else ""
        self.save(job, now=moment)
        return job

    def delete(self, job_id: str) -> bool:
        try:
            root = self.layout(job_id).root
        except ValueError:
            return False
        if not root.is_dir():
            return False
        import shutil

        shutil.rmtree(root)
        LOGGER.info("job deleted id=%s", job_id)
        return True

    # ------------------------------------------------------------------ runs

    def runs_dir(self, job_id: str) -> Path:
        return self.layout(job_id).runs

    def write_run(self, job_id: str, run: JobRun) -> Path:
        return _write_json(self.runs_dir(job_id) / f"{run.run_id}.json", run.to_dict())

    def read_run(self, job_id: str, run_id: str) -> JobRun | None:
        if not _ID_PATTERN.match(run_id or ""):
            return None
        data = _read_json(self.runs_dir(job_id) / f"{run_id}.json")
        return JobRun.from_dict(data) if data is not None else None

    def list_runs(self, job_id: str) -> list[JobRun]:
        runs_dir = self.runs_dir(job_id)
        runs: list[JobRun] = []
        if runs_dir.is_dir():
            for path in sorted(runs_dir.glob("*.json")):
                data = _read_json(path)
                if data is None:
                    continue
                run = JobRun.from_dict(data)
                if not run.run_id:
                    run.run_id = path.stem
                runs.append(run)
        runs.sort(key=lambda run: (run.started_at, run.run_id), reverse=True)
        return runs

    def run_log_path(self, job_id: str, run_id: str) -> Path:
        return self.runs_dir(job_id) / f"{run_id}.log"

    def recover_stale_runs(self, now: datetime | None = None) -> int:
        """Mark records left ``running`` by a dead worker as ``aborted``."""
        moment = now or datetime.now(timezone.utc)
        changed = 0
        for job_id in self.list_ids():
            for run in self.list_runs(job_id):
                if run.status != "running":
                    continue
                run.status = "aborted"
                run.finished_at = _iso(moment)
                if not run.error:
                    run.error = "the worker stopped before the run finished"
                self.write_run(job_id, run)
                changed += 1
        if changed:
            LOGGER.warning("marked %d stale job run(s) as aborted", changed)
        return changed


def prune_runs(
    layout: JobLayout,
    options: JobOptions,
    *,
    now: datetime | None = None,
    keep_run_id: str = "",
) -> int:
    """Delete old run records/logs by count and age; always keep newest + protected.

    Two independent criteria: at most ``retention_runs`` runs are kept (the newest
    first), and runs whose ``started_at`` is older than ``retention_days`` are
    dropped (``0`` disables the age rule). The newest run and any currently
    running one are never deleted.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    runs_dir = layout.runs
    if not runs_dir.is_dir():
        return 0

    entries: list[tuple[str, str, str]] = []  # (started_at, run_id, status)
    for path in sorted(runs_dir.glob("*.json")):
        data = _read_json(path)
        if data is None:
            continue
        entries.append(
            (
                str(data.get("started_at") or ""),
                str(data.get("run_id") or path.stem),
                str(data.get("status") or ""),
            )
        )
    if not entries:
        return 0
    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    protected = {keep_run_id, entries[0][1]}
    protected.update(run_id for _, run_id, status in entries if status == "running")

    cutoff = (
        moment - timedelta(days=options.retention_days)
        if options.retention_days > 0
        else None
    )
    removed = 0
    for index, (started_at, run_id, _status) in enumerate(entries):
        if run_id in protected:
            continue
        over_count = index >= max(1, options.retention_runs)
        started = parse_iso(started_at)
        too_old = cutoff is not None and started is not None and started < cutoff
        if not (over_count or too_old):
            continue
        for suffix in (".json", ".log"):
            target = runs_dir / f"{run_id}{suffix}"
            try:
                if target.is_file():
                    target.unlink()
            except OSError as exc:
                LOGGER.warning("could not prune job run file %s: %s", target, exc)
        removed += 1
    return removed


__all__ = [
    "AGENT_DEFAULT_EXPIRES_DAYS",
    "CronSpec",
    "JOBS_DIR",
    "JOB_EXEC_MODES",
    "JOB_FILENAME",
    "JOB_STATUSES",
    "Job",
    "JobLayout",
    "JobOptions",
    "JobRun",
    "JobSchedule",
    "JobStore",
    "RUNS_DIR",
    "ScheduleError",
    "human_schedule",
    "job_layout",
    "minimum_gap_minutes",
    "new_job_id",
    "new_run_id",
    "next_fire",
    "next_runs",
    "parse_cron",
    "parse_iso",
    "parse_run_at",
    "prune_runs",
    "resolve_timezone",
    "schedule_error",
]

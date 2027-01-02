"""The web interface server: FastAPI + SSE over one subprocess worker per run.

Run creation spawns a ``web.worker`` subprocess (never the agent in-process),
a per-worker pump thread drains its events into a bounded buffer, and the SSE
endpoint replays that buffer to subscribers. Two-tier stop: the graceful
``stop`` command ends the run at its next turn boundary, and if the worker is
still alive ``STOP_GRACE_SECONDS`` later the server escalates to SIGTERM
(then SIGKILL inside the worker handle).

Auth: when ``web_auth_token`` is set every ``/api/`` request must carry
``Authorization: Bearer <token>`` (single user; the token is never logged).
Settings the UI edits persist in a web-only overlay (``web/settings_store.py``)
and reach workers through an explicit spawn environment; ``.env`` keeps serving
console and CLI runs untouched.

Beyond the live run surface, the server serves durable history: the merged task
transcript (``/api/tasks/{id}/transcript``, every run's journal in one list),
the task list (paginated, with the live worker per task), per-run log files
(``/api/tasks/{id}/runs/{run_id}/log``) and the editable settings surface
(``GET``/``PATCH /api/settings``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import checkpoint
from agents.jobs import (
    JOB_EXEC_MODES,
    Job,
    JobOptions,
    JobSchedule,
    JobStore,
    human_schedule,
    next_fire,
    next_runs,
    parse_run_at,
    resolve_timezone,
    schedule_error,
)
from agents.tasks import RUNTIME_DIR, RUNS_DIR, STORAGE_DIR, TASKS_DIR
from core import run_log
from core.config import Settings
from tools.execution.jobs import JOBS_DIR, JobRegistry
from tools.files.checklist import checklist_progress
from tools.files.service import FileTools
from web import dependencies, events, log_stream, settings_store, transcript, uploads
from web.scheduler import JobScheduler
from web.workers import AgentWorker, WorkerError, build_worker_env

LOGGER = logging.getLogger("web.app")

#: How long a graceful stop may take before SIGTERM escalates. A stop now cancels
#: the run's scope, which kills its commands, jobs and MCP servers at once; this
#: grace only covers a worker finishing its own cleanup and exit.
STOP_GRACE_SECONDS = 10.0
#: Events one run keeps buffered for late or reconnecting subscribers.
EVENT_BUFFER = 1000
#: Seconds a quiet SSE stream waits before a keep-alive comment.
SSE_HEARTBEAT_SECONDS = 15.0
#: How many trailing log lines the log-tail endpoint serves at most.
LOG_TAIL_MAX_LINES = 2000
#: The built SPA (`npm --prefix webui run build`), served at `/` when present.
SPA_DIST = Path(__file__).resolve().parent.parent / "webui" / "dist"
#: Raster image extensions the workspace preview modal may render inline. SVG is
#: deliberately excluded (XML can carry script); everything else stays a download.
INLINE_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
}


class RunRequest(BaseModel):
    goal: str = ""
    task_id: str = ""
    resume: bool = False
    replan: bool = False
    review_only: bool = False
    #: Staged upload ids (from ``POST /api/uploads``) attached to the goal message.
    attachments: list[str] = []
    #: Per-run autonomy overrides; empty keeps the configured setting.
    exec_mode: str = ""
    plan_mode: str = ""
    task_reviewer_mode: str = ""


class MessageRequest(BaseModel):
    text: str = ""
    #: Staged upload ids attached to the injected user turn.
    attachments: list[str] = []


class ApprovalRequest(BaseModel):
    nonce: str = ""
    decision: str = ""


class PlanAnswersRequest(BaseModel):
    nonce: str = ""
    answers: list[dict[str, Any]] = []


class SettingsRequest(BaseModel):
    values: dict[str, Any] = {}


class ScheduleRequest(BaseModel):
    kind: str = "cron"
    cron: str = ""
    timezone: str = ""
    run_at: str = ""


class JobOptionsRequest(BaseModel):
    exec_mode: str = ""
    notify: bool | None = None
    overlap: str = ""
    catch_up: str = ""
    retention_runs: int | None = None
    retention_days: int | None = None


class JobRequest(BaseModel):
    name: str = ""
    goal: str = ""
    schedule: ScheduleRequest = Field(default_factory=ScheduleRequest)
    enabled: bool = True
    options: JobOptionsRequest = Field(default_factory=JobOptionsRequest)
    expires_at: str = ""
    max_runs: int = 0


class JobPatchRequest(BaseModel):
    name: str | None = None
    goal: str | None = None
    schedule: ScheduleRequest | None = None
    enabled: bool | None = None
    options: JobOptionsRequest | None = None
    expires_at: str | None = None
    max_runs: int | None = None


class JobPreviewRequest(BaseModel):
    schedule: ScheduleRequest = Field(default_factory=ScheduleRequest)


#: The valid values of the per-run autonomy overrides (the Settings literals).
_EXEC_MODES = ("disabled", "manual", "review", "job", "permissive", "dangerous")
_PLAN_MODES = ("off", "only", "auto", "existing")
_REVIEWER_MODES = ("off", "review", "fix")


def _job_schedule(body: ScheduleRequest) -> JobSchedule:
    return JobSchedule(
        kind=body.kind.strip() or "cron",
        cron=body.cron.strip(),
        timezone=body.timezone.strip(),
        run_at=body.run_at.strip(),
    )


def _job_iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _validate_job_schedule(schedule: JobSchedule, now: datetime) -> None:
    error = schedule_error(schedule, now=now)
    if error:
        raise HTTPException(status_code=422, detail=f"invalid schedule: {error}")


def _normalize_expires_at(value: str, schedule: JobSchedule) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    try:
        moment = parse_run_at(text, resolve_timezone(schedule.timezone))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"invalid expires_at: {exc}") from exc
    return moment.isoformat()


def _job_options(
    store: JobStore, body: JobOptionsRequest | None, *, base: JobOptions | None = None
) -> JobOptions:
    """Validate and merge job options; jobs accept only non-interactive exec modes."""
    defaults = (base or store.default_options()).to_dict()
    if body is not None:
        if body.exec_mode.strip():
            defaults["exec_mode"] = body.exec_mode.strip()
        if body.notify is not None:
            defaults["notify"] = body.notify
        if body.overlap.strip():
            defaults["overlap"] = body.overlap.strip()
        if body.catch_up.strip():
            defaults["catch_up"] = body.catch_up.strip()
        if body.retention_runs is not None:
            if body.retention_runs < 1:
                raise HTTPException(
                    status_code=422, detail="retention_runs must be at least 1"
                )
            defaults["retention_runs"] = body.retention_runs
        if body.retention_days is not None:
            if body.retention_days < 0:
                raise HTTPException(
                    status_code=422, detail="retention_days must be 0 or more"
                )
            defaults["retention_days"] = body.retention_days
    options = JobOptions.from_dict(defaults)
    if options.exec_mode not in JOB_EXEC_MODES:
        raise HTTPException(
            status_code=422,
            detail=(
                "jobs run unattended; exec_mode must be one of "
                + ", ".join(JOB_EXEC_MODES)
            ),
        )
    if options.overlap not in ("skip", "queue", "allow"):
        raise HTTPException(
            status_code=422, detail="overlap must be one of skip, queue, allow"
        )
    if options.catch_up not in ("skip", "once"):
        raise HTTPException(status_code=422, detail="catch_up must be one of skip, once")
    return options


class _RunRecord:
    """Server-side state for one worker: a bounded event buffer and its pump thread."""

    def __init__(self, worker_id: str, worker: AgentWorker) -> None:
        self.worker_id = worker_id
        self.worker = worker
        self.task_id = ""
        self.done = False
        # Live activity derived from the event stream, so the task list can show
        # which task is running and in which phase without reading disk.
        self.phase = ""
        self.paused = False
        self.finished = False
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_BUFFER)
        self._total = 0
        self._cond = threading.Condition()
        self._pump = threading.Thread(target=self._pump_loop, daemon=True, name=f"pump-{worker_id}")

    @property
    def activity(self) -> tuple[str, str]:
        """``(status, phase label)`` of this run: ``"running"``/``"paused"`` or empty."""
        with self._cond:
            if self.done or self.finished:
                return "", ""
            return ("paused" if self.paused else "running"), self.phase

    def start(self) -> None:
        self._pump.start()

    def stop(self) -> None:
        """Ask the run to stop gracefully; escalate to SIGTERM if it lingers."""

        def escalate() -> None:
            deadline = time.monotonic() + STOP_GRACE_SECONDS
            while self.worker.alive and time.monotonic() < deadline:
                time.sleep(0.1)
            if self.worker.alive:
                self.worker.terminate()

        threading.Thread(target=escalate, daemon=True, name=f"stop-{self.worker_id}").start()

    @property
    def event_count(self) -> int:
        with self._cond:
            return self._total

    def since(self, index: int) -> tuple[list[dict[str, Any]], int, bool]:
        """Events buffered after ``index``, plus the buffer total and whether the run ended."""
        with self._cond:
            first = self._total - len(self._events)
            batch = list(islice(self._events, max(0, index - first), None))
            return batch, self._total, self.done

    def wait(self, index: float, timeout: float = SSE_HEARTBEAT_SECONDS) -> None:
        """Block until events past ``index`` arrive or the run ends (or the heartbeat is due)."""
        with self._cond:
            self._cond.wait_for(lambda: self._total > index or self.done, timeout=timeout)

    def _pump_loop(self) -> None:
        while True:
            started = time.monotonic()
            try:
                batch = self.worker.poll(timeout=0.25)
            except (OSError, WorkerError):
                batch = []
            if not batch and self.worker.alive and time.monotonic() - started < 0.01:
                # A poll that returns immediately with nothing must not spin this
                # thread at 100% CPU: a real worker blocks for the timeout, so a
                # fast empty return means back off a beat before asking again.
                time.sleep(0.05)
            if batch:
                with self._cond:
                    for payload in batch:
                        # Server-authoritative seq: the single funnel here covers
                        # every event (including approval cards that bypass the
                        # runner's own emit), so it doubles as the SSE ``id``.
                        self._total += 1
                        payload["seq"] = self._total
                        self._events.append(payload)
                        kind = payload.get("type")
                        if kind == events.KIND_RUN_STARTED and payload.get("task_id"):
                            self.task_id = str(payload["task_id"])
                        elif kind == events.KIND_PHASE:
                            if payload.get("status") == "started":
                                self.phase = str(payload.get("label") or "")
                        elif kind == events.KIND_LOOP:
                            # A loop event means a paused run is executing again.
                            self.paused = False
                        elif kind == events.KIND_RUN_PAUSED:
                            self.paused = True
                        elif kind in (events.KIND_RUN_FINISHED, events.KIND_RUN_STOPPED):
                            self.phase = ""
                            self.finished = True
                    self._cond.notify_all()
            if not self.worker.alive:
                # One last drain of whatever died in the pipe, then close the run.
                try:
                    final = self.worker.poll(timeout=0.0)
                except (OSError, WorkerError):
                    final = []
                if final:
                    with self._cond:
                        for payload in final:
                            self._total += 1
                            payload["seq"] = self._total
                            self._events.append(payload)
                        self._cond.notify_all()
                with self._cond:
                    self.done = True
                    self._cond.notify_all()
                return


class _Idempotency:
    """Bounded TTL memo of a client's ``Idempotency-Key`` to its first outcome.

    A retried submission over a flaky link must not spawn a second worker or
    inject the same message twice. Single-process server state: entries expire
    after ``ttl`` seconds and the oldest are evicted past ``max_entries``.
    """

    def __init__(self, *, ttl: float = 600.0, max_entries: int = 256) -> None:
        self._ttl = ttl
        self._max = max_entries
        self._lock = threading.Lock()
        self._seen: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        if not key:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._seen.get(key)
            if entry is None:
                return None
            stored_at, payload = entry
            if now - stored_at > self._ttl:
                self._seen.pop(key, None)
                return None
            return dict(payload)

    def put(self, key: str, payload: dict[str, Any]) -> None:
        if not key:
            return
        now = time.monotonic()
        with self._lock:
            self._seen = {
                stored: value
                for stored, value in self._seen.items()
                if now - value[0] <= self._ttl
            }
            self._seen[key] = (now, dict(payload))
            while len(self._seen) > self._max:
                oldest = min(self._seen, key=lambda stored: self._seen[stored][0])
                self._seen.pop(oldest, None)


def _int_field(value: Any) -> int:
    """A non-negative int from a persisted JSON field, else 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _tail_lines(path: Path, count: int) -> list[str]:
    """The last ``count`` lines of a file, read from the end in 8 KiB blocks."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        block = 8192
        data = b""
        while data.count(b"\n") <= count and size > 0:
            read = min(block, size)
            size -= read
            handle.seek(size)
            data = handle.read(read) + data
    return data.decode("utf-8", errors="replace").splitlines()[-count:]


def _log_path(settings: Settings) -> Path:
    """The active log file: the exact override, else the run's dated file."""
    if settings.log_file.strip():
        return Path(settings.log_file)
    if not settings.log_dir.strip():
        return Path()
    return (
        Path(settings.log_dir) / f"{settings.log_file_prefix.strip() or 'agent'}-{date.today()}.log"
    )


def _task_runtime(settings: Settings, task_id: str) -> Path:
    """The runtime directory of one task, guarded against traversal."""
    tasks_root = Path(settings.llm_agent_dir) / TASKS_DIR
    runtime = (tasks_root / task_id / RUNTIME_DIR).resolve()
    if not str(runtime).startswith(str(tasks_root.resolve())):
        raise HTTPException(status_code=404, detail="unknown task")
    return runtime


def _sweep_stale_jobs(
    settings: Settings, task_id: str, *, include_persisted: bool = False
) -> None:
    """Kill background jobs an earlier run of this task left behind.

    The run that is stopping kills its own jobs through its cancel scope; this
    sweep reaches jobs from previous runs, whose registry no longer exists. The
    sweep checks ``/proc/<pid>/cmdline`` before killing, so a reused pid is safe.
    A job started with ``persist=True`` survives the sweep unless
    ``include_persisted`` is set: a run stop leaves it alone, task deletion does not.
    """
    if not task_id:
        return
    try:
        runtime = _task_runtime(settings, task_id)
        jobs_root = runtime / JOBS_DIR
        if not jobs_root.is_dir():
            return
        JobRegistry(runtime).cleanup_stale(include_persisted=include_persisted)
    except (HTTPException, OSError, ValueError) as exc:
        LOGGER.warning("stale job sweep failed for task %s: %s", task_id, exc)


def _task_dir(settings: Settings, task_id: str) -> tuple[Path, Path, dict[str, Any]]:
    """``(tasks_root, task_dir, manifest)`` for one task, guarded against traversal."""
    tasks_root = (Path(settings.llm_agent_dir) / TASKS_DIR).resolve()
    task_dir = (tasks_root / task_id).resolve()
    if not str(task_dir).startswith(str(tasks_root)) or not task_dir.is_dir():
        raise HTTPException(status_code=404, detail="unknown task")
    manifest: dict[str, Any] = {}
    try:
        data = json.loads((task_dir / RUNTIME_DIR / "task.json").read_text(encoding="utf-8"))
        if isinstance(data, dict):
            manifest = data
    except (OSError, ValueError):
        pass
    return tasks_root, task_dir, manifest


def _task_file_tools(settings: Settings, task_dir: Path, manifest: dict[str, Any]) -> FileTools:
    """Sandboxed file tools over one task's workspace root and its ``.task/`` storage."""
    workspace = str(manifest.get("workspace") or settings.llm_agent_workspace or task_dir.parent)
    storage = task_dir / STORAGE_DIR
    return FileTools(
        workspace,
        task_root=str(storage) if storage.is_dir() else None,
        access_mode=settings.llm_agent_access_mode,
    )


def create_app(settings: Settings | None = None, *, start_scheduler: bool = True) -> FastAPI:
    # The UI's overlay wins over ``.env``/shell defaults when settings is not supplied.
    if settings is None:
        settings = settings_store.apply_overlay(Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        if start_scheduler and app.state.settings.web_jobs_enabled:
            app.state.scheduler.start()
        try:
            yield
        finally:
            app.state.scheduler.stop()

    app = FastAPI(title="Mel-harness", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.settings = settings
    app.state.workers = {}
    app.state.lock = threading.Lock()
    app.state.idempotency = _Idempotency()
    app.state.deps = dependencies.build_manager(cwd=Path(__file__).resolve().parent.parent)
    app.state.scheduler = JobScheduler(settings)

    @app.middleware("http")
    async def authenticate(request: Request, call_next: Any) -> Any:  # type: ignore[no-untyped-def]
        if request.url.path.startswith("/api/"):
            token = settings.web_auth_token
            if token:
                header = request.headers.get("authorization", "")
                scheme, _, value = header.partition(" ")
                if scheme.lower() != "bearer" or not secrets.compare_digest(value.strip(), token):
                    return JSONResponse({"error": "unauthorized"}, status_code=401)
            request.state.user = request.headers.get("x-user", "").strip() or "default"
        return await call_next(request)

    # Compress the JSON/static surface for slow links (VPN). Starlette's default
    # exclusions keep ``text/event-stream`` uncompressed, so SSE stays live.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    def record_for(worker_id: str) -> _RunRecord:
        with app.state.lock:
            record = app.state.workers.get(worker_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return record

    def attachment_ids(raw: list[str]) -> list[str]:
        """Validate staged upload ids for one message (dedupe, cap, existence)."""
        current = app.state.settings
        unique: list[str] = []
        for value in raw or []:
            text = str(value or "").strip()
            if text and text not in unique:
                unique.append(text)
        limit = int(current.web_upload_max_files)
        if len(unique) > limit:
            raise HTTPException(
                status_code=422,
                detail=f"at most {limit} attachments per message",
            )
        container = Path(current.llm_agent_dir)
        for value in unique:
            if uploads.staged_upload(container, value) is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"unknown or expired attachment: {value!r}",
                )
        return unique

    @app.post("/api/uploads", status_code=201)
    async def upload_attachment(request: Request, name: str = "") -> dict[str, Any]:
        """Stage one uploaded file (raw body) and return its id and descriptor.

        One request carries one file ("Content-Type: application/octet-stream") so
        no multipart dependency is needed. The cap is enforced while streaming.
        """
        if not str(name).strip():
            raise HTTPException(status_code=400, detail="name must not be empty")
        current = app.state.settings
        container = Path(current.llm_agent_dir)
        uploads.cleanup_stale(container)
        writer = uploads.StagedWriter(
            container, name, max_bytes=int(current.web_upload_max_bytes)
        )
        try:
            async for chunk in request.stream():
                writer.write(chunk)
        except uploads.UploadTooLarge as exc:
            writer.abort()
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except BaseException:
            writer.abort()
            raise
        descriptor = writer.finish()
        LOGGER.info(
            "upload staged id=%s kind=%s bytes=%d",
            descriptor["upload_id"],
            descriptor["kind"],
            descriptor["size"],
        )
        return descriptor

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """What the app believes it is: the page that answers 'is it configured right?'."""
        current = app.state.settings
        key = current.api_key.get_secret_value()
        api_key_set = bool(key) and key != "none"
        model_configured = bool(
            str(current.api_base or "").strip()
            or api_key_set
            or (
                current.model_name.strip()
                and current.model_name.strip() != "gpt-4"
            )
        )
        return {
            "ok": True,
            "name": "Mel-harness",
            "model": current.model_name,
            "api_base": str(current.api_base or current.llm_host or ""),
            "api_key_set": api_key_set,
            "model_configured": model_configured,
            "spa_built": SPA_DIST.is_dir(),
            "auth_required": bool(current.web_auth_token),
            "workspace": str(current.llm_agent_workspace or ""),
            "agent_dir": str(current.llm_agent_dir),
            "tasks_dir": str(Path(current.llm_agent_dir) / TASKS_DIR),
            "log_path": str(_log_path(current)),
            "overlay_active": settings_store.overlay_path().is_file(),
            "schema_version": events.SCHEMA_VERSION,
        }

    @app.get("/api/settings")
    async def settings_view() -> dict[str, Any]:
        return {
            "fields": settings_store.field_descriptors(app.state.settings),
            "groups": list(settings_store.GROUPS),
            "overlay_path": str(settings_store.overlay_path()),
            "overlay_active": settings_store.overlay_path().is_file(),
        }

    @app.patch("/api/settings")
    async def patch_settings(body: SettingsRequest) -> dict[str, Any]:
        """Validate against the model, persist to the overlay, apply to new runs."""
        nonlocal settings
        values = dict(body.values)
        # Empty secret submissions mean "keep the current value".
        for name in list(values):
            spec = settings_store.FIELD_BY_NAME.get(name)
            if spec is not None and spec.secret and not str(values[name] or "").strip():
                values.pop(name)
        try:
            updates = settings_store.validate_updates(values)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            settings_store.write_overlay(updates)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not save settings: {exc}") from exc
        settings = settings.model_copy(update=updates)
        app.state.settings = settings
        app.state.scheduler.set_settings(settings)
        LOGGER.info(
            "web settings updated: %s", ", ".join(sorted(updates)) or "(no changes)"
        )
        return {"ok": True, "fields": settings_store.field_descriptors(settings)}

    @app.get("/api/dependencies")
    async def dependency_view() -> dict[str, Any]:
        """The offline probe plus the actions this server is willing to run."""
        current = app.state.settings
        return {
            "probe": dependencies.probe(current),
            "actions": app.state.deps.actions(current),
            "job": app.state.deps.job(),
        }

    @app.post("/api/dependencies/actions/{action_id}")
    async def dependency_install(action_id: str) -> dict[str, Any]:
        job, error = app.state.deps.start(app.state.settings, action_id)
        if job is None:
            if error == "unknown action":
                raise HTTPException(status_code=404, detail="unknown dependency action")
            if error == "already-running":
                raise HTTPException(status_code=409, detail="an install is already running")
            raise HTTPException(status_code=409, detail=error or "install unavailable")
        LOGGER.info("dependency install started: %s (job %s)", action_id, job.id)
        return job.snapshot()

    @app.get("/api/dependencies/actions/{job_id}")
    async def dependency_job(job_id: str) -> dict[str, Any]:
        job = app.state.deps.job()
        if job is None or job["job_id"] != job_id:
            raise HTTPException(status_code=404, detail="unknown install job")
        return job

    @app.get("/api/tasks")
    async def list_tasks(limit: int = 8, offset: int = 0) -> dict[str, Any]:
        """Tasks newest-first, paginated, each tagged with its live worker (if any)."""
        current = app.state.settings
        tasks_root = Path(current.llm_agent_dir) / TASKS_DIR
        tasks: list[dict[str, Any]] = []
        if tasks_root.is_dir():
            for task_dir in sorted(tasks_root.iterdir()):
                manifest_path = task_dir / RUNTIME_DIR / "task.json"
                if not manifest_path.is_file():
                    continue
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(manifest, dict):
                    continue
                tasks.append(
                    {
                        "task_id": manifest.get("task_id", task_dir.name),
                        "goal": str(manifest.get("goal", ""))[:500],
                        "created_at": manifest.get("created_at", ""),
                        "updated_at": manifest.get("updated_at", ""),
                        "latest_run": manifest.get("latest_run", ""),
                        "plan_file": manifest.get("plan_file", ""),
                    }
                )
        tasks.sort(key=lambda task: str(task["updated_at"]), reverse=True)
        with app.state.lock:
            live = {
                record.task_id: record
                for record in app.state.workers.values()
                if record.task_id and record.worker.alive
            }
        for task in tasks:
            record = live.get(str(task["task_id"]))
            status, activity = record.activity if record is not None else ("", "")
            task["active_worker_id"] = record.worker_id if record is not None else ""
            # Live state only: an empty status is a task that is not executing.
            task["status"] = status
            task["activity"] = activity
        total = len(tasks)
        start = max(0, int(offset))
        page_size = max(1, min(int(limit), 100))
        page = tasks[start : start + page_size]
        return {
            "tasks": page,
            "total": total,
            "offset": start,
            "limit": page_size,
            "has_more": start + len(page) < total,
        }

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: str) -> dict[str, Any]:
        """Delete a task and its runtime/storage; a live run for it is terminated first."""
        current = app.state.settings
        _, task_dir, _ = _task_dir(current, task_id)
        with app.state.lock:
            doomed = [
                (worker_id, record)
                for worker_id, record in app.state.workers.items()
                if record.task_id == task_id and record.worker.alive
            ]
            for worker_id, _ in doomed:
                app.state.workers.pop(worker_id, None)
        for _, record in doomed:
            record.stop()  # two-tier stop, then the directory goes regardless
            record.worker.terminate()
        _sweep_stale_jobs(current, task_id, include_persisted=True)
        try:
            shutil.rmtree(task_dir)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"could not delete task: {exc}") from exc
        return {"ok": True, "task_id": task_id, "stopped_runs": len(doomed)}

    @app.get("/api/tasks/{task_id}/sessions")
    async def list_sessions(task_id: str) -> list[dict[str, Any]]:
        runtime = _task_runtime(app.state.settings, task_id)
        runs_root = runtime / RUNS_DIR
        sessions: list[dict[str, Any]] = []
        if runs_root.is_dir():
            for record_path in sorted(runs_root.glob("*.json")):
                data = run_log.read_record(record_path)
                if not data:
                    continue
                if data.get("status") == "running":
                    data = {**data, "status": "aborted"}
                sessions.append(
                    {
                        "run_id": data.get("run_id", record_path.stem),
                        "task_id": data.get("task_id", task_id),
                        "label": data.get("label", ""),
                        "prompt": str(data.get("prompt", ""))[:500],
                        "status": data.get("status", "unknown"),
                        "started_at": data.get("started_at", ""),
                        "elapsed_ms": data.get("elapsed_ms"),
                        "phases": data.get("phases", []),
                    }
                )
        sessions.sort(key=lambda session: str(session["started_at"]), reverse=True)
        return sessions

    @app.get("/api/tasks/{task_id}/runs/{run_id}/log")
    async def run_log_tail(task_id: str, run_id: str, tail: int = LOG_TAIL_MAX_LINES) -> dict[str, Any]:
        """A finished run's tee'd log file as structured entries.

        Each tee line is parsed back into ``{clock, level, logger, text}`` so the
        modal renders the same columns live and persisted; ``truncated`` says the
        file holds more lines than ``tail``.
        """
        runtime = _task_runtime(app.state.settings, task_id)
        guarded = (runtime / RUNS_DIR / f"{run_id}.log").resolve()
        if not str(guarded).startswith(str(runtime)) or not guarded.is_file():
            raise HTTPException(status_code=404, detail="no log for this run")
        count = max(1, min(int(tail), LOG_TAIL_MAX_LINES))
        # Read one extra line to detect truncation without counting the whole file.
        raw = _tail_lines(guarded, count + 1)
        truncated = len(raw) > count
        lines = raw[-count:] if truncated else raw
        return {
            "task_id": task_id,
            "run_id": run_id,
            "entries": [log_stream.parse_record_line(line) for line in lines],
            "truncated": truncated,
        }

    @app.get("/api/tasks/{task_id}/runs")
    async def task_runs(task_id: str) -> list[dict[str, Any]]:
        """Every invocation record of one task, oldest first, tagged with its log.

        ``has_log`` says whether a ``<run_id>.log`` file exists, so the UI can
        show the run picker without probing each run's log. A record left
        ``running`` is reported as ``aborted`` (the two-tier stop killed the
        worker before it closed its record).
        """
        runtime = _task_runtime(app.state.settings, task_id)
        runs_root = runtime / RUNS_DIR
        runs: list[dict[str, Any]] = []
        if runs_root.is_dir():
            for record_path in sorted(runs_root.glob("*.json")):
                data = run_log.read_record(record_path)
                if not data:
                    continue
                run_id = str(data.get("run_id", record_path.stem))
                status = str(data.get("status", "unknown"))
                if status == "running":
                    status = "aborted"
                guarded = (runs_root / f"{run_id}.log").resolve()
                runs.append(
                    {
                        "run_id": run_id,
                        "status": status,
                        "started_at": str(data.get("started_at", "")),
                        "elapsed_ms": data.get("elapsed_ms"),
                        "has_log": guarded.is_file()
                        and str(guarded).startswith(str(runs_root)),
                    }
                )
        runs.sort(key=lambda run: str(run["started_at"]))
        return runs

    @app.get("/api/tasks/{task_id}/status")
    async def task_status(task_id: str) -> dict[str, Any]:
        """The latest run's persisted summary for the status strip after a task switch.

        Composes existing on-disk records only — the run record (status, elapsed),
        the task-context checkpoint (iterations, token totals) and the bound plan
        state (step progress) — so no live worker is needed.
        """
        current = app.state.settings
        _, task_dir, manifest = _task_dir(current, task_id)
        runtime = _task_runtime(current, task_id)
        latest = run_log.latest_record(runtime / RUNS_DIR) or {}
        pointer = checkpoint.read_task_context(runtime) or {}
        run_id = str(latest.get("run_id") or pointer.get("run_id") or "")
        loaded = None
        for candidate in (run_id, str(pointer.get("run_id") or "")):
            if candidate:
                loaded = checkpoint.load_checkpoint(runtime, candidate)
                if loaded is not None:
                    break
        status = str(
            latest.get("status")
            or (loaded.status if loaded is not None else "")
            or pointer.get("status")
            or ""
        )
        fields = latest.get("fields") if isinstance(latest.get("fields"), dict) else {}
        phase = fields.get("phase") if isinstance(fields.get("phase"), dict) else None
        if phase is None:
            phases = latest.get("phases")
            if isinstance(phases, list) and phases and isinstance(phases[-1], dict):
                phase = {
                    "label": phases[-1].get("name", ""),
                    "status": phases[-1].get("status", ""),
                }
        if isinstance(phase, dict) and phase.get("label"):
            phase = {
                key: str(phase[key])
                for key in ("label", "status", "text")
                if phase.get(key)
            }
        else:
            phase = None
        steps_done = 0
        steps_total = 0
        plan_state = str(manifest.get("plan_state") or "")
        if plan_state:
            try:
                tools = _task_file_tools(current, task_dir, manifest)
                progress = checklist_progress(tools.sandbox, plan_state)
                steps_done = int(progress["checked"])
                steps_total = int(progress["items"])
            except (ValueError, OSError):
                pass
        return {
            "task_id": task_id,
            "run_id": run_id,
            "status": status or "idle",
            "elapsed_ms": latest.get("elapsed_ms"),
            "iteration": _int_field(fields.get("iterations"))
            if fields.get("iterations") is not None
            else (int(loaded.iterations) if loaded is not None else 0),
            "tool_calls_made": _int_field(fields.get("tool_calls_made")),
            "context_messages": len(loaded.history) if loaded is not None else 0,
            "cumulative_usage": dict(fields["usage"])
            if isinstance(fields.get("usage"), dict)
            else (dict(loaded.cumulative_usage) if loaded is not None else {}),
            "steps_done": steps_done,
            "steps_total": steps_total,
            "plan_file": str(manifest.get("plan_file") or ""),
            "phase": phase,
        }

    @app.get("/api/tasks/{task_id}/plan")
    async def task_plan(task_id: str) -> dict[str, Any]:
        _, task_dir, manifest = _task_dir(settings, task_id)
        plan_file = str(manifest.get("plan_file") or "")
        if not plan_file:
            raise HTTPException(status_code=404, detail="this task has no plan")
        tools = _task_file_tools(settings, task_dir, manifest)
        try:
            content = tools.read_file(path=plan_file, max_lines=2000)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        steps: list[dict[str, Any]] = []
        done = 0
        total = 0
        plan_state = str(manifest.get("plan_state") or "")
        if plan_state:
            try:
                progress = checklist_progress(tools.sandbox, plan_state)
                steps = progress["steps"]
                done = int(progress["checked"])
                total = int(progress["items"])
            except (ValueError, OSError):
                pass
        return {
            "task_id": task_id,
            "plan_file": plan_file,
            "plan_state": plan_state,
            "text": content,
            "steps": steps,
            "done": done,
            "total": total,
        }

    @app.get("/api/tasks/{task_id}/context")
    async def task_context(task_id: str) -> dict[str, Any]:
        """What the model would see on a resume: the context pointer + its checkpoint."""
        _, _, _ = _task_dir(app.state.settings, task_id)
        runtime = _task_runtime(app.state.settings, task_id)
        pointer = checkpoint.read_task_context(runtime)
        snapshot: dict[str, Any] | None = None
        if pointer and pointer.get("run_id"):
            loaded = checkpoint.load_checkpoint(runtime, str(pointer["run_id"]))
            if loaded is not None:
                snapshot = {
                    "run_id": loaded.run_id,
                    "status": loaded.status,
                    "summary": loaded.summary,
                    "messages": len(loaded.history),
                    "iterations": loaded.iterations,
                    "tool_calls_made": loaded.tool_calls_made,
                    "cumulative_usage": dict(loaded.cumulative_usage),
                    "prompt_usage": dict(loaded.prompt_usage),
                    "plan_file": loaded.plan_file,
                    "plan_state": loaded.plan_state,
                }
        return {"task_id": task_id, "pointer": pointer, "snapshot": snapshot}

    @app.get("/api/tasks/{task_id}/files")
    async def list_task_files(task_id: str, path: str = ".", recursive: bool = False) -> dict[str, Any]:
        _, task_dir, manifest = _task_dir(settings, task_id)
        tools = _task_file_tools(settings, task_dir, manifest)
        try:
            return tools.list_files(path=path, recursive=recursive)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/file")
    async def read_task_file(
        task_id: str, path: str, start_line: int = 1, max_lines: int = 200
    ) -> dict[str, Any]:
        _, task_dir, manifest = _task_dir(settings, task_id)
        tools = _task_file_tools(settings, task_dir, manifest)
        try:
            return tools.read_file(path=path, start_line=start_line, max_lines=max_lines)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}/download")
    async def download_task_file(task_id: str, path: str, inline: bool = False) -> Response:
        """Serve one file byte-for-byte (attachment by default, inline for images).

        The path resolves through the same ``FileTools``/``RoutedSandbox`` routing as
        the sibling file endpoints, so ``limited`` mode rejects absolute paths, ``..``
        and symlink escapes exactly as they do (``full`` mode, the default, resolves
        the host filesystem). Without ``inline`` the response is always
        ``application/octet-stream`` with ``nosniff`` so nothing is rendered inline.
        With ``inline=true`` a whitelisted raster image gets its image media type and
        an inline disposition; every other file keeps the attachment response.
        """
        _, task_dir, manifest = _task_dir(settings, task_id)
        tools = _task_file_tools(settings, task_dir, manifest)
        try:
            result = tools.read_bytes(path=path)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        name = str(result["path"]).rsplit("/", 1)[-1] or "download"
        # A quote or backslash would end the quoted ``filename=`` value early, and a
        # control character cannot ride in a header at all: drop both from both forms.
        clean = "".join(
            ch for ch in name if ch not in '"\\' and ord(ch) >= 32 and ord(ch) != 127
        )
        ascii_name = clean.encode("ascii", "ignore").decode("ascii").strip() or "download"
        media_type = INLINE_IMAGE_TYPES.get(Path(name).suffix.lower()) if inline else None
        disposition = "inline" if media_type else "attachment"
        return Response(
            content=bytes(result["data"]),
            media_type=media_type or "application/octet-stream",
            headers={
                "Content-Disposition": (
                    f'{disposition}; filename="{ascii_name}"; '
                    f"filename*=UTF-8''{quote(clean)}"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/tasks/{task_id}/transcript")
    async def task_transcript(
        task_id: str, limit: int = 2000, before: str = ""
    ) -> dict[str, Any]:
        """The task as one conversation: every run's journal, oldest first, paged.

        Each entry carries its ``run_id`` so the chat view can draw run dividers.
        ``before`` is an exclusive keyset cursor (``<run_id>:<index>``, from the
        previous page's ``next_before``); empty serves the newest page. Legacy
        tasks (no ``context.json`` pointer, therefore pre-checkpoint) serve only
        their newest run — their journals were never meant to be one story — and
        the response says ``legacy: true`` so the UI can explain the cut.
        """
        current = app.state.settings
        runtime = _task_runtime(current, task_id)
        try:
            page = transcript.read_transcript(
                runtime,
                current.llm_agent_journal_dir.strip(),
                limit=limit,
                before=before,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"task_id": task_id, **page}

    def _jobs_store() -> JobStore:
        return JobStore(app.state.settings)

    def _job_or_404(job_id: str) -> Job:
        job = _jobs_store().get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return job

    def _job_view(job: Job) -> dict[str, Any]:
        view = job.to_dict()
        view["human"] = human_schedule(job.schedule)
        upcoming: list[str] = []
        if job.enabled and job.status == "active":
            try:
                upcoming = [
                    moment.isoformat()
                    for moment in next_runs(job.schedule, datetime.now(timezone.utc), 3)
                ]
            except ValueError:
                upcoming = []
        view["upcoming"] = upcoming
        live = app.state.scheduler.live(job.id)
        view["running"] = bool(live and live.get("alive"))
        view["live_run_id"] = live["run_id"] if view["running"] and live else ""
        view["live_trigger"] = live["trigger"] if view["running"] and live else ""
        return view

    @app.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        store = _jobs_store()
        defaults = store.default_options()
        return {
            "jobs": [_job_view(job) for job in store.list_jobs()],
            "exec_modes": list(JOB_EXEC_MODES),
            "defaults": {
                "exec_mode": "job",
                "retention_runs": defaults.retention_runs,
                "retention_days": defaults.retention_days,
            },
        }

    @app.post("/api/jobs/preview")
    async def preview_job_schedule(body: JobPreviewRequest) -> dict[str, Any]:
        schedule = _job_schedule(body.schedule)
        now = datetime.now(timezone.utc)
        error = schedule_error(schedule, now=now)
        result: dict[str, Any] = {
            "ok": not error,
            "error": error,
            "human": human_schedule(schedule),
            "next_runs": [],
        }
        if not error:
            try:
                result["next_runs"] = [
                    moment.isoformat() for moment in next_runs(schedule, now, 3)
                ]
            except ValueError as exc:
                result.update(ok=False, error=str(exc))
        return result

    @app.post("/api/jobs", status_code=201)
    async def create_job(body: JobRequest) -> dict[str, Any]:
        name = body.name.strip()
        goal = body.goal.strip()
        if not name:
            raise HTTPException(status_code=422, detail="name must not be empty")
        if not goal:
            raise HTTPException(status_code=422, detail="goal must not be empty")
        if body.max_runs < 0:
            raise HTTPException(status_code=422, detail="max_runs must be 0 or more")
        store = _jobs_store()
        schedule = _job_schedule(body.schedule)
        now = datetime.now(timezone.utc)
        _validate_job_schedule(schedule, now)
        options = _job_options(store, body.options)
        expires_at = _normalize_expires_at(body.expires_at, schedule)
        job = store.create(
            name=name,
            goal=goal,
            schedule=schedule,
            options=options,
            enabled=body.enabled,
            status="active",
            source="user",
            expires_at=expires_at,
            max_runs=body.max_runs,
            now=now,
        )
        return _job_view(job)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        return _job_view(_job_or_404(job_id))

    @app.patch("/api/jobs/{job_id}")
    async def patch_job(job_id: str, body: JobPatchRequest) -> dict[str, Any]:
        store = _jobs_store()
        job = _job_or_404(job_id)
        now = datetime.now(timezone.utc)
        changes: dict[str, Any] = {}
        schedule = job.schedule
        if body.name is not None:
            name = body.name.strip()
            if not name:
                raise HTTPException(status_code=422, detail="name must not be empty")
            changes["name"] = name
        if body.goal is not None:
            goal = body.goal.strip()
            if not goal:
                raise HTTPException(status_code=422, detail="goal must not be empty")
            changes["goal"] = goal
        schedule_changed = False
        if body.schedule is not None:
            schedule = _job_schedule(body.schedule)
            previous = (
                job.schedule.kind,
                job.schedule.cron,
                job.schedule.timezone,
                job.schedule.run_at,
            )
            if (schedule.kind, schedule.cron, schedule.timezone, schedule.run_at) != previous:
                schedule_changed = True
                _validate_job_schedule(schedule, now)
                changes["schedule"] = schedule
        if body.expires_at is not None:
            changes["expires_at"] = _normalize_expires_at(body.expires_at, schedule)
        if body.max_runs is not None:
            if body.max_runs < 0:
                raise HTTPException(status_code=422, detail="max_runs must be 0 or more")
            changes["max_runs"] = body.max_runs
        if body.options is not None:
            changes["options"] = _job_options(store, body.options, base=job.options)
        enabled = job.enabled if body.enabled is None else bool(body.enabled)
        if body.enabled is not None:
            changes["enabled"] = enabled
        status = job.status
        # A completed/expired job re-arms when enabled with a schedule that fires again.
        if enabled and status != "active" and (body.enabled is not None or schedule_changed):
            error = schedule_error(schedule, now=now)
            if error:
                raise HTTPException(
                    status_code=422, detail=f"cannot enable this job: {error}"
                )
            status = "active"
            changes["status"] = "active"
        if status == "active" and enabled:
            if schedule_changed or changes.get("status") == "active" or body.enabled is True:
                upcoming = next_fire(schedule, now)
                changes["next_run_at"] = _job_iso(upcoming) if upcoming is not None else ""
        elif body.enabled is not None and not enabled:
            changes["next_run_at"] = ""
        updated = store.update(job_id, now=now, **changes)
        if updated is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return _job_view(updated)

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict[str, Any]:
        store = _jobs_store()
        _job_or_404(job_id)
        app.state.scheduler.discard_job(job_id)
        if not store.delete(job_id):
            raise HTTPException(status_code=500, detail="could not delete job")
        return {"ok": True, "job_id": job_id}

    @app.post("/api/jobs/{job_id}/run")
    async def run_job_now(job_id: str) -> dict[str, Any]:
        job = _job_or_404(job_id)
        run_id, error = app.state.scheduler.trigger_run(job, trigger="manual")
        if error:
            status_code = 502 if "could not start" in error else 409
            raise HTTPException(status_code=status_code, detail=error)
        return {"ok": True, "job_id": job_id, "run_id": run_id}

    @app.post("/api/jobs/{job_id}/stop")
    async def stop_job(job_id: str) -> dict[str, Any]:
        _job_or_404(job_id)
        if not app.state.scheduler.stop_job(job_id):
            raise HTTPException(status_code=409, detail="this job has no active run")
        return {"ok": True, "job_id": job_id}

    @app.get("/api/jobs/{job_id}/runs")
    async def job_runs(job_id: str) -> list[dict[str, Any]]:
        _job_or_404(job_id)
        store = _jobs_store()
        runs: list[dict[str, Any]] = []
        for run in store.list_runs(job_id):
            runs.append(
                {
                    "run_id": run.run_id,
                    "job_id": run.job_id,
                    "trigger": run.trigger,
                    "status": run.status,
                    "started_at": run.started_at,
                    "finished_at": run.finished_at,
                    "elapsed_ms": run.elapsed_ms,
                    "iterations": run.iterations,
                    "tool_calls": run.tool_calls,
                    "summary": str(run.report.get("summary") or ""),
                    "error": run.error,
                    "has_log": store.run_log_path(job_id, run.run_id).is_file(),
                }
            )
        return runs

    @app.get("/api/jobs/{job_id}/runs/{run_id}")
    async def job_run_detail(job_id: str, run_id: str) -> dict[str, Any]:
        _job_or_404(job_id)
        store = _jobs_store()
        run = store.read_run(job_id, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown job run")
        payload = run.to_dict()
        payload["has_log"] = store.run_log_path(job_id, run_id).is_file()
        return payload

    @app.get("/api/jobs/{job_id}/runs/{run_id}/log")
    async def job_run_log(
        job_id: str, run_id: str, tail: int = LOG_TAIL_MAX_LINES
    ) -> dict[str, Any]:
        _job_or_404(job_id)
        store = _jobs_store()
        runs_dir = store.runs_dir(job_id).resolve()
        guarded = (runs_dir / f"{run_id}.log").resolve()
        if not str(guarded).startswith(str(runs_dir)) or not guarded.is_file():
            raise HTTPException(status_code=404, detail="no log for this run")
        count = max(1, min(int(tail), LOG_TAIL_MAX_LINES))
        raw = _tail_lines(guarded, count + 1)
        truncated = len(raw) > count
        lines = raw[-count:] if truncated else raw
        return {
            "job_id": job_id,
            "run_id": run_id,
            "entries": [log_stream.parse_record_line(line) for line in lines],
            "truncated": truncated,
        }

    @app.get("/api/logs/tail")
    async def tail_log(lines: int = 50) -> dict[str, Any]:
        if not 1 <= lines <= LOG_TAIL_MAX_LINES:
            raise HTTPException(status_code=422, detail="lines must be between 1 and 2000")
        path = _log_path(app.state.settings)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="no log file yet")
        return {"path": str(path), "lines": _tail_lines(path, lines)}

    @app.get("/api/runs")
    async def list_runs(task_id: str = "") -> list[dict[str, Any]]:
        with app.state.lock:
            records = list(app.state.workers.values())
        return [
            {
                "worker_id": record.worker_id,
                "task_id": record.task_id,
                "alive": record.worker.alive,
                "done": record.done,
                "events": record.event_count,
            }
            for record in records
            if not task_id or record.task_id == task_id
        ]

    @app.post("/api/runs", status_code=201)
    async def create_run(body: RunRequest, request: Request) -> dict[str, str]:
        attachments = attachment_ids(body.attachments)
        if not (body.goal.strip() or attachments or body.resume or body.review_only):
            raise HTTPException(status_code=400, detail="a run needs a goal, attachments, or resume")
        # A retried submission (same Idempotency-Key) returns the run it already
        # created instead of spawning a second worker.
        memo_key = (
            f"run:{request.headers.get('idempotency-key', '').strip()}"
            if request.headers.get("idempotency-key", "").strip()
            else ""
        )
        if memo_key:
            replay = app.state.idempotency.get(memo_key)
            if replay is not None:
                return {"worker_id": str(replay.get("worker_id", ""))}
        # One live run per task: a second runner on the same task would race the
        # journal and context pointer, so the caller gets the live worker instead.
        if body.task_id.strip():
            with app.state.lock:
                for worker_id, record in app.state.workers.items():
                    # A run that already emitted its end event is not live: the
                    # process may still be exiting, but a follow-up belongs to a
                    # new run, never to the finished one.
                    if (
                        record.task_id == body.task_id.strip()
                        and record.worker.alive
                        and not record.finished
                    ):
                        raise HTTPException(
                            status_code=409,
                            detail={
                                "message": "this task already has a live run",
                                "worker_id": worker_id,
                            },
                        )
        # Per-run autonomy overrides: validated here, applied by the worker.
        overrides: dict[str, str] = {}
        for field, value, valid in (
            ("llm_agent_exec_mode", body.exec_mode, _EXEC_MODES),
            ("llm_agent_plan_mode", body.plan_mode, _PLAN_MODES),
            ("llm_agent_task_reviewer_mode", body.task_reviewer_mode, _REVIEWER_MODES),
        ):
            if value and value not in valid:
                raise HTTPException(
                    status_code=422,
                    detail=f"{value!r} is not a valid {field}; expected one of {', '.join(valid)}",
                )
            if value:
                overrides[field] = value
        try:
            worker = AgentWorker.spawn(env=build_worker_env(app.state.settings))
        except OSError as exc:
            raise HTTPException(status_code=502, detail=f"worker failed to start: {exc}") from exc
        worker_id = uuid.uuid4().hex[:12]
        record = _RunRecord(worker_id, worker)
        with app.state.lock:
            app.state.workers[worker_id] = record
        record.start()
        try:
            worker.request(
                "run",
                {
                    "goal": body.goal,
                    "task_id": body.task_id,
                    "resume": body.resume,
                    "replan": body.replan,
                    "review_only": body.review_only,
                    "attachments": attachments,
                    "overrides": overrides,
                },
                timeout=30.0,
            )
        except WorkerError as exc:
            with app.state.lock:
                app.state.workers.pop(worker_id, None)
            worker.terminate()
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if memo_key:
            app.state.idempotency.put(memo_key, {"worker_id": worker_id})
        return {"worker_id": worker_id}

    async def _command(
        worker_id: str, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        record = record_for(worker_id)
        # A finished run may still be exiting; accepting a command now would
        # silently drop it, so tell the caller the run has already ended.
        if not record.worker.alive or record.finished:
            raise HTTPException(status_code=409, detail="this run has already ended")
        try:
            record.worker.post(method, params)
        except WorkerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"ok": True}

    @app.post("/api/runs/{worker_id}/messages")
    async def inject_message(
        worker_id: str, body: MessageRequest, request: Request
    ) -> dict[str, Any]:
        attachments = attachment_ids(body.attachments)
        if not body.text.strip() and not attachments:
            raise HTTPException(status_code=400, detail="text must not be empty")
        header_key = request.headers.get("idempotency-key", "").strip()
        memo_key = f"message:{worker_id}:{header_key}" if header_key else ""
        if memo_key:
            replay = app.state.idempotency.get(memo_key)
            if replay is not None:
                return {"ok": True}
        result = await _command(
            worker_id, "inject", {"text": body.text, "attachments": attachments}
        )
        if memo_key:
            app.state.idempotency.put(memo_key, {"ok": True})
        return result

    @app.post("/api/runs/{worker_id}/approvals")
    async def resolve_approval(worker_id: str, body: ApprovalRequest) -> dict[str, Any]:
        record = record_for(worker_id)
        if not body.nonce.strip():
            raise HTTPException(status_code=400, detail="nonce must not be empty")
        if body.decision.strip() not in ("approved", "denied", "approve", "deny", "allow", "reject"):
            raise HTTPException(status_code=400, detail="decision must be 'approved' or 'denied'")
        if not record.worker.alive:
            raise HTTPException(status_code=409, detail="this run has already ended")
        try:
            response = record.worker.request(
                "resolve_approval",
                {"nonce": body.nonce, "decision": body.decision},
                timeout=10.0,
            )
        except WorkerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        error = str(response.get("error", ""))
        if error:
            raise HTTPException(
                status_code=404 if "nonce" in error else 400, detail=error
            )
        return {"ok": True}

    @app.post("/api/runs/{worker_id}/plan-answers")
    async def resolve_plan_answers(worker_id: str, body: PlanAnswersRequest) -> dict[str, Any]:
        record = record_for(worker_id)
        if not body.nonce.strip():
            raise HTTPException(status_code=400, detail="nonce must not be empty")
        if not record.worker.alive:
            raise HTTPException(status_code=409, detail="this run has already ended")
        try:
            response = record.worker.request(
                "resolve_plan_answers",
                {"nonce": body.nonce, "answers": body.answers},
                timeout=10.0,
            )
        except WorkerError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        error = str(response.get("error", ""))
        if error:
            raise HTTPException(
                status_code=404 if "nonce" in error else 400, detail=error
            )
        return {"ok": True}

    @app.post("/api/runs/{worker_id}/pause")
    async def pause_run(worker_id: str) -> dict[str, Any]:
        return await _command(worker_id, "pause")

    @app.post("/api/runs/{worker_id}/resume")
    async def resume_run(worker_id: str) -> dict[str, Any]:
        return await _command(worker_id, "resume")

    @app.post("/api/runs/{worker_id}/stop")
    async def stop_run(worker_id: str) -> dict[str, Any]:
        record = record_for(worker_id)
        await _command(worker_id, "stop")
        record.stop()  # two-tier: graceful command, SIGTERM if it lingers
        # The task is the unit the user stopped: stop every live worker of this
        # task too, and kill background jobs an earlier run left behind.
        task_id = record.task_id
        if task_id:
            with app.state.lock:
                siblings = [
                    (other_id, other)
                    for other_id, other in app.state.workers.items()
                    if other_id != worker_id
                    and other.task_id == task_id
                    and other.worker.alive
                ]
            for other_id, other in siblings:
                try:
                    await _command(other_id, "stop")
                except HTTPException:
                    pass
                other.stop()
            _sweep_stale_jobs(app.state.settings, task_id)
        return {"ok": True}

    @app.delete("/api/runs/{worker_id}")
    async def remove_run(worker_id: str) -> dict[str, bool]:
        record = record_for(worker_id)
        record.worker.terminate()
        with app.state.lock:
            app.state.workers.pop(worker_id, None)
        return {"ok": True}

    @app.get("/api/runs/{worker_id}/events")
    async def run_events(request: Request, worker_id: str) -> StreamingResponse:
        record = record_for(worker_id)
        # Reconnect resumes where the client last saw: query `after` wins over the
        # SSE-standard Last-Event-ID header, both are the buffer seq the pump stamps.
        after = request.headers.get("last-event-id", "") or request.query_params.get("after", "")
        index = 0
        if str(after).strip().isdigit():
            index = max(0, int(str(after).strip()))

        async def stream() -> Any:
            nonlocal index
            while True:
                if await request.is_disconnected():
                    return
                batch, total, done = record.since(index)
                for payload in batch:
                    index += 1
                    seq = payload.get("seq") or index
                    yield f"id: {seq}\ndata: {json.dumps(payload)}\n\n"
                if done:
                    return
                await asyncio.to_thread(record.wait, index)
                if record.event_count <= index:
                    yield ": keep-alive\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Serve the built SPA at `/`. Every API route is registered first, so the
    # catch-all mount never shadows an endpoint; an unbuilt webui simply
    # leaves the server API-only.
    if SPA_DIST.is_dir():
        app.mount("/", StaticFiles(directory=SPA_DIST, html=True), name="spa")

    return app


def serve(host: str = "", port: int = 0) -> None:
    """Run the server on the configured ``web_host``/``web_port`` (CLI override allowed)."""
    import uvicorn

    settings = settings_store.apply_overlay(Settings())
    bind_host = host or settings.web_host
    bind_port = port or settings.web_port
    if not SPA_DIST.is_dir():
        LOGGER.warning(
            "the web UI is not built (%s is missing): the API runs alone until you run "
            "`make webui` (or `npm --prefix webui install && npm --prefix webui run build`)",
            SPA_DIST,
        )
    if bind_host not in {"127.0.0.1", "localhost", "::1"} and not settings.web_auth_token:
        LOGGER.warning(
            "web host %s accepts connections from other machines while WEB_AUTH_TOKEN is empty; "
            "set WEB_AUTH_TOKEN (or bind WEB_HOST=127.0.0.1) to restrict access",
            bind_host,
        )
    uvicorn.run(create_app(settings), host=bind_host, port=bind_port)


if __name__ == "__main__":
    serve()

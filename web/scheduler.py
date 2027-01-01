"""The scheduled-jobs tick loop and live job-run tracking for the web server.

The scheduler runs as a daemon thread started by the FastAPI lifespan in
``web/app.py`` when ``web_jobs_enabled`` is on. Each tick loads the job store,
fires every due job by spawning one ``web.job_worker`` subprocess (one process
per fire, same isolation as a chat run), and updates the schedule pointer
before the spawn so a crash never causes a burst of duplicate fires. Boot-time
recovery marks stale ``running`` records as ``aborted`` and honours each job's
``catch_up`` policy. Live runs are tracked in memory so the API can show a
running state, trigger run-now, and stop a run.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from agents.jobs import (
    Job,
    JobRun,
    JobStore,
    new_run_id,
    next_fire,
    parse_iso,
)
from core.config import Settings
from web.workers import AgentWorker, build_worker_env

LOGGER = logging.getLogger("web.scheduler")

#: How long a stop may take before the scheduler terminates the worker process.
STOP_GRACE_SECONDS = 10.0
#: How long one poll waits for worker output while watching a job run.
_POLL_IDLE = 0.25


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def default_spawn(settings: Settings) -> Any:
    """Spawn the job worker subprocess with the server's resolved settings."""
    return AgentWorker.spawn(
        command=[sys.executable, "-m", "web.job_worker"],
        env=build_worker_env(settings),
    )


@dataclass
class LiveJobRun:
    """One in-flight job run: the worker process and the run it is executing."""

    job_id: str
    run_id: str
    worker: Any
    trigger: str
    started_at: str
    monitor: threading.Thread | None = field(default=None)


class JobScheduler:
    """Tick loop + live map for scheduled jobs. Safe to drive from tests."""

    def __init__(
        self,
        settings: Settings,
        *,
        spawn: Callable[[Settings], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self._spawn = spawn or default_spawn
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._live: dict[str, LiveJobRun] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def set_settings(self, settings: Settings) -> None:
        """Adopt the server's current settings (PATCH /api/settings replaces them)."""
        self.settings = settings

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
        store = JobStore(self.settings)
        now = self._now()
        try:
            store.recover_stale_runs(now=now)
            self._apply_catch_up(store, now)
        except Exception:  # noqa: BLE001 - recovery must not keep the server from starting
            LOGGER.exception("job scheduler startup recovery failed")
        self._thread = threading.Thread(target=self._loop, daemon=True, name="job-scheduler")
        self._thread.start()
        LOGGER.info("job scheduler started (tick=%.1fs)", self._tick_seconds())

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self._lock:
            entries = list(self._live.values())
        for entry in entries:
            try:
                entry.worker.post("stop")
            except Exception:  # noqa: BLE001
                pass
        deadline = time.monotonic() + STOP_GRACE_SECONDS
        for entry in entries:
            while entry.worker.alive and time.monotonic() < deadline:
                time.sleep(0.05)
            if entry.worker.alive:
                try:
                    entry.worker.terminate()
                except Exception:  # noqa: BLE001
                    pass

    def _loop(self) -> None:
        while not self._stop_event.wait(self._tick_seconds()):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - one bad tick must not stop the loop
                LOGGER.exception("job scheduler tick failed")

    # --------------------------------------------------------------- queries

    def live(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._live.get(job_id)
        if entry is None:
            return None
        return {
            "run_id": entry.run_id,
            "trigger": entry.trigger,
            "started_at": entry.started_at,
            "alive": bool(entry.worker.alive),
        }

    def live_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "job_id": entry.job_id,
                    "run_id": entry.run_id,
                    "trigger": entry.trigger,
                    "started_at": entry.started_at,
                    "alive": bool(entry.worker.alive),
                }
                for entry in self._live.values()
            ]

    # ------------------------------------------------------------- scheduling

    def _now(self) -> datetime:
        moment = self._clock()
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    def _tick_seconds(self) -> float:
        return max(1.0, float(self.settings.web_jobs_tick_seconds))

    def _max_concurrent(self) -> int:
        return max(1, int(self.settings.web_jobs_max_concurrent))

    def _apply_catch_up(self, store: JobStore, now: datetime) -> None:
        """Handle slots missed while the server was down (``catch_up=skip``)."""
        for job in store.list_jobs():
            if not job.enabled or job.status != "active":
                continue
            next_at = parse_iso(job.next_run_at)
            if next_at is None or next_at > now:
                continue
            if job.options.catch_up != "skip":
                continue
            if job.schedule.kind == "once":
                store.update(
                    job.id,
                    status="completed",
                    next_run_at="",
                    last_status="missed",
                    now=now,
                )
                LOGGER.info("job %s missed its one-shot while the server was down", job.id)
                continue
            upcoming = next_fire(job.schedule, now)
            store.update(
                job.id,
                next_run_at=_iso(upcoming) if upcoming is not None else "",
                status="active" if upcoming is not None else "expired",
                now=now,
            )
            LOGGER.info(
                "job %s missed a slot while the server was down; next run %s",
                job.id,
                _iso(upcoming) if upcoming is not None else "never",
            )

    def _expired(self, job: Job, now: datetime) -> bool:
        expires = parse_iso(job.expires_at)
        if expires is not None and now >= expires:
            return True
        return job.max_runs > 0 and job.runs_count >= job.max_runs

    def _expired_after(
        self, job: Job, now: datetime, upcoming: datetime | None, *, fired: bool
    ) -> bool:
        expires = parse_iso(job.expires_at)
        if expires is not None and (now >= expires or (upcoming is not None and upcoming > expires)):
            return True
        if job.max_runs > 0 and job.runs_count + (1 if fired else 0) >= job.max_runs:
            return True
        return False

    def _advance(self, store: JobStore, job: Job, now: datetime, *, fired: bool) -> None:
        """Consume one due slot: compute the next fire or close the job."""
        if job.schedule.kind == "once":
            store.update(job.id, status="completed", next_run_at="", now=now)
            return
        upcoming = next_fire(job.schedule, now)
        if upcoming is None or self._expired_after(job, now, upcoming, fired=fired):
            store.update(job.id, status="expired", next_run_at="", now=now)
            return
        store.update(job.id, next_run_at=_iso(upcoming), now=now)

    def _due_jobs(self, store: JobStore, now: datetime) -> list[tuple[datetime, Job]]:
        due: list[tuple[datetime, Job]] = []
        for job in store.list_jobs():
            if not job.enabled or job.status != "active":
                continue
            next_at = parse_iso(job.next_run_at)
            if next_at is None:
                first = next_fire(job.schedule, now)
                if first is None:
                    store.update(job.id, status="expired", next_run_at="", now=now)
                    continue
                store.update(job.id, next_run_at=_iso(first), now=now)
                next_at = first
            if next_at <= now:
                due.append((next_at, job))
        due.sort(key=lambda item: (item[0], item[1].id))
        return due

    def _busy(self, job_id: str) -> bool:
        with self._lock:
            entry = self._live.get(job_id)
            return entry is not None and bool(entry.worker.alive)

    def _at_capacity(self) -> bool:
        with self._lock:
            active = sum(1 for entry in self._live.values() if entry.worker.alive)
        return active >= self._max_concurrent()

    def tick(self, now: datetime | None = None) -> list[str]:
        """One scheduler pass: fire every due job that policy allows."""
        moment = now or self._now()
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        store = JobStore(self.settings)
        fired: list[str] = []
        for _next_at, job in self._due_jobs(store, moment):
            if self._expired(job, moment):
                store.update(job.id, status="expired", next_run_at="", now=moment)
                LOGGER.info("job %s expired", job.id)
                continue
            if self._busy(job.id):
                if job.options.overlap == "skip":
                    self._record_skipped(store, job, moment)
                    self._advance(store, job, moment, fired=False)
                    LOGGER.info(
                        "job %s skipped: previous run still active (overlap=skip)", job.id
                    )
                    continue
                if job.options.overlap == "queue":
                    LOGGER.info("job %s queued: previous run still active", job.id)
                    continue
                # overlap == "allow": fall through and spawn another run.
            if self._at_capacity():
                LOGGER.info(
                    "job scheduler at max concurrency (%d); leaving %s due",
                    self._max_concurrent(),
                    job.id,
                )
                break
            run_id = self._fire(store, job, moment, trigger="schedule", advance=True)
            if run_id:
                fired.append(run_id)
        return fired

    def _record_skipped(self, store: JobStore, job: Job, now: datetime) -> None:
        run_id = new_run_id(now)
        stamp = _iso(now)
        store.write_run(
            job.id,
            JobRun(
                run_id=run_id,
                job_id=job.id,
                trigger="schedule",
                status="skipped",
                started_at=stamp,
                finished_at=stamp,
                error="previous run still active (overlap=skip)",
                report={"summary": "Skipped because the previous run was still active."},
            ),
        )
        store.update(
            job.id,
            last_run_at=stamp,
            last_status="skipped",
            last_run_id=run_id,
            now=now,
        )

    def _record_failure(
        self,
        store: JobStore,
        job: Job,
        run_id: str,
        trigger: str,
        now: datetime,
        message: str,
    ) -> None:
        stamp = _iso(now)
        store.write_run(
            job.id,
            JobRun(
                run_id=run_id,
                job_id=job.id,
                trigger=trigger,
                status="failed",
                started_at=stamp,
                finished_at=stamp,
                error=message,
                report={"summary": f"failed: {message}", "error": message},
            ),
        )
        try:
            store.update(
                job.id,
                last_run_at=stamp,
                last_status="failed",
                last_run_id=run_id,
                runs_count=job.runs_count + 1,
                now=now,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("could not update job after spawn failure (%s)", exc)

    def _fire(
        self,
        store: JobStore,
        job: Job,
        now: datetime,
        *,
        trigger: str,
        advance: bool,
    ) -> str:
        """Advance the schedule (when asked), spawn the worker, track the run."""
        run_id = new_run_id(now)
        if advance:
            self._advance(store, job, now, fired=True)
        try:
            worker = self._spawn(self.settings)
        except Exception as exc:  # noqa: BLE001 - a spawn failure is a failed run record
            LOGGER.warning("job %s could not spawn a worker: %s", job.id, exc)
            self._record_failure(
                store, job, run_id, trigger, now, f"worker failed to start: {exc}"
            )
            return ""
        entry = LiveJobRun(
            job_id=job.id,
            run_id=run_id,
            worker=worker,
            trigger=trigger,
            started_at=_iso(now),
        )
        with self._lock:
            self._live[job.id] = entry
        try:
            worker.request(
                "run_job",
                {"job": job.to_dict(), "run_id": run_id, "trigger": trigger},
                timeout=30.0,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("job %s worker did not accept the run: %s", job.id, exc)
            with self._lock:
                if self._live.get(job.id) is entry:
                    self._live.pop(job.id, None)
            try:
                worker.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._record_failure(store, job, run_id, trigger, now, f"worker failed: {exc}")
            return ""
        entry.monitor = threading.Thread(
            target=self._watch,
            args=(entry,),
            daemon=True,
            name=f"job-watch-{job.id}",
        )
        entry.monitor.start()
        LOGGER.info("job %s fired run=%s trigger=%s", job.id, run_id, trigger)
        return run_id

    def _watch(self, entry: LiveJobRun) -> None:
        """Drain the worker's events until it exits, then drop it from the live map."""
        while True:
            if not entry.worker.alive:
                break
            started = time.monotonic()
            try:
                batch = entry.worker.poll(timeout=_POLL_IDLE)
            except Exception:  # noqa: BLE001
                batch = []
                time.sleep(0.05)
            if not batch and entry.worker.alive and time.monotonic() - started < 0.01:
                # A poll that returns instantly with nothing must not spin.
                time.sleep(0.05)
        try:
            entry.worker.poll(timeout=0.0)
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            if self._live.get(entry.job_id) is entry:
                self._live.pop(entry.job_id, None)
        LOGGER.info("job run process exited job=%s run=%s", entry.job_id, entry.run_id)

    # ---------------------------------------------------------- manual control

    def trigger_run(self, job: Job, *, trigger: str = "manual") -> tuple[str, str]:
        """Spawn a manual run now; returns ``(run_id, error)``."""
        if job is None:
            return "", "unknown job"
        with self._lock:
            entry = self._live.get(job.id)
            if entry is not None and entry.worker.alive:
                return "", "a run of this job is already active"
        if self._at_capacity():
            return "", "the scheduler is at its concurrent job limit"
        run_id = self._fire(
            JobStore(self.settings), job, self._now(), trigger=trigger, advance=False
        )
        if not run_id:
            return "", "could not start the job run"
        return run_id, ""

    def stop_job(self, job_id: str) -> bool:
        """Ask the live run of ``job_id`` to stop, escalating to SIGTERM if it lingers."""
        with self._lock:
            entry = self._live.get(job_id)
        if entry is None or not entry.worker.alive:
            return False
        try:
            entry.worker.post("stop")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("could not send stop to job %s: %s", job_id, exc)

        def escalate() -> None:
            deadline = time.monotonic() + STOP_GRACE_SECONDS
            while entry.worker.alive and time.monotonic() < deadline:
                time.sleep(0.1)
            if entry.worker.alive:
                try:
                    entry.worker.terminate()
                except Exception:  # noqa: BLE001
                    pass

        threading.Thread(target=escalate, daemon=True, name=f"job-stop-{job_id}").start()
        return True

    def discard_job(self, job_id: str) -> None:
        """Stop and terminate a job's live worker immediately (used on delete)."""
        with self._lock:
            entry = self._live.pop(job_id, None)
        if entry is None:
            return
        try:
            entry.worker.post("stop")
        except Exception:  # noqa: BLE001
            pass
        try:
            entry.worker.terminate()
        except Exception:  # noqa: BLE001
            pass


__all__ = [
    "JobScheduler",
    "LiveJobRun",
    "STOP_GRACE_SECONDS",
    "default_spawn",
]

"""Scheduled jobs API + scheduler tick loop. No network, no real subprocesses."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from agents.jobs import JobRun, JobSchedule, JobStore
from core.config import Settings
from tests import support
from web import app as web_app
from web.scheduler import JobScheduler


def _utc(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0
) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


class _FakeJobWorker:
    """Stands in for one ``web.job_worker`` subprocess."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.posts: list[str] = []
        self.terminated = False
        self.release = threading.Event()
        self._alive = True

    @property
    def alive(self) -> bool:
        return self._alive

    def request(
        self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0
    ) -> dict[str, Any]:
        self.requests.append((method, dict(params or {})))
        return {"result": {"started": True}}

    def post(self, method: str, params: dict[str, Any] | None = None) -> int:
        self.posts.append(method)
        if method == "stop":
            self.finish()
        return 1

    def poll(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        if self._alive and timeout:
            self.release.wait(timeout)
        if not self._alive and timeout == 0:
            return []
        return []

    def finish(self) -> None:
        self._alive = False
        self.release.set()

    def terminate(self, grace: float = 5.0) -> None:
        self.terminated = True
        self.finish()


def _wait_until(predicate: Any, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = support.settings(
            llm_agent_dir=self.dir,
            llm_agent_access_mode="limited",
            llm_agent_tools=False,
            api_key="none",
            model_name="test-model",
            num_retries=0,
            notify_enabled="off",
            web_jobs_enabled=False,
        )
        self.store = JobStore(self.settings)
        self.spawned: list[_FakeJobWorker] = []

    def _scheduler(self, **overrides: Any) -> JobScheduler:
        settings = self.settings
        if overrides:
            settings = support.settings(
                llm_agent_dir=self.dir,
                llm_agent_access_mode="limited",
                llm_agent_tools=False,
                api_key="none",
                model_name="test-model",
                num_retries=0,
                notify_enabled="off",
                web_jobs_enabled=False,
                **overrides,
            )

        def spawn(_settings: Settings) -> _FakeJobWorker:
            worker = _FakeJobWorker()
            self.spawned.append(worker)
            return worker

        scheduler = JobScheduler(settings, spawn=spawn, clock=lambda: _utc(2026, 1, 15, 12, 0))
        self.addCleanup(scheduler.stop)
        return scheduler

    def _job(self, *, cron: str = "0 8 * * *", created: datetime | None = None, **changes: Any):
        payload: dict[str, Any] = {
            "name": "Morning digest",
            "goal": "Summarize overnight failures",
            "schedule": JobSchedule(kind="cron", cron=cron, timezone="UTC"),
            "now": created or _utc(2026, 1, 15, 7, 0),
        }
        payload.update(changes)
        return self.store.create(**payload)

    def test_tick_fires_a_due_cron_job_and_advances_next_run(self) -> None:
        job = self._job()
        self.assertEqual(job.next_run_at, "2026-01-15T08:00:00+00:00")
        scheduler = self._scheduler()
        fired = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 30))
        self.assertEqual(len(fired), 1)
        self.assertEqual(len(self.spawned), 1)
        worker = self.spawned[0]
        self.assertEqual(len(worker.requests), 1)
        method, params = worker.requests[0]
        self.assertEqual(method, "run_job")
        self.assertEqual(params["job"]["id"], job.id)
        self.assertEqual(params["trigger"], "schedule")
        self.assertEqual(params["run_id"], fired[0])
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.next_run_at, "2026-01-16T08:00:00+00:00")
        live = scheduler.live(job.id)
        assert live is not None
        self.assertTrue(live["alive"])
        self.assertEqual(live["run_id"], fired[0])
        worker.finish()
        self.assertTrue(_wait_until(lambda: scheduler.live(job.id) is None))

    def test_tick_does_not_fire_before_next_run(self) -> None:
        self._job()
        scheduler = self._scheduler()
        self.assertEqual(scheduler.tick(now=_utc(2026, 1, 15, 7, 59)), [])
        self.assertEqual(self.spawned, [])

    def test_one_shot_fires_once_then_completes(self) -> None:
        job = self._job(
            schedule=JobSchedule(kind="once", run_at="2026-01-16T09:00:00+00:00"),
            created=_utc(2026, 1, 15, 12, 0),
        )
        scheduler = self._scheduler()
        fired = scheduler.tick(now=_utc(2026, 1, 16, 9, 0, 5))
        self.assertEqual(len(fired), 1)
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.status, "completed")
        self.assertEqual(updated.next_run_at, "")
        self.assertEqual(scheduler.tick(now=_utc(2026, 1, 17, 9, 0, 5)), [])
        self.assertEqual(len(self.spawned), 1)
        self.spawned[0].finish()

    def test_overlap_skip_records_a_skipped_run_and_advances(self) -> None:
        job = self._job(cron="*/15 * * * *", created=_utc(2026, 1, 15, 7, 58))
        scheduler = self._scheduler()
        first = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 5))
        self.assertEqual(len(first), 1)
        # Same job fires again at 08:15 while the first fake worker is still alive.
        second = scheduler.tick(now=_utc(2026, 1, 15, 8, 15, 5))
        self.assertEqual(second, [])
        self.assertEqual(len(self.spawned), 1)
        runs = self.store.list_runs(job.id)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, "skipped")
        self.assertIn("previous run still active", runs[0].error)
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.next_run_at, "2026-01-15T08:30:00+00:00")
        self.assertEqual(updated.last_status, "skipped")
        self.spawned[0].finish()

    def test_max_concurrency_leaves_other_due_jobs_pending(self) -> None:
        first = self._job(name="First")
        second = self._job(name="Second")
        scheduler = self._scheduler(web_jobs_max_concurrent=1)
        fired = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 5))
        self.assertEqual(len(fired), 1)
        self.assertEqual(len(self.spawned), 1)
        fired_job = self.spawned[0].requests[0][1]["job"]["id"]
        other = second if fired_job == first.id else first
        updated = self.store.get(other.id)
        assert updated is not None
        self.assertEqual(updated.next_run_at, "2026-01-15T08:00:00+00:00")
        self.spawned[0].finish()

    def test_expired_job_is_marked_and_not_fired(self) -> None:
        job = self._job(
            expires_at="2026-01-15T07:30:00+00:00",
            created=_utc(2026, 1, 15, 7, 0),
        )
        scheduler = self._scheduler()
        fired = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 5))
        self.assertEqual(fired, [])
        self.assertEqual(self.spawned, [])
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.status, "expired")
        self.assertEqual(updated.next_run_at, "")

    def test_max_runs_expires_after_firing(self) -> None:
        job = self._job(max_runs=1)
        scheduler = self._scheduler()
        fired = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 5))
        self.assertEqual(len(fired), 1)
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.status, "expired")
        self.assertEqual(updated.next_run_at, "")
        self.spawned[0].finish()

    def test_catch_up_skip_advances_due_jobs_without_firing_on_start(self) -> None:
        job = self._job(created=_utc(2026, 1, 14, 7, 0))
        # next_run_at is 2026-01-14T08:00; clock is 2026-01-15T12:00 (missed while down).
        scheduler = self._scheduler()
        scheduler.start()
        scheduler.stop()
        self.assertEqual(self.spawned, [])
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.next_run_at, "2026-01-16T08:00:00+00:00")
        self.assertEqual(updated.status, "active")

    def test_start_recovers_stale_running_records(self) -> None:
        job = self._job()
        self.store.write_run(
            job.id,
            JobRun(
                run_id="run_stale",
                job_id=job.id,
                status="running",
                started_at="2026-01-15T08:00:00+00:00",
            ),
        )
        scheduler = self._scheduler()
        scheduler.start()
        scheduler.stop()
        recovered = self.store.read_run(job.id, "run_stale")
        assert recovered is not None
        self.assertEqual(recovered.status, "aborted")

    def test_trigger_run_and_stop_job(self) -> None:
        job = self._job()
        scheduler = self._scheduler()
        run_id, error = scheduler.trigger_run(job)
        self.assertEqual(error, "")
        self.assertTrue(run_id)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(self.spawned[0].requests[0][1]["trigger"], "manual")
        # A second manual run is refused while the first is live.
        again, error = scheduler.trigger_run(job)
        self.assertEqual(again, "")
        self.assertIn("active", error)
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.next_run_at, "2026-01-15T08:00:00+00:00")
        self.assertTrue(scheduler.stop_job(job.id))
        self.assertIn("stop", self.spawned[0].posts)
        self.assertFalse(scheduler.stop_job(job.id))

    def test_spawn_failure_is_recorded_as_a_failed_run(self) -> None:
        job = self._job()

        def failing_spawn(_settings: Settings) -> Any:
            raise OSError("no executable")

        scheduler = JobScheduler(
            self.settings, spawn=failing_spawn, clock=lambda: _utc(2026, 1, 15, 8, 0, 5)
        )
        self.addCleanup(scheduler.stop)
        fired = scheduler.tick(now=_utc(2026, 1, 15, 8, 0, 5))
        self.assertEqual(fired, [])
        runs = self.store.list_runs(job.id)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].status, "failed")
        self.assertIn("no executable", runs[0].error)
        updated = self.store.get(job.id)
        assert updated is not None
        self.assertEqual(updated.last_status, "failed")
        # The slot was still consumed so the scheduler does not retry in a tight loop.
        self.assertEqual(updated.next_run_at, "2026-01-16T08:00:00+00:00")


class JobsApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = support.settings(
            llm_agent_dir=self.dir,
            llm_agent_access_mode="limited",
            llm_agent_tools=False,
            api_key="none",
            model_name="test-model",
            num_retries=0,
            notify_enabled="off",
            web_jobs_enabled=False,
        )
        self.app = web_app.create_app(self.settings, start_scheduler=False)
        self.spawned: list[_FakeJobWorker] = []

        def spawn(_settings: Settings) -> _FakeJobWorker:
            worker = _FakeJobWorker()
            self.spawned.append(worker)
            return worker

        self.app.state.scheduler = JobScheduler(self.settings, spawn=spawn)
        self.addCleanup(self.app.state.scheduler.stop)
        self.client = TestClient(self.app)
        self.store = JobStore(self.settings)

    def _create(self, **changes: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": "Morning digest",
            "goal": "Summarize overnight CI failures",
            "schedule": {"kind": "cron", "cron": "0 8 * * *", "timezone": "UTC"},
        }
        payload.update(changes)
        response = self.client.post("/api/jobs", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_empty_list_and_defaults(self) -> None:
        response = self.client.get("/api/jobs")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["jobs"], [])
        self.assertEqual(payload["exec_modes"], ["disabled", "job", "dangerous"])
        self.assertEqual(payload["defaults"]["exec_mode"], "job")
        self.assertEqual(payload["defaults"]["retention_runs"], 20)
        self.assertEqual(payload["defaults"]["retention_days"], 30)

    def test_create_cron_job_defaults_to_job_exec_mode(self) -> None:
        job = self._create()
        self.assertEqual(job["source"], "user")
        self.assertEqual(job["options"]["exec_mode"], "job")
        self.assertEqual(job["status"], "active")
        self.assertTrue(job["next_run_at"])
        self.assertIn("Daily at 08:00", job["human"])
        self.assertEqual(len(job["upcoming"]), 3)
        self.assertFalse(job["running"])
        self.assertTrue((self.dir / "jobs" / job["id"] / "job.json").is_file())

    def test_create_one_shot_job(self) -> None:
        future = (datetime.now(timezone.utc) + timedelta(days=1)).replace(microsecond=0)
        job = self._create(
            schedule={"kind": "once", "run_at": future.isoformat(), "timezone": "UTC"}
        )
        self.assertEqual(job["schedule"]["kind"], "once")
        self.assertTrue(job["next_run_at"])
        self.assertIn("Once at", job["human"])

    def test_create_validation_errors(self) -> None:
        cases = [
            ({"name": " ", "goal": "g"}, "name"),
            ({"name": "n", "goal": " "}, "goal"),
            ({"schedule": {"kind": "cron", "cron": "bad"}}, "invalid schedule"),
            (
                {"schedule": {"kind": "once", "run_at": "2020-01-01T00:00:00+00:00"}},
                "in the past",
            ),
            ({"options": {"exec_mode": "permissive"}}, "unattended"),
            ({"options": {"exec_mode": "manual"}}, "unattended"),
            ({"options": {"exec_mode": "review"}}, "unattended"),
            ({"options": {"overlap": "sometimes"}}, "overlap"),
            ({"options": {"catch_up": "always"}}, "catch_up"),
            ({"options": {"retention_runs": 0}}, "retention_runs"),
            ({"expires_at": "not-a-date"}, "expires_at"),
            ({"max_runs": -1}, "max_runs"),
        ]
        for changes, expected in cases:
            with self.subTest(changes=changes):
                payload: dict[str, Any] = {
                    "name": "n",
                    "goal": "g",
                    "schedule": {"kind": "cron", "cron": "0 8 * * *", "timezone": "UTC"},
                }
                payload.update(changes)
                response = self.client.post("/api/jobs", json=payload)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(expected, response.text)

    def test_create_accepts_all_non_interactive_exec_modes(self) -> None:
        for mode in ("disabled", "job", "dangerous"):
            with self.subTest(mode=mode):
                job = self._create(name=f"job {mode}", options={"exec_mode": mode})
                self.assertEqual(job["options"]["exec_mode"], mode)

    def test_preview_endpoint(self) -> None:
        response = self.client.post(
            "/api/jobs/preview",
            json={"schedule": {"kind": "cron", "cron": "0 8 * * 1-5", "timezone": "UTC"}},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["error"], "")
        self.assertIn("Weekdays at 08:00", payload["human"])
        self.assertEqual(len(payload["next_runs"]), 3)
        bad = self.client.post(
            "/api/jobs/preview",
            json={"schedule": {"kind": "cron", "cron": "99 * * * *"}},
        ).json()
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["error"])

    def test_get_patch_disable_enable_and_delete(self) -> None:
        job = self._create()
        job_id = job["id"]
        got = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(got.json()["id"], job_id)

        paused = self.client.patch(f"/api/jobs/{job_id}", json={"enabled": False}).json()
        self.assertFalse(paused["enabled"])
        self.assertEqual(paused["next_run_at"], "")

        enabled = self.client.patch(f"/api/jobs/{job_id}", json={"enabled": True}).json()
        self.assertTrue(enabled["enabled"])
        self.assertTrue(enabled["next_run_at"])

        renamed = self.client.patch(
            f"/api/jobs/{job_id}",
            json={"name": "Renamed", "options": {"exec_mode": "disabled"}},
        ).json()
        self.assertEqual(renamed["name"], "Renamed")
        self.assertEqual(renamed["options"]["exec_mode"], "disabled")

        rescheduled = self.client.patch(
            f"/api/jobs/{job_id}",
            json={"schedule": {"kind": "cron", "cron": "30 9 * * *", "timezone": "UTC"}},
        ).json()
        self.assertIn("Daily at 09:30", rescheduled["human"])

        deleted = self.client.delete(f"/api/jobs/{job_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/jobs/{job_id}").status_code, 404)

    def test_patch_rejects_bad_values(self) -> None:
        job = self._create()
        job_id = job["id"]
        cases = [
            ({"name": ""}, 422),
            ({"goal": "  "}, 422),
            ({"options": {"exec_mode": "permissive"}}, 422),
            ({"schedule": {"kind": "cron", "cron": "nope"}}, 422),
            ({"max_runs": -5}, 422),
        ]
        for body, code in cases:
            with self.subTest(body=body):
                response = self.client.patch(f"/api/jobs/{job_id}", json=body)
                self.assertEqual(response.status_code, code, response.text)
        self.assertEqual(
            self.client.patch("/api/jobs/job_missing", json={"name": "x"}).status_code, 404
        )

    def test_completed_one_shot_rearms_only_with_a_future_run_at(self) -> None:
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0)
        job = self._create(
            schedule={"kind": "once", "run_at": future.isoformat(), "timezone": "UTC"}
        )
        job_id = job["id"]
        # Simulate the one-shot having fired: its run_at is now in the past and it completed.
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).replace(microsecond=0)
        store_job = self.store.get(job_id)
        assert store_job is not None
        store_job.schedule = JobSchedule(
            kind="once", run_at=past.isoformat(), timezone="UTC"
        )
        self.store.save(store_job)
        self.store.update(job_id, status="completed", next_run_at="")
        # Plain re-enable must not rearm a past one-shot.
        response = self.client.patch(f"/api/jobs/{job_id}", json={"enabled": True})
        self.assertEqual(response.status_code, 422)
        self.assertIn("in the past", response.text)
        # A new future run_at rearms it.
        later = future + timedelta(days=1)
        rearmed = self.client.patch(
            f"/api/jobs/{job_id}",
            json={"schedule": {"kind": "once", "run_at": later.isoformat(), "timezone": "UTC"}},
        )
        self.assertEqual(rearmed.status_code, 200, rearmed.text)
        payload = rearmed.json()
        self.assertEqual(payload["status"], "active")
        self.assertTrue(payload["next_run_at"])

    def test_run_now_stop_and_live_state(self) -> None:
        job = self._create()
        job_id = job["id"]
        started = self.client.post(f"/api/jobs/{job_id}/run")
        self.assertEqual(started.status_code, 200, started.text)
        run_id = started.json()["run_id"]
        self.assertTrue(run_id)
        live = self.client.get(f"/api/jobs/{job_id}").json()
        self.assertTrue(live["running"])
        self.assertEqual(live["live_run_id"], run_id)
        self.assertEqual(live["live_trigger"], "manual")
        # A second run while live is a conflict.
        again = self.client.post(f"/api/jobs/{job_id}/run")
        self.assertEqual(again.status_code, 409)
        # Stop reaches the worker's stop command.
        stopped = self.client.post(f"/api/jobs/{job_id}/stop")
        self.assertEqual(stopped.status_code, 200, stopped.text)
        self.assertIn("stop", self.spawned[0].posts)
        worker = self.spawned[0]
        worker.finish()
        self.assertTrue(_wait_until(lambda: not self.client.get(f"/api/jobs/{job_id}").json()["running"]))
        # No active run left to stop.
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/stop").status_code, 409)

    def test_run_now_unknown_job_is_404(self) -> None:
        self.assertEqual(self.client.post("/api/jobs/job_missing/run").status_code, 404)
        self.assertEqual(self.client.post("/api/jobs/job_missing/stop").status_code, 404)

    def test_delete_live_job_discards_worker(self) -> None:
        job = self._create()
        job_id = job["id"]
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/run").status_code, 200)
        worker = self.spawned[0]
        response = self.client.delete(f"/api/jobs/{job_id}")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(worker.terminated)
        self.assertFalse((self.dir / "jobs" / job_id).exists())

    def test_runs_list_detail_and_log_endpoints(self) -> None:
        job = self._create()
        job_id = job["id"]
        self.store.write_run(
            job_id,
            JobRun(
                run_id="run_old",
                job_id=job_id,
                trigger="schedule",
                status="completed",
                started_at="2026-01-15T08:00:00+00:00",
                finished_at="2026-01-15T08:01:00+00:00",
                elapsed_ms=60000.0,
                iterations=3,
                tool_calls=2,
                result={"text": "the expected result"},
                report={"summary": "Did the thing."},
            ),
        )
        log_path = self.store.run_log_path(job_id, "run_old")
        log_path.write_text(
            "08:00:00 INFO    web.job_runner job run started id=x\n"
            "08:01:00 WARNING web.job_runner something odd\n",
            encoding="utf-8",
        )
        runs = self.client.get(f"/api/jobs/{job_id}/runs").json()
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["run_id"], "run_old")
        self.assertEqual(runs[0]["summary"], "Did the thing.")
        self.assertTrue(runs[0]["has_log"])

        detail = self.client.get(f"/api/jobs/{job_id}/runs/run_old").json()
        self.assertEqual(detail["result"]["text"], "the expected result")
        self.assertEqual(detail["report"]["summary"], "Did the thing.")
        self.assertTrue(detail["has_log"])

        log = self.client.get(f"/api/jobs/{job_id}/runs/run_old/log").json()
        self.assertEqual(len(log["entries"]), 2)
        self.assertEqual(log["entries"][1]["level"], "warning")
        self.assertIn("something odd", log["entries"][1]["text"])
        self.assertFalse(log["truncated"])

        self.assertEqual(
            self.client.get(f"/api/jobs/{job_id}/runs/run_missing").status_code, 404
        )
        self.assertEqual(
            self.client.get(f"/api/jobs/{job_id}/runs/run_old/log?tail=1").json()["truncated"],
            True,
        )
        self.assertEqual(
            self.client.get(f"/api/jobs/{job_id}/runs/..%2Fjob/log").status_code, 404
        )

    def test_endpoints_404_for_unknown_job(self) -> None:
        self.assertEqual(self.client.get("/api/jobs/job_missing").status_code, 404)
        self.assertEqual(self.client.get("/api/jobs/job_missing/runs").status_code, 404)
        self.assertEqual(
            self.client.get("/api/jobs/job_missing/runs/run_x").status_code, 404
        )
        self.assertEqual(
            self.client.get("/api/jobs/job_missing/runs/run_x/log").status_code, 404
        )

    def test_settings_patch_updates_scheduler_settings(self) -> None:
        previous = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, previous)
        response = self.client.patch(
            "/api/settings", json={"values": {"web_jobs_tick_seconds": 30}}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.app.state.scheduler.settings.web_jobs_tick_seconds, 30.0)


if __name__ == "__main__":
    unittest.main()

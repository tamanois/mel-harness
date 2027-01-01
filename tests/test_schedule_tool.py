"""The agent-facing schedule_job tool: create/list/update/pause/resume/cancel."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from agents.evidence import EvidenceSink
from agents.jobs import JobSchedule, JobStore
from cli.run_agent import build_toolset
from tests import support
from tools.files.service import FileTools
from tools.schedule import schedule_job_tool

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)


class ScheduleToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = self._settings()
        self.store = JobStore(self.settings)

    def _settings(self, **overrides: Any):
        values: dict[str, Any] = {
            "llm_agent_dir": self.dir,
            "llm_agent_access_mode": "limited",
            "llm_agent_tools": False,
            "api_key": "none",
            "model_name": "test-model",
            "num_retries": 0,
            "notify_enabled": "off",
            "llm_agent_schedule_min_interval_minutes": 15,
            "llm_agent_schedule_max_jobs": 2,
        }
        values.update(overrides)
        return support.settings(**values)

    def _tool(
        self,
        *,
        creator_exec_mode: str = "job",
        allow_create: bool = True,
        settings: Any = None,
        origin: dict[str, Any] | None = None,
    ):
        toolset = schedule_job_tool(
            settings or self.settings,
            self.store,
            origin=origin or {"task_id": "task_1", "run_id": "run_1"},
            creator_exec_mode=creator_exec_mode,
            allow_create=allow_create,
            clock=lambda: NOW,
        )
        return toolset.handlers["schedule_job"]

    def _create(self, **changes: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": "create",
            "name": "Weekday digest",
            "goal": "Summarize overnight CI failures into reports/ci.md",
            "cron": "0 8 * * 1-5",
            "timezone": "UTC",
        }
        payload.update(changes)
        return self._tool()(**payload)

    # --- create ---------------------------------------------------------

    def test_create_recurring_job_defaults(self) -> None:
        result = self._create()
        self.assertTrue(result["ok"])
        self.assertEqual(result["action"], "create")
        self.assertFalse(result["deduped"])
        self.assertEqual(result["source"], "agent")
        self.assertEqual(result["exec_mode"], "job")
        self.assertIn("unattended", result["exec_mode_note"])
        self.assertIn("safe and medium-risk", result["exec_mode_note"])
        self.assertIn("Weekdays at 08:00", result["schedule"])
        self.assertEqual(len(result["next_runs"]), 3)
        self.assertEqual(result["next_runs"][0], "2026-01-16T08:00:00+00:00")
        job_id = result["job_id"]
        job = self.store.get(job_id)
        assert job is not None
        self.assertEqual(job.source, "agent")
        self.assertEqual(job.origin["task_id"], "task_1")
        self.assertEqual(job.origin["run_id"], "run_1")
        self.assertEqual(job.options.exec_mode, "job")
        self.assertEqual(job.options.notify, True)
        self.assertEqual(job.options.retention_runs, 20)
        self.assertEqual(job.options.retention_days, 30)
        # Agent-created jobs expire after 90 days by default.
        expires = datetime.fromisoformat(job.expires_at)
        self.assertEqual((expires - NOW).days, 90)

    def test_create_one_shot_job(self) -> None:
        result = self._create(
            name="One-off",
            cron="",
            run_at="2026-01-16T09:00:00+00:00",
            max_runs=1,
            expires_at="2026-01-20T00:00:00+00:00",
        )
        self.assertEqual(result["schedule"], "Once at 2026-01-16 09:00 (UTC)")
        self.assertEqual(result["next_runs"], ["2026-01-16T09:00:00+00:00"])
        job = self.store.get(result["job_id"])
        assert job is not None
        self.assertEqual(job.schedule.kind, "once")
        self.assertEqual(job.max_runs, 1)
        self.assertEqual(job.expires_at, "2026-01-20T00:00:00+00:00")

    def test_create_validation_errors(self) -> None:
        cases = [
            ({"name": " "}, "name is required"),
            ({"goal": " "}, "goal is required"),
            ({"cron": "", "run_at": ""}, "set cron"),
            ({"run_at": "2026-01-16T09:00:00+00:00"}, "not both"),
            ({"cron": "not a cron"}, "cron"),
            ({"cron": "*/5 * * * *"}, "minimum interval"),
            (
                {"cron": "", "run_at": "2026-01-14T09:00:00+00:00"},
                "in the past",
            ),
            ({"expires_at": "2026-01-14T00:00:00+00:00"}, "expires_at"),
            ({"max_runs": -1}, "max_runs"),
            ({"timezone": "Mars/Olympus"}, "unknown timezone"),
        ]
        for changes, expected in cases:
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, expected):
                    self._create(**changes)
        self.assertEqual(self.store.list_jobs(), [])

    def test_exec_mode_is_never_widened_by_the_agent(self) -> None:
        disabled_tool = self._tool(creator_exec_mode="disabled")
        result = disabled_tool(
            action="create",
            name="No shell",
            goal="Write a summary",
            cron="0 8 * * *",
            timezone="UTC",
        )
        self.assertEqual(result["exec_mode"], "disabled")
        self.assertIn("without shell access", result["exec_mode_note"])

        dangerous_tool = self._tool(creator_exec_mode="dangerous")
        result = dangerous_tool(
            action="create",
            name="From dangerous",
            goal="A different goal",
            cron="0 9 * * *",
            timezone="UTC",
        )
        self.assertEqual(result["exec_mode"], "job")

    def test_max_jobs_cap_and_cancel_frees_a_slot(self) -> None:
        self._create(name="One", goal="Goal one")
        self._create(name="Two", goal="Goal two")
        with self.assertRaisesRegex(ValueError, "limit of 2"):
            self._create(name="Three", goal="Goal three")
        listed = self._tool()(action="list")
        self.assertEqual(listed["total"], 2)
        self._tool()(action="cancel", job_id=listed["jobs"][0]["job_id"])
        third = self._create(name="Three", goal="Goal three")
        self.assertEqual(third["action"], "create")

    def test_identical_create_is_deduped(self) -> None:
        first = self._create()
        second = self._create(name="Different name")
        self.assertEqual(second["job_id"], first["job_id"])
        self.assertTrue(second["deduped"])
        self.assertIn("duplicate", second["note"])
        self.assertEqual(len(self.store.list_jobs()), 1)

    def test_list_returns_compact_jobs(self) -> None:
        job = self._create()
        result = self._tool()(action="list")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["jobs"][0]["job_id"], job["job_id"])
        self.assertEqual(result["jobs"][0]["status"], "active")
        self.assertEqual(result["jobs"][0]["source"], "agent")

    # --- update / pause / resume / cancel -------------------------------

    def test_update_changes_fields_and_reschedules(self) -> None:
        created = self._create()
        job_id = created["job_id"]
        updated = self._tool()(
            action="update",
            job_id=job_id,
            name="Renamed",
            goal="New self-contained goal",
            cron="0 9 * * *",
            notify=False,
            max_runs=5,
        )
        self.assertEqual(updated["name"], "Renamed")
        self.assertEqual(updated["goal"], "New self-contained goal")
        self.assertIn("Daily at 09:00", updated["schedule"])
        self.assertFalse(updated["notify"])
        self.assertEqual(updated["max_runs"], 5)
        job = self.store.get(job_id)
        assert job is not None
        self.assertEqual(job.next_run_at, "2026-01-16T09:00:00+00:00")

    def test_update_validation(self) -> None:
        created = self._create()
        job_id = created["job_id"]
        with self.assertRaisesRegex(ValueError, "unknown job"):
            self._tool()(action="update", job_id="job_missing", name="x")
        with self.assertRaisesRegex(ValueError, "nothing to update"):
            self._tool()(action="update", job_id=job_id)
        with self.assertRaisesRegex(ValueError, "not both"):
            self._tool()(
                action="update", job_id=job_id, cron="0 8 * * *", run_at="2026-01-16T09:00:00+00:00"
            )
        with self.assertRaisesRegex(ValueError, "job_id is required"):
            self._tool()(action="update", name="x")

    def test_update_rearms_a_completed_one_shot(self) -> None:
        created = self._create(
            name="One-off",
            cron="",
            run_at="2026-01-16T09:00:00+00:00",
        )
        job_id = created["job_id"]
        self.store.update(job_id, status="completed", next_run_at="")
        updated = self._tool()(
            action="update", job_id=job_id, run_at="2026-01-20T10:00:00+00:00"
        )
        self.assertEqual(updated["status"], "active")
        self.assertEqual(updated["next_runs"], ["2026-01-20T10:00:00+00:00"])
        job = self.store.get(job_id)
        assert job is not None
        self.assertEqual(job.status, "active")

    def test_pause_and_resume(self) -> None:
        created = self._create()
        job_id = created["job_id"]
        paused = self._tool()(action="pause", job_id=job_id)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["next_runs"], [])
        job = self.store.get(job_id)
        assert job is not None
        self.assertFalse(job.enabled)
        self.assertEqual(job.next_run_at, "")
        resumed = self._tool()(action="resume", job_id=job_id)
        self.assertEqual(resumed["status"], "active")
        self.assertTrue(resumed["next_runs"])
        job = self.store.get(job_id)
        assert job is not None
        self.assertTrue(job.enabled)
        self.assertEqual(job.next_run_at, "2026-01-16T08:00:00+00:00")

    def test_resume_refuses_a_past_one_shot_or_exhausted_limit(self) -> None:
        once = self._create(
            name="One-off", cron="", run_at="2026-01-16T09:00:00+00:00"
        )
        job = self.store.get(once["job_id"])
        assert job is not None
        job.schedule = JobSchedule(kind="once", run_at="2026-01-14T09:00:00+00:00", timezone="UTC")
        self.store.save(job)
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            self._tool()(action="resume", job_id=once["job_id"])
        capped = self._create(name="Capped", goal="Capped goal", max_runs=1)
        self.store.update(capped["job_id"], runs_count=1, enabled=False)
        with self.assertRaisesRegex(ValueError, "max_runs"):
            self._tool()(action="resume", job_id=capped["job_id"])

    def test_cancel_deletes_the_job(self) -> None:
        created = self._create()
        job_id = created["job_id"]
        cancelled = self._tool()(action="cancel", job_id=job_id)
        self.assertTrue(cancelled["ok"])
        self.assertTrue(cancelled["deleted"])
        self.assertIsNone(self.store.get(job_id))
        with self.assertRaisesRegex(ValueError, "unknown job"):
            self._tool()(action="cancel", job_id=job_id)

    def test_invalid_action_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "action must be one of"):
            self._tool()(action="explode")

    def test_scheduled_runs_cannot_mutate_jobs(self) -> None:
        created = self._create()
        job_id = created["job_id"]
        tool = self._tool(allow_create=False)
        with self.assertRaisesRegex(ValueError, "scheduled job runs cannot"):
            tool(
                action="create",
                name="Loop",
                goal="Do it again",
                cron="0 8 * * *",
                timezone="UTC",
            )
        with self.assertRaisesRegex(ValueError, "scheduled job runs cannot"):
            tool(action="pause", job_id=job_id)
        with self.assertRaisesRegex(ValueError, "scheduled job runs cannot"):
            tool(action="cancel", job_id=job_id)
        # Listing remains allowed.
        listed = tool(action="list")
        self.assertEqual(listed["total"], 1)

    # --- wiring ---------------------------------------------------------

    def test_build_toolset_offers_schedule_job_only_when_wired(self) -> None:
        settings = self._settings(llm_agent_tools=True, llm_agent_exec_mode="disabled")
        file_tools = FileTools(
            self.dir / "workspace",
            task_root=self.dir / "storage",
            access_mode="limited",
        )
        evidence = EvidenceSink(
            file_tools.task_sandbox or file_tools.sandbox,
            settings.llm_agent_evidence_dir,
            logical_prefix=".task/",
        )
        wired = build_toolset(
            settings,
            file_tools,
            evidence,
            schedule_store=self.store,
            schedule_origin={"task_id": "t", "run_id": "r"},
        )
        self.assertIn("schedule_job", wired.handlers)
        unwired = build_toolset(settings, file_tools, evidence)
        self.assertNotIn("schedule_job", unwired.handlers)
        hidden = build_toolset(
            settings,
            file_tools,
            evidence,
            schedule_store=self.store,
            with_schedule=False,
        )
        self.assertNotIn("schedule_job", hidden.handlers)
        disabled = self._settings(
            llm_agent_tools=True,
            llm_agent_exec_mode="disabled",
            llm_agent_schedule_enabled=False,
        )
        off = build_toolset(
            disabled,
            file_tools,
            evidence,
            schedule_store=self.store,
        )
        self.assertNotIn("schedule_job", off.handlers)


if __name__ == "__main__":
    unittest.main()

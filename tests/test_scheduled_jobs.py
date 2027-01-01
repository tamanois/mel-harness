"""Scheduled jobs core: cron math, job store, run records and retention. No network."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from agents.jobs import (
    JobOptions,
    JobRun,
    JobSchedule,
    JobStore,
    ScheduleError,
    human_schedule,
    job_layout,
    minimum_gap_minutes,
    next_fire,
    next_runs,
    parse_cron,
    prune_runs,
    schedule_error,
)
from tests import support

BERLIN = ZoneInfo("Europe/Berlin")


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


class CronTests(unittest.TestCase):
    def test_next_fire_daily_at_eight(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC")
        after = _utc(2026, 1, 15, 7, 30)
        moment = next_fire(schedule, after)
        self.assertEqual(moment, _utc(2026, 1, 15, 8, 0))

    def test_next_fire_is_strictly_after(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC")
        moment = next_fire(schedule, _utc(2026, 1, 15, 8, 0))
        self.assertEqual(moment, _utc(2026, 1, 16, 8, 0))

    def test_next_fire_weekdays_only(self) -> None:
        schedule = JobSchedule(kind="cron", cron="30 9 * * 1-5", timezone="UTC")
        # 2026-01-16 is a Friday; the next weekday run after Friday 10:00 is Monday.
        after = _utc(2026, 1, 16, 10, 0)
        moment = next_fire(schedule, after)
        self.assertEqual(moment, _utc(2026, 1, 19, 9, 30))

    def test_next_fire_interval_and_lists(self) -> None:
        schedule = JobSchedule(kind="cron", cron="*/15 6,18 * * *", timezone="UTC")
        moment = next_fire(schedule, _utc(2026, 1, 15, 6, 7))
        self.assertEqual(moment, _utc(2026, 1, 15, 6, 15))
        moment = next_fire(schedule, _utc(2026, 1, 15, 6, 45))
        self.assertEqual(moment, _utc(2026, 1, 15, 18, 0))

    def test_day_of_month_and_weekday_are_ored(self) -> None:
        # Day 1 OR Monday: 2026-01-05 is a Monday even though the day is not the 1st.
        schedule = JobSchedule(kind="cron", cron="0 0 1 * 1", timezone="UTC")
        moment = next_fire(schedule, _utc(2026, 1, 2))
        self.assertEqual(moment, _utc(2026, 1, 5))
        assert moment is not None
        self.assertEqual(moment.weekday(), 0)

    def test_sunday_as_seven(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 12 * * 7", timezone="UTC")
        moment = next_fire(schedule, _utc(2026, 1, 12, 13))
        self.assertEqual(moment, _utc(2026, 1, 18, 12))
        assert moment is not None
        self.assertEqual((moment.weekday() + 1) % 7, 0)

    def test_timezone_offsets(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 8 * * *", timezone="Europe/Berlin")
        moment = next_fire(schedule, _utc(2026, 1, 15, 0, 0))
        self.assertEqual(moment, _utc(2026, 1, 15, 7, 0))

    def test_dst_spring_forward_still_finds_a_real_instant(self) -> None:
        schedule = JobSchedule(kind="cron", cron="30 2 * * *", timezone="Europe/Berlin")
        after = datetime(2026, 3, 28, 3, 0, tzinfo=BERLIN)
        moment = next_fire(schedule, after)
        self.assertIsNotNone(moment)
        assert moment is not None
        self.assertGreater(moment.astimezone(timezone.utc), after.astimezone(timezone.utc))
        self.assertEqual(moment.astimezone(BERLIN).date().isoformat(), "2026-03-29")

    def test_dst_fall_back_is_strictly_later(self) -> None:
        schedule = JobSchedule(kind="cron", cron="30 2 * * *", timezone="Europe/Berlin")
        after = datetime(2026, 10, 25, 3, 0, tzinfo=BERLIN)
        moment = next_fire(schedule, after)
        self.assertIsNotNone(moment)
        assert moment is not None
        self.assertGreater(moment.astimezone(timezone.utc), after.astimezone(timezone.utc))
        self.assertEqual(moment.astimezone(BERLIN).date().isoformat(), "2026-10-26")

    def test_impossible_date_never_fires(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 0 30 2 *", timezone="UTC")
        self.assertIsNone(next_fire(schedule, _utc(2026, 1, 1)))

    def test_next_runs_are_ordered(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 12 * * *", timezone="UTC")
        moments = next_runs(schedule, _utc(2026, 1, 1), 3)
        self.assertEqual(
            moments,
            [_utc(2026, 1, 1, 12), _utc(2026, 1, 2, 12), _utc(2026, 1, 3, 12)],
        )

    def test_minimum_gap_minutes(self) -> None:
        hourly = JobSchedule(kind="cron", cron="0 * * * *", timezone="UTC")
        self.assertEqual(minimum_gap_minutes(hourly, _utc(2026, 1, 1)), 60.0)
        every_five = JobSchedule(kind="cron", cron="*/5 * * * *", timezone="UTC")
        self.assertEqual(minimum_gap_minutes(every_five, _utc(2026, 1, 1)), 5.0)

    def test_parse_cron_rejects_bad_shapes(self) -> None:
        for bad in (
            "",
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * * 13 *",
            "* * * * 8",
            "5-1 * * * *",
            "*/0 * * * *",
            "abc * * * *",
        ):
            with self.subTest(expression=bad):
                with self.assertRaises(ScheduleError):
                    parse_cron(bad)

    def test_parse_cron_accepts_step_ranges(self) -> None:
        spec = parse_cron("1-10/2 0 1 * *")
        self.assertEqual(spec.minutes, (1, 3, 5, 7, 9))

    def test_human_schedule_common_shapes(self) -> None:
        self.assertEqual(
            human_schedule(JobSchedule(kind="cron", cron="0 8 * * 1-5", timezone="UTC")),
            "Weekdays at 08:00 (UTC)",
        )
        self.assertEqual(
            human_schedule(JobSchedule(kind="cron", cron="0 8 * * *", timezone="")),
            "Daily at 08:00",
        )
        self.assertEqual(
            human_schedule(JobSchedule(kind="cron", cron="*/10 * * * *", timezone="UTC")),
            "Every 10 minutes (UTC)",
        )
        self.assertIn(
            "Once at 2026-12-30 09:00",
            human_schedule(JobSchedule(kind="once", run_at="2026-12-30T09:00:00+01:00")),
        )


class OnceScheduleTests(unittest.TestCase):
    def test_once_fires_in_the_future_only(self) -> None:
        schedule = JobSchedule(kind="once", run_at="2026-01-15T09:00:00+00:00")
        self.assertEqual(next_fire(schedule, _utc(2026, 1, 15, 8)), _utc(2026, 1, 15, 9))
        self.assertIsNone(next_fire(schedule, _utc(2026, 1, 15, 9)))
        self.assertIsNone(next_fire(schedule, _utc(2026, 1, 15, 10)))
        self.assertIsNone(minimum_gap_minutes(schedule, _utc(2026, 1, 15, 8)))


class ScheduleValidationTests(unittest.TestCase):
    NOW = _utc(2026, 1, 15, 12, 0)

    def test_valid_cron_passes(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 8 * * 1-5", timezone="UTC")
        self.assertEqual(schedule_error(schedule, now=self.NOW), "")

    def test_min_interval_is_enforced(self) -> None:
        schedule = JobSchedule(kind="cron", cron="*/5 * * * *", timezone="UTC")
        error = schedule_error(schedule, now=self.NOW, min_interval_minutes=15)
        self.assertIn("minimum interval", error)

    def test_past_one_shot_is_rejected_with_a_helpful_message(self) -> None:
        schedule = JobSchedule(kind="once", run_at="2026-01-15T09:00:00+00:00")
        error = schedule_error(schedule, now=self.NOW)
        self.assertIn("in the past", error)

    def test_future_one_shot_passes(self) -> None:
        schedule = JobSchedule(kind="once", run_at="2026-01-16T09:00:00+00:00")
        self.assertEqual(schedule_error(schedule, now=self.NOW), "")

    def test_mixed_fields_and_bad_timezone_are_rejected(self) -> None:
        both = JobSchedule(
            kind="once", cron="0 8 * * *", run_at="2026-01-16T09:00:00+00:00"
        )
        self.assertIn("must not also set cron", schedule_error(both, now=self.NOW))
        cron_with_run_at = JobSchedule(
            kind="cron", cron="0 8 * * *", run_at="2026-01-16T09:00:00+00:00"
        )
        self.assertIn(
            "must not also set run_at", schedule_error(cron_with_run_at, now=self.NOW)
        )
        bad_zone = JobSchedule(kind="cron", cron="0 8 * * *", timezone="Mars/Olympus")
        self.assertIn("unknown timezone", schedule_error(bad_zone, now=self.NOW))
        wrong_kind = JobSchedule(kind="weekly", cron="0 8 * * *")
        self.assertIn("kind", schedule_error(wrong_kind, now=self.NOW))

    def test_never_firing_cron_is_rejected(self) -> None:
        schedule = JobSchedule(kind="cron", cron="0 0 30 2 *", timezone="UTC")
        self.assertIn("never fires", schedule_error(schedule, now=self.NOW))


class JobStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = support.settings(llm_agent_dir=self.dir)
        self.store = JobStore(self.settings)
        self.now = _utc(2026, 1, 15, 12, 0)

    def _create(self, **changes: object):
        payload: dict[str, object] = {
            "name": "Morning digest",
            "goal": "Summarize overnight CI failures",
            "schedule": JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC"),
            "now": self.now,
        }
        payload.update(changes)
        return self.store.create(**payload)

    def test_create_writes_job_json_and_computes_next_run(self) -> None:
        job = self._create()
        path = self.dir / "jobs" / job.id / "job.json"
        self.assertTrue(path.is_file())
        self.assertEqual(job.status, "active")
        self.assertEqual(job.source, "user")
        self.assertEqual(job.options.exec_mode, "job")
        self.assertEqual(job.options.retention_runs, 20)
        self.assertEqual(job.options.retention_days, 30)
        self.assertEqual(job.next_run_at, "2026-01-16T08:00:00+00:00")
        self.assertEqual(self.store.get(job.id), job)

    def test_create_uses_settings_retention_defaults(self) -> None:
        configured = support.settings(
            llm_agent_dir=self.dir,
            web_jobs_default_retention_runs=7,
            web_jobs_default_retention_days=0,
        )
        store = JobStore(configured)
        job = store.create(
            name="x",
            goal="y",
            schedule=JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC"),
            now=self.now,
        )
        self.assertEqual(job.options.retention_runs, 7)
        self.assertEqual(job.options.retention_days, 0)

    def test_create_once_job_and_disabled_job(self) -> None:
        once = self._create(
            name="Reminder",
            schedule=JobSchedule(kind="once", run_at="2026-01-16T09:00:00+00:00"),
        )
        self.assertEqual(once.next_run_at, "2026-01-16T09:00:00+00:00")
        disabled = self._create(name="Paused", enabled=False)
        self.assertEqual(disabled.next_run_at, "")

    def test_update_recomputes_next_run_only_for_timing_changes(self) -> None:
        job = self._create()
        renamed = self.store.update(job.id, name="New name", now=self.now)
        assert renamed is not None
        self.assertEqual(renamed.next_run_at, "2026-01-16T08:00:00+00:00")
        rescheduled = self.store.update(
            job.id,
            schedule=JobSchedule(kind="cron", cron="0 9 * * *", timezone="UTC"),
            now=self.now,
        )
        assert rescheduled is not None
        self.assertEqual(rescheduled.next_run_at, "2026-01-16T09:00:00+00:00")
        paused = self.store.update(job.id, enabled=False, now=self.now)
        assert paused is not None
        self.assertFalse(paused.enabled)
        self.assertEqual(paused.next_run_at, "")
        resumed = self.store.update(job.id, enabled=True, now=self.now)
        assert resumed is not None
        self.assertEqual(resumed.next_run_at, "2026-01-16T09:00:00+00:00")

    def test_update_unknown_job_returns_none(self) -> None:
        self.assertIsNone(self.store.update("job_missing", name="x", now=self.now))

    def test_list_jobs_newest_first_and_delete(self) -> None:
        first = self._create(name="first")
        second = self._create(name="second", now=self.now + timedelta(seconds=5))
        listed = self.store.list_jobs()
        self.assertEqual([job.id for job in listed], [second.id, first.id])
        self.assertTrue(self.store.delete(first.id))
        self.assertIsNone(self.store.get(first.id))
        self.assertFalse(self.store.delete(first.id))
        self.assertFalse((self.dir / "jobs" / first.id).exists())

    def test_agent_source_and_origin_are_persisted(self) -> None:
        job = self._create(source="agent", origin={"task_id": "t1", "run_id": "r1"})
        loaded = self.store.get(job.id)
        assert loaded is not None
        self.assertEqual(loaded.source, "agent")
        self.assertEqual(loaded.origin["task_id"], "t1")
        self.assertEqual(loaded.origin["run_id"], "r1")

    def test_run_records_round_trip_and_ordering(self) -> None:
        job = self._create()
        older = JobRun(
            run_id="run_1",
            job_id=job.id,
            status="completed",
            started_at="2026-01-15T08:00:00+00:00",
            result={"text": "done"},
            report={"summary": "all good"},
        )
        newer = JobRun(
            run_id="run_2",
            job_id=job.id,
            status="failed",
            started_at="2026-01-16T08:00:00+00:00",
            error="boom",
        )
        self.store.write_run(job.id, older)
        self.store.write_run(job.id, newer)
        runs = self.store.list_runs(job.id)
        self.assertEqual([run.run_id for run in runs], ["run_2", "run_1"])
        loaded = self.store.read_run(job.id, "run_1")
        assert loaded is not None
        self.assertEqual(loaded.result["text"], "done")
        self.assertEqual(loaded.report["summary"], "all good")
        self.assertIsNone(self.store.read_run(job.id, "../escape"))

    def test_recover_stale_runs_marks_running_aborted(self) -> None:
        job = self._create()
        running = JobRun(
            run_id="run_live",
            job_id=job.id,
            status="running",
            started_at="2026-01-15T08:00:00+00:00",
        )
        done = JobRun(
            run_id="run_done",
            job_id=job.id,
            status="completed",
            started_at="2026-01-15T07:00:00+00:00",
        )
        self.store.write_run(job.id, running)
        self.store.write_run(job.id, done)
        changed = self.store.recover_stale_runs(now=self.now)
        self.assertEqual(changed, 1)
        recovered = self.store.read_run(job.id, "run_live")
        assert recovered is not None
        self.assertEqual(recovered.status, "aborted")
        self.assertIn("stopped", recovered.error)
        still = self.store.read_run(job.id, "run_done")
        assert still is not None
        self.assertEqual(still.status, "completed")

    def test_layout_paths(self) -> None:
        limited = support.settings(llm_agent_dir=self.dir, llm_agent_access_mode="limited")
        layout = job_layout(limited, "job_abc")
        self.assertEqual(layout.root, self.dir / "jobs" / "job_abc")
        self.assertEqual(layout.storage, layout.root / "storage")
        self.assertEqual(layout.runs, layout.root / "runs")
        self.assertEqual(layout.workspace, (self.dir / "shared-workspace").resolve())
        with self.assertRaises(ValueError):
            job_layout(limited, "../escape")


class PruneRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.settings = support.settings(llm_agent_dir=self.dir)
        self.store = JobStore(self.settings)
        self.now = _utc(2026, 2, 1, 0, 0)
        self.job = self.store.create(
            name="prune",
            goal="x",
            schedule=JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC"),
            now=self.now - timedelta(days=30),
        )
        self.layout = self.store.layout(self.job.id)

    def _run(self, index: int, *, age_days: int, status: str = "completed") -> str:
        run_id = f"run_{index:02d}"
        started = self.now - timedelta(days=age_days, minutes=index)
        self.store.write_run(
            self.job.id,
            JobRun(
                run_id=run_id,
                job_id=self.job.id,
                status=status,
                started_at=started.isoformat(),
            ),
        )
        (self.layout.runs / f"{run_id}.log").write_text("log\n", encoding="utf-8")
        return run_id

    def test_count_criterion_keeps_newest_n(self) -> None:
        for i in range(5):
            self._run(i, age_days=0)
        removed = prune_runs(
            self.layout, JobOptions(retention_runs=2, retention_days=0), now=self.now
        )
        self.assertEqual(removed, 3)
        remaining = sorted(run.run_id for run in self.store.list_runs(self.job.id))
        # run_00 (newest) and run_01 are kept; the older run_02..run_04 are pruned.
        self.assertEqual(remaining, ["run_00", "run_01"])
        self.assertEqual(len(list(self.layout.runs.glob("*.log"))), 2)

    def test_age_criterion_prunes_old_runs(self) -> None:
        self._run(1, age_days=60)
        self._run(2, age_days=10)
        self._run(3, age_days=1)
        removed = prune_runs(
            self.layout, JobOptions(retention_runs=20, retention_days=30), now=self.now
        )
        self.assertEqual(removed, 1)
        self.assertEqual(
            sorted(run.run_id for run in self.store.list_runs(self.job.id)),
            ["run_02", "run_03"],
        )

    def test_newest_run_is_kept_even_when_older_than_retention(self) -> None:
        self._run(1, age_days=400)
        removed = prune_runs(
            self.layout, JobOptions(retention_runs=1, retention_days=30), now=self.now
        )
        self.assertEqual(removed, 0)
        self.assertEqual(len(self.store.list_runs(self.job.id)), 1)

    def test_keep_run_id_and_running_runs_are_protected(self) -> None:
        for i in range(4):
            self._run(i, age_days=0, status="running" if i == 0 else "completed")
        removed = prune_runs(
            self.layout,
            JobOptions(retention_runs=1, retention_days=0),
            now=self.now,
            keep_run_id="run_01",
        )
        self.assertEqual(removed, 2)
        remaining = sorted(run.run_id for run in self.store.list_runs(self.job.id))
        # run_00 (newest + running) and run_01 (protected) stay; run_02 and run_03 go.
        self.assertEqual(remaining, ["run_00", "run_01"])


class JobOptionsTests(unittest.TestCase):
    def test_options_round_trip_with_defaults(self) -> None:
        options = JobOptions.from_dict({"exec_mode": "disabled", "retention_runs": 5})
        self.assertEqual(options.exec_mode, "disabled")
        self.assertEqual(options.retention_runs, 5)
        self.assertEqual(options.retention_days, 0)
        self.assertTrue(options.notify)
        self.assertEqual(options.overlap, "skip")
        self.assertEqual(JobOptions.from_dict(options), options)

    def test_schedule_round_trip(self) -> None:
        schedule = JobSchedule(kind="once", run_at="2026-01-16T09:00:00+00:00")
        self.assertEqual(JobSchedule.from_dict(schedule.to_dict()), schedule)
        self.assertEqual(JobSchedule.from_dict(None), JobSchedule())


if __name__ == "__main__":
    unittest.main()

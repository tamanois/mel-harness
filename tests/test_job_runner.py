"""Job runner and worker: isolated ephemeral runs with result, report and log."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from agents import Agent
from agents.jobs import Job, JobRun, JobSchedule, JobStore
from client import llm_client as llm_client_module
from core.cancel import CancelScope
from tests import support
from tools.spec import ToolSet, ToolSpec
from web import job_runner as job_runner_module
from web import job_worker as job_worker_module
from web.job_runner import job_settings, run_job

NOOP_TOOL = {
    "type": "function",
    "function": {
        "name": "noop",
        "description": "Does nothing.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _agent_with_tools() -> Agent:
    toolset = ToolSet.of(ToolSpec.from_schema(NOOP_TOOL, lambda **kwargs: {"ok": True}))
    return Agent(
        instructions="You are tested.",
        toolsets=(toolset,),
        model_kwargs={"max_agent_loop": 5},
    )


class _Message:
    def __init__(self, content: str | None = None) -> None:
        self.content = content
        self.tool_calls: list[Any] = []
        self.model_extra: dict[str, Any] = {}


class _Choice:
    def __init__(self, message: _Message, finish_reason: str = "stop") -> None:
        self.message = message
        self.finish_reason = finish_reason


class _Response:
    def __init__(self, message: _Message) -> None:
        self.choices = [_Choice(message)]
        self.usage = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}
        self.model = "fake-model"
        self.model_extra: dict[str, Any] = {}


def _final(content: str) -> _Response:
    return _Response(_Message(content))


class _FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed = False

    def enabled_for(self, event: str) -> bool:
        return event in ("completion", "failure")

    def notify(self, notification: Any) -> None:
        self.sent.append(notification)

    def close(self) -> None:
        self.closed = True


class JobRunnerTests(unittest.TestCase):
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
        )
        self.store = JobStore(self.settings)
        self.job = self.store.create(
            name="Morning digest",
            goal="Summarize overnight CI failures",
            schedule=JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC"),
            now=datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        )

    def test_happy_path_writes_result_report_log_and_job_pointers(self) -> None:
        responses = [_final("the expected result"), _final("The job summarized things.")]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ):
            run = run_job(self.job, settings=self.settings, store=self.store, run_id="run_happy")

        self.assertEqual(run.status, "completed")
        self.assertEqual(run.trigger, "schedule")
        self.assertEqual(run.result["text"], "the expected result")
        self.assertEqual(run.report["summary"], "The job summarized things.")
        self.assertEqual(run.report["model"], "test-model")
        self.assertGreaterEqual(run.report["iterations"], 1)
        self.assertEqual(run.report["tool_calls"], 0)
        self.assertEqual(run.usage.get("total_tokens"), 14)
        self.assertEqual(run.error, "")

        record = self.store.read_run(self.job.id, "run_happy")
        assert record is not None
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.result["text"], "the expected result")

        updated = self.store.get(self.job.id)
        assert updated is not None
        self.assertEqual(updated.last_status, "completed")
        self.assertEqual(updated.last_run_id, "run_happy")
        self.assertEqual(updated.runs_count, 1)
        self.assertEqual(updated.last_run_at, run.started_at)

        log_path = self.store.run_log_path(self.job.id, "run_happy")
        self.assertTrue(log_path.is_file())
        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("job run started", log_text)
        self.assertIn("job run finished", log_text)
        self.assertIn("status=completed", log_text)

        # A job run must never create task artifacts.
        self.assertFalse((self.dir / "tasks").exists())

    def test_failure_still_writes_record_report_and_error(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", side_effect=RuntimeError("provider down")
        ):
            run = run_job(self.job, settings=self.settings, store=self.store, run_id="run_fail")

        self.assertEqual(run.status, "failed")
        self.assertIn("provider down", run.error)
        self.assertEqual(run.result["text"], "")
        self.assertIn("failed", run.report["summary"])
        self.assertIn("provider down", run.report["summary"])
        record = self.store.read_run(self.job.id, "run_fail")
        assert record is not None
        self.assertEqual(record.status, "failed")
        updated = self.store.get(self.job.id)
        assert updated is not None
        self.assertEqual(updated.last_status, "failed")

    def test_cancelled_scope_ends_before_any_model_call(self) -> None:
        scope = CancelScope()
        scope.cancel()
        with mock.patch.object(
            job_runner_module, "build_agent", return_value=_agent_with_tools()
        ), mock.patch.object(llm_client_module, "completion") as completion:
            run = run_job(
                self.job,
                settings=self.settings,
                store=self.store,
                run_id="run_cancel",
                cancel=scope,
            )
        completion.assert_not_called()
        self.assertEqual(run.status, "cancelled")

    def test_manual_trigger_is_recorded(self) -> None:
        with mock.patch.object(
            llm_client_module, "completion", return_value=_final("result")
        ):
            run = run_job(
                self.job,
                settings=self.settings,
                store=self.store,
                run_id="run_manual",
                trigger="manual",
            )
        self.assertEqual(run.trigger, "manual")

    def test_notification_uses_the_report_summary(self) -> None:
        fake = _FakeNotifier()
        responses = [_final("the result"), _final("A tidy report.")]
        with mock.patch.object(
            llm_client_module, "completion", side_effect=responses
        ), mock.patch.object(
            job_runner_module.notify, "build_notifier", return_value=fake
        ):
            run_job(self.job, settings=self.settings, store=self.store, run_id="run_notify")

        self.assertTrue(fake.closed)
        self.assertEqual(len(fake.sent), 1)
        notification = fake.sent[0]
        self.assertEqual(notification.event, "completion")
        self.assertIn("Morning digest", notification.title)
        self.assertIn("completed", notification.title)
        self.assertIn("A tidy report.", notification.message)

    def test_notify_option_off_sends_nothing(self) -> None:
        self.job.options.notify = False
        fake = _FakeNotifier()
        with mock.patch.object(
            llm_client_module, "completion", return_value=_final("result")
        ), mock.patch.object(
            job_runner_module.notify, "build_notifier", return_value=fake
        ):
            run_job(self.job, settings=self.settings, store=self.store, run_id="run_quiet")
        self.assertEqual(fake.sent, [])

    def test_job_settings_apply_exec_mode_and_disable_planning(self) -> None:
        settings = support.settings(
            llm_agent_dir=self.dir,
            llm_agent_exec_mode="dangerous",
            llm_agent_plan_mode="auto",
            llm_agent_task_reviewer_mode="fix",
            llm_agent_plan_interactive=True,
        )
        self.job.options.exec_mode = "job"
        effective = job_settings(settings, self.job)
        self.assertEqual(effective.llm_agent_exec_mode, "job")
        self.assertEqual(effective.llm_agent_plan_mode, "off")
        self.assertEqual(effective.llm_agent_task_reviewer_mode, "off")
        self.assertFalse(effective.llm_agent_plan_interactive)

    def test_stores_use_the_unbound_agent_dir_not_the_workspace(self) -> None:
        seen: list[tuple[str, Path]] = []

        def capture(label: str, value: Any):
            def fake(settings: Any) -> Any:
                seen.append((label, Path(settings.llm_agent_dir)))
                return value

            return fake

        with mock.patch.object(
            job_runner_module, "_global_memory", side_effect=capture("memory", "GM")
        ), mock.patch.object(
            job_runner_module, "_skills", side_effect=capture("skills", "SKILLS")
        ), mock.patch.object(
            job_runner_module, "build_agent", return_value=_agent_with_tools()
        ) as build, mock.patch.object(
            llm_client_module, "completion", return_value=_final("result")
        ):
            run_job(self.job, settings=self.settings, store=self.store, run_id="run_stores")

        self.assertEqual(seen, [("memory", self.dir), ("skills", self.dir)])
        build_settings = build.call_args.args[0]
        self.assertEqual(
            Path(build_settings.llm_agent_dir).resolve(),
            (self.dir / "shared-workspace").resolve(),
        )
        self.assertEqual(build.call_args.kwargs["global_memory"], "GM")
        self.assertEqual(build.call_args.kwargs["skills"], "SKILLS")

    def test_job_skill_creation_is_off_by_default_and_configurable(self) -> None:
        self.assertFalse(self.settings.llm_agent_job_skill_creation)
        with mock.patch.object(
            job_runner_module, "build_agent", return_value=_agent_with_tools()
        ) as build, mock.patch.object(
            llm_client_module, "completion", return_value=_final("result")
        ):
            run_job(self.job, settings=self.settings, store=self.store, run_id="run_no_skill")
        self.assertFalse(build.call_args.kwargs["with_skill_creation"])

        enabled = self.settings.model_copy(update={"llm_agent_job_skill_creation": True})
        with mock.patch.object(
            job_runner_module, "build_agent", return_value=_agent_with_tools()
        ) as build, mock.patch.object(
            llm_client_module, "completion", return_value=_final("result")
        ):
            run_job(self.job, settings=enabled, store=self.store, run_id="run_with_skill")
        self.assertTrue(build.call_args.kwargs["with_skill_creation"])


class _ScriptedStdin:
    """A stdin line source: yields scripted lines, then EOF or waits until released."""

    def __init__(self, lines: list[str], *, eof: bool) -> None:
        self._lines = list(lines)
        self._eof = eof
        self.release = threading.Event()

    def __iter__(self):
        yield from self._lines
        if not self._eof:
            self.release.wait(timeout=10.0)


class JobWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.job = Job(
            id="job_worker_test",
            name="Worker test",
            goal="Say hello",
            schedule=JobSchedule(kind="cron", cron="0 8 * * *", timezone="UTC"),
        )

    def _env(self) -> dict[str, str]:
        return {
            "LLM_AGENT_DIR": str(self.dir),
            "MODEL_NAME": "test-model",
            "API_KEY": "none",
            "NUM_RETRIES": "0",
            "NOTIFY_ENABLED": "off",
        }

    def test_run_job_command_starts_run_and_emits_finished_event(self) -> None:
        line = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "run_job",
                "params": {
                    "job": self.job.to_dict(),
                    "run_id": "run_worker",
                    "trigger": "manual",
                },
            }
        )
        stdin = _ScriptedStdin([line], eof=False)
        self.addCleanup(stdin.release.set)
        stdout = io.StringIO()
        fake_run = JobRun(
            run_id="run_worker",
            job_id=self.job.id,
            trigger="manual",
            status="completed",
        )
        with mock.patch.dict(os.environ, self._env(), clear=True), mock.patch.object(
            job_worker_module, "configure_logging"
        ), mock.patch.object(
            job_worker_module, "run_job", return_value=fake_run
        ) as run_job_mock, mock.patch.object(
            job_worker_module.sys, "stdin", stdin
        ), mock.patch.object(
            job_worker_module.sys, "stdout", stdout
        ):
            code = job_worker_module.main()
        self.assertEqual(code, 0)
        self.assertTrue(run_job_mock.called)
        payloads = [json.loads(item) for item in stdout.getvalue().splitlines() if item]
        replies = [item for item in payloads if "id" in item]
        events = [item for item in payloads if item.get("method") == "event"]
        self.assertEqual(replies[0]["result"], {"started": True})
        self.assertTrue(
            any(
                event["params"]["type"] == "job_run_finished"
                and event["params"]["status"] == "completed"
                for event in events
            )
        )

    def test_unknown_method_returns_error_reply(self) -> None:
        line = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "nope"})
        stdin = _ScriptedStdin([line], eof=True)
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, self._env(), clear=True), mock.patch.object(
            job_worker_module, "configure_logging"
        ), mock.patch.object(
            job_worker_module.sys, "stdin", stdin
        ), mock.patch.object(
            job_worker_module.sys, "stdout", stdout
        ):
            code = job_worker_module.main()
        self.assertEqual(code, 0)
        payloads = [json.loads(item) for item in stdout.getvalue().splitlines() if item]
        self.assertEqual(payloads[0]["id"], 7)
        self.assertIn("unknown method", payloads[0]["error"])


if __name__ == "__main__":
    unittest.main()

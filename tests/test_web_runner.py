"""The web Runner: run lifecycle, pause/resume/inject/stop, emitted events. Litellm is mocked; no network."""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents import RunResult, RunStatus, checkpoint
from agents.agent import Agent
from agents.planner import Plan, PlanOption, PlanQuestion
from agents.tasks import resolve_task
from client import llm_client as llm_client_module
from client.tool_loop import LoopProgress
from core.config import Settings
from tests import support
from tools.spec import ToolSet, ToolSpec
from web import events
from web import runner as runner_module
from web import uploads as uploads_module

NOOP_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "noop",
        "description": "Does nothing.",
        "parameters": {"type": "object", "properties": {}},
    },
}


class _Function:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, call_id: str, name: str) -> None:
        self.id = call_id
        self.type = "function"
        self.function = _Function(name, "{}")


class _Message:
    def __init__(self, content: str | None = None, tool_calls: list[_ToolCall] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []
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
        self.model_extra = {}


def _final(content: str = "done!") -> _Response:
    return _Response(_Message(content))


def _settings(agent_dir: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "llm_agent_dir": agent_dir,
        "llm_agent_tools": False,
        "num_retries": 0,
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


def _agent() -> Agent:
    toolset = ToolSet.of(
        ToolSpec.from_schema(NOOP_TOOL, lambda **kwargs: {"ok": True})
    )
    return Agent(
        instructions="You are tested.",
        toolsets=(toolset,),
        model_kwargs={"max_agent_loop": 5},
    )


class _Emitter:
    def __init__(self, case: unittest.TestCase) -> None:
        self._case = case
        self.events: list[dict[str, Any]] = []
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()

    def __call__(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)
        self._queue.put(payload)

    def kinds(self) -> list[str]:
        return [payload["type"] for payload in self.events]

    def wait_for(self, kind: str, timeout: float = 15.0) -> dict[str, Any]:
        while True:
            try:
                payload = self._queue.get(timeout=timeout)
            except queue.Empty:
                self._case.fail(f"no {kind!r} event within {timeout}s; saw {self.kinds()}")
            if payload["type"] == kind:
                return payload


class RunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.emitter = _Emitter(self)

    def _runner(self) -> runner_module.Runner:
        return runner_module.Runner(_settings(self.agent_dir), self.emitter)

    def _start(self, runner: runner_module.Runner, goal: str, **kwargs: Any) -> tuple[threading.Thread, list[str]]:
        statuses: list[str] = []
        thread = threading.Thread(
            target=lambda: statuses.append(runner.run(goal, **kwargs)), daemon=True
        )
        thread.start()
        self.addCleanup(lambda: thread.join(timeout=15))
        return thread, statuses

    def test_a_completed_run_emits_started_and_finished(self):
        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", mock.Mock(return_value=_final())):
            thread, statuses = self._start(runner, "do the thing")
            started = self.emitter.wait_for(events.KIND_RUN_STARTED)
            finished = self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["completed"])
        self.assertEqual(started["goal"], "do the thing")
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["text"], "done!")

    def test_a_paused_run_checkpoints_waits_for_resume_and_finishes(self):
        runner = self._runner()
        runner.pause()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", mock.Mock(return_value=_final())):
            thread, statuses = self._start(runner, "long task")
            paused = self.emitter.wait_for(events.KIND_RUN_PAUSED)
            self.assertEqual(paused["iterations"], 0)
            runner.resume()
            finished = self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["completed"])
        self.assertEqual(finished["status"], "completed")

    def test_injected_direction_lands_as_a_user_turn(self):
        seen_messages: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen_messages.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        runner.inject("adjust course")
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            thread, statuses = self._start(runner, "do the thing")
            self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["completed"])
        contents = [message.get("content") for message in seen_messages[0]]
        self.assertIn("do the thing", contents)
        self.assertIn("adjust course", contents)

    def test_a_stop_before_the_run_starts_ends_it_stopped(self):
        runner = self._runner()
        runner.stop()
        completion = mock.Mock(return_value=_final())
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", completion):
            thread, statuses = self._start(runner, "doomed run")
            self.emitter.wait_for(events.KIND_RUN_STOPPED)
            self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["stopped"])
        completion.assert_not_called()

    def test_stop_cancels_the_runs_shared_cancel_scope(self) -> None:
        runner = self._runner()
        self.assertFalse(runner._cancel.cancelled)
        self.assertIsNone(runner._stop_only())

        runner.stop()

        self.assertTrue(runner._cancel.cancelled)
        self.assertEqual(runner._stop_only().action, "stop")
        self.assertEqual(runner._control().action, "stop")

    def test_the_executor_agent_receives_the_runs_cancel_scope(self) -> None:
        seen: dict[str, Any] = {}

        def build_agent(settings: Any, **kwargs: Any) -> Agent:
            seen.update(kwargs)
            return _agent()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", side_effect=build_agent), \
                mock.patch.object(llm_client_module, "completion", return_value=_final()):
            thread, statuses = self._start(runner, "do the thing")
            self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)

        self.assertEqual(statuses, ["completed"])
        self.assertIs(seen.get("cancel"), runner._cancel)

    def test_a_stop_during_the_final_model_call_reports_stopped(self):
        runner = self._runner()

        def completion(*args: Any, **kwargs: Any) -> _Response:
            # The user clicked Stop while this final response was in flight.
            runner.stop()
            return _final()

        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(
                    llm_client_module, "completion", side_effect=completion
                ):
            thread, statuses = self._start(runner, "do the thing")
            self.emitter.wait_for(events.KIND_RUN_STOPPED)
            finished = self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["stopped"])
        self.assertEqual(finished["status"], "stopped")

    def test_a_missing_resume_task_fails_with_an_honest_event(self):
        runner = self._runner()
        status = runner.run("nothing here", resume=True, task_id="no-such-task")
        self.assertEqual(status, "failed")
        finished = [
            payload for payload in self.emitter.events if payload["type"] == events.KIND_RUN_FINISHED
        ]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "failed")
        self.assertIn("no task", finished[0]["error"])

    def test_a_failed_turn_reports_its_error_and_journals_a_notice(self):
        # A tiny window trips the context preflight: the loop returns a FAILED
        # result (no exception), which must still carry its message to the UI.
        runner = runner_module.Runner(
            _settings(self.agent_dir, llm_context_tokens=50), self.emitter
        )
        completion = mock.Mock(return_value=_final())
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", completion):
            thread, statuses = self._start(runner, "do the thing")
            finished = self.emitter.wait_for(events.KIND_RUN_FINISHED)
        thread.join(timeout=15)
        self.assertEqual(statuses, ["failed"])
        self.assertEqual(finished["status"], "failed")
        self.assertTrue(finished["error"])
        notices = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT
            and (payload.get("meta") or {}).get("kind") == "run_error"
        ]
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0]["content"], finished["error"])
        completion.assert_not_called()


class ColdResumeTests(unittest.TestCase):
    """The task's context pointer is what a cold web resume reads back."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.emitter = _Emitter(self)

    def _runner(self) -> runner_module.Runner:
        return runner_module.Runner(_settings(self.agent_dir), self.emitter)

    def _seed_context(self, history: list[dict[str, Any]]) -> Any:
        layout = resolve_task(_settings(self.agent_dir), "original goal")
        checkpoint.save_checkpoint(
            layout.runtime,
            checkpoint.Checkpoint(
                run_id="prev-run",
                task_id=layout.task_id,
                status="stopped",
                summary="the prior run's summary",
                history=history,
            ),
        )
        checkpoint.write_task_context(
            layout.runtime, run_id="prev-run", status="stopped"
        )
        return layout

    def test_a_cold_resume_replays_the_stored_conversation(self):
        layout = self._seed_context(
            [
                {"role": "user", "content": "ORIGINAL_MARKER first turn"},
                {"role": "assistant", "content": "ORIGINAL_MARKER reply"},
            ]
        )
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("", resume=True, task_id=layout.task_id)
        self.assertEqual(status, "completed")
        self.assertTrue(seen)
        joined = "\n".join(str(m.get("content") or "") for m in seen[0])
        self.assertIn("ORIGINAL_MARKER first turn", joined)
        self.assertIn("ORIGINAL_MARKER reply", joined)

    def test_a_pointer_naming_a_missing_checkpoint_falls_back_to_orientation(self):
        layout = resolve_task(_settings(self.agent_dir), "original goal")
        checkpoint.write_task_context(
            layout.runtime, run_id="gone-run", status="crashed"
        )
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("", resume=True, task_id=layout.task_id)
        self.assertEqual(status, "completed")
        # No checkpoint to replay, so the resume is an ordinary orientation turn.
        joined = "\n".join(str(m.get("content") or "") for m in seen[0])
        self.assertNotIn("ORIGINAL_MARKER", joined)


if __name__ == "__main__":
    unittest.main()


class _RecordingChannel:
    """A notifier channel that records what it was asked to deliver."""

    name = "recording"

    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed = False

    def send(self, notification: Any) -> None:
        self.sent.append(notification)

    def close(self, timeout: float = 2.0) -> None:
        self.closed = True


class RunTotalsTests(unittest.TestCase):
    """Run-wide accounting, stop handling and the reviewer/notification wiring."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.emitter = _Emitter(self)

    def _events(self, kind: str) -> list[dict[str, Any]]:
        return [payload for payload in self.emitter.events if payload["type"] == kind]

    def _wait_for_event(self, kind: str) -> dict[str, Any]:
        for _ in range(200):
            items = self._events(kind)
            if items:
                return items[0]
            time.sleep(0.02)
        self.fail(f"no {kind} event was emitted")

    def test_loop_and_finish_events_carry_run_wide_totals(self) -> None:
        responses = [
            _Response(_Message("checking", [_ToolCall("c1", "noop")])),
            _Response(_Message("checking", [_ToolCall("c2", "noop")])),
            _final("done!"),
        ]
        runner = runner_module.Runner(_settings(self.agent_dir), self.emitter)
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=responses):
            status = runner.run("do the thing")

        self.assertEqual(status, "completed")
        loops = self._events(events.KIND_LOOP)
        self.assertEqual(len(loops), 3)
        # Each request reported 14 tokens (11 prompt + 3 completion).
        self.assertEqual(loops[-1]["cumulative_usage"]["total_tokens"], 42)
        # Each loop event is emitted after that turn's tool calls ran.
        self.assertEqual([payload["run_tool_calls_made"] for payload in loops], [1, 2, 2])
        self.assertGreaterEqual(loops[-1]["context_messages"], 2)
        self.assertGreaterEqual(loops[-1]["run_elapsed_ms"], 0)
        finished = self._events(events.KIND_RUN_FINISHED)[0]
        self.assertEqual(finished["usage"]["total_tokens"], 42)
        self.assertEqual(finished["tool_calls_made"], 2)
        self.assertEqual(finished["iterations"], 3)
        self.assertGreater(finished["elapsed_ms"], 0)
        # The run record holds the same totals, so a reload hydrates them.
        record_path = next((Path(self.agent_dir) / "tasks").glob("*/runtime/runs/*.json"))
        record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["fields"]["usage"]["total_tokens"], 42)
        self.assertEqual(record["fields"]["iterations"], 3)

    def test_usage_accumulates_across_loops_and_phases(self) -> None:
        runner = runner_module.Runner(_settings(self.agent_dir), self.emitter)

        def progress(iteration: int, total: int) -> LoopProgress:
            return LoopProgress(
                iteration=iteration,
                limit=5,
                elapsed_ms=1.0,
                total_elapsed_ms=1.0,
                usage={},
                cumulative_usage={"prompt_tokens": total, "total_tokens": total},
                tool_names=[],
                text="",
                tool_calls_made=0,
            )

        self.assertEqual(runner._combine_usage(progress(1, 10))["total_tokens"], 10)
        self.assertEqual(runner._combine_usage(progress(2, 25))["total_tokens"], 25)
        # A fresh loop restarts its per-loop counter: the run total keeps what came before.
        self.assertEqual(runner._combine_usage(progress(1, 5))["total_tokens"], 30)
        self.assertEqual(runner._combine_usage(progress(2, 9))["total_tokens"], 34)
        self.assertEqual(runner._combine_usage(progress(1, 1))["total_tokens"], 35)

    def test_stop_before_questions_never_opens_a_card(self) -> None:
        settings = _settings(self.agent_dir, llm_agent_plan_interactive=True)
        runner = runner_module.Runner(settings, self.emitter)
        runner.stop()
        plan = Plan(path=".task/plans/p.md", text="## Steps\n- [ ] one\n")
        with mock.patch.object(runner_module, "_generate_plan_questions") as generate:
            refined, changed = runner._interactive_refine(settings, "goal", plan, task_root=None)
        generate.assert_not_called()
        self.assertEqual((refined, changed), (plan, False))
        self.assertEqual(self._events(events.KIND_PLAN_QUESTIONS), [])

    def test_stop_cancels_a_waiting_question_card(self) -> None:
        settings = _settings(
            self.agent_dir,
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=30,
        )
        runner = runner_module.Runner(settings, self.emitter)
        plan = Plan(path=".task/plans/p.md", text="## Steps\n- [ ] one\n")
        questions = [PlanQuestion(question="Which?", options=(PlanOption("A", True),))]
        outcome: list[Any] = []
        thread = threading.Thread(
            target=lambda: outcome.append(
                runner._interactive_refine(settings, "goal", plan, task_root=None)
            ),
            daemon=True,
        )
        with mock.patch.object(
            runner_module, "_generate_plan_questions", return_value=questions
        ), mock.patch.object(runner_module, "_plan_phase") as refine:
            thread.start()
            card = self._wait_for_event(events.KIND_PLAN_QUESTIONS)
            runner.stop()
            thread.join(10)
        refine.assert_not_called()
        self.assertEqual(outcome[0], (plan, False))
        cancelled = [
            payload
            for payload in self._events(events.KIND_PLAN_QUESTIONS)
            if payload.get("cancelled")
        ]
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0]["nonce"], card["nonce"])
        self.assertTrue(cancelled[0]["resolved"])

    def test_the_closing_review_journals_with_reviewer_scope_and_stop_control(self) -> None:
        audit = [
            (
                "review",
                RunResult(status=RunStatus.COMPLETED, text="Both steps verified.", iterations=2),
            )
        ]
        seen: dict[str, Any] = {}

        def fake_task_review(session: Any, settings: Any, plan: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return audit

        runner = runner_module.Runner(
            _settings(self.agent_dir, llm_agent_task_reviewer_mode="review"), self.emitter
        )
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", return_value=_final()), \
                mock.patch.object(runner_module, "_task_review", side_effect=fake_task_review):
            status = runner.run("do the thing")

        self.assertEqual(status, "completed")
        self.assertTrue(callable(seen.get("journal")))
        self.assertTrue(callable(seen.get("control")))
        review_events = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "task_review"
        ]
        self.assertEqual(len(review_events), 1)
        self.assertEqual(review_events[0]["meta"]["scope"], "task_reviewer")
        self.assertEqual(review_events[0]["meta"]["label"], "review")

    def test_a_completed_web_run_notifies_telegram_only_with_a_summary(self) -> None:
        channel = _RecordingChannel()
        built: list[bool] = []

        def fake_build(settings: Any, *, desktop: bool = True) -> Any:
            built.append(desktop)
            return runner_module.notify.Notifier(
                [channel],
                events=runner_module.notify._parse_events(settings.notify_events),
                min_seconds=settings.notify_min_seconds,
            )

        runner = runner_module.Runner(
            _settings(self.agent_dir, notify_min_seconds=0), self.emitter
        )
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(
                    llm_client_module, "completion", return_value=_final("all done")
                ), \
                mock.patch.object(
                    runner_module.summary_agent,
                    "completion_summary",
                    return_value="Short summary of the work",
                ) as summarizer, \
                mock.patch.object(runner_module.notify, "build_notifier", side_effect=fake_build):
            status = runner.run("do the thing")

        self.assertEqual(status, "completed")
        self.assertEqual(built, [False])
        summarizer.assert_called_once()
        completions = [
            notice
            for notice in channel.sent
            if notice.event == runner_module.notify.EVENT_COMPLETION
        ]
        self.assertEqual(len(completions), 1)
        self.assertIn("Short summary of the work", completions[0].message)
        self.assertTrue(channel.closed)

    def test_a_failed_web_run_notifies_the_failure_without_a_summary(self) -> None:
        channel = _RecordingChannel()

        def fake_build(settings: Any, *, desktop: bool = True) -> Any:
            return runner_module.notify.Notifier(
                [channel],
                events=runner_module.notify._parse_events(settings.notify_events),
                min_seconds=settings.notify_min_seconds,
            )

        runner = runner_module.Runner(self.agent_dir and _settings(self.agent_dir), self.emitter)
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(
                    llm_client_module, "completion", side_effect=RuntimeError("provider down")
                ), \
                mock.patch.object(
                    runner_module.summary_agent, "completion_summary"
                ) as summarizer, \
                mock.patch.object(runner_module.notify, "build_notifier", side_effect=fake_build):
            status = runner.run("do the thing")

        self.assertEqual(status, "failed")
        summarizer.assert_not_called()
        failures = [
            notice for notice in channel.sent if notice.event == runner_module.notify.EVENT_FAILURE
        ]
        self.assertEqual(len(failures), 1)
        self.assertTrue(channel.closed)


class AttachmentTests(unittest.TestCase):
    """Staged uploads bound into the task storage and named in the user turn."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.emitter = _Emitter(self)

    def _stage(self, name: str, data: bytes) -> str:
        writer = uploads_module.StagedWriter(self.agent_dir, name, max_bytes=4096)
        writer.write(data)
        return writer.finish()["upload_id"]

    def _runner(self) -> runner_module.Runner:
        return runner_module.Runner(_settings(self.agent_dir), self.emitter)

    def test_run_binds_attachments_and_appends_the_note_to_the_first_turn(self):
        upload_id = self._stage("notes.md", b"hello")
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("read the notes", attachments=[upload_id])
        self.assertEqual(status, "completed")
        saved = self.agent_dir / "tasks" / runner.task_id / "storage" / "uploads" / "notes.md"
        self.assertEqual(saved.read_bytes(), b"hello")
        user_turns = [str(m.get("content") or "") for m in seen[0] if m.get("role") == "user"]
        turn = next(content for content in user_turns if content.startswith("read the notes"))
        self.assertIn(".task/uploads/notes.md", turn)
        self.assertIn("$LLM_AGENT_TASK_STORAGE/uploads/notes.md", turn)
        self.assertIn("read it as needed", turn)
        transcript = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT and payload.get("role") == "user"
        ]
        self.assertEqual(len(transcript), 1)
        meta = transcript[0]["meta"]
        self.assertEqual(meta["attachments"][0]["path"], ".task/uploads/notes.md")
        self.assertEqual(meta["attachments"][0]["kind"], "text")
        self.assertEqual(meta["attachments"][0]["size"], 5)
        # The bubble shows what the person typed; the model still reads the note.
        self.assertEqual(meta["user_text"], "read the notes")
        self.assertIn("Attached files (saved in this task's storage):", transcript[0]["content"])

    def test_an_attachment_only_goal_becomes_the_first_turn(self):
        upload_id = self._stage("plot.png", b"\x89PNG")
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("", attachments=[upload_id])
        self.assertEqual(status, "completed")
        user_turns = [str(m.get("content") or "") for m in seen[0] if m.get("role") == "user"]
        self.assertTrue(
            user_turns[0].startswith("Attached files (saved in this task's storage):")
        )
        self.assertIn(".task/uploads/plot.png", user_turns[0])
        self.assertIn("$LLM_AGENT_TASK_STORAGE/uploads/plot.png", user_turns[0])
        self.assertIn("inspect with describe_image", user_turns[0])
        transcript = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT and payload.get("role") == "user"
        ]
        meta = transcript[0]["meta"]
        self.assertEqual(meta["user_text"], "")
        self.assertEqual(meta["attachments"][0]["name"], "plot.png")

    def test_an_unknown_attachment_degrades_to_the_plain_turn(self):
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("do the thing", attachments=["ffffffffffff"])
        self.assertEqual(status, "completed")
        user_turns = [str(m.get("content") or "") for m in seen[0] if m.get("role") == "user"]
        self.assertIn("do the thing", user_turns)
        transcript = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT and payload.get("role") == "user"
        ]
        self.assertNotIn("attachments", transcript[0].get("meta") or {})
        self.assertNotIn("user_text", transcript[0].get("meta") or {})

    def test_a_queued_injection_binds_its_attachment_at_the_turn_boundary(self):
        upload_id = self._stage("late.md", b"late")
        seen: list[list[dict[str, Any]]] = []

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            return _final()

        runner = self._runner()
        # Queued before the task exists: binding happens when the loop polls control.
        runner.inject("look at this", [upload_id])
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("do the thing")
        self.assertEqual(status, "completed")
        user_turns = [str(m.get("content") or "") for m in seen[0] if m.get("role") == "user"]
        injected = [content for content in user_turns if content.startswith("look at this")]
        self.assertEqual(len(injected), 1)
        self.assertIn(".task/uploads/late.md", injected[0])
        saved = self.agent_dir / "tasks" / runner.task_id / "storage" / "uploads" / "late.md"
        self.assertTrue(saved.is_file())
        # The injected turn carries the same display meta as the goal turn.
        transcript = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT and payload.get("role") == "user"
        ]
        injected_entry = next(
            payload
            for payload in transcript
            if str(payload.get("content") or "").startswith("look at this")
        )
        meta = injected_entry["meta"]
        self.assertEqual(meta["user_text"], "look at this")
        self.assertEqual(meta["attachments"][0]["path"], ".task/uploads/late.md")
        self.assertEqual(meta["attachments"][0]["kind"], "text")
        self.assertEqual(meta["attachments"][0]["size"], 4)

    def test_an_injection_during_the_final_answer_is_answered(self):
        upload_id = self._stage("mid-answer.md", b"mid")
        seen: list[list[dict[str, Any]]] = []
        runner = self._runner()

        def completion(*args: Any, **kwargs: Any) -> _Response:
            seen.append([dict(message) for message in kwargs["messages"]])
            if len(seen) == 1:
                # The user types while the final answer is being generated.
                runner.inject("also check this", [upload_id])
            return _final(f"answer {len(seen)}")

        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", side_effect=completion):
            status = runner.run("do the thing")
        self.assertEqual(status, "completed")
        self.assertEqual(len(seen), 2)
        injected = [
            str(m.get("content") or "")
            for m in seen[1]
            if m.get("role") == "user" and str(m.get("content") or "").startswith("also check this")
        ]
        self.assertEqual(len(injected), 1)
        self.assertIn(".task/uploads/mid-answer.md", injected[0])
        self.assertEqual(runner._run.text if runner._run else "", "answer 2")
        transcript = [
            payload
            for payload in self.emitter.events
            if payload["type"] == events.KIND_TRANSCRIPT and payload.get("role") == "user"
        ]
        self.assertTrue(
            any(".task/uploads/mid-answer.md" in str(payload.get("content") or "") for payload in transcript)
        )
        saved = self.agent_dir / "tasks" / runner.task_id / "storage" / "uploads" / "mid-answer.md"
        self.assertTrue(saved.is_file())

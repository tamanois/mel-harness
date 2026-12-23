"""The web Runner: run lifecycle, pause/resume/inject/stop, emitted events. Litellm is mocked; no network."""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents import checkpoint
from agents.agent import Agent
from agents.tasks import resolve_task
from client import llm_client as llm_client_module
from core.config import Settings
from tools.spec import ToolSet, ToolSpec
from web import events
from web import runner as runner_module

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
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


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

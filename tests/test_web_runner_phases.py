"""The web Runner's phases: plan dispatch, checklist ticks, approvals, the closing audit.

Every test keeps litellm mocked; nothing touches the network or the repo's own
``.agent-dir`` (temporary task dirs only).
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents import RunResult, RunStatus
from agents.planner import Plan
from agents.tasks import bind_plan_to_manifest, resolve_task
from client import llm_client as llm_client_module
from tests.test_web_runner import (
    _Emitter,
    _Message,
    _Response,
    _agent,
    _settings,
)
from tools.files.paths import PathSandbox
from web import events
from web import runner as runner_module

#: The plan file the fixture seeds, in the manifest's routing language.
PLAN_PATH = ".task/plans/plan-2026-01-01-0000-fixture.md"
STATE_PATH = ".task/plans/plan-2026-01-01-0000-fixture.state.md"


def _final(content: str = "done!") -> Any:
    return _Response(_Message(content))


class _PhaseRunnerCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.emitter = _Emitter(self)

    def _runner(self, **settings_overrides: Any) -> runner_module.Runner:
        return runner_module.Runner(
            _settings(self.agent_dir, **settings_overrides), self.emitter
        )

    def _events(self, kind: str) -> list[dict[str, Any]]:
        return [payload for payload in self.emitter.events if payload["type"] == kind]

    def _phases(self) -> list[tuple[str, str]]:
        return [(payload["label"], payload["status"]) for payload in self._events(events.KIND_PHASE)]

    def _seed_task(self) -> Any:
        """One real task on disk with a real plan and state file, manifest bound."""
        layout = resolve_task(_settings(self.agent_dir), "seed the fixture task")
        plans = Path(layout.storage) / "plans"
        plans.mkdir(parents=True, exist_ok=True)
        body = "## Steps\n- [ ] first step\n- [ ] second step\n"
        (plans / "plan-2026-01-01-0000-fixture.md").write_text(body, encoding="utf-8")
        (plans / "plan-2026-01-01-0000-fixture.state.md").write_text(body, encoding="utf-8")
        return bind_plan_to_manifest(layout, PLAN_PATH, STATE_PATH)

    def _wait_for_card(self) -> dict[str, Any]:
        for _ in range(150):
            cards = self._events(events.KIND_APPROVAL_REQUIRED)
            if cards:
                return cards[0]
            time.sleep(0.02)
        self.fail("no approval card was emitted")


class PlanDispatchTests(_PhaseRunnerCase):
    def test_plan_mode_only_dispatches_the_plan_phase_and_finishes_completed(self):
        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return (
                RunResult(
                    status=RunStatus.COMPLETED,
                    text="planned",
                    iterations=3,
                    usage={"prompt_tokens": 1200, "completion_tokens": 40, "total_tokens": 1240},
                ),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n- [ ] second step\n"),
            )

        runner = self._runner(llm_agent_plan_mode="only")
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase):
            status = runner.run("plan the thing")
        self.assertEqual(status, "completed")
        self.assertEqual(self._phases(), [("plan", "started"), ("plan", "completed")])
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "completed")
        # The planner's own run is what the finished event reports, never zeros.
        self.assertEqual(finished[0]["usage"]["total_tokens"], 1240)
        self.assertEqual(finished[0]["iterations"], 3)

    def test_plan_mode_only_seeds_the_state_file_and_binds_it(self):
        body = "## Steps\n1. first step\n2. second step\n"

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text=body
            )

        runner = self._runner(llm_agent_plan_mode="only")
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase):
            status = runner.run("plan the thing")
        self.assertEqual(status, "completed")
        # The bound state path exists on disk with one checklist item per step.
        state_path = (
            Path(self.agent_dir)
            / "tasks"
            / runner.task_id
            / "storage"
            / "plans"
            / f"{Path(PLAN_PATH).name[:-3]}.state.md"
        )
        self.assertTrue(state_path.is_file(), state_path)
        text = state_path.read_text(encoding="utf-8")
        self.assertIn("- [ ] first step", text)
        self.assertIn("- [ ] second step", text)
        # The manifest binds the state path the panel reads.
        layout = resolve_task(_settings(self.agent_dir), "", resume=True, task_id=runner.task_id)
        manifest = runner_module.read_task_manifest(layout)
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.plan_state, STATE_PATH)

    def test_a_failed_plan_phase_fails_a_plan_only_run_and_keeps_one_finished_event(self):
        runner = self._runner(llm_agent_plan_mode="only")
        with mock.patch.object(runner_module, "_plan_phase", return_value=(None, None)):
            status = runner.run("plan the thing")
        self.assertEqual(status, "failed")
        self.assertIn(("plan", "failed"), self._phases())
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "failed")

    def test_a_crashing_plan_phase_degrades_and_the_goal_run_still_finishes(self):
        def crash(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
            raise RuntimeError("planner exploded")

        runner = self._runner(llm_agent_plan_mode="auto")
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", mock.Mock(return_value=_final())), \
                mock.patch.object(runner_module, "_plan_phase", side_effect=crash):
            status = runner.run("do the thing anyway")
        self.assertEqual(status, "completed")
        self.assertIn(("plan", "failed"), self._phases())
        self.assertIn(("goal", "completed"), self._phases())

    def test_a_fresh_existing_plan_mode_run_without_a_plan_fails_without_an_executor(self):
        runner = self._runner(llm_agent_plan_mode="existing")
        with mock.patch.object(runner_module, "build_agent") as build_agent:
            status = runner.run("do the thing")
        build_agent.assert_not_called()
        self.assertEqual(status, "failed")
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "failed")
        self.assertTrue(
            any("no plan file" in str(payload.get("text", "")) for payload in self._events(events.KIND_LOG))
        )


class ReviewOnlyTests(_PhaseRunnerCase):
    def test_a_review_only_run_without_a_resumable_task_fails(self):
        runner = self._runner()
        with mock.patch.object(runner_module, "_task_review") as review:
            status = runner.run("", task_id="no-such-task", review_only=True)
        review.assert_not_called()
        self.assertEqual(status, "failed")
        self.assertEqual(len(self._events(events.KIND_RUN_FINISHED)), 1)

    def test_a_review_only_run_of_a_planned_task_runs_the_reviewer(self):
        layout = self._seed_task()
        seen: list[str] = []

        def fake_task_review(session: Any, settings: Any, plan: Plan, **kwargs: Any) -> None:
            self.assertIsNone(session)  # review-only has no executor session
            seen.append(plan.path)

        runner = self._runner(llm_agent_task_reviewer_mode="review")
        with mock.patch.object(runner_module, "_task_review", side_effect=fake_task_review):
            status = runner.run("", task_id=layout.task_id, review_only=True)
        self.assertEqual(status, "completed")
        self.assertEqual(seen, [PLAN_PATH])
        self.assertIn(("task-review", "started"), self._phases())
        self.assertIn(("task-review", "completed"), self._phases())
        # The audit never downgrades the run it verified.
        self.assertEqual(self._events(events.KIND_RUN_FINISHED)[0]["status"], "completed")

    def test_a_review_only_run_reports_the_audit_usage(self):
        layout = self._seed_task()
        audit = [
            (
                "task-review",
                RunResult(
                    status=RunStatus.COMPLETED,
                    text="looks good",
                    usage={"prompt_tokens": 500, "completion_tokens": 277, "total_tokens": 777},
                ),
            )
        ]
        runner = self._runner(llm_agent_task_reviewer_mode="review")
        with mock.patch.object(runner_module, "_task_review", return_value=audit):
            status = runner.run("", task_id=layout.task_id, review_only=True)
        self.assertEqual(status, "completed")
        finished = self._events(events.KIND_RUN_FINISHED)[0]
        self.assertEqual(finished["usage"]["total_tokens"], 777)
        self.assertEqual(finished["text"], "looks good")

    def test_a_review_only_fix_run_builds_an_executor_session_for_remediation(self):
        layout = self._seed_task()
        seen: list[Any] = []

        def fake_task_review(session: Any, settings: Any, plan: Plan, **kwargs: Any) -> None:
            self.assertIsNotNone(session)  # fix mode needs an executor to feed findings to
            seen.append(kwargs.get("goal"))

        runner = self._runner(llm_agent_task_reviewer_mode="fix")
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(runner_module, "_task_review", side_effect=fake_task_review):
            status = runner.run("", task_id=layout.task_id, review_only=True)
        self.assertEqual(status, "completed")
        self.assertEqual(len(seen), 1)
        self.assertIn(("task-review", "started"), self._phases())

    def test_a_review_only_run_journals_its_assessment(self):
        layout = self._seed_task()
        audit = [
            (
                "Task review",
                RunResult(
                    status=RunStatus.COMPLETED,
                    text="The verifier confirmed both steps are done.",
                    usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                ),
            )
        ]
        runner = self._runner(llm_agent_task_reviewer_mode="review")
        with mock.patch.object(runner_module, "_task_review", return_value=audit):
            status = runner.run("", task_id=layout.task_id, review_only=True)
        self.assertEqual(status, "completed")
        journal_dir = (
            Path(self.agent_dir) / "tasks" / layout.task_id / "runtime" / "journal"
        )
        contents = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted(journal_dir.glob("journal-*.jsonl"))
        )
        self.assertIn("The verifier confirmed both steps are done.", contents)
        self.assertIn("task_review", contents)
        # The journal is framed so the merged transcript can label the block.
        self.assertIn("run_start", contents)
        self.assertIn("run_end", contents)


class CompletedRunTests(_PhaseRunnerCase):
    def test_a_completed_run_closes_exactly_once_with_the_outcome(self):
        runner = self._runner()
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(llm_client_module, "completion", mock.Mock(return_value=_final("web done"))):
            status = runner.run("do the thing")
        self.assertEqual(status, "completed")
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "completed")
        self.assertEqual(finished[0]["text"], "web done")
        self.assertIn(("goal", "started"), self._phases())
        self.assertIn(("goal", "completed"), self._phases())
        # Loop events carry the context measurement the UI's context panel reads.
        loops = self._events(events.KIND_LOOP)
        self.assertTrue(loops)
        self.assertIn("context_tokens", loops[0])
        self.assertIn("context_source", loops[0])
        self.assertIn("context_limit", loops[0])


class ChecklistTickTests(_PhaseRunnerCase):
    def _runner_with_state(self) -> tuple[runner_module.Runner, Path]:
        root = Path(self._tmp.name) / "sandbox"
        root.mkdir(parents=True, exist_ok=True)
        state = root / "state.md"
        state.write_text("## Steps\n- [ ] one\n- [ ] two\n", encoding="utf-8")
        runner = self._runner()
        runner._plan_sandbox = PathSandbox(root)
        runner._plan_state = "state.md"
        return runner, state

    def test_ticks_fire_on_real_changes_only(self):
        runner, state = self._runner_with_state()
        self.assertTrue(runner._emit_checklist_tick())
        first = self._events(events.KIND_CHECKLIST_TICK)[0]
        self.assertEqual(first["steps_total"], 2)
        self.assertEqual(first["steps_done"], 0)
        self.assertEqual(first["next_text"], "one")
        # An unchanged state file emits nothing new.
        state.write_text("## Steps\n- [ ] one\n- [ ] two\n", encoding="utf-8")
        self.assertFalse(runner._emit_checklist_tick())
        self.assertEqual(len(self._events(events.KIND_CHECKLIST_TICK)), 1)
        # Ticking a step changes the counts and the next open item.
        state.write_text("## Steps\n- [x] one\n- [ ] two\n", encoding="utf-8")
        self.assertTrue(runner._emit_checklist_tick())
        second = self._events(events.KIND_CHECKLIST_TICK)[-1]
        self.assertEqual(second["steps_done"], 1)
        self.assertEqual(second["next_text"], "two")

    def test_a_missing_state_file_is_ignored(self):
        runner = self._runner()
        runner._plan_sandbox = PathSandbox(Path(self._tmp.name) / "nope")
        runner._plan_state = "missing.md"
        self.assertFalse(runner._emit_checklist_tick())
        self.assertEqual(self._events(events.KIND_CHECKLIST_TICK), [])


class ApprovalWiringTests(_PhaseRunnerCase):
    def test_resolve_approval_lands_a_wire_form_decision(self):
        runner = self._runner()
        runner._approvals.run_id = "run-1"
        outcomes: list[str] = []
        asker = threading.Thread(
            target=lambda: outcomes.append(runner._approvals.ask({"command": "ls"}, timeout=10))
        )
        asker.start()
        self.addCleanup(asker.join, 10)
        card = self._wait_for_card()
        self.assertEqual(card["run_id"], "run-1")
        self.assertTrue(runner.resolve_approval(card["nonce"], "yes"))
        asker.join(timeout=10)
        self.assertEqual(outcomes, ["approved"])

    def test_stop_denies_a_waiting_card(self):
        runner = self._runner()
        outcomes: list[str] = []
        asker = threading.Thread(
            target=lambda: outcomes.append(runner._approvals.ask({"command": "ls"}, timeout=10))
        )
        asker.start()
        self.addCleanup(asker.join, 10)
        self._wait_for_card()
        runner.stop()
        asker.join(timeout=10)
        self.assertEqual(outcomes, ["denied"])
        self.assertFalse(asker.is_alive())


if __name__ == "__main__":
    unittest.main()
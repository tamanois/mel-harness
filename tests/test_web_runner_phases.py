"""The web Runner's phases: plan dispatch, checklist ticks, approvals, the closing audit.

Every test keeps litellm mocked; nothing touches the network or the repo's own
``.agent-dir`` (temporary task dirs only).
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agents import RunResult, RunStatus
from agents import planner
from agents.planner import Plan, PlanOption, PlanQuestion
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
        summary = mock.patch.object(
            runner_module,
            "_generate_plan_summary",
            return_value="Generated planning summary.",
        )
        self.generate_summary = summary.start()
        self.addCleanup(summary.stop)

    def _runner(self, **settings_overrides: Any) -> runner_module.Runner:
        settings_overrides.setdefault("llm_agent_plan_summary", True)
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
        return self._wait_for_event(events.KIND_APPROVAL_REQUIRED)

    def _wait_for_event(self, kind: str) -> dict[str, Any]:
        for _ in range(150):
            items = self._events(kind)
            if items:
                return items[0]
            time.sleep(0.02)
        self.fail(f"no {kind} event was emitted")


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
        # The summary runs as a short second plan phase after the plan itself.
        self.assertEqual(
            self._phases(),
            [
                ("plan", "started"),
                ("plan", "completed"),
                ("plan", "started"),
                ("plan", "completed"),
            ],
        )
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "completed")
        # The planner's own run is what the finished event reports, never zeros.
        self.assertEqual(finished[0]["usage"]["total_tokens"], 1240)
        self.assertEqual(finished[0]["iterations"], 3)

    def test_the_plan_phase_receives_the_runs_cancel_scope(self):
        seen: dict[str, Any] = {}

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            seen.update(kwargs)
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text="## Steps\n- [ ] one\n"
            )

        runner = self._runner(llm_agent_plan_mode="only")
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(
                    runner_module, "_generate_plan_questions", return_value=[]
                ):
            status = runner.run("plan the thing")

        self.assertEqual(status, "completed")
        self.assertIs(seen.get("cancel"), runner._cancel)
        self.assertTrue(callable(seen.get("control")))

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
        assert manifest is not None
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
        self.generate_summary.assert_not_called()

    def test_plan_only_emits_the_agent_generated_summary_as_a_transcript_entry(self):
        body = "## Steps\n1. first step\n2. second step\n"

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text=body
            )

        runner = self._runner(
            llm_agent_plan_mode="only", llm_agent_plan_interactive=False
        )
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase):
            status = runner.run("plan the thing")

        self.assertEqual(status, "completed")
        summaries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["content"], "Generated planning summary.")
        self.assertEqual(summaries[0]["meta"]["label"], "planning summary")
        self.assertEqual(summaries[0]["meta"]["plan_file"], PLAN_PATH)
        self.assertFalse(summaries[0]["meta"]["revised"])
        self.generate_summary.assert_called_once()
        args = self.generate_summary.call_args.args
        self.assertEqual(args[1], "plan the thing")
        self.assertEqual(args[2].path, PLAN_PATH)
        kwargs = self.generate_summary.call_args.kwargs
        self.assertFalse(kwargs["revised"])
        self.assertEqual(kwargs["previous_plan"], "")

    def test_plan_summary_is_skipped_when_disabled(self):
        body = "## Steps\n1. first step\n"

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text=body
            )

        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=False,
            llm_agent_plan_summary=False,
        )
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase):
            status = runner.run("plan the thing")

        self.assertEqual(status, "completed")
        summaries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        ]
        self.assertEqual(summaries, [])
        self.generate_summary.assert_not_called()

    def test_plan_only_streams_tagged_planner_entries_and_persists_the_phase(self):
        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            journal = kwargs["journal"]
            self.assertIsNotNone(journal)
            assert journal is not None
            tagged = planner.tag_plan_entries(journal, attempt="draft")
            assert tagged is not None
            tagged({"role": "assistant", "content": "drafting the plan"})
            tagged({"role": "tool", "content": "plan written", "tool_call_id": "c1"})
            tagged(
                {"role": "assistant", "content": "## Steps\n1. first step", "meta": {"final": True}}
            )
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text="## Steps\n1. first step\n"
            )

        runner = self._runner(
            llm_agent_plan_mode="only", llm_agent_plan_interactive=False
        )
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase):
            status = runner.run("plan the thing")

        self.assertEqual(status, "completed")
        plan_entries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan"
        ]
        self.assertEqual(
            [entry["content"] for entry in plan_entries],
            ["drafting the plan", "plan written", "## Steps\n1. first step"],
        )
        # The attempt and the final marker ride the SSE transcript so the UI can
        # hide drafts and render exactly one merged plan card.
        self.assertEqual(plan_entries[-1]["meta"]["attempt"], "draft")
        self.assertIs(plan_entries[-1]["meta"]["final"], True)
        # The journal file carries the same entries so a reload/task switch shows them.
        journal_dir = Path(self.agent_dir) / "tasks" / runner.task_id / "runtime" / "journal"
        content = "\n".join(
            path.read_text(encoding="utf-8") for path in sorted(journal_dir.glob("journal-*.jsonl"))
        )
        self.assertIn('"kind": "plan"', content)
        self.assertIn("drafting the plan", content)
        # The run record persists the last phase for GET /api/tasks/{id}/status.
        runs_dir = Path(self.agent_dir) / "tasks" / runner.task_id / "runtime" / "runs"
        records = [json.loads(path.read_text(encoding="utf-8")) for path in runs_dir.glob("*.json")]
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0]["fields"]["phase"],
            {"label": "plan", "status": "completed"},
        )
        # The user's request is the first transcript entry, before the planner's work.
        transcript = self._events(events.KIND_TRANSCRIPT)
        self.assertEqual(transcript[0]["role"], "user")
        self.assertEqual(transcript[0]["content"], "plan the thing")
        self.assertEqual(transcript[1]["meta"]["kind"], "plan")

    def test_the_draft_plan_is_held_until_refinement_and_summary_finish(self):
        questions = [
            PlanQuestion(
                question="Which format?",
                options=(PlanOption("Markdown", True), PlanOption("CSV")),
            )
        ]
        seen_during_summary: list[list[dict[str, Any]]] = []

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            journal = kwargs["journal"]
            assert journal is not None
            attempt = "refine" if kwargs.get("answers") else "draft"
            tagged = planner.tag_plan_entries(journal, attempt=attempt)
            assert tagged is not None
            tagged({"role": "assistant", "content": f"{attempt.upper()} PLAN"})
            tagged(
                {
                    "role": "assistant",
                    "content": f"{attempt.upper()} PLAN",
                    "meta": {"final": True},
                }
            )
            return RunResult(status=RunStatus.COMPLETED, text=f"{attempt.upper()} PLAN"), Plan(
                path=PLAN_PATH, text=f"{attempt.upper()} PLAN"
            )

        def summary_side_effect(*args: Any, **kwargs: Any) -> str:
            seen_during_summary.append(list(self.emitter.events))
            return "Generated planning summary."

        self.generate_summary.side_effect = summary_side_effect
        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=10,
        )
        statuses: list[str] = []
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(
                    runner_module, "_generate_plan_questions", return_value=questions
                ):
            thread = threading.Thread(target=lambda: statuses.append(runner.run("plan it")))
            thread.start()
            self.addCleanup(thread.join, 15)
            card = self._wait_for_event(events.KIND_PLAN_QUESTIONS)
            # While the questions are open, the planner's tool/answer chatter has
            # streamed, but no plan document is visible yet.
            open_docs = [
                payload
                for payload in self._events(events.KIND_TRANSCRIPT)
                if (payload.get("meta") or {}).get("kind") == "plan"
                and (payload.get("meta") or {}).get("final")
            ]
            self.assertEqual(open_docs, [])
            self.assertTrue(
                any(
                    (payload.get("meta") or {}).get("kind") == "plan"
                    and not (payload.get("meta") or {}).get("final")
                    for payload in self._events(events.KIND_TRANSCRIPT)
                )
            )
            runner.resolve_plan_answers(
                card["nonce"],
                [{"question": "Which format?", "answer": "CSV", "source": "option"}],
            )
            thread.join(10)

        self.assertEqual(statuses, ["completed"])
        # During the summary call the plan document is still held back.
        self.assertEqual(len(seen_during_summary), 1)
        during_docs = [
            payload
            for payload in seen_during_summary[0]
            if payload["type"] == events.KIND_TRANSCRIPT
            and (payload.get("meta") or {}).get("kind") == "plan"
            and (payload.get("meta") or {}).get("final")
        ]
        self.assertEqual(during_docs, [])
        self.assertTrue(
            any(
                payload["type"] == events.KIND_PHASE
                and payload["label"] == "plan"
                and payload["status"] == "started"
                and payload.get("text") == "summarizing the plan"
                for payload in seen_during_summary[0]
            )
        )
        # Only the refined plan document is released, then its summary, in order.
        final_docs = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan"
            and (payload.get("meta") or {}).get("final")
        ]
        self.assertEqual([entry["content"] for entry in final_docs], ["REFINE PLAN"])
        transcript = self._events(events.KIND_TRANSCRIPT)
        plan_index = transcript.index(final_docs[0])
        summary_index = next(
            index
            for index, payload in enumerate(transcript)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        )
        self.assertLess(plan_index, summary_index)

    def test_summary_generation_failure_degrades_without_failing_the_run(self):
        body = "## Steps\n1. first step\n"

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return RunResult(status=RunStatus.COMPLETED, text="planned"), Plan(
                path=PLAN_PATH, text=body
            )

        self.generate_summary.side_effect = RuntimeError("summary planner down")
        runner = self._runner(
            llm_agent_plan_mode="only", llm_agent_plan_interactive=False
        )
        with mock.patch.object(
            runner_module, "_plan_phase", side_effect=fake_plan_phase
        ), self.assertLogs("web.runner", level="WARNING") as logs:
            status = runner.run("plan the thing")

        self.assertEqual(status, "completed")
        self.assertIn("planning summary unavailable", "\n".join(logs.output))
        summaries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        ]
        self.assertEqual(summaries, [])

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
        # The failure line rides the runner logger (the worker's bridge turns it
        # into the live event and the run's log file), not a direct KIND_LOG emit.
        with self.assertLogs("web.runner", level="WARNING") as logcap:
            with mock.patch.object(runner_module, "build_agent") as build_agent:
                status = runner.run("do the thing")
        build_agent.assert_not_called()
        self.assertEqual(status, "failed")
        finished = self._events(events.KIND_RUN_FINISHED)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["status"], "failed")
        self.assertTrue(any("no plan file" in line for line in logcap.output))
        self.assertFalse(self._events(events.KIND_LOG))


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


class ResumePlanTests(_PhaseRunnerCase):
    def test_resume_with_auto_revises_the_same_plan_from_history_and_goal(self):
        seeded = self._seed_task()
        layout = resolve_task(
            _settings(self.agent_dir), "", resume=True, task_id=seeded.task_id
        )
        journal_dir = Path(layout.runtime) / "journal"
        journal_dir.mkdir(parents=True, exist_ok=True)
        (journal_dir / "journal-prior.jsonl").write_text(
            '{"type":"run_start","run_id":"prior","ts":"2026-01-01T00:00:00"}\n'
            '{"role":"user","content":"we agreed on a simpler approach"}\n'
            '{"role":"assistant","content":"noted"}\n'
            '{"type":"run_end","run_id":"prior","status":"completed"}\n',
            encoding="utf-8",
        )
        seen: dict[str, Any] = {}

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            seen.update(kwargs)
            seen["goal"] = goal
            return (
                RunResult(status=RunStatus.COMPLETED, text="revised"),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n- [ ] second step\n"),
            )

        runner = self._runner(
            llm_agent_plan_mode="auto",
            llm_agent_plan_interactive=False,
            llm_agent_task_reviewer_mode="off",
        )
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(
                    llm_client_module, "completion", mock.Mock(return_value=_final())
                ):
            status = runner.run(
                "fold in the new requirement", task_id=layout.task_id, resume=True
            )

        self.assertEqual(status, "completed")
        self.assertEqual(seen["target"], PLAN_PATH)
        self.assertEqual(seen["base"].path, PLAN_PATH)
        self.assertEqual(seen["goal"], "fold in the new requirement")
        self.assertIn("we agreed on a simpler approach", seen["history"])
        self.assertIn(("plan", "started"), self._phases())
        self.assertIn(("goal", "completed"), self._phases())

    def test_resume_with_only_revises_the_plan_and_stops(self):
        seeded = self._seed_task()
        layout = resolve_task(
            _settings(self.agent_dir), "", resume=True, task_id=seeded.task_id
        )

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return (
                RunResult(status=RunStatus.COMPLETED, text="revised"),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n- [ ] second step\n"),
            )

        runner = self._runner(
            llm_agent_plan_mode="only", llm_agent_plan_interactive=False
        )
        with mock.patch.object(
            runner_module, "_plan_phase", side_effect=fake_plan_phase
        ) as plan_phase, mock.patch.object(runner_module, "build_agent") as build_agent:
            status = runner.run("revise it", task_id=layout.task_id, resume=True)

        self.assertEqual(status, "completed")
        plan_phase.assert_called_once()
        build_agent.assert_not_called()
        self.assertIn(("plan", "started"), self._phases())
        self.assertIn(("plan", "completed"), self._phases())
        summaries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertTrue(summaries[0]["meta"]["revised"])
        summary_kwargs = self.generate_summary.call_args.kwargs
        self.assertTrue(summary_kwargs["revised"])
        self.assertEqual(
            summary_kwargs["previous_plan"],
            "## Steps\n- [ ] first step\n- [ ] second step\n",
        )


class InteractivePlanTests(_PhaseRunnerCase):
    def test_questions_are_asked_and_answers_refine_the_plan(self):
        questions = [
            PlanQuestion(
                question="Which output format?",
                options=(PlanOption("Markdown", True), PlanOption("CSV")),
            )
        ]
        calls: list[dict[str, Any]] = []

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            calls.append(dict(kwargs))
            return (
                RunResult(status=RunStatus.COMPLETED, text="plan"),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n"),
            )

        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=10,
        )
        statuses: list[str] = []
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(
                    runner_module,
                    "_generate_plan_questions",
                    return_value=questions,
                ):
            thread = threading.Thread(target=lambda: statuses.append(runner.run("plan it")))
            thread.start()
            self.addCleanup(thread.join, 15)
            card = self._wait_for_event(events.KIND_PLAN_QUESTIONS)
            self.assertEqual(card["questions"][0]["question"], "Which output format?")
            # The draft is not summarized while its questions are still open.
            self.generate_summary.assert_not_called()
            self.assertFalse(
                any(
                    (payload.get("meta") or {}).get("kind") == "plan_summary"
                    for payload in self._events(events.KIND_TRANSCRIPT)
                )
            )
            self.assertTrue(
                runner.resolve_plan_answers(
                    card["nonce"],
                    [{"question": "Which output format?", "answer": "CSV", "source": "option"}],
                )
            )
            thread.join(10)

        self.assertEqual(statuses, ["completed"])
        self.assertEqual(len(calls), 2)  # draft, then refinement with the answers
        refinement = calls[1]
        self.assertEqual(refinement["target"], PLAN_PATH)
        self.assertIsNotNone(refinement["base"])
        self.assertEqual(refinement["answers"][0].answer, "CSV")
        # Both planner runs get the journal sink so planner messages are visible.
        self.assertIsNotNone(calls[0]["journal"])
        self.assertIsNotNone(refinement["journal"])
        # The phase carries the waiting hint while the card is open, then refining.
        phases = self._events(events.KIND_PHASE)
        self.assertTrue(
            any(
                phase["label"] == "plan"
                and phase["status"] == "started"
                and phase.get("text") == "waiting for your answers"
                for phase in phases
            )
        )
        self.assertTrue(
            any(
                phase["label"] == "plan"
                and phase["status"] == "started"
                and phase.get("text") == "refining the plan with your answers"
                for phase in phases
            )
        )
        summaries = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan_summary"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertTrue(summaries[0]["meta"]["revised"])
        self.generate_summary.assert_called_once()
        kwargs = self.generate_summary.call_args.kwargs
        self.assertTrue(kwargs["revised"])
        self.assertEqual(kwargs["previous_plan"], "## Steps\n- [ ] first step\n")
        self.assertEqual(len(self._events(events.KIND_PLAN_QUESTIONS)), 2)


class StopDuringPlanningTests(_PhaseRunnerCase):
    def test_stop_while_waiting_for_plan_answers_ends_the_run_without_a_summary(self):
        questions = [
            PlanQuestion(
                question="Which format?",
                options=(PlanOption("Markdown", True), PlanOption("CSV")),
            )
        ]

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            return (
                RunResult(status=RunStatus.COMPLETED, text="plan"),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n"),
            )

        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=60,
        )
        statuses: list[str] = []
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(
                    runner_module, "_generate_plan_questions", return_value=questions
                ):
            thread = threading.Thread(target=lambda: statuses.append(runner.run("plan it")))
            thread.start()
            self.addCleanup(thread.join, 15)
            self._wait_for_event(events.KIND_PLAN_QUESTIONS)
            runner.stop()
            thread.join(10)

        self.assertEqual(statuses, ["stopped"])
        self.generate_summary.assert_not_called()
        phases = self._phases()
        self.assertIn(("plan", "stopped"), phases)
        self.assertNotIn(("goal", "started"), phases)
        self.assertEqual(len(self._events(events.KIND_RUN_STOPPED)), 1)
        self.assertEqual(self._events(events.KIND_RUN_FINISHED)[0]["status"], "stopped")

    def test_stop_while_waiting_releases_the_draft_plan_without_a_summary(self):
        questions = [
            PlanQuestion(
                question="Which format?",
                options=(PlanOption("Markdown", True), PlanOption("CSV")),
            )
        ]

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            journal = kwargs["journal"]
            assert journal is not None
            tagged = planner.tag_plan_entries(journal, attempt="draft")
            assert tagged is not None
            tagged({"role": "assistant", "content": "DRAFT PLAN", "meta": {"final": True}})
            return RunResult(status=RunStatus.COMPLETED, text="DRAFT PLAN"), Plan(
                path=PLAN_PATH, text="DRAFT PLAN"
            )

        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=60,
        )
        statuses: list[str] = []
        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(
                    runner_module, "_generate_plan_questions", return_value=questions
                ):
            thread = threading.Thread(target=lambda: statuses.append(runner.run("plan it")))
            thread.start()
            self.addCleanup(thread.join, 15)
            self._wait_for_event(events.KIND_PLAN_QUESTIONS)
            runner.stop()
            thread.join(10)

        self.assertEqual(statuses, ["stopped"])
        self.generate_summary.assert_not_called()
        final_docs = [
            payload
            for payload in self._events(events.KIND_TRANSCRIPT)
            if (payload.get("meta") or {}).get("kind") == "plan"
            and (payload.get("meta") or {}).get("final")
        ]
        self.assertEqual([entry["content"] for entry in final_docs], ["DRAFT PLAN"])

    def test_stop_during_the_plan_phase_skips_questions_summary_and_goal(self):
        runner = self._runner(
            llm_agent_plan_mode="only",
            llm_agent_plan_interactive=True,
            llm_agent_plan_answer_timeout=60,
        )

        def fake_plan_phase(settings: Any, goal: str, **kwargs: Any) -> tuple[Any, Plan]:
            runner.stop()
            return (
                RunResult(status=RunStatus.COMPLETED, text="plan"),
                Plan(path=PLAN_PATH, text="## Steps\n- [ ] first step\n"),
            )

        with mock.patch.object(runner_module, "_plan_phase", side_effect=fake_plan_phase), \
                mock.patch.object(runner_module, "_generate_plan_questions") as questions:
            status = runner.run("plan it")

        self.assertEqual(status, "stopped")
        questions.assert_not_called()
        self.generate_summary.assert_not_called()
        self.assertEqual(self._events(events.KIND_PLAN_QUESTIONS), [])
        self.assertEqual(len(self._events(events.KIND_RUN_STOPPED)), 1)
        self.assertEqual(self._events(events.KIND_RUN_FINISHED)[0]["status"], "stopped")


class PlanlessReviewTests(_PhaseRunnerCase):
    def test_reviewer_runs_without_a_plan_in_a_normal_run(self):
        seen: list[Any] = []

        def fake_task_review(session: Any, settings: Any, plan: Any, **kwargs: Any) -> list:
            seen.append(plan)
            return [
                (
                    "Task review",
                    RunResult(status=RunStatus.COMPLETED, text="goal met", elapsed_ms=1.0),
                )
            ]

        runner = self._runner(llm_agent_task_reviewer_mode="review")
        with mock.patch.object(runner_module, "build_agent", return_value=_agent()), \
                mock.patch.object(
                    llm_client_module, "completion", mock.Mock(return_value=_final())
                ), \
                mock.patch.object(runner_module, "_task_review", side_effect=fake_task_review):
            status = runner.run("do the thing")

        self.assertEqual(status, "completed")
        self.assertEqual(seen, [None])
        self.assertIn(("task-review", "started"), self._phases())

    def test_review_only_without_a_plan_reviews_against_the_goal(self):
        layout = resolve_task(_settings(self.agent_dir), "unplanned task")
        seen: list[tuple[Any, Any, Any]] = []

        def fake_task_review(session: Any, settings: Any, plan: Any, **kwargs: Any) -> list:
            seen.append((session, plan, kwargs.get("goal")))
            return [
                (
                    "Task review",
                    RunResult(status=RunStatus.COMPLETED, text="goal met", elapsed_ms=1.0),
                )
            ]

        runner = self._runner(llm_agent_task_reviewer_mode="review")
        with mock.patch.object(runner_module, "_task_review", side_effect=fake_task_review):
            status = runner.run("", task_id=layout.task_id, review_only=True)

        self.assertEqual(status, "completed")
        self.assertEqual(seen[0][0], None)
        self.assertEqual(seen[0][1], None)
        self.assertEqual(seen[0][2], "unplanned task")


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
"""Checkpoint save/load, compaction-aware rebuild and the run handle. No network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agents import checkpoint
from client.context import PromptUsage
from client.tool_loop import LoopState


class _Session:
    def __init__(self, history, *, pending=None, usage=None):
        self.history = history
        self.pending_loop = pending
        self.prompt_usage = usage


class CheckpointPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runtime = Path(self._tmp.name)

    def test_round_trip_preserves_every_field(self):
        original = checkpoint.Checkpoint(
            run_id="run-1",
            task_id="task-1",
            status="paused",
            summary="worked on it",
            history=[{"role": "user", "content": "hi"}],
            prompt_usage={"real": 100, "anchor": 1},
            iterations=3,
            tool_calls_made=2,
            cumulative_usage={"total_tokens": 50},
            plan_file="plan.md",
            plan_state="plan.state.md",
        )
        checkpoint.save_checkpoint(self.runtime, original)
        loaded = checkpoint.load_checkpoint(self.runtime, "run-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.to_dict(), original.to_dict())

    def test_a_missing_checkpoint_loads_as_none(self):
        self.assertIsNone(checkpoint.load_checkpoint(self.runtime, "absent"))

    def test_load_ignores_a_corrupt_file(self):
        path = checkpoint.checkpoint_path(self.runtime, "run-1")
        path.parent.mkdir(parents=True)
        path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(checkpoint.load_checkpoint(self.runtime, "run-1"))


class ResumeRebuildTests(unittest.TestCase):
    def _checkpoint(self, messages: int) -> checkpoint.Checkpoint:
        history = [{"role": "user", "content": f"m{index}"} for index in range(messages)]
        return checkpoint.Checkpoint(
            run_id="run-1",
            summary="the summary",
            history=history,
            prompt_usage={"real": 500, "anchor": messages},
        )

    def test_under_budget_replays_whole_and_seeds_the_anchor(self):
        rebuilt = checkpoint.rebuild_resume(self._checkpoint(2), limit=100_000)
        self.assertFalse(rebuilt.compacted)
        self.assertEqual(len(rebuilt.messages), 2)
        self.assertIsNotNone(rebuilt.prompt_usage)
        self.assertEqual(rebuilt.prompt_usage.anchor, 2)

    def test_over_budget_compacts_and_carries_the_summary(self):
        rebuilt = checkpoint.rebuild_resume(self._checkpoint(40), limit=200, keep_last=2)
        self.assertTrue(rebuilt.compacted)
        self.assertIsNone(rebuilt.prompt_usage)
        joined = "\n".join(str(m.get("content")) for m in rebuilt.messages)
        self.assertIn("the summary", joined)

    def test_without_a_limit_it_always_replays(self):
        rebuilt = checkpoint.rebuild_resume(self._checkpoint(40), limit=0)
        self.assertFalse(rebuilt.compacted)
        self.assertEqual(len(rebuilt.messages), 40)

    def test_an_empty_conversation_replays_empty(self):
        rebuilt = checkpoint.rebuild_resume(checkpoint.Checkpoint(run_id="r"), limit=100)
        self.assertEqual(rebuilt.messages, [])
        self.assertIsNone(rebuilt.prompt_usage)


class RunCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runtime = Path(self._tmp.name)

    def test_save_snapshots_history_accounting_and_anchor(self):
        handle = checkpoint.RunCheckpoint(self.runtime, run_id="run-1", task_id="task-1")
        pending = LoopState(iterations=4, tool_calls_made=3, cumulative_usage={"total_tokens": 99})
        usage = PromptUsage()
        usage.update({"prompt_tokens": 120}, 5)
        session = _Session([{"role": "user", "content": "hi"}], pending=pending, usage=usage)
        handle.observer()("the summary")
        saved = handle.save(session, "paused")
        self.assertEqual(saved.status, "paused")
        self.assertEqual(saved.summary, "the summary")
        self.assertEqual(saved.iterations, 4)
        self.assertEqual(saved.prompt_usage, {"real": 120, "anchor": 5})
        loaded = checkpoint.load_checkpoint(self.runtime, "run-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.history, [{"role": "user", "content": "hi"}])

    def test_a_completed_run_persists_the_session_totals(self):
        from agents.session import SessionTotals

        class _Completed:
            history = [{"role": "user", "content": "hi"}]
            pending_loop = None
            prompt_usage = None
            totals = SessionTotals(
                iterations=7,
                tool_calls_made=5,
                usage={"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80},
            )

        handle = checkpoint.RunCheckpoint(self.runtime, run_id="run-2", task_id="task-2")
        saved = handle.save(_Completed(), "completed")
        self.assertEqual(saved.iterations, 7)
        self.assertEqual(saved.tool_calls_made, 5)
        self.assertEqual(saved.cumulative_usage["total_tokens"], 80)
        loaded = checkpoint.load_checkpoint(self.runtime, "run-2")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.tool_calls_made, 5)
        self.assertEqual(loaded.cumulative_usage["total_tokens"], 80)


class TaskContextPointerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runtime = Path(self._tmp.name)

    def test_round_trip_carries_run_status_and_summary(self):
        checkpoint.write_task_context(
            self.runtime, run_id="run-9", status="completed", summary="all done"
        )
        pointer = checkpoint.read_task_context(self.runtime)
        self.assertIsNotNone(pointer)
        self.assertEqual(pointer["run_id"], "run-9")
        self.assertEqual(pointer["status"], "completed")
        self.assertEqual(pointer["summary"], "all done")

    def test_a_missing_pointer_reads_as_none(self):
        self.assertIsNone(checkpoint.read_task_context(self.runtime))

    def test_a_corrupt_pointer_reads_as_none(self):
        checkpoint.task_context_path(self.runtime).write_text("{not json", encoding="utf-8")
        self.assertIsNone(checkpoint.read_task_context(self.runtime))

    def test_a_pointer_naming_a_missing_checkpoint_leaves_the_resume_to_the_caller(self):
        checkpoint.write_task_context(self.runtime, run_id="run-x", status="stopped")
        self.assertIsNone(checkpoint.load_checkpoint(self.runtime, "run-x"))


if __name__ == "__main__":
    unittest.main()

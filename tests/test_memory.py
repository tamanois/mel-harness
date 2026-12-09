"""Working-memory store and tool tests (no network)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.memory import MAX_CONTENT_CHARS, MemoryStore  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402
from tools.memory import memory  # noqa: E402


class MemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(self._tmp.name)
        self.store = MemoryStore(self.sandbox, "memory")

    def test_record_assigns_ids_per_kind(self) -> None:
        first = self.store.record("finding", "prices are split-adjusted")
        second = self.store.record("finding", "two providers disagree")
        decision = self.store.record("decision", "use adjusted closes")

        self.assertEqual(first["id"], "F001")
        self.assertEqual(second["id"], "F002")
        self.assertEqual(decision["id"], "D001")

    def test_records_are_appended_as_json_lines(self) -> None:
        self.store.record("finding", "one", evidence=["evidence/a.md"])

        records = Path(self._tmp.name, "memory", "records.jsonl")
        lines = records.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertEqual(entry["kind"], "finding")
        self.assertEqual(entry["evidence"], ["evidence/a.md"])

    def test_read_materializes_a_view_with_sections(self) -> None:
        self.store.record("finding", "alpha")
        self.store.record("decision", "beta")
        self.store.record("open_question", "gamma")

        view = self.store.read()

        self.assertIn("## Findings", view)
        self.assertIn("**F001** alpha", view)
        self.assertIn("## Decisions", view)
        self.assertIn("**D001** beta", view)
        self.assertIn("## Open questions", view)
        self.assertIn("**Q001** gamma", view)

    def test_supersede_keeps_history_but_hides_the_old_record(self) -> None:
        original = self.store.record("finding", "wrong")

        replacement = self.store.supersede(original["id"], "right")

        self.assertEqual(replacement["supersedes"], "F001")
        view = self.store.read()
        self.assertNotIn("**F001** wrong", view)
        self.assertIn("**F002** right", view)
        self.assertIn("supersedes F001", view)
        # The original line is still on disk.
        records = Path(self._tmp.name, "memory", "records.jsonl").read_text(encoding="utf-8")
        self.assertIn('"content": "wrong"', records)

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.record("gossip", "x")

    def test_empty_content_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.record("finding", "   ")

    def test_superseding_a_missing_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.supersede("F999", "x")

    def test_overlong_content_is_truncated_not_rejected(self) -> None:
        with self.assertLogs("agents.memory", level="WARNING") as logs:
            entry = self.store.record("finding", "a" * (MAX_CONTENT_CHARS + 100))

        self.assertEqual(len(entry["content"]), MAX_CONTENT_CHARS)
        self.assertIn(" … ", entry["content"])
        self.assertIn("truncated", "\n".join(logs.output))

    def test_overlong_supersede_is_truncated_too(self) -> None:
        original = self.store.record("finding", "short")

        entry = self.store.supersede(original["id"], "b" * (MAX_CONTENT_CHARS + 50))

        self.assertEqual(len(entry["content"]), MAX_CONTENT_CHARS)


class MemoryToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = MemoryStore(PathSandbox(self._tmp.name), "memory")

    def test_record_action(self) -> None:
        result = memory(self.store, "record", kind="finding", content="hello")

        self.assertEqual(result["id"], "F001")

    def test_read_action_returns_the_view(self) -> None:
        memory(self.store, "record", content="hello")

        result = memory(self.store, "read")

        self.assertEqual(result["path"], "memory/working_memory.md")
        self.assertIn("hello", result["view"])

    def test_supersede_action_requires_a_target(self) -> None:
        with self.assertRaises(ValueError):
            memory(self.store, "supersede", content="x")

    def test_unknown_action_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            memory(self.store, "forget")


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = MemoryStore(PathSandbox(self._tmp.name), "memory")

    def test_checkpoint_is_written_to_its_own_file(self) -> None:
        path = self.store.record_checkpoint("progress: 3/10", run_id="abc")

        self.assertTrue(path.startswith("memory/checkpoint-abc-"))
        self.assertEqual(Path(self._tmp.name, path).read_text(encoding="utf-8"), "progress: 3/10")

    def test_empty_checkpoint_writes_nothing(self) -> None:
        self.assertEqual(self.store.record_checkpoint("  "), "")

    def test_default_and_repeated_run_checkpoints_are_unique(self) -> None:
        for run_id in ("", "abc"):
            first = self.store.record_checkpoint("first", run_id=run_id)
            second = self.store.record_checkpoint("second", run_id=run_id)
            self.assertNotEqual(first, second)
            self.assertNotIn(":", first)
            self.assertEqual(Path(self._tmp.name, first).read_bytes(), b"first")
            self.assertEqual(Path(self._tmp.name, second).read_bytes(), b"second")

    def test_unsafe_run_ids_are_rejected(self) -> None:
        for run_id in ("../escape", r"..\escape", "C:relative", "NUL", "name.", "name ", "/root"):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                self.store.record_checkpoint("checkpoint", run_id=run_id)

    def test_failed_checkpoint_replace_cleans_temp_and_records_nothing(self) -> None:
        with mock.patch("tools.files.operations.os.replace", side_effect=OSError("sharing violation")):
            with self.assertRaises(OSError):
                self.store.record_checkpoint("checkpoint")
        self.assertEqual(list(Path(self._tmp.name, "memory").iterdir()), [])

    def test_unsafe_id_is_validated_even_for_empty_checkpoint(self) -> None:
        with self.assertRaises(ValueError):
            self.store.record_checkpoint("", run_id="../escape")


if __name__ == "__main__":
    unittest.main()

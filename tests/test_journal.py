"""Append-only execution journal tests (no network)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.journal import Journal, journal_runs, read_journal  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402


class JournalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(self._tmp.name)

    def test_each_append_is_one_json_line(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="2026-01-02-030405")

        journal.append({"role": "assistant", "content": "hi", "tool_calls": []})
        journal.append({"role": "tool", "tool_call_id": "1", "content": "ok"})

        lines = (Path(self._tmp.name) / journal.path).read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        messages = [entry for entry in entries if entry.get("type") not in {"run_start", "run_end"}]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(messages[0]["content"], "hi")
        self.assertIn("ts", messages[0])
        self.assertEqual(messages[1]["tool_call_id"], "1")

    def test_run_markers_frame_the_file_and_are_not_messages(self) -> None:
        journal = Journal(
            self.sandbox,
            "journal",
            stamp="2026-01-02-030405",
            run_id="abc123",
            task_id="t1",
        )
        journal.append({"role": "user", "content": "go"})
        journal.finish("completed")

        lines = (Path(self._tmp.name) / journal.path).read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines]
        self.assertEqual(entries[0]["type"], "run_start")
        self.assertEqual(entries[0]["run_id"], "abc123")
        self.assertEqual(entries[0]["task_id"], "t1")
        self.assertEqual(entries[-1]["type"], "run_end")
        self.assertEqual(entries[-1]["status"], "completed")
        self.assertEqual([message["role"] for message in read_journal(self.sandbox, "journal")], ["user"])

    def test_journal_runs_pairs_start_and_end(self) -> None:
        first = Journal(self.sandbox, "journal", stamp="2026-01-02-030405", run_id="r1")
        first.append({"role": "user", "content": "old"})
        first.finish("completed")
        second = Journal(self.sandbox, "journal", stamp="2026-01-02-030506", run_id="r2")
        second.append({"role": "user", "content": "new"})
        second.finish("failed")

        runs = journal_runs(self.sandbox, "journal")

        self.assertEqual([run["run_id"] for run in runs], ["r1", "r2"])
        self.assertEqual([run["status"] for run in runs], ["completed", "failed"])
        self.assertTrue(runs[0]["started_at"])
        self.assertTrue(runs[0]["ended_at"])

    def test_journal_runs_is_empty_without_a_directory(self) -> None:
        self.assertEqual(journal_runs(self.sandbox, "missing"), [])
        self.assertEqual(journal_runs(self.sandbox, ""), [])

    def test_path_is_workspace_relative(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="2026-01-02-030405")

        self.assertTrue(journal.path.startswith("journal/journal-2026-01-02-030405"))

    def test_write_failure_does_not_raise(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="x")

        with mock.patch.object(Path, "open", side_effect=OSError("disk full")):
            journal.append({"role": "user", "content": "still fine"})

    def test_read_journal_returns_the_messages(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="2026-01-02-030405")
        journal.append({"role": "user", "content": "go"})
        journal.append({"role": "assistant", "content": "done"})

        messages = read_journal(self.sandbox, "journal")

        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "go")

    def test_read_journal_aggregates_files_in_chronological_order(self) -> None:
        old = Journal(self.sandbox, "journal", stamp="2026-01-02-030405")
        old.append({"role": "user", "content": "old"})
        new = Journal(self.sandbox, "journal", stamp="2026-01-02-030506")
        new.append({"role": "user", "content": "new"})

        messages = read_journal(self.sandbox, "journal")

        self.assertEqual([message["content"] for message in messages], ["old", "new"])

    def test_read_journal_keeps_the_most_recent_messages_under_a_limit(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="2026-01-02-030405")
        for index in range(5):
            journal.append({"role": "user", "content": f"m{index}"})

        messages = read_journal(self.sandbox, "journal", limit=2)

        self.assertEqual([message["content"] for message in messages], ["m3", "m4"])

    def test_read_journal_is_empty_without_a_directory(self) -> None:
        self.assertEqual(read_journal(self.sandbox, "missing"), [])
        self.assertEqual(read_journal(self.sandbox, ""), [])

    def test_torn_utf8_and_json_tail_keeps_valid_messages_and_markers(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="x", run_id="r1")
        journal.append({"role": "user", "content": "valid"})
        journal.finish("completed")
        target = Path(self._tmp.name) / journal.path
        with target.open("ab") as handle:
            handle.write(b'{"role":"assistant","content":"\xe2\x82\n{"role":')
        messages = read_journal(self.sandbox, "journal")
        self.assertEqual([message["content"] for message in messages], ["valid"])
        self.assertEqual(journal_runs(self.sandbox, "journal")[0]["status"], "completed")

    def test_unsafe_stamp_is_rejected(self) -> None:
        for stamp in ("../escape", r"..\escape", "NUL", "stamp:stream"):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                Journal(self.sandbox, "journal", stamp=stamp)

    def test_invalid_utf8_is_not_replaced_into_a_message(self) -> None:
        journal = Journal(self.sandbox, "journal", stamp="x", run_id="r1")
        journal.append({"role": "user", "content": "caf\u00e9 \U0001f600"})
        with (Path(self._tmp.name) / journal.path).open("ab") as handle:
            handle.write(b'{"role":"assistant","content":"\xff"}\n')
            handle.write(b'[]\nnull\n{"role":')
        messages = read_journal(self.sandbox, "journal")
        self.assertEqual([message["content"] for message in messages], ["caf\u00e9 \U0001f600"])
        self.assertEqual(journal_runs(self.sandbox, "journal")[0]["run_id"], "r1")


if __name__ == "__main__":
    unittest.main()

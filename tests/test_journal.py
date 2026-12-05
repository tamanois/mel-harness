"""Append-only execution journal tests (no network)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.journal import Journal, read_journal  # noqa: E402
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
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        self.assertEqual(first["role"], "assistant")
        self.assertEqual(first["content"], "hi")
        self.assertIn("ts", first)
        second = json.loads(lines[1])
        self.assertEqual(second["tool_call_id"], "1")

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


if __name__ == "__main__":
    unittest.main()

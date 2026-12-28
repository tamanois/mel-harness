"""Merged task transcript: keyset pagination, display-group boundaries, legacy rule."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from web.transcript import read_transcript


def _write_journal(
    runtime: Path, run_id: str, messages: list[dict[str, Any]], *, started_at: str = ""
) -> None:
    journal = runtime / "journal"
    journal.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "type": "run_start",
                "run_id": run_id,
                "ts": started_at or "2026-12-28T10:00:00",
            }
        )
    ]
    lines.extend(json.dumps(message) for message in messages)
    lines.append(json.dumps({"type": "run_end", "run_id": run_id, "status": "completed"}))
    (journal / f"journal-{run_id}.jsonl").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_context(runtime: Path, run_id: str) -> None:
    (runtime / "context.json").write_text(
        json.dumps({"run_id": run_id, "status": "completed"}), encoding="utf-8"
    )


class ReadTranscriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.runtime = Path(self._tmp.name) / "runtime"

    def test_default_reads_the_whole_transcript_oldest_first(self):
        _write_journal(
            self.runtime,
            "run-1",
            [{"role": "user", "content": f"m{i}"} for i in range(5)],
        )
        page = read_transcript(self.runtime)
        self.assertEqual(
            [message["content"] for message in page["messages"]],
            ["m0", "m1", "m2", "m3", "m4"],
        )
        self.assertFalse(page["has_more"])
        self.assertFalse(page["truncated"])
        self.assertEqual(page["next_before"], "")
        self.assertEqual(page["runs"][0]["messages"], 5)
        self.assertFalse(page["legacy"])
        # The run id rides every message.
        self.assertEqual(page["messages"][0]["run_id"], "run-1")

    def test_pages_backwards_with_a_stable_cursor(self):
        messages = [
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"m{index}"}
            for index in range(8)
        ]
        _write_journal(self.runtime, "run-1", messages)

        first = read_transcript(self.runtime, limit=3)
        self.assertEqual([m["content"] for m in first["messages"]], ["m5", "m6", "m7"])
        self.assertTrue(first["has_more"])
        self.assertTrue(first["truncated"])
        self.assertEqual(first["next_before"], "run-1:5")

        second = read_transcript(self.runtime, limit=3, before=first["next_before"])
        self.assertEqual([m["content"] for m in second["messages"]], ["m2", "m3", "m4"])
        self.assertTrue(second["has_more"])
        self.assertEqual(second["next_before"], "run-1:2")

        third = read_transcript(self.runtime, limit=3, before=second["next_before"])
        self.assertEqual([m["content"] for m in third["messages"]], ["m0", "m1"])
        self.assertFalse(third["has_more"])
        self.assertEqual(third["next_before"], "")

    def test_a_cursor_stays_valid_while_a_live_run_appends(self):
        _write_journal(
            self.runtime,
            "run-1",
            [{"role": "user", "content": f"m{i}"} for i in range(6)],
        )
        first = read_transcript(self.runtime, limit=2)
        self.assertEqual([m["content"] for m in first["messages"]], ["m4", "m5"])
        # The live run appends another message before the person scrolls further up.
        journal = self.runtime / "journal" / "journal-run-1.jsonl"
        text = journal.read_text(encoding="utf-8")
        appended = text.replace(
            json.dumps({"type": "run_end", "run_id": "run-1", "status": "completed"}),
            json.dumps({"role": "assistant", "content": "m6"})
            + "\n"
            + json.dumps({"type": "run_end", "run_id": "run-1", "status": "completed"}),
        )
        journal.write_text(appended, encoding="utf-8")
        older = read_transcript(self.runtime, limit=2, before=first["next_before"])
        self.assertEqual([m["content"] for m in older["messages"]], ["m2", "m3"])

    def test_a_page_never_starts_with_an_orphan_tool_result(self):
        messages = [
            {"role": "user", "content": "m0"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "list_files", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "m2"},
            {"role": "assistant", "content": "m3"},
            {"role": "user", "content": "m4"},
            {"role": "assistant", "content": "m5"},
        ]
        _write_journal(self.runtime, "run-1", messages)
        page = read_transcript(self.runtime, limit=4)
        self.assertEqual(
            [m["content"] for m in page["messages"]], ["", "m2", "m3", "m4", "m5"]
        )
        self.assertEqual(page["messages"][0]["role"], "assistant")
        self.assertTrue(page["has_more"])
        self.assertEqual(page["next_before"], "run-1:1")

    def test_a_page_pulls_in_the_plan_document_a_summary_merges_onto(self):
        messages = [
            {"role": "user", "content": "m0"},
            {
                "role": "assistant",
                "content": "PLAN DOC",
                "meta": {"kind": "plan", "final": True},
            },
            {
                "role": "assistant",
                "content": "PLAN SUMMARY",
                "meta": {"kind": "plan_summary"},
            },
            {"role": "user", "content": "m3"},
            {"role": "assistant", "content": "m4"},
        ]
        _write_journal(self.runtime, "run-1", messages)
        page = read_transcript(self.runtime, limit=3)
        self.assertEqual(
            [m["content"] for m in page["messages"]],
            ["PLAN DOC", "PLAN SUMMARY", "m3", "m4"],
        )
        self.assertEqual(page["next_before"], "run-1:1")

    def test_pages_span_runs_and_keep_the_cursor_per_run(self):
        _write_journal(
            self.runtime,
            "run-a",
            [
                {"role": "user", "content": "a0"},
                {"role": "assistant", "content": "a1"},
            ],
            started_at="2026-12-28T10:00:00",
        )
        _write_journal(
            self.runtime,
            "run-b",
            [
                {"role": "user", "content": "b0"},
                {"role": "assistant", "content": "b1"},
            ],
            started_at="2026-12-28T11:00:00",
        )
        _write_context(self.runtime, "run-b")

        first = read_transcript(self.runtime, limit=3)
        self.assertEqual([m["content"] for m in first["messages"]], ["a1", "b0", "b1"])
        self.assertEqual(first["next_before"], "run-a:1")
        second = read_transcript(self.runtime, limit=3, before=first["next_before"])
        self.assertEqual([m["content"] for m in second["messages"]], ["a0"])
        self.assertFalse(second["has_more"])
        self.assertEqual([run["run_id"] for run in first["runs"]], ["run-a", "run-b"])

    def test_legacy_tasks_keep_only_their_newest_run(self):
        _write_journal(
            self.runtime,
            "run-1",
            [{"role": "user", "content": "old"}],
            started_at="2026-12-28T10:00:00",
        )
        _write_journal(
            self.runtime,
            "run-2",
            [{"role": "user", "content": "new"}],
            started_at="2026-12-28T11:00:00",
        )
        page = read_transcript(self.runtime)
        self.assertTrue(page["legacy"])
        self.assertEqual([m["content"] for m in page["messages"]], ["new"])

        _write_context(self.runtime, "run-2")
        merged = read_transcript(self.runtime)
        self.assertFalse(merged["legacy"])
        self.assertEqual([m["content"] for m in merged["messages"]], ["old", "new"])

    def test_malformed_cursors_raise_and_unknown_cursors_end_the_history(self):
        _write_journal(self.runtime, "run-1", [{"role": "user", "content": "m0"}])
        with self.assertRaises(ValueError):
            read_transcript(self.runtime, before="not-a-cursor")
        with self.assertRaises(ValueError):
            read_transcript(self.runtime, before="run-1:abc")
        empty = read_transcript(self.runtime, before="gone:3")
        self.assertEqual(empty["messages"], [])
        self.assertFalse(empty["has_more"])
        self.assertEqual(empty["next_before"], "")

    def test_limit_is_clamped(self):
        _write_journal(
            self.runtime,
            "run-1",
            [{"role": "user", "content": f"m{i}"} for i in range(4)],
        )
        self.assertEqual(len(read_transcript(self.runtime, limit=0)["messages"]), 1)
        self.assertEqual(len(read_transcript(self.runtime, limit=1_000_000)["messages"]), 4)


if __name__ == "__main__":
    unittest.main()

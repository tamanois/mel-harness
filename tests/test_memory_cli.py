"""Manual global-memory browser CLI tests (offline, fake embedder)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agents.global_memory import GlobalMemory
from scripts import memory_cli
from tests.test_global_memory import FakeEmbeddingFunction


class MemoryCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = GlobalMemory(
            Path(self._tmp.name) / "global-memory",
            embedding_function=FakeEmbeddingFunction(),
            dedupe_threshold=0.999,
        )

    def _run(self, *argv: str) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = memory_cli.main(list(argv), store=self.store)
        return code, out.getvalue(), err.getvalue()

    def test_add_get_list_update_delete_roundtrip(self) -> None:
        code, out, _ = self._run("add", "user prefers rust", "--kind", "preference", "--json")
        self.assertEqual(code, 0)
        saved = json.loads(out)
        self.assertFalse(saved["updated"])
        record_id = saved["id"]

        code, out, _ = self._run("get", record_id, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["content"], "user prefers rust")

        code, out, _ = self._run("list", "--kind", "preference", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["total"], 1)
        self.assertEqual(payload["records"][0]["id"], record_id)

        code, out, _ = self._run("update", record_id, "user prefers go", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["updated"])
        self.assertEqual(self.store.get_record(record_id)["content"], "user prefers go")

        code, out, _ = self._run("delete", record_id, "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["forgotten"])
        self.assertIsNone(self.store.get_record(record_id))

    def test_get_missing_record_returns_error(self) -> None:
        code, _, err = self._run("get", "nope")

        self.assertEqual(code, 1)
        self.assertIn("no global memory record", err)

    def test_list_on_empty_store(self) -> None:
        code, out, _ = self._run("list")

        self.assertEqual(code, 0)
        self.assertIn("no global memory records", out)

    def test_recall_returns_matching_record(self) -> None:
        self._run("add", "the user works on linux", "--kind", "environment")

        code, out, _ = self._run("recall", "linux", "--json")

        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["count"], 1)
        self.assertIn("linux", payload["results"][0]["content"])

    def test_add_reads_content_from_stdin(self) -> None:
        with mock.patch("sys.stdin", io.StringIO("piped durable fact")):
            code, out, _ = self._run("add", "-", "--json")

        self.assertEqual(code, 0)
        record_id = json.loads(out)["id"]
        self.assertEqual(self.store.get_record(record_id)["content"], "piped durable fact")

    def test_human_list_output_shows_preview_and_total(self) -> None:
        self._run("add", "alpha fact")

        code, out, _ = self._run("list")

        self.assertEqual(code, 0)
        self.assertIn("alpha fact", out)
        self.assertIn("1 record(s)", out)

    def test_update_uses_stdin_content(self) -> None:
        self._run("add", "old fact")
        records = self.store.list_records()
        record_id = records[0]["id"]

        with mock.patch("sys.stdin", io.StringIO("new fact")):
            code, _, _ = self._run("update", record_id, "-")

        self.assertEqual(code, 0)
        self.assertEqual(self.store.get_record(record_id)["content"], "new fact")

    def test_list_limit_reports_shown_of_total(self) -> None:
        self._run("add", "alpha fact")
        self._store_add_distinct("beta fact")

        code, out, _ = self._run("list", "--limit", "1")

        self.assertEqual(code, 0)
        self.assertIn("showing 1 of 2", out)

    def _store_add_distinct(self, content: str) -> None:
        # Fake embeddings can collide on tiny strings; use a distinct store save anyway.
        self.store.save(content, kind="note")

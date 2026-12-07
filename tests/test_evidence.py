"""Evidence sink tests: persisted payloads stay inside the sandbox (no network)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.evidence import EvidenceSink  # noqa: E402
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox  # noqa: E402


class EvidenceSinkTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(self._tmp.name)
        self.sink = EvidenceSink(self.sandbox, "evidence")

    def test_persist_writes_content_and_returns_a_relative_path(self) -> None:
        relative = self.sink.persist("fetch", "# page\n\nbody")

        self.assertTrue(relative.startswith("evidence/fetch-"))
        self.assertTrue(relative.endswith(".md"))
        self.assertEqual((Path(self._tmp.name) / relative).read_text(encoding="utf-8"), "# page\n\nbody")

    def test_identical_payloads_collapse_to_one_file(self) -> None:
        first = self.sink.persist("fetch", "same")
        second = self.sink.persist("fetch", "same")

        self.assertEqual(first, second)

    def test_different_payloads_use_different_files(self) -> None:
        self.assertNotEqual(self.sink.persist("fetch", "a"), self.sink.persist("fetch", "b"))

    def test_empty_directory_writes_at_the_root(self) -> None:
        sink = EvidenceSink(self.sandbox, "")

        relative = sink.persist("fetch", "x")

        self.assertTrue(relative.startswith("fetch-"))
        self.assertNotIn("/", relative)

    def test_logical_prefix_is_prepended_to_the_returned_path(self) -> None:
        sink = EvidenceSink(self.sandbox, "evidence", logical_prefix=".task/")

        relative = sink.persist("fetch", "x")

        self.assertTrue(relative.startswith(".task/evidence/fetch-"))
        stored = Path(self._tmp.name) / relative.split("/", 1)[1]
        self.assertTrue(stored.is_file())

    def test_oversized_payload_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.sink.persist("fetch", "x" * (MAX_WRITE_BYTES + 1))

    def test_persist_bytes_writes_binary_and_returns_a_relative_path(self) -> None:
        relative = self.sink.persist_bytes("screenshot", b"\x89PNG\r\n", "png")

        self.assertTrue(relative.startswith("evidence/screenshot-"))
        self.assertTrue(relative.endswith(".png"))
        self.assertEqual(
            (Path(self._tmp.name) / relative).read_bytes(), b"\x89PNG\r\n"
        )


if __name__ == "__main__":
    unittest.main()

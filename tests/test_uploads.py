"""Web attachment uploads: staging, name sanitizing, binding and the pointer note."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from web import uploads


class SanitizeTests(unittest.TestCase):
    def test_strips_paths_dots_and_control_characters(self):
        self.assertEqual(uploads.sanitize_filename("../../etc/passwd"), "passwd")
        self.assertEqual(uploads.sanitize_filename(r"C:\Temp\report.txt"), "report.txt")
        self.assertEqual(uploads.sanitize_filename(".hidden.md"), "hidden.md")
        self.assertEqual(uploads.sanitize_filename("a\x00b\x1f.txt"), "ab.txt")
        self.assertEqual(uploads.sanitize_filename("  ..  "), "file")
        self.assertEqual(uploads.sanitize_filename(""), "file")

    def test_windows_names_never_reach_a_device_or_lose_characters(self):
        with mock.patch.object(uploads, "_WINDOWS", True):
            self.assertEqual(uploads.sanitize_filename("CON"), "_CON")
            self.assertEqual(uploads.sanitize_filename("nul.txt"), "_nul.txt")
            self.assertEqual(uploads.sanitize_filename("report. "), "report")
            self.assertEqual(uploads.sanitize_filename("notes.txt"), "notes.txt")
        with mock.patch.object(uploads, "_WINDOWS", False):
            self.assertEqual(uploads.sanitize_filename("CON"), "CON")
            self.assertEqual(uploads.sanitize_filename("report. "), "report.")

    def test_caps_length_keeping_the_extension(self):
        name = uploads.sanitize_filename("x" * 300 + ".png")
        self.assertLessEqual(len(name), uploads.MAX_NAME_CHARS)
        self.assertTrue(name.endswith(".png"))

    def test_classify_kinds(self):
        self.assertEqual(uploads.classify("plot.PNG"), "image")
        self.assertEqual(uploads.classify("notes.md"), "text")
        self.assertEqual(uploads.classify("archive.zip"), "binary")
        self.assertEqual(uploads.classify("LICENSE"), "binary")


class _ContainerCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"
        self.storage = Path(self._tmp.name) / "tasks" / "t1" / "storage"

    def _stage(self, name: str, data: bytes, *, max_bytes: int = 1024) -> dict:
        writer = uploads.StagedWriter(self.container, name, max_bytes=max_bytes)
        writer.write(data)
        return writer.finish()


class StagedUploadTests(_ContainerCase):
    def test_stage_returns_a_descriptor_and_staged_lookup_finds_it(self):
        info = self._stage("notes.md", b"hello")
        self.assertEqual(info["name"], "notes.md")
        self.assertEqual(info["size"], 5)
        self.assertEqual(info["kind"], "text")
        self.assertEqual(uploads.staged_upload(self.container, info["upload_id"]), info)
        self.assertIsNone(uploads.staged_upload(self.container, "000000000000"))
        self.assertIsNone(uploads.staged_upload(self.container, "../../etc"))
        self.assertIsNone(uploads.staged_upload(self.container, "nope"))

    def test_over_cap_raises_and_abort_removes_the_partial_directory(self):
        writer = uploads.StagedWriter(self.container, "big.bin", max_bytes=4)
        writer.write(b"abcd")
        with self.assertRaises(uploads.UploadTooLarge):
            writer.write(b"e")
        writer.abort()
        root = uploads.staging_root(self.container)
        self.assertEqual(list(root.iterdir()) if root.is_dir() else [], [])

    def test_staged_names_are_sanitized_before_writing(self):
        info = self._stage("../evil.txt", b"x")
        self.assertEqual(info["name"], "evil.txt")
        self.assertTrue((uploads.staging_root(self.container) / info["upload_id"] / "evil.txt").is_file())


class BindTests(_ContainerCase):
    def test_bind_moves_into_task_uploads_and_consumes_the_staging(self):
        info = self._stage("notes.md", b"hello")
        bound = uploads.bind_uploads(self.container, self.storage, [info["upload_id"]])
        self.assertEqual(len(bound), 1)
        self.assertEqual(bound[0].name, "notes.md")
        self.assertEqual(bound[0].path, ".task/uploads/notes.md")
        self.assertEqual(bound[0].size, 5)
        self.assertEqual(bound[0].kind, "text")
        self.assertEqual((self.storage / "uploads" / "notes.md").read_bytes(), b"hello")
        self.assertIsNone(uploads.staged_upload(self.container, info["upload_id"]))
        with self.assertRaises(ValueError):
            uploads.bind_uploads(self.container, self.storage, [info["upload_id"]])

    def test_a_collision_gets_a_numbered_suffix(self):
        first = self._stage("notes.md", b"one")
        uploads.bind_uploads(self.container, self.storage, [first["upload_id"]])
        second = self._stage("notes.md", b"two")
        bound = uploads.bind_uploads(self.container, self.storage, [second["upload_id"]])
        self.assertEqual(bound[0].name, "notes-2.md")
        self.assertEqual(bound[0].path, ".task/uploads/notes-2.md")
        self.assertEqual((self.storage / "uploads" / "notes-2.md").read_bytes(), b"two")
        self.assertEqual((self.storage / "uploads" / "notes.md").read_bytes(), b"one")

    def test_an_unknown_id_raises(self):
        with self.assertRaises(ValueError):
            uploads.bind_uploads(self.container, self.storage, ["ffffffffffff"])


class AttachmentNoteTests(unittest.TestCase):
    def test_the_note_wording_follows_the_file_kind(self):
        note = uploads.attachment_note(
            [
                {"path": ".task/uploads/plot.png", "size": 2048, "kind": "image"},
                {"path": ".task/uploads/notes.md", "size": 12, "kind": "text"},
                {"path": ".task/uploads/data.zip", "size": 5 * 1024 * 1024, "kind": "binary"},
            ]
        )
        lines = note.splitlines()
        self.assertEqual(lines[0], "Attached files (saved inside the workspace):")
        self.assertEqual(
            lines[1],
            "- `.task/uploads/plot.png` (2.0 KB, image) — inspect with describe_image.",
        )
        self.assertEqual(lines[2], "- `.task/uploads/notes.md` (12 B, text) — read it as needed.")
        self.assertEqual(
            lines[3],
            "- `.task/uploads/data.zip` (5.0 MB, binary) — inspect it as needed.",
        )

    def test_empty_attachments_produce_no_note(self):
        self.assertEqual(uploads.attachment_note([]), "")
        self.assertEqual(
            uploads.attachment_note([{"path": "", "size": 1, "kind": "text"}]), ""
        )

    def test_attachment_meta_records_the_typed_text_and_the_bound_files(self):
        meta = uploads.attachment_meta(
            [
                uploads.Attachment(
                    name="notes.md", size=5, kind="text", path=".task/uploads/notes.md"
                ),
                {"name": "plot.png", "size": 2048, "kind": "image", "path": ".task/uploads/plot.png"},
            ],
            "read the notes",
        )
        self.assertEqual(meta["user_text"], "read the notes")
        self.assertEqual(
            meta["attachments"],
            [
                {"name": "notes.md", "path": ".task/uploads/notes.md", "size": 5, "kind": "text"},
                {"name": "plot.png", "size": 2048, "kind": "image", "path": ".task/uploads/plot.png"},
            ],
        )
        # An attachment-only turn still records the (empty) typed text.
        only = uploads.attachment_meta([{"name": "a.txt", "size": 1, "kind": "text", "path": ".task/uploads/a.txt"}], "")
        self.assertEqual(only["user_text"], "")
        self.assertEqual(uploads.attachment_meta([], "text"), {})


class CleanupTests(_ContainerCase):
    def test_stale_staged_uploads_are_removed_and_fresh_ones_kept(self):
        stale = self._stage("old.txt", b"old")
        fresh = self._stage("new.txt", b"new")
        old_time = time.time() - 7200
        os.utime(uploads.staging_root(self.container) / stale["upload_id"], (old_time, old_time))
        removed = uploads.cleanup_stale(self.container, max_age=3600)
        self.assertEqual(removed, 1)
        self.assertIsNone(uploads.staged_upload(self.container, stale["upload_id"]))
        self.assertIsNotNone(uploads.staged_upload(self.container, fresh["upload_id"]))

    def test_cleanup_without_a_staging_directory_is_a_no_op(self):
        self.assertEqual(uploads.cleanup_stale(self.container), 0)


if __name__ == "__main__":
    unittest.main()

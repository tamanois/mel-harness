"""Tests for the sandboxed file tools in ``tools/files`` (no network)."""

from __future__ import annotations

import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from stat import S_IMODE
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.files import FileTools  # noqa: E402
from tools.files import operations as files_operations  # noqa: E402
from tools.files import render as files_render  # noqa: E402
from tools.files import search as files_search  # noqa: E402
from tools.files.checklist import (  # noqa: E402
    CHECKLIST_STATUS_TOOL,
    CHECKLIST_TOOL,
    checklist_progress,
    checklist_status,
    checklist_tool,
    tick_checklist_item,
)
from tools.files.paths import MAX_WRITE_BYTES, PathSandbox  # noqa: E402
from tools.files.plan import UPDATE_PLAN_TOOL, plan_tool, update_plan  # noqa: E402
from tools.files.router import RoutedSandbox  # noqa: E402
from tests import support  # noqa: E402


class FileToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "agent_dir"
        self.files = FileTools(self.root)

    def _write(self, relative: str, text: str) -> Path:
        path = self.files.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return path

    def _link(self, target: str | Path, relative: str) -> Path:
        link = self.files.root / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        support.make_symlink(self, str(target), link)
        return link

    def test_root_is_created(self) -> None:
        self.assertTrue(self.files.root.is_dir())

    def test_root_parents_are_created(self) -> None:
        nested = self.base / "a" / "b" / "agent_dir"
        tools = FileTools(nested)
        self.assertTrue(tools.root.is_dir())

    def test_empty_root_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FileTools("")

    def test_root_that_is_a_file_is_rejected(self) -> None:
        root_file = self.base / "not-a-directory"
        root_file.write_text("x", encoding="utf-8")
        with self.assertRaises(ValueError):
            FileTools(root_file)

    def test_schemas_and_handlers_match(self) -> None:
        names = {tool["function"]["name"] for tool in self.files.tools}
        self.assertEqual(names, set(self.files.handlers))

    def test_absolute_paths_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.files.write_file(str(self.base / "outside.txt"), "x")

    def test_parent_traversal_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.files.write_file("../escape.txt", "x")
        with self.assertRaises(ValueError):
            self.files.read_file("sub/../../escape.txt")

    def test_symlink_inside_root_is_allowed(self) -> None:
        self._write("inside.txt", "hello")
        self._link("inside.txt", "link.txt")
        result = self.files.read_file("link.txt")
        self.assertEqual(result["content"], "hello")

    def test_symlink_escaping_root_is_rejected(self) -> None:
        outside = self.base / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        self._link(outside, "escape.txt")
        with self.assertRaises(ValueError):
            self.files.read_file("escape.txt")

    def test_symlink_loop_is_rejected(self) -> None:
        self._link("b", "a")
        self._link("a", "b")
        with self.assertRaises(ValueError):
            self.files.read_file("a")

    def test_list_files_returns_metadata(self) -> None:
        self._write("b.txt", "b")
        self._write("sub/a.txt", "a")
        result = self.files.list_files()
        self.assertEqual(result["path"], ".")
        self.assertEqual([entry["path"] for entry in result["entries"]], ["b.txt", "sub"])
        self.assertEqual(result["entries"][0]["type"], "file")
        self.assertEqual(result["entries"][1]["type"], "directory")
        self.assertIn("modified", result["entries"][0])
        self.assertFalse(result["truncated"])

    def test_list_files_recursive(self) -> None:
        self._write("sub/a.txt", "a")
        result = self.files.list_files(recursive=True)
        self.assertIn("sub/a.txt", [entry["path"] for entry in result["entries"]])

    def test_recursive_listing_does_not_follow_symlinked_directories(self) -> None:
        self._write("real/a.txt", "a")
        self._link("real", "linkdir")
        result = self.files.list_files(recursive=True)
        paths = [entry["path"] for entry in result["entries"]]
        self.assertIn("linkdir", paths)
        self.assertIn("real/a.txt", paths)
        self.assertNotIn("linkdir/a.txt", paths)

    def test_list_files_truncates(self) -> None:
        self._write("a.txt", "a")
        self._write("b.txt", "b")
        self._write("c.txt", "c")
        with mock.patch.object(files_operations, "MAX_LIST_ENTRIES", 2):
            result = self.files.list_files()
        self.assertEqual(len(result["entries"]), 2)
        self.assertTrue(result["truncated"])

    def test_list_files_rejects_missing_and_file_paths(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.files.list_files("missing")
        self._write("file.txt", "x")
        with self.assertRaises(NotADirectoryError):
            self.files.list_files("file.txt")

    def test_search_names_finds_files_and_directories_case_insensitively(self) -> None:
        self._write("Docs/ReadMe.md", "x")
        self._write("src/report.txt", "x")
        result = self.files.search_names("readme")
        self.assertEqual([entry["path"] for entry in result["results"]], ["Docs/ReadMe.md"])
        self.assertEqual(result["results"][0]["type"], "file")

        result = self.files.search_names("SRC")
        self.assertEqual([entry["path"] for entry in result["results"]], ["src"])
        self.assertEqual(result["results"][0]["type"], "directory")

    def test_search_names_respects_start_path_and_skips_symlinked_dirs(self) -> None:
        self._write("real/target.txt", "x")
        self._link("real", "linkdir")
        result = self.files.search_names("target", path="real")
        self.assertEqual([entry["path"] for entry in result["results"]], ["real/target.txt"])

        result = self.files.search_names("target", path=".")
        self.assertEqual([entry["path"] for entry in result["results"]], ["real/target.txt"])

    def test_search_names_truncates_results_and_entries(self) -> None:
        for index in range(3):
            self._write(f"match-{index}.txt", "x")
        result = self.files.search_names("match", max_results=2)
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(result["truncated"])

        with mock.patch.object(files_search, "MAX_SEARCH_ENTRIES", 2):
            result = self.files.search_names("zzz")
        self.assertEqual(result["entries_scanned"], 2)
        self.assertTrue(result["truncated"])

    def test_search_names_rejects_invalid_inputs(self) -> None:
        self._write("file.txt", "x")
        with self.assertRaises(ValueError):
            self.files.search_names("")
        with self.assertRaises(ValueError):
            self.files.search_names("x", max_results=0)
        with self.assertRaises(ValueError):
            self.files.search_names("*", match="regex")
        with self.assertRaises(FileNotFoundError):
            self.files.search_names("x", path="missing")
        with self.assertRaises(NotADirectoryError):
            self.files.search_names("x", path="file.txt")
        with self.assertRaises(ValueError):
            self.files.search_names("x", path="../outside")

    def test_search_names_matches_a_glob_by_name(self) -> None:
        self._write("a.md", "x")
        self._write("docs/b.MD", "x")
        self._write("c.txt", "x")

        result = self.files.search_names("*.md", match="glob")

        self.assertEqual(
            [entry["path"] for entry in result["results"]], ["a.md", "docs/b.MD"]
        )
        self.assertEqual(result["match"], "glob")

    def test_search_names_glob_matches_directories_too(self) -> None:
        self._write("package/src/x.txt", "x")
        self._write("other/y.txt", "x")

        result = self.files.search_names("pack*", match="glob")

        self.assertEqual([entry["path"] for entry in result["results"]], ["package"])

    def test_search_names_substring_mode_is_still_the_default(self) -> None:
        self._write("a.md", "x")
        self._write("b.txt", "x")

        result = self.files.search_names("*.md")

        self.assertEqual(result["results"], [])
        self.assertEqual(result["match"], "substring")

    def test_search_content_finds_lines_case_insensitively(self) -> None:
        self._write("notes.txt", "Alpha\nbeta ALPHA\nnothing\n")
        result = self.files.search_content("alpha")
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["path"], "notes.txt")
        self.assertEqual(result["results"][0]["line"], 1)
        self.assertEqual(result["results"][1]["line"], 2)
        self.assertEqual(result["files_scanned"], 1)
        self.assertFalse(result["truncated"])

        result = self.files.search_content("ALPHA", path="notes.txt")
        self.assertEqual(len(result["results"]), 2)

    def test_search_content_skips_symlinks_and_binary_files(self) -> None:
        self._write("real/target.txt", "needle\n")
        self._link("real", "linkdir")
        (self.files.root / "binary.bin").write_bytes(b"\xff\xfe")
        (self.files.root / "nul.bin").write_bytes(b"needle\x00")
        self._link("real/target.txt", "link.txt")

        result = self.files.search_content("needle")
        self.assertEqual([match["path"] for match in result["results"]], ["real/target.txt"])
        self.assertGreaterEqual(result["files_skipped"], 3)

    def test_search_content_truncates_results_files_and_bytes(self) -> None:
        self._write("one.txt", "needle\nneedle\nneedle\n")
        result = self.files.search_content("needle", max_results=2)
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(result["truncated"])

        self._write("two.txt", "needle\n")
        with mock.patch.object(files_search, "MAX_SEARCH_FILES", 1):
            result = self.files.search_content("needle")
        self.assertTrue(result["truncated"])

        with mock.patch.object(files_search, "MAX_SEARCH_BYTES", 7):
            result = self.files.search_content("needle")
        self.assertTrue(result["truncated"])

    def test_search_content_skips_oversized_files(self) -> None:
        self._write("large.txt", "needle")
        with mock.patch.object(files_search, "MAX_READ_BYTES", 3):
            result = self.files.search_content("needle")
        self.assertEqual(result["results"], [])
        self.assertEqual(result["files_skipped"], 1)

    def test_search_content_rejects_invalid_inputs(self) -> None:
        self._write("file.txt", "x")
        with self.assertRaises(ValueError):
            self.files.search_content("")
        with self.assertRaises(ValueError):
            self.files.search_content("x", max_results=0)
        with self.assertRaises(ValueError):
            self.files.search_content("x", include=None)  # type: ignore[arg-type]
        with self.assertRaises(FileNotFoundError):
            self.files.search_content("x", path="missing")
        with self.assertRaises(ValueError):
            self.files.search_content("x", path="../outside")

    def test_search_content_limits_the_scan_with_an_include_glob(self) -> None:
        self._write("notes.md", "needle\n")
        self._write("notes.txt", "needle\n")
        self._write("deep/docs/page.md", "needle\n")

        result = self.files.search_content("needle", include="*.md")

        self.assertEqual(
            sorted(match["path"] for match in result["results"]),
            ["deep/docs/page.md", "notes.md"],
        )
        self.assertEqual(result["files_filtered"], 1)
        self.assertEqual(result["files_scanned"], 2)

    def test_search_content_include_can_target_a_subdirectory(self) -> None:
        self._write("docs/a.md", "needle\n")
        self._write("other/b.md", "needle\n")

        result = self.files.search_content("needle", include="docs/*.md")

        self.assertEqual([match["path"] for match in result["results"]], ["docs/a.md"])

    def test_search_content_include_filters_a_single_file_path(self) -> None:
        self._write("notes.txt", "needle\n")

        matched = self.files.search_content("needle", path="notes.txt", include="*.txt")
        skipped = self.files.search_content("needle", path="notes.txt", include="*.md")

        self.assertEqual(len(matched["results"]), 1)
        self.assertEqual(skipped["results"], [])
        self.assertEqual(skipped["files_filtered"], 1)

    def test_model_list_files_returns_compact_text(self) -> None:
        self._write("b.txt", "b")
        self._write("sub/a.txt", "a")
        self._write("empty/.keep", "")
        (self.files.root / "empty" / ".keep").unlink()

        rendered = self.files.handlers["list_files"]()
        self.assertIn("Directory: . | entries: 3 | truncated: false", rendered)
        self.assertIn("[file] b.txt (1 bytes, modified ", rendered)
        self.assertIn("[dir] sub", rendered)

        empty = self.files.handlers["list_files"](path="empty")
        self.assertIn("(empty directory)", empty)
        raw = self.files.list_files()
        self.assertIsInstance(raw, dict)
        self.assertIn("skipped_directories", raw)

    def test_model_search_names_returns_compact_text(self) -> None:
        for index in range(3):
            self._write(f"match-{index}.txt", "x")

        rendered = self.files.handlers["search_names"](query="match", max_results=2)
        self.assertIn(
            "Search names: query='match' match=substring path=. | results: 2 | truncated: true",
            rendered,
        )
        self.assertIn("[file] match-0.txt", rendered)
        self.assertIn("More results may exist", rendered)
        self.assertIn("No matching names.", self.files.handlers["search_names"](query="zzz"))

    def test_model_search_content_returns_grep_like_text(self) -> None:
        self._write("notes.txt", "Alpha\nbeta ALPHA\n")
        (self.files.root / "blob.bin").write_bytes(b"alpha\x00")

        rendered = self.files.handlers["search_content"](query="alpha")
        self.assertIn(
            "Search content: query='alpha' path=. include=(any) | results: 2 | truncated: false",
            rendered,
        )
        self.assertIn("notes.txt:1: Alpha", rendered)
        self.assertIn("notes.txt:2: beta ALPHA", rendered)

        empty = self.files.handlers["search_content"](query="zzz")
        self.assertIn("No matches.", empty)
        self.assertIn("Some files were skipped", empty)
        raw = self.files.search_content("alpha")
        self.assertIsInstance(raw, dict)
        self.assertIn("skipped_directories", raw)

    def test_discovery_skips_unreadable_nested_directories(self) -> None:
        self._write("open/a.txt", "needle\n")
        (self.files.root / "locked").mkdir()
        real_iterdir = Path.iterdir

        def iter_child(path: Path):
            if path.name == "locked":
                raise PermissionError("denied")
            return real_iterdir(path)

        with mock.patch.object(Path, "iterdir", iter_child):
            listing = self.files.list_files(recursive=True)
            rendered_listing = self.files.handlers["list_files"](recursive=True)
            names = self.files.search_names("a.txt")
            content = self.files.search_content("needle")

        self.assertIn("open/a.txt", [entry["path"] for entry in listing["entries"]])
        self.assertEqual(listing["skipped_directories"], 1)
        self.assertFalse(listing["truncated"])
        self.assertIn("Skipped 1 unreadable subdirectories.", rendered_listing)
        self.assertEqual([entry["path"] for entry in names["results"]], ["open/a.txt"])
        self.assertEqual(names["skipped_directories"], 1)
        self.assertEqual([match["path"] for match in content["results"]], ["open/a.txt"])
        self.assertEqual(content["skipped_directories"], 1)

    def test_discovery_still_reports_an_unreadable_top_level_directory(self) -> None:
        self._write("file.txt", "x")
        with mock.patch.object(Path, "iterdir", side_effect=PermissionError("denied")):
            with self.assertRaises(OSError):
                self.files.list_files()
            with self.assertRaises(OSError):
                self.files.search_names("x")
            with self.assertRaises(OSError):
                self.files.search_content("x")

    def test_read_file_returns_line_window(self) -> None:
        self._write("notes.txt", "one\ntwo\nthree\n")
        result = self.files.read_file("notes.txt", start_line=2, max_lines=1)
        self.assertEqual(result["content"], "two")
        self.assertEqual(result["start_line"], 2)
        self.assertEqual(result["end_line"], 2)
        self.assertEqual(result["total_lines"], 3)
        self.assertTrue(result["truncated"])
        self.assertFalse(result["binary"])

    def test_read_file_decodes_binary_content_with_replacement_characters(self) -> None:
        payload = b"\x89PNG\r\n\x1a\n\x00\x00\xff\xfe"
        (self.files.root / "image.png").write_bytes(payload)

        result = self.files.read_file("image.png")

        self.assertTrue(result["binary"])
        self.assertEqual(result["size_bytes"], len(payload))
        self.assertIn("\ufffd", result["content"])

    def test_read_file_flags_nul_bytes_in_valid_utf8(self) -> None:
        (self.files.root / "blob.bin").write_bytes(b"abc\x00def")

        result = self.files.read_file("blob.bin")

        self.assertTrue(result["binary"])
        self.assertEqual(result["content"], "abc\x00def")

    def test_read_file_only_flags_real_binary_content(self) -> None:
        self._write("utf8.txt", "caf\u00e9 \u2713\n")

        result = self.files.read_file("utf8.txt")

        self.assertFalse(result["binary"])
        self.assertEqual(result["content"], "caf\u00e9 \u2713")

    def test_read_file_out_of_range_start(self) -> None:
        self._write("notes.txt", "one\ntwo\n")
        result = self.files.read_file("notes.txt", start_line=10)
        self.assertEqual(result["content"], "")
        self.assertEqual(result["end_line"], 9)
        self.assertFalse(result["truncated"])

    def test_read_file_rejects_oversize_file(self) -> None:
        self._write("large.txt", "abcd")
        with mock.patch.object(files_operations, "MAX_READ_BYTES", 3):
            with self.assertRaises(ValueError):
                self.files.read_file("large.txt")

    def test_read_file_rejects_directories(self) -> None:
        (self.files.root / "sub").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.files.read_file("sub")
        with self.assertRaises(ValueError):
            self.files.read_file(".")

    def test_read_file_rejects_missing_and_dangling_links(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.files.read_file("missing.txt")
        self._link("missing-target", "dangling.txt")
        with self.assertRaises(FileNotFoundError):
            self.files.read_file("dangling.txt")

    def test_model_read_file_returns_numbered_text(self) -> None:
        self._write("notes.txt", "one\ntwo\nthree\n")
        renderer = self.files.handlers["read_file"]
        text = renderer(path="notes.txt", start_line=2, max_lines=1)
        self.assertIn("Path: notes.txt | total_lines: 3", text)
        self.assertIn("Showing lines 2-2 of 3.", text)
        self.assertIn("More lines follow: call read_file with start_line=3.", text)
        self.assertIn("   2 | two", text)
        self.assertNotIn("{\"content\"", text)

    def test_model_read_file_reports_empty_out_of_range_binary_and_long_lines(self) -> None:
        renderer = self.files.handlers["read_file"]
        self._write("empty.txt", "")
        empty = renderer(path="empty.txt")
        self.assertIn("the file is empty", empty)
        self.assertIn("write_file", empty)

        self._write("notes.txt", "one\ntwo\n")
        past = renderer(path="notes.txt", start_line=10)
        self.assertIn("start_line=10 is past the end", past)

        self._write("blank.txt", "\n")
        blank = renderer(path="blank.txt")
        self.assertIn("Showing lines 1-1 of 1.", blank)
        self.assertIn("   1 | ", blank)

        (self.files.root / "blob.bin").write_bytes(b"a\x00b")
        binary = renderer(path="blob.bin")
        self.assertIn("binary or non-UTF-8", binary)

        self._write("long.txt", "abcdefghij\n")
        with mock.patch.object(files_render, "MAX_DISPLAY_LINE_CHARS", 4):
            long_text = renderer(path="long.txt")
        self.assertIn("abcd", long_text)
        self.assertIn("line 1 truncated, 10 chars", long_text)

    def test_model_read_file_reports_line_endings_and_end_of_file(self) -> None:
        self._write("crlf.txt", "one\r\ntwo")
        text = self.files.handlers["read_file"](path="crlf.txt")
        self.assertIn("line_endings: crlf", text)
        self.assertIn("ends_with_newline: no", text)
        self.assertIn("End of file.", text)

    def test_anchored_style_exposes_exact_text_edit_contract(self) -> None:
        edit_schema = next(
            schema for schema in self.files.tools if schema["function"]["name"] == "edit_file"
        )
        properties = edit_schema["function"]["parameters"]["properties"]
        self.assertIn("old_string", properties)
        self.assertIn("new_string", properties)
        self.assertNotIn("start_line", properties)
        read_schema = next(
            schema for schema in self.files.tools if schema["function"]["name"] == "read_file"
        )
        self.assertIn("display-only", read_schema["function"]["description"])

    def test_model_read_then_anchored_edit_does_not_need_gutter(self) -> None:
        self._write("notes.txt", "alpha\nbeta\ngamma\n")
        rendered = self.files.handlers["read_file"](path="notes.txt")
        self.assertIn("   2 | beta", rendered)
        receipt = self.files.handlers["edit_file"](
            path="notes.txt", old_string="beta", new_string="BETA"
        )
        self.assertIn("replaced 1 match", receipt)
        self.assertIn("2 | BETA", receipt)
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "alpha\nBETA\ngamma\n",
        )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires FIFO support")
    def test_read_and_write_reject_special_files(self) -> None:
        os.mkfifo(self.files.root / "pipe")
        with self.assertRaises(ValueError):
            self.files.read_file("pipe")
        with self.assertRaises(ValueError):
            self.files.write_file("pipe", "x")

    def test_write_file_creates_a_missing_file(self) -> None:
        result = self.files.write_file("notes.txt", "hello")
        self.assertTrue(result["created"])
        self.assertFalse(result["overwritten"])
        self.assertEqual(result["bytes_written"], 5)

    def test_write_file_refuses_to_replace_without_overwrite(self) -> None:
        self.files.write_file("notes.txt", "hello")

        with self.assertRaises(ValueError) as raised:
            self.files.write_file("notes.txt", "bye")

        message = str(raised.exception)
        self.assertIn("notes.txt", message)
        self.assertIn("overwrite=true", message)
        self.assertIn("edit_file", message)
        self.assertIn("different path", message)
        # The refused write leaves the original file intact.
        self.assertEqual((self.files.root / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_write_file_replaces_when_overwrite_is_true(self) -> None:
        self.files.write_file("notes.txt", "hello")

        result = self.files.write_file("notes.txt", "bye", overwrite=True)

        self.assertFalse(result["created"])
        self.assertTrue(result["overwritten"])
        self.assertEqual((self.files.root / "notes.txt").read_text(encoding="utf-8"), "bye")

    @unittest.skipIf(support.IS_WINDOWS, "POSIX file modes")
    def test_overwrite_preserves_the_file_mode(self) -> None:
        target = self._write("notes.txt", "hello")
        os.chmod(target, 0o640)

        self.files.write_file("notes.txt", "bye", overwrite=True)

        self.assertEqual(target.stat().st_mode & 0o777, 0o640)

    def test_write_file_requires_boolean_flags(self) -> None:
        self.files.write_file("notes.txt", "hello")

        with self.assertRaises(ValueError):
            self.files.write_file("notes.txt", "x", overwrite="yes")  # type: ignore[arg-type]

    def test_write_file_appends_and_creates_parents(self) -> None:
        self.files.write_file("a/b/notes.txt", "one")
        result = self.files.write_file("a/b/notes.txt", "two", append=True)
        self.assertTrue(result["append"])
        self.assertEqual((self.files.root / "a/b/notes.txt").read_text(encoding="utf-8"), "onetwo")

    def test_write_file_rejects_oversize_content(self) -> None:
        with mock.patch.object(files_operations, "MAX_WRITE_BYTES", 2):
            with self.assertRaises(ValueError):
                self.files.write_file("notes.txt", "abc")

    def test_write_file_rejects_non_string_content(self) -> None:
        with self.assertRaises(ValueError):
            self.files.write_file("notes.txt", 123)  # type: ignore[arg-type]

    def test_write_file_rejects_directory_and_dangling_link(self) -> None:
        (self.files.root / "sub").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.files.write_file("sub", "x")
        self._link("missing-target", "dangling.txt")
        with self.assertRaises(ValueError):
            self.files.write_file("dangling.txt", "x")

    def test_write_file_follows_safe_symlink(self) -> None:
        target = self._write("target.txt", "old")
        self._link("target.txt", "link.txt")
        self.files.write_file("link.txt", "new", overwrite=True)
        self.assertEqual(target.read_text(encoding="utf-8"), "new")
        self.assertTrue((self.files.root / "link.txt").is_symlink())

    def test_write_file_refuses_to_replace_through_a_symlink(self) -> None:
        self._write("target.txt", "old")
        self._link("target.txt", "link.txt")

        with self.assertRaises(ValueError):
            self.files.write_file("link.txt", "new")

        self.assertEqual((self.files.root / "target.txt").read_text(encoding="utf-8"), "old")

    def test_edit_file_replaces_exact_text_with_receipt(self) -> None:
        self._write("notes.txt", "one\ntwo\nthree\n")
        receipt = self.files.edit_file("notes.txt", "two", "TWO")
        self.assertIn("Path: notes.txt", receipt)
        self.assertIn("replaced 1 match", receipt)
        self.assertIn("2 | TWO", receipt)
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "one\nTWO\nthree\n",
        )

    def test_edit_file_replaces_multiline_and_preserves_trailing_newline(self) -> None:
        self._write("notes.txt", "one\ntwo\nthree\n")
        self.files.edit_file("notes.txt", "two\nthree", "TWO\nTHREE")
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "one\nTWO\nTHREE\n",
        )

    def test_edit_file_deletes_matched_text(self) -> None:
        self._write("notes.txt", "one\ntwo\nthree\n")
        self.files.edit_file("notes.txt", "two\n", "")
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "one\nthree\n",
        )

    def test_edit_file_inserts_through_anchor(self) -> None:
        self._write("notes.txt", "one\nthree\n")
        self.files.edit_file("notes.txt", "one\n", "one\nmiddle\n")
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "one\nmiddle\nthree\n",
        )

    def test_edit_file_replace_all(self) -> None:
        self._write("notes.txt", "x = 1\nx += 1\n")
        receipt = self.files.edit_file("notes.txt", "x", "y", replace_all=True)
        self.assertIn("replaced 2 matches", receipt)
        self.assertEqual(
            (self.files.root / "notes.txt").read_text(encoding="utf-8"),
            "y = 1\ny += 1\n",
        )

    def test_edit_file_normalizes_crlf_matching_and_preserves_style(self) -> None:
        self._write("notes.txt", "one\r\ntwo\r\n")
        self.files.edit_file("notes.txt", "one\ntwo", "ONE\nTWO")
        self.assertEqual(
            (self.files.root / "notes.txt").read_bytes(),
            b"ONE\r\nTWO\r\n",
        )

    def test_edit_file_unchanged_receipt_is_not_an_error(self) -> None:
        self._write("notes.txt", "one\ntwo\n")
        result = files_operations.edit_file(self.files.sandbox, "notes.txt", "two", "two")
        self.assertFalse(result["changed"])
        self.assertEqual(result["replacements"], 1)
        receipt = self.files.edit_file("notes.txt", "two", "two")
        self.assertIn("no change", receipt)

    def test_edit_file_reports_ambiguity_with_lines(self) -> None:
        self._write("notes.txt", "same\na\nsame\nb\n")
        with self.assertRaises(ValueError) as raised:
            self.files.edit_file("notes.txt", "same", "other")
        message = str(raised.exception)
        self.assertIn("occurs 2 times", message)
        self.assertIn("1, 3", message)
        self.assertIn("replace_all=true", message)

    def test_edit_file_not_found_reports_closest_region_and_gutter_hint(self) -> None:
        self._write("notes.txt", "alpha\nbeta\ngamma\n")
        with self.assertRaises(ValueError) as raised:
            self.files.edit_file("notes.txt", "beta\nmissing", "x")
        message = str(raised.exception)
        self.assertIn("not found", message)
        self.assertIn("Closest region", message)
        self.assertIn("beta", message)

        with self.assertRaises(ValueError) as gutter:
            self.files.edit_file("notes.txt", "  2 | beta", "x")
        self.assertIn("line-number gutter", str(gutter.exception))

    def test_edit_file_rejects_empty_old_string_and_nul(self) -> None:
        self._write("notes.txt", "ok\n")
        with self.assertRaises(ValueError):
            self.files.edit_file("notes.txt", "", "x")
        with self.assertRaises(ValueError):
            self.files.edit_file("notes.txt", "ok", "x\x00y")

    def test_edit_file_rejects_missing_directory_dangling_and_escaping_links(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.files.edit_file("missing.txt", "a", "b")
        (self.files.root / "sub").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.files.edit_file("sub", "a", "b")
        self._link("missing-target", "dangling.txt")
        with self.assertRaises(FileNotFoundError):
            self.files.edit_file("dangling.txt", "a", "b")
        outside = self.base / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        self._link(outside, "escape.txt")
        with self.assertRaises(ValueError):
            self.files.edit_file("escape.txt", "secret", "x")

        target = self._write("target.txt", "old\n")
        self._link("target.txt", "link.txt")
        self.files.edit_file("link.txt", "old", "new")
        self.assertEqual(target.read_text(encoding="utf-8"), "new\n")
        self.assertTrue((self.files.root / "link.txt").is_symlink())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires FIFO support")
    def test_edit_file_rejects_special_files(self) -> None:
        os.mkfifo(self.files.root / "pipe")
        with self.assertRaises(ValueError):
            self.files.edit_file("pipe", "a", "b")

    def test_edit_file_rejects_binary_oversize_atomic_failure_and_preserves_mode(self) -> None:
        (self.files.root / "invalid.bin").write_bytes(b"\xff\xfe")
        with self.assertRaises(ValueError):
            self.files.edit_file("invalid.bin", "a", "b")

        self._write("notes.txt", "one\n")
        with mock.patch.object(files_operations, "MAX_WRITE_BYTES", 2):
            with self.assertRaises(ValueError):
                self.files.edit_file("notes.txt", "one", "two")

        with mock.patch.object(
            files_operations.os, "replace", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                self.files.edit_file("notes.txt", "one", "two")
        self.assertEqual((self.files.root / "notes.txt").read_text(encoding="utf-8"), "one\n")
        self.assertEqual(list(self.files.root.glob(".edit-*.tmp")), [])

        path = self.files.root / "notes.txt"
        if not support.IS_WINDOWS:  # POSIX file modes
            path.chmod(0o640)
        self.files.edit_file("notes.txt", "one", "two")
        if not support.IS_WINDOWS:
            self.assertEqual(S_IMODE(path.stat().st_mode), 0o640)

    def test_create_directory_is_idempotent(self) -> None:
        first = self.files.create_directory("a/b")
        self.assertTrue(first["created"])
        second = self.files.create_directory("a/b")
        self.assertFalse(second["created"])
        self.assertTrue((self.files.root / "a/b").is_dir())

    def test_create_directory_rejects_file_conflict(self) -> None:
        self._write("conflict", "x")
        with self.assertRaises(FileExistsError):
            self.files.create_directory("conflict")

    def test_create_directory_allows_root(self) -> None:
        result = self.files.create_directory(".")
        self.assertEqual(result, {"path": ".", "created": False})

    def test_delete_file_and_empty_directory(self) -> None:
        self._write("file.txt", "x")
        self.assertEqual(self.files.delete_path("file.txt")["type"], "file")
        self.assertFalse((self.files.root / "file.txt").exists())

        (self.files.root / "empty").mkdir()
        self.assertEqual(self.files.delete_path("empty")["type"], "directory")
        self.assertFalse((self.files.root / "empty").exists())

    def test_delete_non_empty_directory_requires_recursive_flag(self) -> None:
        self._write("dir/file.txt", "x")
        with self.assertRaises(ValueError):
            self.files.delete_path("dir")
        self.assertTrue((self.files.root / "dir/file.txt").exists())

        self.files.delete_path("dir", recursive=True)
        self.assertFalse((self.files.root / "dir").exists())

    def test_delete_symlink_preserves_target(self) -> None:
        target = self._write("target.txt", "x")
        self._link("target.txt", "link.txt")
        result = self.files.delete_path("link.txt")
        self.assertEqual(result["type"], "symlink")
        self.assertTrue(target.exists())
        self.assertFalse((self.files.root / "link.txt").is_symlink())

    def test_delete_refuses_root_and_missing_paths(self) -> None:
        with self.assertRaises(ValueError):
            self.files.delete_path(".")
        with self.assertRaises(FileNotFoundError):
            self.files.delete_path("missing")

    def test_boolean_arguments_are_validated(self) -> None:
        self._write("dir/file.txt", "x")
        with self.assertRaises(ValueError):
            self.files.list_files(recursive="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.files.write_file("dir/file.txt", "y", append="false")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.files.delete_path("dir", recursive="false")  # type: ignore[arg-type]
        self.assertTrue((self.files.root / "dir/file.txt").exists())

    def test_move_file_and_create_destination_parent(self) -> None:
        self._write("file.txt", "x")
        result = self.files.move_path("file.txt", "nested/moved.txt")
        self.assertEqual(result["source"], "file.txt")
        self.assertEqual(result["destination"], "nested/moved.txt")
        self.assertFalse((self.files.root / "file.txt").exists())
        self.assertEqual((self.files.root / "nested/moved.txt").read_text(encoding="utf-8"), "x")

    def test_move_directory(self) -> None:
        self._write("dir/file.txt", "x")
        self.files.move_path("dir", "moved")
        self.assertTrue((self.files.root / "moved/file.txt").exists())

    def test_move_rejects_existing_destination(self) -> None:
        self._write("source.txt", "x")
        self._write("destination.txt", "y")
        with self.assertRaises(FileExistsError):
            self.files.move_path("source.txt", "destination.txt")

    def test_move_refuses_root_and_missing_source(self) -> None:
        with self.assertRaises(ValueError):
            self.files.move_path(".", "x")
        self._write("file.txt", "x")
        with self.assertRaises(ValueError):
            self.files.move_path("file.txt", ".")
        with self.assertRaises(FileNotFoundError):
            self.files.move_path("missing.txt", "x")

    def test_move_directory_into_itself_is_rejected(self) -> None:
        (self.files.root / "dir").mkdir()
        with self.assertRaises(ValueError):
            self.files.move_path("dir", "dir/child")

    def test_move_symlink_preserves_absolute_target(self) -> None:
        target = self._write("target.txt", "x")
        self._link("target.txt", "link.txt")
        self.files.move_path("link.txt", "nested/link.txt")
        moved = self.files.root / "nested/link.txt"
        self.assertTrue(moved.is_symlink())
        self.assertEqual(Path(os.readlink(moved)), target.resolve())
        self.assertTrue(target.exists())
        self.assertFalse((self.files.root / "link.txt").is_symlink())

    def test_move_reports_cross_device_error(self) -> None:
        self._write("source.txt", "x")
        with mock.patch.object(
            files_operations.os,
            "rename",
            side_effect=OSError(errno.EXDEV, "cross-device"),
        ):
            with self.assertRaises(ValueError):
                self.files.move_path("source.txt", "destination.txt")
        self.assertTrue((self.files.root / "source.txt").exists())


class ReadFileBytesTests(unittest.TestCase):
    """``read_file_bytes`` / ``FileTools.read_bytes``: byte-for-byte downloads."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "agent_dir"
        self.files = FileTools(self.root)

    def test_returns_exact_bytes_for_binary_content(self) -> None:
        data = b"\x00\x01\xff not-utf8 binary"
        (self.files.root / "blob.bin").write_bytes(data)
        result = self.files.read_bytes("blob.bin")
        self.assertEqual(result["data"], data)
        self.assertEqual(result["path"], "blob.bin")
        self.assertEqual(result["size_bytes"], len(data))

    def test_missing_dangling_and_directory_entries_are_refused(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.files.read_bytes("missing.bin")
        # An internal dangling link reaches the dangling check; an outside target is
        # already rejected by the resolver, so both refusals hold inside the sandbox.
        support.make_symlink(self, self.files.root / "gone.bin", self.files.root / "dangling.bin")
        with self.assertRaises(FileNotFoundError):
            self.files.read_bytes("dangling.bin")
        (self.files.root / "dir").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.files.read_bytes("dir")

    def test_escape_traversal_absolute_and_outside_symlinks_are_refused(self) -> None:
        outside = self.base / "outside.bin"
        outside.write_bytes(b"x")
        with self.assertRaises(ValueError):
            self.files.read_bytes("../outside.bin")
        with self.assertRaises(ValueError):
            self.files.read_bytes(str(outside))
        support.make_symlink(self, outside, self.files.root / "escape.bin")
        with self.assertRaises(ValueError):
            self.files.read_bytes("escape.bin")

    def test_oversize_files_are_refused(self) -> None:
        (self.files.root / "big.bin").write_bytes(b"x" * 10)
        with self.assertRaises(ValueError) as ctx:
            files_operations.read_file_bytes(self.files.sandbox, "big.bin", max_bytes=4)
        self.assertIn("too large to download", str(ctx.exception))
        with mock.patch.object(files_operations, "MAX_DOWNLOAD_BYTES", 8):
            with self.assertRaises(ValueError):
                self.files.read_bytes("big.bin")

    def test_task_storage_routes_through_the_routed_sandbox(self) -> None:
        task_root = self.base / "task"
        evidence = task_root / "evidence"
        evidence.mkdir(parents=True)
        data = b"\x89PNG task evidence"
        (evidence / "shot.bin").write_bytes(data)
        tools = FileTools(self.root / "shared", task_root=task_root)
        result = tools.read_bytes(".task/evidence/shot.bin")
        self.assertEqual(result["data"], data)


class ChecklistToolTests(unittest.TestCase):
    """The deterministic checklist tick used to keep a plan's status current."""

    PLAN = (
        "# Plan\n"
        "\n"
        "## Steps\n"
        "1. write it\n"
        "\n"
        "## Checklist\n"
        "- [ ] first item\n"
        "- [ ] second item\n"
        "* [x] third item\n"
    )

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sandbox = PathSandbox(Path(self._tmp.name) / "agent_dir")
        self.path = self.sandbox.root / "plans" / "p.md"
        self.path.parent.mkdir(parents=True)
        self.path.write_text(self.PLAN, encoding="utf-8")

    def _text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def test_ticks_the_requested_item_only(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", 2)

        self.assertTrue(result["changed"])
        self.assertEqual(result["items"], 3)
        self.assertEqual(result["index"], 2)
        self.assertEqual(result["path"], "plans/p.md")
        lines = self._text().splitlines()
        self.assertIn("- [ ] first item", lines)
        self.assertIn("- [x] second item", lines)
        # Untouched neighbours and headings survive verbatim.
        self.assertIn("* [x] third item", lines)
        self.assertIn("## Steps", lines)
        self.assertIn("1. write it", lines)

    def test_counts_only_checklist_items(self) -> None:
        # The numbered "1. write it" line must not be treated as an item.
        tick_checklist_item(self.sandbox, "plans/p.md", 1)
        self.assertIn("- [x] first item", self._text())

    def test_unchecking_restores_the_box(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", 3, checked=False)

        self.assertTrue(result["changed"])
        self.assertIn("* [ ] third item", self._text())

    def test_ticking_an_already_ticked_item_is_a_no_op(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", 3)

        self.assertFalse(result["changed"])
        self.assertEqual(self._text(), self.PLAN)

    def test_unknown_index_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as raised:
            tick_checklist_item(self.sandbox, "plans/p.md", 4)
        self.assertIn("the file has 3", str(raised.exception))

    def test_files_without_a_checklist_are_rejected(self) -> None:
        (self.sandbox.root / "plain.md").write_text("# nothing here\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "plain.md", 1)

    def test_missing_file_and_bad_index_are_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            tick_checklist_item(self.sandbox, "plans/nope.md", 1)
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "plans/p.md", 0)

    def test_path_escapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "../p.md", 1)
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, str(self.path), 1)

    def test_leading_indentation_and_crlf_are_preserved(self) -> None:
        nested = self.sandbox.root / "nested.md"
        nested.write_bytes(b"  - [ ] nested item\r\n")

        tick_checklist_item(self.sandbox, "nested.md", 1)

        self.assertEqual(nested.read_bytes(), b"  - [x] nested item\r\n")

    @unittest.skipIf(support.IS_WINDOWS, "POSIX file modes")
    def test_file_mode_is_preserved(self) -> None:
        self.path.chmod(0o640)

        tick_checklist_item(self.sandbox, "plans/p.md", 1)

        self.assertEqual(S_IMODE(self.path.stat().st_mode), 0o640)

    def test_schema_declares_the_expected_parameters(self) -> None:
        function = CHECKLIST_TOOL["function"]

        self.assertEqual(function["name"], "tick_checklist_item")
        self.assertEqual(
            set(function["parameters"]["properties"]), {"index", "indexes", "checked"}
        )
        # One of index/indexes is required, which JSON Schema cannot express here;
        # the handler enforces it instead.
        self.assertNotIn("required", function["parameters"])

    def test_the_status_tool_takes_no_arguments(self) -> None:
        function = CHECKLIST_STATUS_TOOL["function"]

        self.assertEqual(function["name"], "checklist_status")
        self.assertEqual(function["parameters"]["properties"], {})

    def test_the_bound_toolset_needs_no_path(self) -> None:
        toolset = checklist_tool(self.sandbox, "plans/p.md")

        self.assertEqual(set(toolset.names), {"tick_checklist_item", "checklist_status"})
        ticked = toolset.handlers["tick_checklist_item"](index=1)
        self.assertTrue(ticked["changed"])
        self.assertIn("- [x] first item", self._text())

        status = toolset.handlers["checklist_status"]()
        self.assertEqual(status["path"], "plans/p.md")
        self.assertEqual(status["items"], 3)
        self.assertEqual(status["checked"], 2)
        self.assertEqual(status["remaining"], 1)
        self.assertEqual(status["next_index"], 2)
        self.assertEqual(status["next_text"], "second item")
        self.assertFalse(status["complete"])
        self.assertEqual(
            status["steps"],
            [
                {"index": 1, "checked": True, "text": "first item"},
                {"index": 2, "checked": False, "text": "second item"},
                {"index": 3, "checked": True, "text": "third item"},
            ],
        )

    def test_a_batch_ticks_several_items_in_one_call(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", indexes=[1, 2])

        self.assertTrue(result["changed"])
        self.assertEqual(result["indexes"], [1, 2])
        self.assertNotIn("index", result)
        lines = self._text().splitlines()
        self.assertIn("- [x] first item", lines)
        self.assertIn("- [x] second item", lines)
        self.assertEqual(result["remaining"], 0)

    def test_a_batch_can_clear_several_items(self) -> None:
        tick_checklist_item(self.sandbox, "plans/p.md", indexes=[1, 2])

        result = tick_checklist_item(self.sandbox, "plans/p.md", indexes=[1, 3], checked=False)

        self.assertTrue(result["changed"])
        self.assertIn("- [ ] first item", self._text())
        self.assertIn("* [ ] third item", self._text())

    def test_duplicate_positions_are_collapsed(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", indexes=[1, 1, 2])

        self.assertEqual(result["indexes"], [1, 2])
        self.assertEqual(result["items"], 3)

    def test_index_and_indexes_are_mutually_exclusive(self) -> None:
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "plans/p.md")
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "plans/p.md", 1, indexes=[2])
        with self.assertRaises(ValueError):
            tick_checklist_item(self.sandbox, "plans/p.md", indexes=[])

    def test_one_bad_position_rejects_the_whole_batch(self) -> None:
        with self.assertRaises(ValueError) as raised:
            tick_checklist_item(self.sandbox, "plans/p.md", indexes=[1, 9])

        self.assertIn("the file has 3", str(raised.exception))
        # Nothing was written: validation happens before the edit.
        self.assertEqual(self._text(), self.PLAN)

    def test_the_tick_result_reports_remaining_and_next_item(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", 1)

        self.assertEqual(result["remaining"], 1)
        self.assertEqual(result["next_index"], 2)
        self.assertEqual(result["next_text"], "second item")

    def test_a_no_op_tick_still_reports_progress(self) -> None:
        result = tick_checklist_item(self.sandbox, "plans/p.md", 3)

        self.assertFalse(result["changed"])
        self.assertEqual(result["remaining"], 2)
        self.assertEqual(result["next_index"], 1)
        self.assertEqual(result["next_text"], "first item")

    def test_a_finished_checklist_has_no_next_item(self) -> None:
        tick_checklist_item(self.sandbox, "plans/p.md", 1)
        result = tick_checklist_item(self.sandbox, "plans/p.md", 2)

        self.assertEqual(result["remaining"], 0)
        self.assertNotIn("next_index", result)
        self.assertNotIn("next_text", result)

    def test_status_counts_ticked_and_total_items(self) -> None:
        self.assertEqual(checklist_status(self.sandbox, "plans/p.md"), (1, 3))

        tick_checklist_item(self.sandbox, "plans/p.md", 1)

        self.assertEqual(checklist_status(self.sandbox, "plans/p.md"), (2, 3))

    def test_status_of_a_missing_file_is_empty(self) -> None:
        self.assertEqual(checklist_status(self.sandbox, "plans/missing.md"), (0, 0))

        progress = checklist_progress(self.sandbox, "plans/missing.md")
        self.assertEqual(progress["items"], 0)
        self.assertEqual(progress["remaining"], 0)
        self.assertFalse(progress["complete"])


class UpdatePlanToolTests(unittest.TestCase):
    """The planning phase's single write: create, replace or extend the plan file."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.sandbox = PathSandbox(self.root)
        self.target = "plans/plan.md"
        self.path = self.root / "plans" / "plan.md"

    def test_schema_takes_no_path_and_says_it_creates_the_file(self) -> None:
        function = UPDATE_PLAN_TOOL["function"]
        params = function["parameters"]

        self.assertEqual(function["name"], "update_plan")
        self.assertNotIn("path", params["properties"])
        self.assertEqual(set(params["required"]), {"content"})
        # The name says "update", so the description must say it creates the plan too.
        self.assertIn("Create or replace", function["description"])

    def test_replace_creates_the_plan_and_its_directory(self) -> None:
        result = update_plan(self.sandbox, self.target, "## Goal\n\nship it")

        self.assertEqual(self.path.read_text(encoding="utf-8"), "## Goal\n\nship it")
        self.assertEqual(result["path"], self.target)
        self.assertEqual(result["mode"], "replace")
        self.assertTrue(result["created"])

    def test_replace_overwrites_an_existing_plan(self) -> None:
        update_plan(self.sandbox, self.target, "first")

        result = update_plan(self.sandbox, self.target, "second")

        self.assertEqual(self.path.read_text(encoding="utf-8"), "second")
        self.assertTrue(result["overwritten"])

    @unittest.skipIf(support.IS_WINDOWS, "POSIX file modes")
    def test_file_mode_is_preserved_when_replacing(self) -> None:
        update_plan(self.sandbox, self.target, "first")
        self.path.chmod(0o640)

        update_plan(self.sandbox, self.target, "second")

        self.assertEqual(S_IMODE(self.path.stat().st_mode), 0o640)

    def test_append_keeps_the_earlier_text(self) -> None:
        update_plan(self.sandbox, self.target, "## Goal\n\nship it\n")

        update_plan(self.sandbox, self.target, "## Risks\n\nnone\n", mode="append")

        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "## Goal\n\nship it\n## Risks\n\nnone\n",
        )

    def test_empty_content_is_refused(self) -> None:
        with self.assertRaises(ValueError) as raised:
            update_plan(self.sandbox, self.target, "   ")

        self.assertIn("non-empty", str(raised.exception))
        self.assertFalse(self.path.exists())

    def test_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(ValueError) as raised:
            update_plan(self.sandbox, self.target, "x", mode="rewrite")

        self.assertIn("replace", str(raised.exception))
        self.assertFalse(self.path.exists())

    def test_oversized_content_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            update_plan(self.sandbox, self.target, "x" * (MAX_WRITE_BYTES + 1))

    def test_the_bound_target_can_be_task_storage(self) -> None:
        workspace = self.root / "workspace"
        storage = self.root / "task"
        routed = RoutedSandbox(workspace, storage)

        update_plan(routed, ".task/plans/plan.md", "## Goal\n")

        self.assertTrue((storage / "plans" / "plan.md").is_file())
        self.assertFalse((workspace / "plans" / "plan.md").exists())

    def test_plan_tool_is_a_one_tool_set_bound_to_the_plan(self) -> None:
        toolset = plan_tool(self.sandbox, self.target)

        self.assertEqual(toolset.names, ("update_plan",))
        toolset.handlers["update_plan"](content="## Goal\n")
        self.assertTrue(self.path.is_file())


class FullAccessFileToolsTests(unittest.TestCase):
    """In full mode the same tools accept absolute paths and '..' anywhere."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.files = FileTools(self.base / "workspace", access_mode="full")

    def test_absolute_paths_round_trip(self) -> None:
        target = self.base / "outside" / "note.txt"

        self.files.write_file(str(target), "hello")

        self.assertEqual(self.files.read_file(str(target))["content"], "hello")

    def test_parent_traversal_is_allowed(self) -> None:
        self.files.write_file("../note.txt", "hello")

        self.assertTrue((self.base / "note.txt").is_file())

    def test_absolute_result_renders_as_an_absolute_path(self) -> None:
        self.files.write_file(str(self.base / "outside.txt"), "x")

        result = self.files.list_files(str(self.base))

        self.assertEqual(result["path"], str(self.base))

    def test_schema_advertises_absolute_paths(self) -> None:
        schema = {tool["function"]["name"]: tool for tool in self.files.tools}["read_file"]
        description = schema["function"]["parameters"]["properties"]["path"]["description"]

        self.assertIn("absolute", description)

    def test_limited_schema_stays_relative(self) -> None:
        limited = FileTools(self.base / "limited")
        schema = {tool["function"]["name"]: tool for tool in limited.tools}["read_file"]
        description = schema["function"]["parameters"]["properties"]["path"]["description"]

        self.assertNotIn("absolute", description)


if __name__ == "__main__":
    unittest.main()

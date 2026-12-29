"""Windows-aware filesystem, path and logging behavior.

Most cases run on every platform by forcing the Windows branch on; the ones that
need real Windows semantics (reparse points, Win32 name rules) skip elsewhere.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from core import fsutil, logging_setup, stdio
from tests import support
from tools.files import FileTools
from tools.files import router as files_router
from tools.files.paths import PathSandbox, check_windows_component, is_link
from tools.files.router import RoutedSandbox


class ReplaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_replace_overwrites_the_target(self) -> None:
        source, target = self.root / "a.tmp", self.root / "a.txt"
        source.write_bytes(b"new")
        target.write_bytes(b"old")

        fsutil.replace(source, target)

        self.assertEqual(target.read_bytes(), b"new")
        self.assertFalse(source.exists())

    def test_a_momentarily_locked_target_is_retried_on_windows(self) -> None:
        calls = {"count": 0}

        def flaky(source, target):
            calls["count"] += 1
            if calls["count"] < 3:
                raise PermissionError("locked")

        with mock.patch.object(fsutil, "_WINDOWS", True), \
                mock.patch.object(fsutil.os, "replace", side_effect=flaky), \
                mock.patch.object(fsutil.time, "sleep"):
            fsutil.replace("a", "b")

        self.assertEqual(calls["count"], 3)

    def test_a_target_that_stays_locked_eventually_raises(self) -> None:
        with mock.patch.object(fsutil, "_WINDOWS", True), \
                mock.patch.object(fsutil.os, "replace", side_effect=PermissionError("locked")) as replace, \
                mock.patch.object(fsutil.time, "sleep"):
            with self.assertRaises(PermissionError):
                fsutil.replace("a", "b")

        self.assertEqual(replace.call_count, fsutil._REPLACE_ATTEMPTS)

    def test_posix_does_not_retry(self) -> None:
        with mock.patch.object(fsutil, "_WINDOWS", False), \
                mock.patch.object(fsutil.os, "replace", side_effect=PermissionError("denied")) as replace:
            with self.assertRaises(PermissionError):
                fsutil.replace("a", "b")

        replace.assert_called_once()

    def test_a_non_permission_error_is_never_retried(self) -> None:
        with mock.patch.object(fsutil, "_WINDOWS", True), \
                mock.patch.object(fsutil.os, "replace", side_effect=OSError("disk full")) as replace:
            with self.assertRaises(OSError):
                fsutil.replace("a", "b")

        replace.assert_called_once()

    @unittest.skipUnless(support.IS_WINDOWS, "Windows read-only attribute")
    def test_rmtree_removes_read_only_files_on_windows(self) -> None:
        folder = self.root / "tree"
        folder.mkdir()
        locked = folder / "locked.txt"
        locked.write_text("x", encoding="utf-8")
        os.chmod(locked, 0o444)

        fsutil.rmtree(folder)

        self.assertFalse(folder.exists())


class Utf8StreamTests(unittest.TestCase):
    def test_a_windows_console_stream_is_switched_to_utf8_with_replacement(self) -> None:
        stream = mock.Mock()
        with mock.patch.object(stdio, "_WINDOWS", True), \
                mock.patch.object(stdio.sys, "stdout", stream), \
                mock.patch.object(stdio.sys, "stderr", io.StringIO()):
            stdio.use_utf8_streams()

        stream.reconfigure.assert_called_once_with(encoding="utf-8", errors="replace")

    def test_other_platforms_and_unconfigurable_streams_are_left_alone(self) -> None:
        stream = mock.Mock()
        with mock.patch.object(stdio, "_WINDOWS", False), \
                mock.patch.object(stdio.sys, "stdout", stream):
            stdio.use_utf8_streams()
        stream.reconfigure.assert_not_called()

        with mock.patch.object(stdio, "_WINDOWS", True), \
                mock.patch.object(stdio.sys, "stdout", io.StringIO()), \
                mock.patch.object(stdio.sys, "stderr", io.StringIO()):
            stdio.use_utf8_streams()  # StringIO cannot be reconfigured: must not raise

    def test_a_stream_that_refuses_reconfiguration_does_not_raise(self) -> None:
        stream = mock.Mock()
        stream.reconfigure.side_effect = ValueError("closed")
        with mock.patch.object(stdio, "_WINDOWS", True), \
                mock.patch.object(stdio.sys, "stdout", stream), \
                mock.patch.object(stdio.sys, "stderr", io.StringIO()):
            stdio.use_utf8_streams()


class TolerantRotationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "run.log"

    def _record(self, text: str) -> logging.LogRecord:
        return logging.LogRecord("t", logging.INFO, "", 0, text, (), None)

    def test_a_refused_rollover_keeps_logging_and_backs_off(self) -> None:
        handler = logging_setup._TolerantRotatingFileHandler(
            self.path, maxBytes=50, backupCount=1, encoding="utf-8"
        )
        self.addCleanup(handler.close)

        with mock.patch.object(
            logging.handlers.RotatingFileHandler, "doRollover", side_effect=PermissionError("in use")
        ) as rollover:
            for index in range(5):
                handler.emit(self._record(f"line {index} " + "x" * 40))

        self.assertEqual(rollover.call_count, 1, "a refused rollover must back off, not retry per record")
        content = self.path.read_text(encoding="utf-8")
        self.assertEqual(content.count("line "), 5)

    def test_the_windows_default_uses_the_tolerant_handler_and_posix_does_not(self) -> None:
        settings = support.settings(log_dir=self._tmp.name, log_file="")
        for flag, expected in (
            (True, logging_setup._TolerantRotatingFileHandler),
            (False, logging.handlers.RotatingFileHandler),
        ):
            with mock.patch.object(logging_setup, "_WINDOWS", flag):
                handler = logging_setup._file_handler(settings, logging.INFO)
            self.addCleanup(handler.close)
            self.assertIs(type(handler), expected)


class WindowsNameRuleTests(unittest.TestCase):
    """``check_windows_component`` is pure, so it is exercised on every platform."""

    def test_names_windows_would_reinterpret_are_rejected(self) -> None:
        for bad in ("a:stream", "NUL", "nul.txt", "COM1", "lpt9.log", "con", "name.", "name ", 'a"b', "a|b", "a?b", "a*b", "a<b", "tab\there", "CONOUT$"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                check_windows_component(bad)

    def test_ordinary_names_are_accepted(self) -> None:
        for good in ("notes.txt", ".task", ".gitignore", "a b.txt", "COM10", "console.log", "nul_device", "日本語.md", "a-b_c.d"):
            with self.subTest(name=good):
                check_windows_component(good)


class WindowsRoutingTests(unittest.TestCase):
    """The ``.task`` prefix accepts both separators and any case on Windows."""

    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.sandbox = RoutedSandbox(base / "workspace", base / "storage")

    def _route(self, raw: str):
        with mock.patch.object(files_router, "_WINDOWS", True):
            return self.sandbox._route(raw)

    def test_every_spelling_reaches_task_storage(self) -> None:
        for raw, rest in (
            (".task", "."),
            (".task/evidence/a.txt", "evidence/a.txt"),
            (".task\\evidence\\a.txt", "evidence/a.txt"),
            (".TASK\\Evidence/a.txt", "Evidence/a.txt"),
            (".Task//plans", "plans"),
        ):
            with self.subTest(raw=raw):
                target, sub = self._route(raw)
                self.assertIs(target, self.sandbox.task)
                self.assertEqual(sub, rest)

    def test_look_alikes_stay_in_the_workspace(self) -> None:
        for raw in (".tasks/x", ".task-old/x", "src\\.task\\x", "x/.task"):
            with self.subTest(raw=raw):
                target, sub = self._route(raw)
                self.assertIs(target, self.sandbox.workspace)
                self.assertEqual(sub, raw)

    def test_posix_keeps_the_exact_prefix_rule(self) -> None:
        with mock.patch.object(files_router, "_WINDOWS", False):
            self.assertIs(self.sandbox._route(".TASK/x")[0], self.sandbox.workspace)
            self.assertIs(self.sandbox._route(".task\\x")[0], self.sandbox.workspace)
            self.assertIs(self.sandbox._route(".task/x")[0], self.sandbox.task)


@unittest.skipUnless(support.IS_WINDOWS, "Win32 path semantics")
class WindowsSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "ws"
        self.files = FileTools(self.root)
        self.sandbox = PathSandbox(self.root)

    def test_anchored_and_drive_relative_paths_are_rejected(self) -> None:
        for raw in ("C:\\Windows\\win.ini", "C:win.ini", "\\\\server\\share\\x", "\\rooted", "/rooted", "\\\\?\\C:\\x", "\\\\.\\NUL"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.sandbox.resolve(raw)

    def test_trimmed_names_cannot_smuggle_a_traversal(self) -> None:
        for raw in (".. /x", "... /x", "a/.. /b", "a\\..\\b", "..\\x"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.sandbox.resolve(raw)

    def test_streams_and_devices_cannot_be_created(self) -> None:
        for raw in ("notes.txt:hidden", "nul", "dir/COM1.txt", "trailing."):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.files.write_file(raw, "x")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_backslash_paths_work_like_slash_paths(self) -> None:
        self.files.write_file("a/b.txt", "hello")

        self.assertEqual(self.files.read_file("a\\b.txt")["content"], "hello")

    def test_the_task_prefix_routes_with_backslashes(self) -> None:
        files = FileTools(self.root, Path(self._tmp.name) / "task-storage")

        files.write_file(".task\\evidence\\page.txt", "evidence")

        self.assertEqual(
            (Path(self._tmp.name) / "task-storage" / "evidence" / "page.txt").read_text(encoding="utf-8"),
            "evidence",
        )
        self.assertFalse((self.root / ".task").exists())


@unittest.skipUnless(support.IS_WINDOWS, "directory junctions")
class JunctionTests(unittest.TestCase):
    """Junctions need no privilege, unlike symlinks, so they are testable everywhere on Windows."""

    def setUp(self) -> None:
        self._tmp = support.temp_dir()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "ws"
        self.files = FileTools(self.root)
        self.outside = self.base / "outside"
        self.outside.mkdir()
        (self.outside / "secret.txt").write_text("secret", encoding="utf-8")
        self.junction = self.root / "link"
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(self.junction), str(self.outside)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            self.skipTest(f"cannot create a junction here: {result.stderr.strip()}")

    def test_a_junction_is_recognised_as_a_link(self) -> None:
        self.assertTrue(is_link(self.junction))
        self.assertFalse(is_link(self.root))
        self.assertFalse(is_link(self.outside / "secret.txt"))

    def test_the_sandbox_refuses_a_junction_that_leaves_the_root(self) -> None:
        with self.assertRaises(ValueError):
            self.files.read_file("link/secret.txt")

    def test_recursive_listing_and_search_do_not_follow_it(self) -> None:
        listing = self.files.list_files(".", recursive=True)
        names = [entry["path"] for entry in listing["entries"]]
        self.assertIn("link", names)
        self.assertNotIn("link/secret.txt", names)
        entry = next(entry for entry in listing["entries"] if entry["path"] == "link")
        self.assertEqual(entry["type"], "symlink")

        self.assertEqual(self.files.search_names("secret")["results"], [])
        self.assertEqual(self.files.search_content("secret")["results"], [])

    def test_deleting_an_in_root_junction_leaves_its_target_alone(self) -> None:
        inside = self.root / "real"
        inside.mkdir()
        (inside / "keep.txt").write_text("keep", encoding="utf-8")
        inner = self.root / "inner"
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(inner), str(inside)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        outcome = self.files.delete_path("inner", recursive=True)

        self.assertEqual(outcome["type"], "symlink")
        self.assertFalse(inner.exists())
        self.assertEqual((inside / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_a_junction_that_leaves_the_root_cannot_be_acted_on_through_the_tools(self) -> None:
        # Same rule as an escaping symlink: the path resolves outside, so it is refused.
        with self.assertRaises(ValueError):
            self.files.delete_path("link", recursive=True)
        self.assertEqual((self.outside / "secret.txt").read_text(encoding="utf-8"), "secret")


if __name__ == "__main__":
    unittest.main()

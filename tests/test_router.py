"""Routing sandbox tests: ``.task/`` isolates task storage from the shared workspace."""

from __future__ import annotations

import sys
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.files import FileTools  # noqa: E402
from tools.files.operations import delete_path, move_path, write_file  # noqa: E402
from tools.files.router import TASK_PREFIX, RoutedSandbox  # noqa: E402


class RoutedSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.workspace = root / "workspace"
        self.task = root / "task"
        self.sandbox = RoutedSandbox(self.workspace, self.task)

    def test_ordinary_paths_resolve_to_the_workspace(self) -> None:
        lexical, _ = self.sandbox.resolve("report.md")
        self.assertEqual(lexical, self.workspace.resolve() / "report.md")

    def test_task_prefix_resolves_to_task_storage(self) -> None:
        lexical, _ = self.sandbox.resolve(".task/plans/plan.md")
        self.assertEqual(lexical, self.task.resolve() / "plans" / "plan.md")

    def test_bare_task_prefix_resolves_to_the_task_root(self) -> None:
        lexical, _ = self.sandbox.resolve(TASK_PREFIX)
        self.assertEqual(lexical, self.task.resolve())

    def test_dot_task_alias_routes_to_storage(self) -> None:
        lexical, _ = self.sandbox.resolve("./.task/./plans/plan.md")
        self.assertEqual(lexical, self.task.resolve() / "plans" / "plan.md")

    @unittest.skipUnless(os.name == "nt", "Windows path spellings")
    def test_windows_task_spellings_and_unsafe_names(self) -> None:
        for spelling in (r".TASK\plans/plan.md", r".\.task\.\plans\plan.md"):
            lexical, _ = self.sandbox.resolve(spelling)
            self.assertEqual(lexical, self.task.resolve() / "plans" / "plan.md")
        for bad in (r"C:relative", r"\rooted", r"\\server\share", ".task/NUL.txt",
                    ".task/file:stream", ".task/name.", ".task/name ", r".task\..\escape"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                self.sandbox.resolve(bad)

    @unittest.skipUnless(os.name != "nt", "POSIX literal backslash")
    def test_posix_backslash_is_not_a_separator(self) -> None:
        lexical, _ = self.sandbox.resolve(r".task\file")
        self.assertEqual(lexical, self.workspace.resolve() / r".task\file")

    def test_a_name_that_only_starts_with_task_is_ordinary(self) -> None:
        lexical, _ = self.sandbox.resolve(".tasking/file.md")
        self.assertEqual(lexical, self.workspace.resolve() / ".tasking" / "file.md")

    def test_task_paths_render_with_the_logical_prefix(self) -> None:
        lexical, _ = self.sandbox.resolve(".task/evidence/fetch-a.md")
        self.assertEqual(self.sandbox.relative(lexical), ".task/evidence/fetch-a.md")
        self.assertEqual(self.sandbox.relative(self.task.resolve()), ".task")

    def test_workspace_paths_render_without_a_prefix(self) -> None:
        lexical, _ = self.sandbox.resolve("report.md")
        self.assertEqual(self.sandbox.relative(lexical), "report.md")

    def test_absolute_and_parent_paths_are_rejected(self) -> None:
        for bad in ("/etc/passwd", "../escape", ".task/../../escape"):
            with self.assertRaises(ValueError):
                self.sandbox.resolve(bad)

    def test_both_roots_are_protected_from_deletion(self) -> None:
        with self.assertRaises(ValueError):
            self.sandbox.require_not_root(self.workspace.resolve(), "delete")
        with self.assertRaises(ValueError):
            self.sandbox.require_not_root(self.task.resolve(), "delete")

    def test_listing_task_root_shows_only_exposed_directories(self) -> None:
        (self.task / "plans").mkdir(parents=True)
        (self.task / "evidence").mkdir()

        files = FileTools(self.workspace, task_root=self.task)
        listing = files.list_files(".task")

        names = {entry["path"] for entry in listing["entries"]}
        self.assertEqual(names, {".task/plans", ".task/evidence"})

    def test_runtime_is_not_reachable_through_task_storage(self) -> None:
        # Private state lives in a sibling directory, so .task/runtime cannot exist.
        (self.task / "evidence").mkdir(parents=True)
        files = FileTools(self.workspace, task_root=self.task)

        with self.assertRaises(FileNotFoundError):
            files.read_file(".task/runtime/journal.jsonl")


class CrossNamespaceMoveTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.workspace = root / "workspace"
        self.task = root / "task"
        self.sandbox = RoutedSandbox(self.workspace, self.task)
        (self.task / "evidence").mkdir(parents=True)
        write_file(self.sandbox, "report.md", "hi")

    def test_moving_a_workspace_file_into_task_storage_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            move_path(self.sandbox, "report.md", ".task/evidence/report.md")

    def test_moving_within_the_workspace_is_allowed(self) -> None:
        moved = move_path(self.sandbox, "report.md", "renamed.md")

        self.assertEqual(moved, {"source": "report.md", "destination": "renamed.md"})


class FullAccessRoutingTests(unittest.TestCase):
    """Full mode frees the workspace side but keeps .task/ storage confined."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.workspace = root / "workspace"
        self.task = root / "task"
        self.sandbox = RoutedSandbox(self.workspace, self.task, access_mode="full")

    def test_relative_paths_still_resolve_under_the_workspace(self) -> None:
        lexical, _ = self.sandbox.resolve("report.md")
        self.assertEqual(lexical, self.workspace.resolve() / "report.md")

    def test_absolute_paths_are_accepted(self) -> None:
        outside = Path(self._tmp.name) / "outside.txt"

        lexical, _ = self.sandbox.resolve(str(outside))

        self.assertEqual(lexical, outside)

    def test_parent_traversal_from_the_workspace_is_accepted(self) -> None:
        _, resolved = self.sandbox.resolve("../outside.txt")

        self.assertEqual(resolved, self.workspace.resolve().parent / "outside.txt")

    def test_resolved_root_alias_is_protected(self) -> None:
        lexical, _ = self.sandbox.resolve("../workspace")
        with self.assertRaises(ValueError):
            self.sandbox.require_not_root(lexical, "delete")

    def test_destructive_ancestors_of_either_root_are_protected(self) -> None:
        for path in ("..", str(self.workspace.parent), str(self.task)):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    delete_path(self.sandbox, path, recursive=True)
                with self.assertRaises(ValueError):
                    move_path(self.sandbox, path, str(self.workspace.parent / "moved"))
        self.assertTrue(self.workspace.is_dir())
        self.assertTrue(self.task.is_dir())

    @unittest.skipUnless(os.name == "nt", "Windows full-mode path guards")
    def test_full_mode_rejects_devices_streams_and_ambiguous_anchors(self) -> None:
        for path in (r"C:relative", r"\rooted", r"\\?\C:\file", r"\\.\NUL", "NUL.txt", "file:stream", "name.", "name "):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.sandbox.resolve(path)

    def test_task_link_labels_keep_the_link_identity(self) -> None:
        target = self.task / "target.txt"
        target.write_bytes(b"x")
        link = self.task / "link.txt"
        try:
            link.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        self.assertEqual(self.sandbox.relative(link), ".task/link.txt")
        result = delete_path(self.sandbox, ".task/link.txt")
        self.assertEqual(result["path"], ".task/link.txt")
        self.assertTrue(target.exists())

    def test_absolute_task_destination_is_still_task_namespace(self) -> None:
        with self.assertRaises(ValueError):
            self.sandbox.require_same_namespace(self.workspace / "file", self.task / "file")

    def test_task_storage_stays_confined(self) -> None:
        with self.assertRaises(ValueError):
            self.sandbox.resolve(".task/../../escape")

    def test_absolute_result_outside_the_roots_renders_absolute(self) -> None:
        outside = (Path(self._tmp.name) / "outside.txt").resolve()

        self.assertEqual(self.sandbox.relative(outside), str(outside))


@unittest.skipUnless(os.name == "nt", "Native Windows junctions")
class JunctionRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.workspace = self.base / "workspace"
        self.task = self.base / "task"
        self.outside = self.base / "outside"
        for path in (self.workspace, self.task, self.outside):
            path.mkdir()
        (self.outside / "secret.txt").write_bytes(b"secret")

    def junction(self, link: Path, target: Path) -> None:
        result = subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_task_junction_escape_is_confined_in_both_modes(self) -> None:
        self.junction(self.task / "escape", self.outside)
        for mode in ("full", "limited"):
            files = FileTools(self.workspace, task_root=self.task, access_mode=mode)
            for name, arguments in (
                ("read_file", {"path": r".TASK\escape\secret.txt"}),
                ("write_file", {"path": ".task/escape/new.txt", "content": "x"}),
                ("delete_path", {"path": ".task/escape", "recursive": True}),
                ("move_path", {"source": ".task/escape", "destination": ".task/moved"}),
            ):
                with self.subTest(mode=mode, tool=name), self.assertRaises(ValueError):
                    files.handlers[name](**arguments)
        self.assertEqual((self.outside / "secret.txt").read_bytes(), b"secret")

    def test_resolved_task_namespace_cannot_be_crossed_through_a_junction(self) -> None:
        (self.task / "plans").mkdir()
        (self.task / "plans/p.md").write_bytes(b"plan")
        self.junction(self.workspace / "alias", self.task / "plans")
        files = FileTools(self.workspace, task_root=self.task, access_mode="full")
        files.write_file("report.md", "report")
        with self.assertRaises(ValueError):
            files.move_path("report.md", "alias/report.md")
        with self.assertRaises(ValueError):
            files.move_path("alias/p.md", "p.md")
        self.assertEqual(files.read_file("alias/p.md")["content"], "plan")
        self.assertIn("alias", [entry["path"] for entry in files.list_files()["entries"]])
        limited = FileTools(self.workspace, task_root=self.task, access_mode="limited")
        with self.assertRaises(ValueError):
            limited.read_file("alias/p.md")
        result = files.delete_path("alias", recursive=True)
        self.assertEqual(result["path"], "alias")
        self.assertEqual((self.task / "plans/p.md").read_bytes(), b"plan")

    def test_junction_aliases_of_both_roots_are_protected(self) -> None:
        self.junction(self.workspace / "root-alias", self.workspace)
        self.junction(self.workspace / "task-alias", self.task)
        files = FileTools(self.workspace, task_root=self.task, access_mode="full")
        for path in ("root-alias", "task-alias"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                files.delete_path(path, recursive=True)


if __name__ == "__main__":
    unittest.main()

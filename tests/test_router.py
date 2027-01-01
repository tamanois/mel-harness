"""Routing sandbox tests: ``.task/`` isolates task storage from the shared workspace."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.files import FileTools  # noqa: E402
from tools.files.operations import move_path, write_file  # noqa: E402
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

    def test_absolute_path_inside_task_storage_resolves_there(self) -> None:
        target = (self.task / "evidence" / "fetch-a.md").resolve()

        lexical, resolved = self.sandbox.resolve(str(target))

        self.assertEqual(lexical, target)
        self.assertEqual(resolved, target)
        self.assertEqual(self.sandbox.relative(lexical), ".task/evidence/fetch-a.md")

    def test_absolute_task_path_symlink_escape_is_rejected(self) -> None:
        outside = Path(self._tmp.name) / "outside.md"
        outside.write_text("x", encoding="utf-8")
        (self.task / "evidence").mkdir(parents=True)
        link = self.task / "evidence" / "link.md"
        link.symlink_to(outside)

        with self.assertRaises(ValueError):
            self.sandbox.resolve(str(link))
        with self.assertRaises(ValueError):
            self.sandbox.resolve(".task/evidence/link.md")

    def test_limited_file_tools_accept_absolute_task_storage_paths(self) -> None:
        (self.task / "evidence").mkdir(parents=True)
        target = self.task / "evidence" / "a.md"
        target.write_text("hello", encoding="utf-8")
        files = FileTools(self.workspace, task_root=self.task)

        listing = files.list_files(str((self.task / "evidence").resolve()))
        read = files.read_file(str(target.resolve()))

        self.assertEqual(listing["entries"][0]["path"], ".task/evidence/a.md")
        self.assertEqual(read["path"], ".task/evidence/a.md")
        self.assertEqual(read["content"], "hello")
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

    def test_task_storage_stays_confined(self) -> None:
        with self.assertRaises(ValueError):
            self.sandbox.resolve(".task/../../escape")

    def test_absolute_result_outside_the_roots_renders_absolute(self) -> None:
        outside = (Path(self._tmp.name) / "outside.txt").resolve()

        self.assertEqual(self.sandbox.relative(outside), str(outside))


if __name__ == "__main__":
    unittest.main()

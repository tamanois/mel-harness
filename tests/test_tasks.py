"""Task identity resolution: shared workspace + per-task storage/runtime layout."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from agents.evidence import EvidenceSink
from agents.journal import Journal
from agents.memory import MemoryStore
from agents.tasks import bind_workspace, resolve_task, resolve_workspace, runtime_relative
from core.config import Settings
from tools.files import FileTools
from tools.files.operations import write_file
from tools.files.paths import PathSandbox


def _settings(agent_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "api_key": "none",
        "model_name": "test-model",
        "llm_agent_dir": agent_dir,
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


class ResolveTaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"

    def test_new_task_creates_storage_runtime_and_shared_workspace(self) -> None:
        layout = resolve_task(_settings(self.container), "Find cheap stocks")

        self.assertTrue(layout.storage.is_dir())
        self.assertTrue(layout.runtime.is_dir())
        self.assertTrue(layout.workspace.is_dir())
        self.assertEqual(layout.container, self.container)
        self.assertEqual(layout.workspace, self.container / "shared_workspace")
        self.assertEqual(layout.storage, self.container / "tasks" / layout.task_id / "storage")
        self.assertEqual(layout.runtime, self.container / "tasks" / layout.task_id / "runtime")

    def test_task_id_puts_the_timestamp_first(self) -> None:
        layout = resolve_task(
            _settings(self.container), "find", now=datetime(2026, 2, 3, 4, 5, 6)
        )

        self.assertTrue(layout.task_id.startswith("2026-02-03-040506-"))
        self.assertTrue(layout.task_id.endswith("-find"))

    def test_two_new_runs_get_distinct_tasks(self) -> None:
        first = resolve_task(
            _settings(self.container), "same goal", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        second = resolve_task(
            _settings(self.container), "same goal", now=datetime(2026, 1, 1, 10, 0, 1)
        )

        self.assertNotEqual(first.task_id, second.task_id)
        self.assertNotEqual(first.storage, second.storage)
        self.assertEqual(first.workspace, second.workspace)

    def test_resume_picks_the_latest_task_by_time(self) -> None:
        first = resolve_task(
            _settings(self.container), "zzz", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        second = resolve_task(
            _settings(self.container), "aaa", now=datetime(2026, 1, 1, 10, 0, 1)
        )
        resumed = resolve_task(_settings(self.container), "ignored", resume=True)

        self.assertEqual(resumed.task_id, second.task_id)
        self.assertEqual(resumed.storage, second.storage)

    def test_resume_with_a_specific_id(self) -> None:
        first = resolve_task(
            _settings(self.container), "alpha", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        resolve_task(_settings(self.container), "beta", now=datetime(2026, 1, 1, 10, 0, 1))
        resumed = resolve_task(
            _settings(self.container), "ignored", resume=True, task_id=first.task_id
        )

        self.assertEqual(resumed.task_id, first.task_id)

    def test_resume_with_no_previous_task_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_task(_settings(self.container), "goal", resume=True)

    def test_resume_with_an_unknown_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_task(_settings(self.container), "goal", resume=True, task_id="missing")

    def test_task_id_without_resume_has_no_effect(self) -> None:
        first = resolve_task(
            _settings(self.container), "alpha", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        ignored = resolve_task(
            _settings(self.container),
            "alpha",
            task_id=first.task_id,
            now=datetime(2026, 1, 1, 10, 0, 1),
        )

        # Without --resume a new task is always created, even when a task id is passed.
        self.assertNotEqual(ignored.task_id, first.task_id)

    def test_resume_prefers_the_explicit_id_over_the_latest(self) -> None:
        first = resolve_task(
            _settings(self.container), "alpha", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        resolve_task(_settings(self.container), "beta", now=datetime(2026, 1, 1, 10, 0, 1))
        resumed = resolve_task(
            _settings(self.container), "ignored", resume=True, task_id=first.task_id
        )

        self.assertEqual(resumed.task_id, first.task_id)


class BindWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"

    def test_bind_workspace_rebinds_llm_agent_dir_to_the_shared_workspace(self) -> None:
        settings = _settings(self.container)
        layout = resolve_task(settings, "goal")

        bound = bind_workspace(settings, layout)

        self.assertEqual(bound.llm_agent_dir, layout.workspace)
        self.assertEqual(bound.llm_agent_dir, self.container / "shared_workspace")
        self.assertNotEqual(bound.llm_agent_dir, layout.storage)
        self.assertEqual(bound.llm_agent_workspace, settings.llm_agent_workspace)
        self.assertEqual(bound.llm_agent_plan_mode, settings.llm_agent_plan_mode)
        self.assertEqual(bound.model_name, settings.model_name)
        self.assertIsNot(bound, settings)

    def test_runtime_relative_joins_parts_under_the_runtime(self) -> None:
        layout = resolve_task(_settings(self.container), "goal")

        self.assertEqual(runtime_relative(layout, "memory"), f"tasks/{layout.task_id}/runtime/memory")
        self.assertEqual(
            runtime_relative(layout, "journal"), f"tasks/{layout.task_id}/runtime/journal"
        )
        self.assertEqual(runtime_relative(layout), f"tasks/{layout.task_id}/runtime")


class ColdStartTests(unittest.TestCase):
    """A gitignored ``agent_dir`` is absent on a fresh checkout: every writer must mkdir."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"  # deliberately not created

    def test_cold_start_creates_every_directory_writers_need(self) -> None:
        settings = _settings(self.container)
        self.assertFalse(self.container.exists())

        layout = resolve_task(settings, "cold start")
        workspace = bind_workspace(settings, layout)

        # Planner-style plan write through .task/, evidence write-through, then runtime stores.
        files = FileTools(workspace.llm_agent_dir, task_root=layout.storage)
        write_file(files.sandbox, ".task/plans/plan-x.md", "# plan\n")
        EvidenceSink(files.task_sandbox, workspace.llm_agent_evidence_dir).persist("fetch", "hi")

        container_sandbox = PathSandbox(settings.llm_agent_dir)
        MemoryStore(container_sandbox, runtime_relative(layout, "memory")).record("finding", "x")
        Journal(container_sandbox, runtime_relative(layout, "journal")).append({"role": "user"})

        self.assertTrue((layout.storage / "plans" / "plan-x.md").is_file())
        self.assertTrue((layout.storage / workspace.llm_agent_evidence_dir).is_dir())
        self.assertFalse((layout.workspace / "plans").exists())
        self.assertTrue((layout.runtime / "memory" / "records.jsonl").is_file())
        self.assertTrue((layout.runtime / "journal").is_dir())


class ResolveWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"

    def test_default_resolves_under_the_container(self) -> None:
        self.assertEqual(
            resolve_workspace(_settings(self.container)),
            (self.container / "shared_workspace").resolve(),
        )

    def test_absolute_workspace_is_used_as_is(self) -> None:
        external = Path(self._tmp.name) / "external_ws"
        settings = _settings(self.container, llm_agent_workspace=str(external))

        self.assertEqual(resolve_workspace(settings), external.resolve())

    def test_relative_workspace_resolves_under_the_container(self) -> None:
        settings = _settings(self.container, llm_agent_workspace="my_ws")

        self.assertEqual(resolve_workspace(settings), (self.container / "my_ws").resolve())


class SharedWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"

    def test_tasks_share_one_workspace_and_keep_separate_storage(self) -> None:
        settings = _settings(self.container)
        first = resolve_task(settings, "first")
        second = resolve_task(settings, "second")

        self.assertEqual(first.workspace, second.workspace)
        self.assertNotEqual(first.storage, second.storage)

    def test_workspace_files_survive_between_tasks(self) -> None:
        settings = _settings(self.container)
        first = resolve_task(settings, "first")
        write_file(FileTools(first.workspace).sandbox, "report.md", "shared\n")

        second = resolve_task(settings, "second")
        files = FileTools(second.workspace)

        self.assertEqual(files.read_file("report.md")["content"], "shared")
        # Task storage is a sibling of the shared workspace, not inside it.
        self.assertFalse((second.workspace / ".task").exists())

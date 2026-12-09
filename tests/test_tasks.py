"""Task identity resolution: shared workspace + per-task storage/runtime layout."""

from __future__ import annotations

import dataclasses
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from agents.evidence import EvidenceSink
from agents.journal import Journal
from agents.memory import MemoryStore
from agents.tasks import (
    bind_plan_to_manifest,
    bind_workspace,
    manifest_path,
    read_task_manifest,
    resolve_task,
    resolve_workspace,
    runs_dir,
    runtime_relative,
    update_task_manifest,
    write_task_manifest,
)
from core.config import Settings
from tools.files import FileTools
from tools.files.operations import write_file
from tools.files.paths import PathSandbox


def _settings(agent_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "api_key": "none",
        "model_name": "test-model",
        "llm_agent_dir": agent_dir,
        "llm_agent_access_mode": "limited",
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
        self.assertEqual(layout.workspace, self.container / "shared-workspace")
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

    def test_resume_rejects_unsafe_single_component_ids(self) -> None:
        for task_id in ("..", ".", "../escape", r"..\escape", "C:relative", "/root",
                        "NUL.txt", "name.", "name ", "task:stream"):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                resolve_task(_settings(self.container), "", resume=True, task_id=task_id)
        self.assertFalse(self.container.exists())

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


class TaskManifestTests(unittest.TestCase):
    """The task id and goal live in the manifest, not only in the directory name."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.container = Path(self._tmp.name) / "agent_dir"

    def test_a_new_task_records_its_goal_in_the_manifest(self) -> None:
        layout = resolve_task(_settings(self.container), "Find cheap stocks", goal_source="cli")

        manifest = read_task_manifest(layout)

        assert manifest is not None
        self.assertEqual(manifest.task_id, layout.task_id)
        self.assertEqual(manifest.goal, "Find cheap stocks")
        self.assertEqual(manifest.goal_source, "cli")
        self.assertEqual(manifest.workspace, str(layout.workspace))
        self.assertFalse(manifest.backfilled)
        self.assertTrue(manifest_path(layout).is_file())

    def test_failed_manifest_replace_keeps_original_and_cleans_temporary(self) -> None:
        layout = resolve_task(_settings(self.container), "original")
        target = manifest_path(layout)
        original = target.read_bytes()
        manifest = read_task_manifest(layout)
        assert manifest is not None
        with mock.patch("tools.files.operations.os.replace", side_effect=OSError("sharing violation")):
            self.assertIsNone(write_task_manifest(layout, dataclasses.replace(manifest, goal="new")))
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_resume_keeps_the_original_goal_and_appends_an_amendment(self) -> None:
        first = resolve_task(
            _settings(self.container), "original goal", now=datetime(2026, 1, 1, 10, 0, 0)
        )

        resolve_task(
            _settings(self.container),
            "amended goal",
            resume=True,
            task_id=first.task_id,
        )

        manifest = read_task_manifest(first)
        assert manifest is not None
        self.assertEqual(manifest.goal, "original goal")
        self.assertEqual(manifest.goal_amendments, ("amended goal",))

    def test_resume_without_a_goal_keeps_the_recorded_one(self) -> None:
        first = resolve_task(_settings(self.container), "original goal")

        resolve_task(_settings(self.container), "", resume=True, task_id=first.task_id)

        manifest = read_task_manifest(first)
        assert manifest is not None
        self.assertEqual(manifest.goal, "original goal")

    def test_a_legacy_task_is_backfilled_without_losing_its_id(self) -> None:
        legacy_id = "2026-01-01-000000-legacy"
        legacy = self.container / "tasks" / legacy_id
        (legacy / "storage").mkdir(parents=True)
        (legacy / "runtime").mkdir()

        resumed = resolve_task(
            _settings(self.container), "", resume=True, task_id=legacy_id, goal_source="resume"
        )

        manifest = read_task_manifest(resumed)
        assert manifest is not None
        self.assertTrue(manifest.backfilled)
        self.assertEqual(manifest.task_id, legacy_id)
        self.assertEqual(manifest.slug, "legacy")
        self.assertTrue(manifest.created_at.startswith("2026-01-01T00:00:00"))

    def test_binding_a_plan_updates_the_manifest(self) -> None:
        layout = resolve_task(_settings(self.container), "goal")

        bind_plan_to_manifest(layout, ".task/plans/p.md", ".task/plans/p.state.md")

        manifest = read_task_manifest(layout)
        assert manifest is not None
        self.assertEqual(manifest.plan_file, ".task/plans/p.md")
        self.assertEqual(manifest.plan_state, ".task/plans/p.state.md")

    def test_resume_latest_prefers_the_most_recently_updated_task(self) -> None:
        older = resolve_task(
            _settings(self.container), "older", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        resolve_task(_settings(self.container), "newer", now=datetime(2026, 1, 1, 10, 0, 1))
        manifest = read_task_manifest(older)
        assert manifest is not None

        write_task_manifest(
            older,
            dataclasses.replace(manifest, updated_at="2099-01-01T00:00:00+00:00"),
        )

        resumed = resolve_task(_settings(self.container), "", resume=True)

        self.assertEqual(resumed.task_id, older.task_id)

    def test_update_task_manifest_records_the_latest_run(self) -> None:
        layout = resolve_task(_settings(self.container), "goal")

        update_task_manifest(layout, latest_run="abc123")

        manifest = read_task_manifest(layout)
        assert manifest is not None
        self.assertEqual(manifest.latest_run, "abc123")

    def test_two_runs_in_the_same_second_get_distinct_task_ids(self) -> None:
        first = resolve_task(
            _settings(self.container), "same goal", now=datetime(2026, 1, 1, 10, 0, 0)
        )
        second = resolve_task(
            _settings(self.container), "same goal", now=datetime(2026, 1, 1, 10, 0, 0)
        )

        self.assertNotEqual(first.task_id, second.task_id)
        self.assertTrue(second.task_id.endswith("-2"))
        self.assertEqual(runs_dir(first), first.runtime / "runs")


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
        self.assertEqual(bound.llm_agent_dir, self.container / "shared-workspace")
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
            (self.container / "shared-workspace").resolve(),
        )

    def test_absolute_workspace_is_used_as_is(self) -> None:
        external = Path(self._tmp.name) / "external_ws"
        settings = _settings(self.container, llm_agent_workspace=str(external))

        self.assertEqual(resolve_workspace(settings), external.resolve())

    def test_relative_workspace_resolves_under_the_container(self) -> None:
        settings = _settings(self.container, llm_agent_workspace="my_ws")

        self.assertEqual(resolve_workspace(settings), (self.container / "my_ws").resolve())

    def test_full_mode_defaults_to_mel_workspace(self) -> None:
        settings = _settings(self.container, llm_agent_access_mode="full")

        self.assertEqual(
            resolve_workspace(settings), Path("~/mel-workspace").expanduser().resolve()
        )

    def test_explicit_workspace_wins_in_full_mode(self) -> None:
        external = Path(self._tmp.name) / "external_ws"
        settings = _settings(
            self.container,
            llm_agent_access_mode="full",
            llm_agent_workspace=str(external),
        )

        self.assertEqual(resolve_workspace(settings), external.resolve())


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

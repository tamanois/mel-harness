"""The web app: auth, run lifecycle endpoints, SSE, settings, sessions and transcript. No network."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import quote

from fastapi.testclient import TestClient

from agents import checkpoint
from core.config import Settings
from tests import support
from tools.execution.jobs import KEEP_MARKER
from web import app as web_app
from web import events, settings_store


class _FakeWorker:
    """Stands in for ``AgentWorker``: scripted events, recorded commands."""

    def __init__(self, scripted_events: list[dict[str, Any]] | None = None) -> None:
        self._events = list(scripted_events or [])
        self._drained = False
        self.posted: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.terminated = False
        self._alive = True
        #: ``resolve_approval`` responses the fake returns (the default lands).
        self.approval_response: dict[str, Any] = {"result": {"ok": True}}

    @property
    def alive(self) -> bool:
        return self._alive

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        self.requests.append((method, dict(params or {})))
        if method == "resolve_approval":
            return self.approval_response
        return {"result": {"started": True}}

    def post(self, method: str, params: dict[str, Any] | None = None) -> int:
        self.posted.append((method, dict(params or {})))
        return 1

    def poll(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        if self._drained:
            # Mirror the real worker's blocking poll, so the server's pump thread
            # parks instead of spinning when a test's fake stays alive.
            if timeout:
                time.sleep(timeout)
            return []
        self._drained = True
        self._alive = False
        return self._events

    def terminate(self, grace: float = 5.0) -> None:
        self.terminated = True
        self._alive = False


class _LiveWorker(_FakeWorker):
    """Drains its scripted events once but stays alive, so a task stays "live"."""

    def poll(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        if self._drained:
            if timeout:
                time.sleep(timeout)
            return []
        self._drained = True
        return self._events


def _settings(agent_dir: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "api_key": "none",
        "model_name": "test-model",
        "llm_agent_dir": agent_dir,
        "log_dir": "",
        "browser_mcp_command": "",
        "computer_mcp_command": "",
    }
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return support.settings(**values)


class _AppTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _client(self, settings: Settings, worker: _FakeWorker | None = None) -> TestClient:
        worker = worker if worker is not None else _FakeWorker()
        self.worker = worker
        patcher = mock.patch.object(web_app.AgentWorker, "spawn", return_value=worker)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = TestClient(web_app.create_app(settings))
        self.addCleanup(client.close)
        # End the fake's liveness after the test so the server's background threads
        # (event pump, stop escalation) exit instead of outliving the test.
        self.addCleanup(lambda: setattr(worker, "_alive", False))
        return client


class AuthTests(_AppTestCase):
    def test_a_token_rejects_missing_and_wrong_credentials(self):
        client = self._client(_settings(self.agent_dir, web_auth_token="secret"))
        self.assertEqual(client.get("/api/runs").status_code, 401)
        self.assertEqual(
            client.get("/api/runs", headers={"Authorization": "Bearer wrong"}).status_code, 401
        )

    def test_the_right_token_is_accepted(self):
        client = self._client(_settings(self.agent_dir, web_auth_token="secret"))
        response = client.get("/api/runs", headers={"Authorization": "Bearer secret"})
        self.assertEqual(response.status_code, 200)


class RunEndpointTests(_AppTestCase):
    def test_a_run_needs_a_goal_or_resume(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.post("/api/runs", json={"goal": "  "}).status_code, 400)

    def test_review_only_needs_no_goal(self):
        client = self._client(_settings(self.agent_dir))
        response = client.post("/api/runs", json={"goal": "", "review_only": True})
        self.assertEqual(response.status_code, 201)
        params = self.worker.requests[0][1]
        self.assertTrue(params["review_only"])

    def test_an_unknown_autonomy_override_is_a_422(self):
        client = self._client(_settings(self.agent_dir))
        for body in (
            {"goal": "g", "exec_mode": "yolo"},
            {"goal": "g", "plan_mode": "sometimes"},
            {"goal": "g", "task_reviewer_mode": "vibes"},
        ):
            self.assertEqual(client.post("/api/runs", json=body).status_code, 422)

    def test_valid_overrides_reach_the_worker(self):
        client = self._client(_settings(self.agent_dir))
        response = client.post(
            "/api/runs",
            json={"goal": "g", "exec_mode": "dangerous", "plan_mode": "off"},
        )
        self.assertEqual(response.status_code, 201)
        params = self.worker.requests[0][1]
        self.assertEqual(
            params["overrides"],
            {"llm_agent_exec_mode": "dangerous", "llm_agent_plan_mode": "off"},
        )

    def test_creating_a_run_spawns_a_worker_and_dispatches_run(self):
        client = self._client(_settings(self.agent_dir))
        response = client.post("/api/runs", json={"goal": "do the thing"})
        self.assertEqual(response.status_code, 201)
        worker_id = response.json()["worker_id"]
        self.assertEqual(
            self.worker.requests,
            [
                (
                    "run",
                    {
                        "goal": "do the thing",
                        "task_id": "",
                        "resume": False,
                        "replan": False,
                        "review_only": False,
                        "attachments": [],
                        "overrides": {},
                    },
                )
            ],
        )
        self.assertEqual(len(client.get("/api/runs").json()), 1)

    def test_a_retried_create_with_the_same_idempotency_key_returns_the_same_run(self):
        client = self._client(_settings(self.agent_dir))
        headers = {"Idempotency-Key": "create-1"}
        first = client.post("/api/runs", json={"goal": "g"}, headers=headers)
        second = client.post("/api/runs", json={"goal": "g"}, headers=headers)
        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)
        self.assertEqual(first.json()["worker_id"], second.json()["worker_id"])
        self.assertEqual(len(self.worker.requests), 1)
        # A different key is a fresh submission.
        third = client.post(
            "/api/runs", json={"goal": "g"}, headers={"Idempotency-Key": "create-2"}
        )
        self.assertNotEqual(third.json()["worker_id"], first.json()["worker_id"])
        self.assertEqual(len(self.worker.requests), 2)

    def test_a_retried_inject_with_the_same_idempotency_key_reaches_the_worker_once(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        worker._alive = True
        worker._drained = True
        headers = {"Idempotency-Key": "msg-1"}
        first = client.post(
            f"/api/runs/{worker_id}/messages", json={"text": "more"}, headers=headers
        )
        second = client.post(
            f"/api/runs/{worker_id}/messages", json={"text": "more"}, headers=headers
        )
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual([m for m, _ in worker.posted if m == "inject"], ["inject"])
        # Without a key every send still lands.
        client.post(f"/api/runs/{worker_id}/messages", json={"text": "more"})
        client.post(f"/api/runs/{worker_id}/messages", json={"text": "more"})
        self.assertEqual(len([m for m, _ in worker.posted if m == "inject"]), 3)

    def test_commands_reach_a_live_worker(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        # keep the fake alive across commands
        worker._alive = True
        worker._drained = True
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        self.assertEqual(client.post(f"/api/runs/{worker_id}/pause").status_code, 200)
        self.assertEqual(
            client.post(f"/api/runs/{worker_id}/messages", json={"text": "more"}).status_code, 200
        )
        self.assertEqual(client.post(f"/api/runs/{worker_id}/stop").status_code, 200)

    def test_an_empty_message_is_rejected(self):
        client = self._client(_settings(self.agent_dir))
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        self.assertEqual(
            client.post(f"/api/runs/{worker_id}/messages", json={"text": " "}).status_code, 400
        )

    def test_an_approval_decision_reaches_the_worker(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        worker._alive = True
        worker._drained = True
        response = client.post(
            f"/api/runs/{worker_id}/approvals", json={"nonce": "ab12", "decision": "approved"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.worker.requests[-1], ("resolve_approval", {"nonce": "ab12", "decision": "approved"})
        )

    def test_a_bad_approval_request_is_rejected(self):
        client = self._client(_settings(self.agent_dir))
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        self.assertEqual(
            client.post(f"/api/runs/{worker_id}/approvals", json={"nonce": "", "decision": "no"}).status_code,
            400,
        )
        self.assertEqual(
            client.post(f"/api/runs/{worker_id}/approvals", json={"nonce": "ab", "decision": "hmm"}).status_code,
            400,
        )

    def test_an_unknown_approval_nonce_is_a_404(self):
        worker = _FakeWorker()
        worker.approval_response = {"error": "unknown approval nonce"}
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        # Keep the fake alive so the endpoint reaches the worker, not the 409.
        worker._alive = True
        worker._drained = True
        response = client.post(
            f"/api/runs/{worker_id}/approvals", json={"nonce": "deadbeef", "decision": "denied"}
        )
        self.assertEqual(response.status_code, 404)

    def test_delete_terminates_and_removes_the_run(self):
        client = self._client(_settings(self.agent_dir))
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        self.assertTrue(client.delete(f"/api/runs/{worker_id}").json()["ok"])
        self.assertTrue(self.worker.terminated)
        self.assertEqual(client.get("/api/runs").json(), [])


class SettingsAndHistoryTests(_AppTestCase):
    def test_every_editable_field_is_helped_curated_and_correctly_flagged(self):
        # Metadata contract for the settings page: every editable field exists
        # on Settings, carries a plain-language help text, choice fields explain
        # every one of their options, numeric hints stay optional, and only the
        # host/port rebind truly needs a server restart.
        fields = settings_store.EDITABLE_FIELDS
        self.assertTrue(fields)
        base = support.settings()
        for spec in fields:
            self.assertTrue(hasattr(base, spec.name), spec.name)
            self.assertTrue(spec.help, f"{spec.name} has no help")
            self.assertTrue(spec.label, f"{spec.name} has no label")
            self.assertIn(spec.group, settings_store.GROUPS)
            if spec.kind == "choice":
                self.assertEqual(
                    {value for value, _ in spec.option_help},
                    set(spec.options),
                    f"{spec.name} option_help does not cover its options",
                )
            self.assertTrue(spec.restart is (spec.name in {"web_host", "web_port"}), spec.name)

    def test_every_editable_field_belongs_to_one_section(self):
        names = [spec.name for spec in settings_store.EDITABLE_FIELDS]
        mapped = [
            name
            for entries in settings_store.SETTINGS_SECTIONS.values()
            for _, group_names in entries
            for name in group_names
        ]
        self.assertEqual(sorted(mapped), sorted(names))
        self.assertEqual(len(mapped), len(set(mapped)))
        self.assertEqual(set(settings_store.SETTINGS_SECTIONS), set(settings_store.GROUPS))
        for spec in settings_store.EDITABLE_FIELDS:
            sections = {
                section
                for section, _ in settings_store.SETTINGS_SECTIONS[spec.group]
            }
            self.assertIn(settings_store.SECTION_BY_FIELD[spec.name], sections, spec.name)

    def test_settings_describe_the_editable_surface_and_hide_secrets(self):
        client = self._client(_settings(self.agent_dir, web_auth_token="secret"))
        payload = client.get("/api/settings", headers={"Authorization": "Bearer secret"}).json()
        fields = {field["name"]: field for field in payload["fields"]}
        self.assertEqual(fields["model_name"]["value"], "test-model")
        # Secret fields never carry a value; "none" is the unset sentinel.
        self.assertNotIn("value", payload.get("secrets", {}))
        self.assertFalse(fields["api_key"]["value_set"])
        self.assertTrue(fields["web_auth_token"]["value_set"])
        self.assertEqual(fields["api_key"]["value"], "")

    def test_patching_settings_validates_persists_and_applies(self):
        with tempfile.TemporaryDirectory() as overlay_dir:
            previous_cwd = os.getcwd()
            os.chdir(overlay_dir)
            try:
                client = self._client(_settings(self.agent_dir, web_auth_token="secret"))
                headers = {"Authorization": "Bearer secret"}
                response = client.patch(
                    "/api/settings", json={"values": {"model_name": "new-model"}}, headers=headers
                )
                self.assertEqual(response.status_code, 200)
                overlay = json.loads((Path(overlay_dir) / ".web-settings.json").read_text())
                self.assertEqual(overlay["model_name"], "new-model")
                # The invalid value is refused and changes nothing.
                bad = client.patch(
                    "/api/settings", json={"values": {"web_port": "not-a-port"}}, headers=headers
                )
                self.assertEqual(bad.status_code, 422)
                unknown = client.patch(
                    "/api/settings", json={"values": {"nope": "1"}}, headers=headers
                )
                self.assertEqual(unknown.status_code, 422)
            finally:
                os.chdir(previous_cwd)

    def test_sessions_and_the_merged_transcript_read_the_task_runtime(self):
        agent_dir = self.agent_dir
        runtime = agent_dir / "tasks" / "task-1" / "runtime"
        runs = runtime / "runs"
        runs.mkdir(parents=True)
        (runtime / "task.json").write_text(
            json.dumps({"task_id": "task-1", "goal": "g", "created_at": "", "updated_at": ""}),
            encoding="utf-8",
        )
        (runs / "run-1.json").write_text(
            json.dumps(
                {
                    "run_id": "run-1",
                    "task_id": "task-1",
                    "label": "web",
                    "prompt": "the goal",
                    "status": "completed",
                    "started_at": "2026-12-22T12:00:00",
                }
            ),
            encoding="utf-8",
        )
        journal = runtime / "journal"
        journal.mkdir()
        (journal / "journal-run-1.jsonl").write_text(
            '{"type":"run_start","run_id":"run-1","ts":"2026-12-22T12:00:00"}\n'
            '{"role":"user","content":"hi"}\n'
            '{"role":"assistant","content":"there"}\n'
            '{"type":"run_end","run_id":"run-1","status":"completed"}\n',
            encoding="utf-8",
        )
        client = self._client(_settings(agent_dir))
        sessions = client.get("/api/tasks/task-1/sessions").json()
        self.assertEqual(sessions[0]["run_id"], "run-1")
        self.assertEqual(sessions[0]["status"], "completed")
        transcript = client.get("/api/tasks/task-1/transcript").json()
        self.assertEqual(
            [message["role"] for message in transcript["messages"]], ["user", "assistant"]
        )
        self.assertEqual(transcript["messages"][0]["run_id"], "run-1")
        self.assertEqual(transcript["runs"][0]["run_id"], "run-1")
        self.assertEqual(transcript["runs"][0]["status"], "completed")
        self.assertFalse(transcript["legacy"])

    def test_the_transcript_merges_runs_but_legacy_tasks_keep_the_latest_only(self):
        agent_dir = self.agent_dir
        journal = agent_dir / "tasks" / "task-2" / "runtime" / "journal"
        journal.mkdir(parents=True)
        for run_id, word in (("run-1", "first"), ("run-2", "second")):
            (journal / f"journal-{run_id}.jsonl").write_text(
                f'{{"type":"run_start","run_id":"{run_id}"}}\n'
                f'{{"role":"user","content":"{word} goal"}}\n'
                f'{{"role":"assistant","content":"{word} answer"}}\n'
                f'{{"type":"run_end","run_id":"{run_id}","status":"completed"}}\n',
                encoding="utf-8",
            )
        client = self._client(_settings(agent_dir))
        # No context pointer: a pre-checkpoint task serves only its newest run.
        legacy = client.get("/api/tasks/task-2/transcript").json()
        self.assertTrue(legacy["legacy"])
        self.assertEqual(
            [message["content"] for message in legacy["messages"]],
            ["second goal", "second answer"],
        )
        # With a pointer, every run is one conversation, oldest first.
        (agent_dir / "tasks" / "task-2" / "runtime" / "context.json").write_text(
            json.dumps({"run_id": "run-2", "status": "completed"}), encoding="utf-8"
        )
        merged = client.get("/api/tasks/task-2/transcript").json()
        self.assertFalse(merged["legacy"])
        self.assertEqual(
            [message["content"] for message in merged["messages"]],
            ["first goal", "first answer", "second goal", "second answer"],
        )

    def test_the_transcript_orders_runs_by_start_time_not_file_name(self):
        journal = self.agent_dir / "tasks" / "task-order" / "runtime" / "journal"
        journal.mkdir(parents=True)
        # Files are named by run id (hex), so aa sorts first though it ran later.
        for run_id, ts, word in (
            ("zz-run", "2026-12-22T10:00:00.000", "older"),
            ("aa-run", "2026-12-22T11:00:00.000", "newer"),
        ):
            (journal / f"journal-{run_id}.jsonl").write_text(
                f'{{"type":"run_start","run_id":"{run_id}","ts":"{ts}"}}\n'
                f'{{"role":"user","content":"{word} goal"}}\n'
                f'{{"role":"assistant","content":"{word} answer"}}\n'
                f'{{"type":"run_end","run_id":"{run_id}","status":"completed"}}\n',
                encoding="utf-8",
            )
        (self.agent_dir / "tasks" / "task-order" / "runtime" / "context.json").write_text(
            json.dumps({"run_id": "aa-run", "status": "completed"}), encoding="utf-8"
        )
        client = self._client(_settings(self.agent_dir))
        merged = client.get("/api/tasks/task-order/transcript").json()
        self.assertEqual(
            [message["content"] for message in merged["messages"]],
            ["older goal", "older answer", "newer goal", "newer answer"],
        )
        self.assertEqual([run["run_id"] for run in merged["runs"]], ["zz-run", "aa-run"])

    def test_large_json_responses_are_gzipped_on_request(self):
        client = self._client(_settings(self.agent_dir))
        plain = client.get("/api/settings", headers={"Accept-Encoding": "identity"})
        self.assertIsNone(plain.headers.get("content-encoding"))
        compressed = client.get("/api/settings", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(compressed.headers.get("content-encoding"), "gzip")
        self.assertIn("fields", compressed.json())

    def test_the_transcript_endpoint_pages_backwards_with_a_before_cursor(self):
        journal = self.agent_dir / "tasks" / "task-pages" / "runtime" / "journal"
        journal.mkdir(parents=True)
        lines = ['{"type":"run_start","run_id":"run-1","ts":"2026-12-22T12:00:00"}']
        for index in range(5):
            lines.append(json.dumps({"role": "user", "content": f"m{index}"}))
        lines.append('{"type":"run_end","run_id":"run-1","status":"completed"}')
        (journal / "journal-run-1.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        client = self._client(_settings(self.agent_dir))

        first = client.get("/api/tasks/task-pages/transcript?limit=2").json()
        self.assertEqual([m["content"] for m in first["messages"]], ["m3", "m4"])
        self.assertTrue(first["has_more"])
        self.assertEqual(first["next_before"], "run-1:3")

        second = client.get(
            f"/api/tasks/task-pages/transcript?limit=2&before={first['next_before']}"
        ).json()
        self.assertEqual([m["content"] for m in second["messages"]], ["m1", "m2"])
        self.assertTrue(second["has_more"])

        bad = client.get("/api/tasks/task-pages/transcript?before=nope")
        self.assertEqual(bad.status_code, 400)

    def test_the_context_endpoint_reports_the_snapshot_the_model_would_see(self):
        runtime = self.agent_dir / "tasks" / "task-ctx" / "runtime"
        runtime.mkdir(parents=True)
        (runtime / "task.json").write_text(
            json.dumps({"task_id": "task-ctx"}), encoding="utf-8"
        )
        client = self._client(_settings(self.agent_dir))
        empty = client.get("/api/tasks/task-ctx/context").json()
        self.assertIsNone(empty["pointer"])
        self.assertIsNone(empty["snapshot"])
        snapshot = checkpoint.Checkpoint(
            run_id="run-7",
            task_id="task-ctx",
            status="completed",
            summary="half done",
            history=[{"role": "user", "content": "hi"}],
            iterations=3,
            tool_calls_made=4,
            cumulative_usage={"total_tokens": 20},
        )
        checkpoint.save_checkpoint(runtime, snapshot)
        checkpoint.write_task_context(runtime, run_id="run-7", status="completed")
        served = client.get("/api/tasks/task-ctx/context").json()
        self.assertEqual(served["pointer"]["run_id"], "run-7")
        self.assertEqual(served["snapshot"]["messages"], 1)
        self.assertEqual(served["snapshot"]["iterations"], 3)
        self.assertEqual(served["snapshot"]["tool_calls_made"], 4)
        self.assertEqual(served["snapshot"]["summary"], "half done")
        self.assertEqual(client.get("/api/tasks/nope/context").status_code, 404)

    def test_a_run_log_file_is_served_after_the_run(self):
        runs = self.agent_dir / "tasks" / "task-3" / "runtime" / "runs"
        runs.mkdir(parents=True)
        # One tee-formatted record line and one unparseable line: the first
        # parses into fields, the second falls back to a plain info entry.
        (runs / "run-9.log").write_text(
            "01:02:03 INFO    web.runner run started run_id=run-9\nfreeform line\n",
            encoding="utf-8",
        )
        client = self._client(_settings(self.agent_dir))
        served = client.get("/api/tasks/task-3/runs/run-9/log").json()
        self.assertFalse(served["truncated"])
        self.assertEqual(
            served["entries"],
            [
                {
                    "clock": "01:02:03",
                    "level": "info",
                    "logger": "web.runner",
                    "text": "run started run_id=run-9",
                },
                {"clock": "", "level": "info", "logger": "", "text": "freeform line"},
            ],
        )
        missing = client.get("/api/tasks/task-3/runs/nope/log")
        self.assertEqual(missing.status_code, 404)

    def test_the_task_run_list_reports_records_with_their_log_availability(self):
        runs = self.agent_dir / "tasks" / "task-3" / "runtime" / "runs"
        runs.mkdir(parents=True)
        (runs / "run-9.log").write_text("hello run\n", encoding="utf-8")
        (runs / "run-1.json").write_text(
            json.dumps(
                {
                    "run_id": "run-1",
                    "status": "completed",
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "elapsed_ms": 1200,
                }
            ),
            encoding="utf-8",
        )
        (runs / "run-9.json").write_text(
            json.dumps(
                {
                    "run_id": "run-9",
                    "status": "running",
                    "started_at": "2026-01-02T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        client = self._client(_settings(self.agent_dir))
        runs_json = client.get("/api/tasks/task-3/runs").json()
        self.assertEqual([run["run_id"] for run in runs_json], ["run-1", "run-9"])
        self.assertEqual(runs_json[0]["has_log"], False)
        self.assertEqual(runs_json[0]["elapsed_ms"], 1200)
        # A record left running when the process died reads as aborted.
        self.assertEqual(runs_json[1]["status"], "aborted")
        self.assertEqual(runs_json[1]["has_log"], True)
        empty = self._client(_settings(self.agent_dir)).get("/api/tasks/task-none/runs")
        self.assertEqual(empty.json(), [])


class TaskManagementTests(_AppTestCase):
    def _seed_task(self, task_id: str, updated_at: str) -> None:
        runtime = self.agent_dir / "tasks" / task_id / "runtime"
        runtime.mkdir(parents=True)
        (runtime / "task.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "goal": f"goal {task_id}",
                    "created_at": updated_at,
                    "updated_at": updated_at,
                }
            ),
            encoding="utf-8",
        )

    def test_the_task_list_is_paginated_newest_first_with_live_workers(self):
        self._seed_task("task-1", "2026-01-01")
        self._seed_task("task-2", "2026-01-02")
        self._seed_task("task-3", "2026-01-03")
        client = self._client(_settings(self.agent_dir))
        page = client.get("/api/tasks", params={"limit": 2}).json()
        self.assertEqual(page["total"], 3)
        self.assertTrue(page["has_more"])
        self.assertEqual([task["task_id"] for task in page["tasks"]], ["task-3", "task-2"])
        everything = client.get("/api/tasks", params={"limit": 100}).json()
        self.assertFalse(everything["has_more"])
        self.assertEqual(len(everything["tasks"]), 3)

    def test_deleting_a_task_removes_its_directory(self):
        self._seed_task("task-4", "2026-01-01")
        client = self._client(_settings(self.agent_dir))
        response = client.delete("/api/tasks/task-4")
        self.assertEqual(response.status_code, 200)
        self.assertFalse((self.agent_dir / "tasks" / "task-4").exists())
        self.assertEqual(client.delete("/api/tasks/task-4").status_code, 404)

    def test_a_second_live_run_for_a_task_is_a_409_with_the_worker_id(self):
        self._seed_task("task-5", "2026-01-01")
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        # Keep the first fake alive so create_run reports the live run.
        first = client.post("/api/runs", json={"goal": "g", "task_id": "task-5"})
        self.assertEqual(first.status_code, 201)
        with self.app_state_workers_lock(client) as workers:
            record = next(iter(workers.values()))
            record.task_id = "task-5"
            worker._alive = True
            worker._drained = True
            second = client.post("/api/runs", json={"goal": "g", "task_id": "task-5"})
        self.assertEqual(second.status_code, 409)
        self.assertEqual(second.json()["detail"]["worker_id"], record.worker_id)

    def test_runs_can_be_filtered_by_task(self):
        client = self._client(_settings(self.agent_dir))
        client.post("/api/runs", json={"goal": "g"})
        with self.app_state_workers_lock(client) as workers:
            record = next(iter(workers.values()))
            record.task_id = "task-6"
            self.assertEqual(len(client.get("/api/runs").json()), 1)
            self.assertEqual(client.get("/api/runs", params={"task_id": "task-7"}).json(), [])
            self.assertEqual(len(client.get("/api/runs", params={"task_id": "task-6"}).json()), 1)

    @staticmethod
    def app_state_workers_lock(client: TestClient):
        class _Locked:
            def __init__(self, app_state: Any) -> None:
                self._app_state = app_state

            def __enter__(self) -> dict[str, Any]:
                with self._app_state.lock:
                    return self._app_state.workers

            def __exit__(self, *args: Any) -> None:
                return None

        return _Locked(client.app.state)

    def test_the_task_list_reports_the_live_status_and_phase(self):
        self._seed_task("task-live", "2026-01-01")
        worker = _LiveWorker(
            [
                events.event(events.KIND_RUN_STARTED, "r1", task_id="task-live"),
                events.event(events.KIND_PHASE, "r1", label="task-review", status="started"),
            ]
        )
        client = self._client(_settings(self.agent_dir), worker=worker)
        created = client.post("/api/runs", json={"goal": "g", "task_id": "task-live"})
        self.assertEqual(created.status_code, 201)
        with self.app_state_workers_lock(client) as workers:
            record = next(iter(workers.values()))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and record.activity != ("running", "task-review"):
                time.sleep(0.02)
        page = client.get("/api/tasks", params={"limit": 100}).json()
        row = next(task for task in page["tasks"] if task["task_id"] == "task-live")
        self.assertEqual(row["active_worker_id"], record.worker_id)
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["activity"], "task-review")

    def test_an_idle_task_reports_no_status(self):
        self._seed_task("task-idle", "2026-01-01")
        client = self._client(_settings(self.agent_dir))
        page = client.get("/api/tasks").json()
        row = page["tasks"][0]
        self.assertEqual(row["status"], "")
        self.assertEqual(row["activity"], "")
        self.assertEqual(row["active_worker_id"], "")

    def test_a_finished_but_alive_run_does_not_block_a_follow_up(self):
        worker = _LiveWorker(
            [
                events.event(events.KIND_RUN_STARTED, "r1", task_id="task-live"),
                events.event(
                    events.KIND_RUN_FINISHED, "r1", task_id="task-live", status="completed"
                ),
            ]
        )
        client = self._client(_settings(self.agent_dir), worker=worker)
        created = client.post("/api/runs", json={"goal": "g", "task_id": "task-live"})
        self.assertEqual(created.status_code, 201)
        with self.app_state_workers_lock(client) as workers:
            record = next(iter(workers.values()))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not record.finished:
                time.sleep(0.02)
        self.assertTrue(record.finished)
        self.assertTrue(record.worker.alive)
        # A message for the ended run is refused instead of being dropped.
        refused = client.post(
            f"/api/runs/{record.worker_id}/messages", json={"text": "late"}
        )
        self.assertEqual(refused.status_code, 409)
        # The task is not live anymore: a follow-up starts a new (resumed) run.
        follow_up = client.post("/api/runs", json={"goal": "again", "task_id": "task-live"})
        self.assertEqual(follow_up.status_code, 201)
        self.assertEqual(len(self.worker.requests), 2)


class StopTaskScopeTests(_AppTestCase):
    """A stop ends the task: sibling runs stop too and stale jobs are killed."""

    def _client_with_workers(
        self, settings: Settings, workers: list[_FakeWorker]
    ) -> TestClient:
        patcher = mock.patch.object(web_app.AgentWorker, "spawn", side_effect=workers)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = TestClient(web_app.create_app(settings))
        self.addCleanup(client.close)
        for worker in workers:
            self.addCleanup(lambda w=worker: setattr(w, "_alive", False))
        return client

    def test_stop_stops_sibling_runs_and_kills_stale_jobs(self) -> None:
        task_id = "2026-01-01-000000-stop-me"
        first_worker = _LiveWorker()
        second_worker = _LiveWorker()
        client = self._client_with_workers(
            _settings(self.agent_dir), [first_worker, second_worker]
        )
        first = client.post("/api/runs", json={"goal": "g", "task_id": task_id})
        second = client.post("/api/runs", json={"goal": "g", "task_id": task_id})
        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)
        workers = client.app.state.workers
        for record in workers.values():
            record.task_id = task_id

        # A job left behind by an earlier run of this task: recorded pid + command.
        job_dir = self.agent_dir / "tasks" / task_id / "runtime" / "jobs" / "old-job"
        job_dir.mkdir(parents=True)
        # A real job runs in its own session (its pid is its process group), which is
        # what cleanup_stale's killpg relies on.
        process = subprocess.Popen(["/bin/bash", "-c", "sleep 30"], start_new_session=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        (job_dir / "pid").write_text(str(process.pid), encoding="utf-8")
        (job_dir / "command").write_text("sleep 30", encoding="utf-8")

        response = client.post(f"/api/runs/{first.json()['worker_id']}/stop")

        self.assertEqual(response.status_code, 200)
        self.assertIn(("stop", {}), first_worker.posted)
        # The sibling run of the same task is stopped as well.
        self.assertIn(("stop", {}), second_worker.posted)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.02)
        self.assertIsNotNone(process.poll(), "the stale background job was not killed")

    def test_stop_leaves_a_persisted_job_but_task_deletion_kills_it(self) -> None:
        task_id = "2026-01-01-000000-keep-me"
        worker = _LiveWorker()
        client = self._client_with_workers(_settings(self.agent_dir), [worker])
        created = client.post("/api/runs", json={"goal": "g", "task_id": task_id})
        self.assertEqual(created.status_code, 201)
        for record in client.app.state.workers.values():
            record.task_id = task_id

        job_dir = self.agent_dir / "tasks" / task_id / "runtime" / "jobs" / "kept-job"
        job_dir.mkdir(parents=True)
        process = subprocess.Popen(["/bin/bash", "-c", "sleep 30"], start_new_session=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        (job_dir / "pid").write_text(str(process.pid), encoding="utf-8")
        (job_dir / "command").write_text("sleep 30", encoding="utf-8")
        (job_dir / KEEP_MARKER).touch()

        stop = client.post(f"/api/runs/{created.json()['worker_id']}/stop")
        self.assertEqual(stop.status_code, 200)
        time.sleep(0.1)
        self.assertIsNone(process.poll(), "a run stop killed a persisted job")

        deleted = client.delete(f"/api/tasks/{task_id}")
        self.assertEqual(deleted.status_code, 200)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.02)
        self.assertIsNotNone(process.poll(), "task deletion did not kill the persisted job")


class TaskArtifactTests(_AppTestCase):
    """The plan, workspace and evidence endpoints over one real task layout."""

    def _seed(self) -> str:
        task_dir = self.agent_dir / "tasks" / "2026-01-01-000000-fixture"
        runtime = task_dir / "runtime"
        runtime.mkdir(parents=True)
        workspace = Path(self._tmp.name) / "workspace"
        workspace.mkdir()
        (workspace / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        (workspace / "plot.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe binary")
        (workspace / "nested").mkdir()
        storage = task_dir / "storage" / "plans"
        storage.mkdir(parents=True)
        body = "## Steps\n- [ ] first\n- [x] done one\n"
        (task_dir / "storage" / "plans" / "plan-x.md").write_text(body, encoding="utf-8")
        (task_dir / "storage" / "plans" / "plan-x.state.md").write_text(body, encoding="utf-8")
        evidence = task_dir / "storage" / "evidence"
        evidence.mkdir()
        (evidence / "page.txt").write_text("the fetched page\n", encoding="utf-8")
        (task_dir / "runtime" / "task.json").write_text(
            json.dumps(
                {
                    "task_id": "2026-01-01-000000-fixture",
                    "goal": "g",
                    "workspace": str(workspace),
                    "plan_file": ".task/plans/plan-x.md",
                    "plan_state": ".task/plans/plan-x.state.md",
                }
            ),
            encoding="utf-8",
        )
        return "2026-01-01-000000-fixture"

    def test_the_plan_endpoint_returns_text_and_step_progress(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir))
        payload = client.get(f"/api/tasks/{task_id}/plan").json()
        self.assertEqual(payload["plan_file"], ".task/plans/plan-x.md")
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["done"], 1)
        self.assertEqual([step["checked"] for step in payload["steps"]], [False, True])
        self.assertIn("## Steps", payload["text"]["content"])

    def test_a_task_without_a_plan_is_a_404_and_an_unknown_task_too(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir))
        (self.agent_dir / "tasks" / task_id / "runtime" / "task.json").write_text(
            json.dumps({"task_id": task_id, "goal": "g"}), encoding="utf-8"
        )
        self.assertEqual(client.get(f"/api/tasks/{task_id}/plan").status_code, 404)
        self.assertEqual(client.get("/api/tasks/no-such/plan").status_code, 404)

    def test_the_files_endpoints_serve_workspace_and_task_storage(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir))
        listing = client.get(f"/api/tasks/{task_id}/files").json()
        self.assertIn("notes.txt", [entry["path"] for entry in listing["entries"]])
        content = client.get(f"/api/tasks/{task_id}/file", params={"path": "notes.txt"}).json()
        self.assertEqual(content["content"], "alpha\nbeta\ngamma")
        evidence = client.get(
            f"/api/tasks/{task_id}/files", params={"path": ".task/evidence"}
        ).json()
        self.assertTrue(any(str(entry["path"]).endswith("page.txt") for entry in evidence["entries"]))

    def test_an_unsafe_file_path_is_refused(self):
        task_id = self._seed()
        # The confined mode is what makes the path rules real; full accepts anything.
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        self.assertEqual(
            client.get(f"/api/tasks/{task_id}/file", params={"path": "/etc/passwd"}).status_code, 400
        )
        self.assertEqual(
            client.get(f"/api/tasks/{task_id}/file", params={"path": "../escape"}).status_code, 400
        )

    def test_file_endpoints_reject_unknown_tasks(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.get("/api/tasks/no-such/files").status_code, 404)
        self.assertEqual(
            client.get("/api/tasks/no-such/file", params={"path": "x"}).status_code, 404
        )

    def test_download_serves_exact_bytes_with_attachment_headers(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        response = client.get(f"/api/tasks/{task_id}/download", params={"path": "notes.txt"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"alpha\nbeta\ngamma\n")
        self.assertEqual(response.headers["content-type"], "application/octet-stream")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        disposition = response.headers["content-disposition"]
        self.assertTrue(disposition.startswith("attachment;"))
        self.assertIn('filename="notes.txt"', disposition)
        self.assertIn("filename*=UTF-8''notes.txt", disposition)

    def test_download_serves_binary_and_task_storage_files_byte_for_byte(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        blob = client.get(f"/api/tasks/{task_id}/download", params={"path": "plot.bin"})
        self.assertEqual(blob.status_code, 200)
        self.assertEqual(blob.content, b"\x89PNG\r\n\x1a\n\x00\xff\xfe binary")
        evidence = client.get(
            f"/api/tasks/{task_id}/download", params={"path": ".task/evidence/page.txt"}
        )
        self.assertEqual(evidence.status_code, 200)
        self.assertEqual(evidence.content, b"the fetched page\n")

    def test_download_inline_serves_raster_images_with_their_media_type(self):
        task_id = self._seed()
        workspace = Path(self._tmp.name) / "workspace"
        (workspace / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xffphoto")
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        response = client.get(
            f"/api/tasks/{task_id}/download",
            params={"path": "photo.png", "inline": "true"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"\x89PNG\r\n\x1a\n\x00\xffphoto")
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertTrue(response.headers["content-disposition"].startswith("inline;"))
        plain = client.get(f"/api/tasks/{task_id}/download", params={"path": "photo.png"})
        self.assertEqual(plain.headers["content-type"], "application/octet-stream")
        self.assertTrue(plain.headers["content-disposition"].startswith("attachment;"))

    def test_download_inline_keeps_non_images_and_svg_as_attachments(self):
        task_id = self._seed()
        workspace = Path(self._tmp.name) / "workspace"
        (workspace / "diagram.svg").write_text("<svg></svg>", encoding="utf-8")
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        for name in ("notes.txt", "plot.bin", "diagram.svg"):
            response = client.get(
                f"/api/tasks/{task_id}/download",
                params={"path": name, "inline": "true"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "application/octet-stream")
            self.assertTrue(
                response.headers["content-disposition"].startswith("attachment;"),
                name,
            )

    def test_download_sanitizes_quotes_and_control_characters_in_the_filename(self):
        task_id = self._seed()
        workspace = Path(self._tmp.name) / "workspace"
        (workspace / 'quote"name.txt').write_bytes(b"payload\n")
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        response = client.get(
            f"/api/tasks/{task_id}/download", params={"path": 'quote"name.txt'}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"payload\n")
        disposition = response.headers["content-disposition"]
        self.assertIn('filename="quotename.txt"', disposition)
        self.assertIn("filename*=UTF-8''quotename.txt", disposition)
        self.assertEqual(disposition.count('"'), 2)

    def test_download_refuses_unsafe_paths_directories_and_oversize(self):
        task_id = self._seed()
        client = self._client(_settings(self.agent_dir, llm_agent_access_mode="limited"))
        base = f"/api/tasks/{task_id}/download"
        self.assertEqual(client.get(base, params={"path": "/etc/passwd"}).status_code, 400)
        self.assertEqual(client.get(base, params={"path": "../escape"}).status_code, 400)
        self.assertEqual(client.get(base, params={"path": "nested"}).status_code, 400)
        with mock.patch("tools.files.operations.MAX_DOWNLOAD_BYTES", 8):
            response = client.get(base, params={"path": "notes.txt"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("too large to download", response.json()["detail"])

    def test_download_rejects_unknown_tasks_and_requires_auth(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(
            client.get("/api/tasks/no-such/download", params={"path": "x"}).status_code, 404
        )
        guarded = self._client(_settings(self.agent_dir, web_auth_token="secret"))
        self.assertEqual(guarded.get("/api/tasks/x/download", params={"path": "x"}).status_code, 401)


class SseTests(_AppTestCase):
    def test_the_stream_replays_the_buffered_events_and_closes(self):
        scripted = [
            events.event(events.KIND_RUN_STARTED, "run-1", task_id="task-1", goal="g"),
            events.event(events.KIND_RUN_FINISHED, "run-1", status="completed", text="done"),
        ]
        client = self._client(_settings(self.agent_dir), worker=_FakeWorker(scripted))
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        with client.stream(
            "GET",
            f"/api/runs/{worker_id}/events",
            headers={"Accept-Encoding": "gzip"},
        ) as response:
            self.assertEqual(response.status_code, 200)
            # The event stream is never compressed (Starlette excludes it), so
            # small writes reach the browser immediately.
            self.assertNotEqual(response.headers.get("content-encoding"), "gzip")
            payloads = [
                json.loads(line[len("data: ") :])
                for line in response.iter_lines()
                if line.startswith("data: ")
            ]
        self.assertEqual(
            [payload["type"] for payload in payloads],
            [events.KIND_RUN_STARTED, events.KIND_RUN_FINISHED],
        )


class TaskStatusTests(_AppTestCase):
    def _task(self, task_id: str, **manifest_extra: Any) -> Path:
        task_dir = self.agent_dir / "tasks" / task_id
        runtime = task_dir / "runtime"
        runtime.mkdir(parents=True)
        manifest = {
            "task_id": task_id,
            "goal": "g",
            "created_at": "",
            "updated_at": "",
            **manifest_extra,
        }
        (runtime / "task.json").write_text(json.dumps(manifest), encoding="utf-8")
        return task_dir

    def test_status_composes_the_latest_run_checkpoint_and_plan(self):
        task_dir = self._task(
            "task-1",
            plan_file=".task/plans/p.md",
            plan_state=".task/plans/p.state.md",
        )
        runtime = task_dir / "runtime"
        runs = runtime / "runs"
        runs.mkdir(parents=True)
        (runs / "run-1.json").write_text(
            json.dumps(
                {
                    "run_id": "run-1",
                    "task_id": "task-1",
                    "status": "completed",
                    "started_at": "2026-12-22T12:00:00",
                    "elapsed_ms": 4200.0,
                }
            ),
            encoding="utf-8",
        )
        checkpoint.save_checkpoint(
            runtime,
            checkpoint.Checkpoint(
                run_id="run-1",
                task_id="task-1",
                status="completed",
                iterations=3,
                cumulative_usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            ),
        )
        state = task_dir / "storage" / "plans" / "p.state.md"
        state.parent.mkdir(parents=True)
        state.write_text("- [x] one\n- [ ] two\n", encoding="utf-8")

        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/tasks/task-1/status").json()

        self.assertEqual(payload["run_id"], "run-1")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["elapsed_ms"], 4200.0)
        self.assertEqual(payload["iteration"], 3)
        self.assertEqual(payload["cumulative_usage"]["total_tokens"], 120)
        self.assertEqual(payload["steps_done"], 1)
        self.assertEqual(payload["steps_total"], 2)
        self.assertEqual(payload["plan_file"], ".task/plans/p.md")
        self.assertIsNone(payload["phase"])

    def test_status_returns_the_persisted_phase_for_hydration(self):
        task_dir = self._task("task-phase")
        runs = task_dir / "runtime" / "runs"
        runs.mkdir(parents=True)
        (runs / "run-phase.json").write_text(
            json.dumps(
                {
                    "run_id": "run-phase",
                    "task_id": "task-phase",
                    "status": "completed",
                    "fields": {
                        "phase": {
                            "label": "plan",
                            "status": "started",
                            "text": "waiting for your answers",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/tasks/task-phase/status").json()

        self.assertEqual(
            payload["phase"],
            {
                "label": "plan",
                "status": "started",
                "text": "waiting for your answers",
            },
        )

    def test_status_falls_back_to_the_last_recorded_phase(self):
        task_dir = self._task("task-phases")
        runs = task_dir / "runtime" / "runs"
        runs.mkdir(parents=True)
        (runs / "run-phases.json").write_text(
            json.dumps(
                {
                    "run_id": "run-phases",
                    "task_id": "task-phases",
                    "status": "completed",
                    "phases": [
                        {"name": "plan", "status": "completed"},
                        {"name": "goal", "status": "completed"},
                    ],
                }
            ),
            encoding="utf-8",
        )

        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/tasks/task-phases/status").json()

        self.assertEqual(payload["phase"], {"label": "goal", "status": "completed"})

    def test_a_task_with_no_runs_reads_as_idle(self):
        self._task("task-2")
        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/tasks/task-2/status").json()
        self.assertEqual(payload["status"], "idle")
        self.assertEqual(payload["run_id"], "")
        self.assertEqual(payload["steps_total"], 0)

    def test_an_unknown_task_status_is_a_404(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.get("/api/tasks/nope/status").status_code, 404)

    def test_status_prefers_the_run_record_totals_over_the_checkpoint(self):
        task_dir = self._task("task-totals")
        runs = task_dir / "runtime" / "runs"
        runs.mkdir(parents=True)
        (runs / "run-totals.json").write_text(
            json.dumps(
                {
                    "run_id": "run-totals",
                    "task_id": "task-totals",
                    "status": "completed",
                    "elapsed_ms": 61_000.0,
                    "fields": {
                        "usage": {
                            "prompt_tokens": 900,
                            "completion_tokens": 100,
                            "total_tokens": 1000,
                        },
                        "iterations": 19,
                    },
                }
            ),
            encoding="utf-8",
        )
        checkpoint.save_checkpoint(
            task_dir / "runtime",
            checkpoint.Checkpoint(
                run_id="run-totals",
                task_id="task-totals",
                status="completed",
                iterations=1,
                cumulative_usage={"total_tokens": 14},
            ),
        )
        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/tasks/task-totals/status").json()
        self.assertEqual(payload["iteration"], 19)
        self.assertEqual(payload["cumulative_usage"]["total_tokens"], 1000)
        self.assertEqual(payload["elapsed_ms"], 61_000.0)


class PlanAnswersEndpointTests(_AppTestCase):
    def test_plan_answers_reach_the_worker(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        worker._alive = True
        worker._drained = True
        response = client.post(
            f"/api/runs/{worker_id}/plan-answers",
            json={
                "nonce": "q1",
                "answers": [{"question": "Which?", "answer": "JSON"}],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.worker.requests[-1],
            (
                "resolve_plan_answers",
                {
                    "nonce": "q1",
                    "answers": [{"question": "Which?", "answer": "JSON"}],
                },
            ),
        )

    def test_an_empty_plan_answers_nonce_is_a_400(self):
        client = self._client(_settings(self.agent_dir))
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        response = client.post(
            f"/api/runs/{worker_id}/plan-answers", json={"nonce": "", "answers": []}
        )
        self.assertEqual(response.status_code, 400)


class HealthEndpointTests(_AppTestCase):
    def test_health_reports_the_default_setup_as_unconfigured(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = support.settings(
                llm_agent_dir=self.agent_dir,
                log_dir="",
            )
        client = self._client(settings)
        payload = client.get("/api/health").json()
        self.assertFalse(payload["model_configured"])
        self.assertFalse(payload["api_key_set"])
        self.assertIn("spa_built", payload)

    def test_health_reports_a_configured_model_and_key(self):
        client = self._client(
            _settings(self.agent_dir, api_key="secret", api_base="http://x/v1")
        )
        payload = client.get("/api/health").json()
        self.assertTrue(payload["model_configured"])
        self.assertTrue(payload["api_key_set"])


class StaticServingTests(_AppTestCase):
    def test_serves_the_built_spa_at_root(self):
        dist = Path(self._tmp.name) / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("<html>spa ok</html>", encoding="utf-8")
        with mock.patch.object(web_app, "SPA_DIST", dist):
            client = self._client(_settings(self.agent_dir))
            self.assertIn("spa ok", client.get("/").text)

    def test_api_routes_are_not_shadowed_by_the_mount(self):
        dist = Path(self._tmp.name) / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("<html>spa</html>", encoding="utf-8")
        with mock.patch.object(web_app, "SPA_DIST", dist):
            client = self._client(_settings(self.agent_dir))
            self.assertEqual(client.get("/healthz").json(), {"ok": True})


class UploadAndAttachmentTests(_AppTestCase):
    def _upload(self, client: TestClient, name: str, data: bytes = b"hello"):
        return client.post(
            f"/api/uploads?name={quote(name)}",
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )

    def test_an_upload_is_staged_and_described(self):
        client = self._client(_settings(self.agent_dir))
        response = self._upload(client, "../notes.md", b"hello")
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["name"], "notes.md")
        self.assertEqual(body["size"], 5)
        self.assertEqual(body["kind"], "text")
        staged = self.agent_dir / "uploads-staging" / body["upload_id"] / "notes.md"
        self.assertEqual(staged.read_bytes(), b"hello")

    def test_an_upload_without_a_name_is_rejected(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.post("/api/uploads", content=b"x").status_code, 400)

    def test_an_oversize_upload_is_refused_and_leaves_nothing_staged(self):
        client = self._client(_settings(self.agent_dir, web_upload_max_bytes=4))
        response = self._upload(client, "big.bin", b"12345")
        self.assertEqual(response.status_code, 413)
        staging = self.agent_dir / "uploads-staging"
        self.assertEqual(list(staging.iterdir()) if staging.is_dir() else [], [])

    def test_an_upload_requires_the_token_when_set(self):
        client = self._client(_settings(self.agent_dir, web_auth_token="secret"))
        self.assertEqual(self._upload(client, "a.txt", b"x").status_code, 401)

    def test_creating_a_run_with_attachments_forwards_the_ids(self):
        client = self._client(_settings(self.agent_dir))
        upload = self._upload(client, "notes.md", b"hello").json()
        response = client.post(
            "/api/runs", json={"goal": "", "attachments": [upload["upload_id"]]}
        )
        self.assertEqual(response.status_code, 201)
        params = self.worker.requests[0][1]
        self.assertEqual(params["goal"], "")
        self.assertEqual(params["attachments"], [upload["upload_id"]])

    def test_an_unknown_attachment_is_rejected(self):
        client = self._client(_settings(self.agent_dir))
        response = client.post(
            "/api/runs", json={"goal": "g", "attachments": ["ffffffffffff"]}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.worker.requests, [])

    def test_too_many_attachments_are_rejected(self):
        client = self._client(_settings(self.agent_dir, web_upload_max_files=1))
        first = self._upload(client, "a.txt", b"a").json()
        second = self._upload(client, "b.txt", b"b").json()
        response = client.post(
            "/api/runs",
            json={"goal": "g", "attachments": [first["upload_id"], second["upload_id"]]},
        )
        self.assertEqual(response.status_code, 422)

    def test_an_attachment_only_inject_reaches_the_worker(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker._alive = True
        worker._drained = True
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        upload = self._upload(client, "notes.md", b"hello").json()
        response = client.post(
            f"/api/runs/{worker_id}/messages",
            json={"text": "", "attachments": [upload["upload_id"]]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            worker.posted[-1],
            ("inject", {"text": "", "attachments": [upload["upload_id"]]}),
        )

    def test_an_inject_with_an_unknown_attachment_is_rejected(self):
        worker = _FakeWorker()
        client = self._client(_settings(self.agent_dir), worker=worker)
        worker._alive = True
        worker._drained = True
        worker_id = client.post("/api/runs", json={"goal": "g"}).json()["worker_id"]
        response = client.post(
            f"/api/runs/{worker_id}/messages",
            json={"text": "", "attachments": ["ffffffffffff"]},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(worker.posted, [])


if __name__ == "__main__":
    unittest.main()

"""The dependency probe and the whitelisted install actions. No network, no real installs."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from core.config import Settings
from tests import support
from web import dependencies
from web.app import create_app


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


def _probe_settings(agent_dir: Path, **overrides: Any) -> Settings:
    return _settings(agent_dir, **overrides)


class _FakeLookup:
    """Injectable probe collaborators: everything present unless listed."""

    def __init__(self, binaries: set[str] = set(), packages: set[str] = set(), cache: set[str] = set()) -> None:
        self._binaries = binaries
        self._packages = packages
        self._cache = cache

    def which(self, name: str) -> str | None:
        return f"/usr/bin/{name}" if name in self._binaries else None

    def version(self, name: str) -> str | None:
        return "1.2.3" if name in self._packages else None

    def cache(self, pattern: str) -> bool:
        return pattern in self._cache


class CommandBinaryTests(unittest.TestCase):
    def test_a_plain_command_yields_its_first_word(self):
        self.assertEqual(dependencies.command_binary("cua-driver mcp"), "cua-driver")

    def test_env_prefixes_and_assignments_are_skipped(self):
        self.assertEqual(
            dependencies.command_binary("env CUA_DRIVER_RS_ENABLE_WAYLAND=1 cua-driver mcp"),
            "cua-driver",
        )

    def test_only_assignments_keeps_nothing(self):
        self.assertEqual(dependencies.command_binary("FOO=bar env BAZ=1"), "")

    def test_empty_has_no_binary(self):
        self.assertEqual(dependencies.command_binary(""), "")


class PlatformHintTests(unittest.TestCase):
    def test_the_playwright_cache_follows_the_platform(self):
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": r"C:\Users\x\AppData\Local"}), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PLAYWRIGHT_BROWSERS_PATH", None)
            with mock.patch.object(dependencies.sys, "platform", "win32"):
                self.assertEqual(
                    dependencies._playwright_cache(),
                    Path(r"C:\Users\x\AppData\Local") / "ms-playwright",
                )
            with mock.patch.object(dependencies.sys, "platform", "darwin"):
                self.assertEqual(
                    dependencies._playwright_cache(),
                    Path.home() / "Library" / "Caches" / "ms-playwright",
                )
            with mock.patch.object(dependencies.sys, "platform", "linux"):
                self.assertEqual(
                    dependencies._playwright_cache(), Path.home() / ".cache" / "ms-playwright"
                )

    def test_an_explicit_browsers_path_wins_everywhere(self):
        with mock.patch.dict(os.environ, {"PLAYWRIGHT_BROWSERS_PATH": "/opt/browsers"}):
            for platform in ("win32", "linux"):
                with mock.patch.object(dependencies.sys, "platform", platform):
                    self.assertEqual(dependencies._playwright_cache(), Path("/opt/browsers"))

    def test_install_hints_name_the_platforms_interpreter_and_cua_installer(self):
        with mock.patch.object(dependencies.sys, "platform", "win32"):
            self.assertEqual(dependencies._venv_python(), ".venv\\Scripts\\python.exe")
            self.assertIn("install.ps1", dependencies._cua_install_hint())
        with mock.patch.object(dependencies.sys, "platform", "linux"):
            self.assertEqual(dependencies._venv_python(), ".venv/bin/python")
            self.assertEqual(dependencies._cua_install_hint(), "make cua")


class ProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _items(self, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {item["id"]: item for item in payload["items"]}

    def test_a_fully_equipped_machine_is_all_ok(self):
        lookup = _FakeLookup(
            binaries={"npx", "cua-driver"},
            packages=set(dependencies.REQUIRED_PACKAGES),
            cache={"chromium"},
        )
        payload = dependencies.probe(
            _probe_settings(
                self.agent_dir,
                api_key="sk-real",
                browser_mcp_command="npx @playwright/mcp",
                computer_mcp_command="cua-driver mcp",
            ),
            _which=lookup.which,
            _version=lookup.version,
            _cache=lookup.cache,
        )
        items = self._items(payload)
        self.assertEqual(items["pip-litellm"]["status"], "ok")
        self.assertEqual(items["node"]["status"], "ok")
        # A ready item carries no install hint and no setting hint.
        self.assertEqual(items["node"]["install_hint"], "")
        self.assertEqual(items["node"]["setting"], "")
        self.assertEqual(items["browser-mcp"]["status"], "ok")
        self.assertEqual(items["browser-mcp"]["actions"], [])
        self.assertEqual(items["browser-fetch"]["status"], "ok")
        self.assertEqual(items["cua-driver"]["status"], "ok")
        self.assertEqual(items["embeddings"]["status"], "ok")
        self.assertEqual(items["model-endpoint"]["status"], "ok")
        self.assertEqual(payload["summary"]["attention"], 0)

    def test_missing_packages_are_flagged_and_offer_the_pip_action(self):
        lookup = _FakeLookup(binaries={"npx", "cua-driver"}, packages=set())
        payload = dependencies.probe(
            _probe_settings(self.agent_dir), _which=lookup.which, _version=lookup.version
        )
        items = self._items(payload)
        self.assertEqual(items["pip-litellm"]["status"], "missing")
        self.assertEqual(items["pip-litellm"]["actions"], ["install-python-deps"])
        self.assertGreaterEqual(payload["summary"]["attention"], len(dependencies.REQUIRED_PACKAGES))

    def test_an_empty_browser_command_is_disabled_not_missing(self):
        payload = dependencies.probe(_probe_settings(self.agent_dir))
        self.assertEqual(self._items(payload)["browser-mcp"]["status"], "disabled")

    def test_a_browser_command_without_a_launcher_is_missing(self):
        payload = dependencies.probe(
            _probe_settings(self.agent_dir, browser_mcp_command="npx @playwright/mcp"),
            _which=lambda name: None,
            _version=lambda name: "1",
        )
        item = self._items(payload)["browser-mcp"]
        self.assertEqual(item["status"], "missing")
        self.assertEqual(item["actions"], ["install-mcp-browser"])

    def test_a_browser_command_without_the_browser_offers_the_install_action(self):
        lookup = _FakeLookup(binaries={"npx"})
        payload = dependencies.probe(
            _probe_settings(self.agent_dir, browser_mcp_command="npx @playwright/mcp"),
            _which=lookup.which,
            _version=lambda name: "1",
            _cache=lookup.cache,
        )
        item = self._items(payload)["browser-mcp"]
        self.assertEqual(item["status"], "missing")
        self.assertEqual(item["actions"], ["install-mcp-browser"])
        self.assertIn("install-browser chrome-for-testing", item["detail"])

    def test_the_cua_probe_reads_the_real_binary_behind_the_env_prefix(self):
        payload = dependencies.probe(
            _probe_settings(
                self.agent_dir,
                computer_mcp_command="env CUA_DRIVER_RS_ENABLE_WAYLAND=1 cua-driver mcp",
            ),
            _which=lambda name: "/usr/bin/env" if name == "env" else None,
        )
        item = self._items(payload)["cua-driver"]
        self.assertEqual(item["status"], "missing", "'env' passing which must not mask a missing driver")
        self.assertEqual(item["path"], "cua-driver")

    def test_telegram_needs_both_halves(self):
        payload = dependencies.probe(_probe_settings(self.agent_dir, telegram_bot_token="t"))
        self.assertEqual(self._items(payload)["telegram"]["status"], "misconfigured")
        payload = dependencies.probe(
            _probe_settings(self.agent_dir, telegram_bot_token="t", telegram_chat_id="c")
        )
        self.assertEqual(self._items(payload)["telegram"]["status"], "ok")
        payload = dependencies.probe(_probe_settings(self.agent_dir))
        self.assertEqual(self._items(payload)["telegram"]["status"], "optional")

    def test_the_default_model_flags_as_misconfigured(self):
        payload = dependencies.probe(_probe_settings(self.agent_dir, model_name="gpt-4"))
        self.assertEqual(self._items(payload)["model-endpoint"]["status"], "misconfigured")

    def test_a_keyless_openai_style_setup_is_optional_not_missing(self):
        payload = dependencies.probe(_probe_settings(self.agent_dir, api_key=""))
        self.assertEqual(self._items(payload)["model-endpoint"]["status"], "optional")

    def test_the_summary_counts_add_up(self):
        payload = dependencies.probe(_probe_settings(self.agent_dir))
        self.assertEqual(payload["summary"]["total"], len(payload["items"]))
        self.assertEqual(
            payload["summary"]["ok"] + payload["summary"]["attention"] + payload["summary"]["optional"],
            payload["summary"]["total"],
        )


class ActionRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def test_every_action_is_declared_and_described(self):
        manager = dependencies.build_manager()
        for action in manager.actions(_settings(self.agent_dir)):
            self.assertTrue(action["label"])
            self.assertTrue(action["description"])

    def test_the_mcp_browser_action_requires_npx(self):
        manager = dependencies.build_manager()
        with mock.patch.object(dependencies.shutil, "which", return_value=None):
            actions = {a["id"]: a for a in manager.actions(_settings(self.agent_dir))}
        self.assertFalse(actions["install-mcp-browser"]["available"])
        self.assertIn("npx", actions["install-mcp-browser"]["reason"])


class InstallJobTests(unittest.TestCase):
    """Runs real whitelisted commands — no-op python -c payloads via the registry's own shape."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"
        self.manager = dependencies.DependencyManager(cwd=self._tmp.name)

    def _wait(self, job) -> dict[str, Any]:
        for _ in range(100):
            snapshot = self.manager.job()
            if snapshot and snapshot["status"] != "running":
                return snapshot
            time.sleep(0.02)
        self.fail("job never finished")

    def test_a_successful_job_reports_ok_and_keeps_its_output(self):
        with mock.patch.dict(dependencies.ACTIONS):
            dependencies.ACTIONS["echo-test"] = dependencies.ActionSpec(
                "echo-test", "Echo", "test",
                (sys.executable, "-c", "print('installed things')"),
            )
            job, error = self.manager.start(_settings(self.agent_dir), "echo-test")
            self.assertEqual(error, "")
        snapshot = self._wait(job)
        self.assertEqual(snapshot["status"], "ok")
        self.assertEqual(snapshot["exit_code"], 0)
        self.assertEqual(snapshot["output"], ["installed things"])

    def test_a_failing_command_reports_failed(self):
        with mock.patch.dict(dependencies.ACTIONS):
            dependencies.ACTIONS["fail-test"] = dependencies.ActionSpec(
                "fail-test", "Fail", "test",
                (sys.executable, "-c", "import sys; sys.exit(3)"),
            )
            job, error = self.manager.start(_settings(self.agent_dir), "fail-test")
            self.assertEqual(error, "")
            snapshot = self._wait(job)
        self.assertEqual(snapshot["status"], "failed")
        self.assertEqual(snapshot["exit_code"], 3)

    def test_a_second_job_is_refused_while_one_runs(self):
        with mock.patch.dict(dependencies.ACTIONS):
            dependencies.ACTIONS["slow-test"] = dependencies.ActionSpec(
                "slow-test", "Slow", "test",
                (sys.executable, "-c", "import time; time.sleep(30)"),
            )
            job, error = self.manager.start(_settings(self.agent_dir), "slow-test")
            self.assertEqual(error, "")
            _second, reason = self.manager.start(_settings(self.agent_dir), "slow-test")
            self.assertEqual(reason, "already-running")
            self.assertIsNone(_second)
            # Do not hang the suite: kill the child directly.
            job._process.kill()
            job._thread.join(timeout=5)

    def test_a_timeout_status_is_reported(self):
        with mock.patch.dict(dependencies.ACTIONS):
            dependencies.ACTIONS["hang-test"] = dependencies.ActionSpec(
                "hang-test", "Hang", "test",
                (sys.executable, "-c", "import time; time.sleep(60)"),
                timeout=0.5,
            )
            job, error = self.manager.start(_settings(self.agent_dir), "hang-test")
            self.assertEqual(error, "")
            # Poll until the timer has fired and the pump noticed.
            for _ in range(200):
                if self.manager.job()["status"] == "timeout":
                    break
                time.sleep(0.02)
            snapshot = self.manager.job()
        self.assertEqual(snapshot["status"], "timeout")
        job._process.kill()
        if job._thread:
            job._thread.join(timeout=5)


class DependencyEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.agent_dir = Path(self._tmp.name) / "agent_dir"

    def _client(self, settings: Settings) -> TestClient:
        client = TestClient(create_app(settings))
        self.addCleanup(client.close)
        return client

    def test_the_probe_endpoint_returns_items_actions_and_the_current_job(self):
        client = self._client(_settings(self.agent_dir))
        payload = client.get("/api/dependencies").json()
        self.assertIn("probe", payload)
        self.assertIn("actions", payload)
        self.assertIsNone(payload["job"])
        ids = {item["id"] for item in payload["probe"]["items"]}
        self.assertIn("python", ids)
        self.assertIn("pip-litellm", ids)
        self.assertIn("model-endpoint", ids)

    def test_an_unknown_action_is_a_404(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.post("/api/dependencies/actions/nope").status_code, 404)

    def test_starting_a_whitelisted_action_returns_the_job_snapshot(self):
        client = self._client(_settings(self.agent_dir))
        with mock.patch.dict(dependencies.ACTIONS):
            dependencies.ACTIONS["echo-ep"] = dependencies.ActionSpec(
                "echo-ep", "Echo", "test", (sys.executable, "-c", "print('hi')")
            )
            response = client.post("/api/dependencies/actions/echo-ep")
            self.assertEqual(response.status_code, 200)
            job_id = response.json()["job_id"]
            # The job finishes on its own; poll the status endpoint.
            for _ in range(100):
                snapshot = client.get(f"/api/dependencies/actions/{job_id}").json()
                if snapshot["status"] != "running":
                    break
                time.sleep(0.02)
        self.assertEqual(snapshot["status"], "ok")

    def test_an_unknown_job_id_is_a_404(self):
        client = self._client(_settings(self.agent_dir))
        self.assertEqual(client.get("/api/dependencies/actions/missing").status_code, 404)


if __name__ == "__main__":
    unittest.main()

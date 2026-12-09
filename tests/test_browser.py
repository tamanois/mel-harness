"""Tests for the MCP-backed browser toolset. No network, no subprocess."""

from __future__ import annotations

import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agents.session import RunResult, RunStatus
from tools import browser as browser_module
from tools.browser import BROWSER_EXPLORE_TOOL, browser_explore_tool, browser_tools

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake"


class _FakeClient:
    def __init__(self, tools, results=None):
        self._tools = tools
        self._results = results or {}
        self.calls = []
        self.closed = False

    def list_tools(self):
        return self._tools

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self._results.get(
            name, {"content": [{"type": "text", "text": "ok"}], "isError": False}
        )

    def close(self):
        self.closed = True


NAV_TOOL = {
    "name": "browser_navigate",
    "description": "Navigate to a URL",
    "inputSchema": {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    },
}
SNAP_TOOL = {
    "name": "browser_snapshot",
    "description": "Capture the accessibility snapshot",
    "inputSchema": {"type": "object", "properties": {}},
}
UPLOAD_TOOL = {
    "name": "browser_file_upload",
    "description": "Upload files from the host",
    "inputSchema": {
        "type": "object",
        "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
    },
}


def _build(tools, results=None, **kwargs):
    captured = {}

    def factory(argv, timeout=None, cwd=None):
        captured["argv"] = argv
        captured["timeout"] = timeout
        captured["cwd"] = cwd
        client = _FakeClient(tools, results)
        captured["client"] = client
        return client

    toolset = browser_tools("npx --yes @playwright/mcp@0.0.86", _client_factory=factory, **kwargs)
    return toolset, captured


class BrowserToolsTests(unittest.TestCase):
    def test_blank_command_returns_empty_toolset(self):
        self.assertFalse(browser_tools(""))

    def test_discovers_one_spec_per_tool(self):
        toolset, _captured = _build([NAV_TOOL, SNAP_TOOL])

        self.assertEqual(toolset.names, ("browser_navigate", "browser_snapshot"))
        self.assertEqual(set(toolset.handlers), {"browser_navigate", "browser_snapshot"})

    def test_headless_appends_flag(self):
        _toolset, captured = _build([NAV_TOOL], headless=True)

        self.assertEqual(captured["argv"][-1], "--headless")

    def test_headless_false_omits_flag(self):
        _toolset, captured = _build([NAV_TOOL], headless=False)

        self.assertNotIn("--headless", captured["argv"])

    def test_forwards_the_sandbox_cwd_to_the_client(self):
        _toolset, captured = _build([NAV_TOOL], cwd="/tmp/agent")

        self.assertEqual(captured["cwd"], "/tmp/agent")

    def test_strips_filename_from_the_arguments(self):
        toolset, captured = _build([SNAP_TOOL])

        result = toolset.handlers["browser_snapshot"](filename="../../escape.txt")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(captured["client"].calls, [("browser_snapshot", {})])

    def test_file_upload_is_blocked_before_reaching_the_server(self):
        toolset, _captured = _build([UPLOAD_TOOL])

        result = toolset.handlers["browser_file_upload"](paths=["/etc/passwd"])

        self.assertEqual(result["status"], "failed")
        self.assertIn("disabled", result["error"])

    def test_an_unpersistable_screenshot_keeps_the_text(self):
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "browser_snapshot": {
                "content": [
                    {"type": "text", "text": "page text"},
                    {"type": "image", "data": image},
                ],
                "isError": False,
            }
        }

        def sink(_data):
            raise ValueError("too large")

        toolset, _captured = _build([SNAP_TOOL], results=results, sink=sink)
        result = toolset.handlers["browser_snapshot"]()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["text"], "page text")
        self.assertNotIn("screenshots", result)

    def test_factory_failure_returns_empty_toolset(self):
        def factory(argv, timeout=None):
            raise RuntimeError("npx missing")

        self.assertFalse(browser_tools("npx foo", _client_factory=factory))

    def test_discovery_and_cleanup_failure_still_returns_empty(self):
        client = _FakeClient([])
        client.list_tools = mock.Mock(side_effect=ValueError("bad discovery"))
        client.close = mock.Mock(side_effect=OSError("cleanup failed"))
        with self.assertLogs(browser_module.LOGGER, level="WARNING"):
            self.assertFalse(browser_tools("npx foo", _client_factory=lambda *args, **kwargs: client))
        client.close.assert_called_once_with()

    def test_handler_forwards_and_returns_text(self):
        toolset, _captured = _build([NAV_TOOL])

        result = toolset.handlers["browser_navigate"](url="https://example.com")

        self.assertEqual(result, {"status": "ok", "text": "ok"})

    def test_handler_marks_is_error(self):
        results = {
            "browser_navigate": {
                "content": [{"type": "text", "text": "boom"}],
                "isError": True,
            }
        }
        toolset, _captured = _build([NAV_TOOL], results=results)

        result = toolset.handlers["browser_navigate"](url="https://x")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "boom")

    def test_handler_persists_screenshots_and_hints(self):
        data = base64.b64encode(PNG_BYTES).decode()
        results = {
            "browser_take_screenshot": {
                "content": [{"type": "image", "data": data, "mimeType": "image/png"}],
                "isError": False,
            }
        }
        shot_tool = {
            "name": "browser_take_screenshot",
            "description": "Take a screenshot",
            "inputSchema": {"type": "object", "properties": {}},
        }
        saved = []

        def sink(png):
            saved.append(png)
            return "evidence/shot-1.png"

        toolset, _captured = _build([shot_tool], results=results, sink=sink)

        result = toolset.handlers["browser_take_screenshot"]()

        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        self.assertEqual(saved, [PNG_BYTES])
        self.assertIn("describe_image", result["hint"])

    def test_handler_catches_client_exception(self):
        class _Boom:
            def list_tools(self):
                return [NAV_TOOL]

            def call(self, name, arguments):
                raise RuntimeError("crash")

            def close(self):
                pass

        toolset = browser_tools("npx foo", _client_factory=lambda argv, timeout=None: _Boom())

        result = toolset.handlers["browser_navigate"](url="https://x")

        self.assertEqual(result["status"], "failed")
        self.assertIn("crash", result["error"])


class AutoDescribeWrapperTests(unittest.TestCase):
    SHOT_TOOL = {
        "name": "browser_take_screenshot",
        "description": "Take a screenshot",
        "inputSchema": {
            "type": "object",
            "properties": {"fullPage": {"type": "boolean"}},
        },
    }

    def _wrapped(self, *, describe=None, stats=None):
        results = {
            "browser_take_screenshot": {
                "content": [
                    {"type": "text", "text": "shot at .playwright-mcp/page-1.png"},
                    {"type": "image", "data": base64.b64encode(PNG_BYTES).decode()},
                ],
                "isError": False,
            }
        }
        saved: list[bytes] = []

        def sink(png: bytes) -> str:
            saved.append(png)
            return "evidence/shot-1.png"

        toolset, captured = _build([self.SHOT_TOOL], results=results, sink=sink)
        describe = describe or (lambda **kwargs: {"description": "a big heading"})
        wrapped = browser_module.wrap_screenshot(toolset, describe, stats=stats)
        return wrapped, captured, saved

    def test_schema_gains_purpose_and_context(self) -> None:
        wrapped, _captured, _saved = self._wrapped()

        function = wrapped.schemas[0]["function"]
        self.assertIn("purpose", function["parameters"]["properties"])
        self.assertIn("context", function["parameters"]["properties"])
        self.assertIn("purpose", function["parameters"]["required"])
        # The original MCP parameters are preserved.
        self.assertIn("fullPage", function["parameters"]["properties"])

    def test_handler_describes_and_drops_the_scratch_path(self) -> None:
        calls: list[dict] = []

        def describe(**kwargs):
            calls.append(kwargs)
            return {"description": "a big heading"}

        wrapped, captured, saved = self._wrapped(describe=describe)
        result = wrapped.handlers["browser_take_screenshot"](
            purpose="read the heading", context="home page"
        )

        self.assertEqual(result["description"], "a big heading")
        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        self.assertNotIn("text", result)
        self.assertNotIn("hint", result)
        self.assertEqual(saved, [PNG_BYTES])
        self.assertEqual(
            calls,
            [
                {
                    "paths": ["evidence/shot-1.png"],
                    "purpose": "read the heading",
                    "context": "home page",
                }
            ],
        )
        # purpose/context are harness-only and never reach the MCP server.
        self.assertEqual(captured["client"].calls, [("browser_take_screenshot", {})])

    def test_describe_failure_keeps_the_screenshot(self) -> None:
        stats = browser_module.BrowserStats()

        def describe(**kwargs):
            raise RuntimeError("vision down")

        wrapped, _captured, _saved = self._wrapped(describe=describe, stats=stats)
        result = wrapped.handlers["browser_take_screenshot"](purpose="x")

        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        self.assertIn("vision down", result["description_error"])
        self.assertEqual(stats.descriptions, [])

    def test_blank_purpose_is_rejected(self) -> None:
        wrapped, _captured, _saved = self._wrapped()

        with self.assertRaises(ValueError):
            wrapped.handlers["browser_take_screenshot"](purpose="   ")

    def test_stats_accumulate_described_paths(self) -> None:
        stats = browser_module.BrowserStats()
        wrapped, _captured, _saved = self._wrapped(stats=stats)

        wrapped.handlers["browser_take_screenshot"](purpose="x")

        self.assertEqual(stats.descriptions, ["evidence/shot-1.png"])

    def test_wrap_without_the_screenshot_tool_is_a_noop(self) -> None:
        toolset, _captured = _build([NAV_TOOL])

        self.assertIs(browser_module.wrap_screenshot(toolset, lambda **kwargs: {}), toolset)


class BrowserExploreTests(unittest.TestCase):
    def test_schema_name_and_required_fields(self) -> None:
        function = BROWSER_EXPLORE_TOOL["function"]

        self.assertEqual(function["name"], "browser_explore")
        self.assertEqual(function["parameters"]["required"], ["objective"])

    def test_tool_binds_the_runner(self) -> None:
        toolset = browser_explore_tool(lambda prompt: "done")

        self.assertEqual(toolset.names, ("browser_explore",))
        self.assertEqual(set(toolset.handlers), {"browser_explore"})

    def test_handler_returns_the_report(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(
                status=RunStatus.COMPLETED,
                text="## Findings\n- heading renders",
                iterations=3,
                tool_calls_made=4,
            )

        handler = browser_explore_tool(runner).handlers["browser_explore"]
        result = handler(objective="verify the heading")

        self.assertEqual(result["report"], "## Findings\n- heading renders")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 4)
        self.assertFalse(result["truncated"])
        self.assertEqual(prompts, ["verify the heading"])

    def test_url_prefixes_the_prompt(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        browser_explore_tool(runner).handlers["browser_explore"](
            objective="check the layout", url="https://example.com"
        )

        self.assertEqual(prompts, ["Start at https://example.com\n\ncheck the layout"])

    def test_context_is_included(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        browser_explore_tool(runner).handlers["browser_explore"](
            objective="check the price of the Pro plan",
            url="https://example.com/pricing",
            context="The Pro plan is the second tier; prices are in EUR.",
        )

        self.assertEqual(
            prompts,
            [
                "Context:\nThe Pro plan is the second tier; prices are in EUR."
                "\n\nStart at https://example.com/pricing"
                "\n\ncheck the price of the Pro plan"
            ],
        )

    def test_context_without_url(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        browser_explore_tool(runner).handlers["browser_explore"](
            objective="check the heading", context="The page is a demo."
        )

        self.assertEqual(prompts, ["Context:\nThe page is a demo.\n\ncheck the heading"])

    def test_blank_objective_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            browser_explore_tool(lambda prompt: "x").handlers["browser_explore"](
                objective="   "
            )

    def test_returns_the_delegation_evidence_ids(self) -> None:
        stats = browser_module.BrowserStats()

        def runner(prompt: str) -> RunResult:
            stats.screenshots.extend(["evidence/a.png", "evidence/b.png"])
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        handler = browser_explore_tool(runner, stats=stats).handlers["browser_explore"]
        result = handler(objective="check")

        self.assertEqual(result["evidence_ids"], ["evidence/a.png", "evidence/b.png"])

    def test_resets_the_stats_per_delegation(self) -> None:
        stats = browser_module.BrowserStats()
        stats.screenshots.append("stale.png")

        def runner(prompt: str) -> RunResult:
            stats.screenshots.append("fresh.png")
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        handler = browser_explore_tool(runner, stats=stats).handlers["browser_explore"]
        result = handler(objective="check")

        self.assertEqual(result["evidence_ids"], ["fresh.png"])

    def test_logs_the_delegation_start_and_done(self) -> None:
        stats = browser_module.BrowserStats()

        def runner(prompt: str) -> RunResult:
            stats.screenshots.append("evidence/a.png")
            stats.descriptions.append("evidence/a.png")
            return RunResult(
                status=RunStatus.COMPLETED, text="ok", tool_calls_made=2
            )

        handler = browser_explore_tool(runner, stats=stats).handlers["browser_explore"]
        with self.assertLogs("tools.browser", level="INFO") as logs:
            handler(objective="check", url="https://example.com")

        joined = "\n".join(logs.output)
        self.assertIn("browser delegation started", joined)
        self.assertIn("browser delegation done", joined)
        self.assertIn("screenshots=1", joined)
        self.assertIn("describes=1", joined)

    def test_on_event_reports_start_and_done(self) -> None:
        events: list[dict] = []
        stats = browser_module.BrowserStats()

        def runner(prompt: str) -> RunResult:
            stats.screenshots.append("evidence/a.png")
            return RunResult(status=RunStatus.COMPLETED, text="ok", tool_calls_made=3)

        handler = browser_explore_tool(
            runner, stats=stats, on_event=events.append
        ).handlers["browser_explore"]
        handler(objective="check the pricing page", url="https://example.com/pricing")

        self.assertEqual([event["phase"] for event in events], ["start", "done"])
        self.assertEqual(events[0]["objective"], "check the pricing page")
        self.assertEqual(events[0]["url"], "https://example.com/pricing")
        done = events[1]
        self.assertEqual(done["tool_calls"], 3)
        self.assertEqual(done["screenshots"], 1)
        self.assertEqual(done["stop"], "completed")
        self.assertGreaterEqual(done["elapsed_s"], 0.0)

    def test_a_raising_event_observer_does_not_break_the_delegation(self) -> None:
        def boom(event: dict) -> None:
            raise RuntimeError("console exploded")

        handler = browser_explore_tool(
            lambda prompt: RunResult(status=RunStatus.COMPLETED, text="ok"),
            on_event=boom,
        ).handlers["browser_explore"]

        result = handler(objective="check")

        self.assertEqual(result["status"], "completed")

    def test_a_failed_subagent_is_marked_truncated(self) -> None:
        def runner(prompt: str) -> RunResult:
            return RunResult(
                status=RunStatus.FAILED, text="", stop_reason="max_agent_loop"
            )

        result = browser_explore_tool(runner).handlers["browser_explore"](
            objective="check it"
        )

        self.assertTrue(result["truncated"])
        self.assertEqual(result["stop_reason"], "max_agent_loop")
        self.assertIn("hint", result)


class BrowserStartupTests(unittest.TestCase):
    """The default command never spawns a missing launcher, and one process reuses one server."""

    def setUp(self) -> None:
        browser_module._CLIENTS.clear()
        self.addCleanup(browser_module._CLIENTS.clear)

    def test_a_missing_launcher_returns_empty_without_spawning(self) -> None:
        with mock.patch.object(browser_module.shutil, "which", return_value=None), \
                mock.patch.object(browser_module, "McpClient") as factory:
            toolset = browser_tools("npx --yes @playwright/mcp@0.0.86 --browser chromium")

        self.assertFalse(toolset)
        factory.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Native Windows command-line parsing")
    def test_windows_quoting_and_literal_shell_metacharacters(self) -> None:
        self.assertEqual(browser_module._command_argv(
            '"C:\\Program Files\\node.exe" "C:\\npm dir\\npx-cli.js" "a&b" "%PATH%"'
        ), [r"C:\Program Files\node.exe", r"C:\npm dir\npx-cli.js", "a&b", "%PATH%"])
        with self.assertRaises(ValueError):
            browser_module._command_argv('npx "unterminated')

    def test_npx_batch_resolves_to_node_without_shell(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root)
            launcher = prefix / "npx.cmd"
            script = prefix / "node_modules" / "npm" / "bin" / "npx-cli.js"
            script.parent.mkdir(parents=True)
            script.touch()
            node = prefix / "separate" / "node.exe"
            node.parent.mkdir()
            node.touch()
            with mock.patch.object(browser_module, "Path", type(prefix)), \
                    mock.patch.object(browser_module.os, "name", "nt"), mock.patch.object(
                browser_module.shutil, "which", side_effect=[str(launcher), str(node)]
            ):
                argv = browser_module._resolve_argv(["npx.cmd", "a&b", "%PATH%"])
            self.assertEqual(argv, [str(node), str(script), "a&b", "%PATH%"])

    def test_unknown_batch_wrapper_is_not_launched(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root)
            with mock.patch.object(browser_module, "Path", type(prefix)), \
                    mock.patch.object(browser_module.os, "name", "nt"), \
                    mock.patch.object(browser_module.shutil, "which", return_value=str(prefix / "other.cmd")):
                with self.assertRaises(ValueError):
                    browser_module._resolve_argv(["other.cmd", "a&b"])

    def test_dead_cache_is_replaced_even_when_cleanup_fails(self) -> None:
        stale = mock.Mock(alive=False)
        stale.close.side_effect = OSError("cleanup failed")
        fresh = _FakeClient([NAV_TOOL])
        key = (("resolved", "--headless"), 5.0, None)
        browser_module._CLIENTS[key] = (stale, [NAV_TOOL])
        with mock.patch.object(browser_module, "_resolve_argv", return_value=["resolved"]), \
                mock.patch.object(browser_module, "McpClient", return_value=fresh):
            self.assertTrue(browser_tools("npx", timeout=5.0))
        self.assertIs(browser_module._CLIENTS[key][0], fresh)
        stale.close.assert_called_once_with()

    def test_a_second_call_reuses_the_server(self) -> None:
        constructed: list[object] = []

        class _Client:
            def __init__(self, argv, timeout=None, cwd=None):
                constructed.append(self)

            def list_tools(self):
                return [NAV_TOOL]

            def close(self):
                pass

        with mock.patch.object(browser_module.shutil, "which", return_value="/usr/bin/npx"), \
                mock.patch.object(browser_module, "McpClient", _Client):
            first = browser_tools("npx --yes @playwright/mcp@0.0.86", timeout=5.0)
            second = browser_tools("npx --yes @playwright/mcp@0.0.86", timeout=5.0)

        self.assertEqual(len(constructed), 1)
        self.assertEqual(first.names, ("browser_navigate",))
        self.assertEqual(second.names, first.names)


if __name__ == "__main__":
    unittest.main()

"""Tests for the MCP-backed computer toolset. No network, no subprocess."""

from __future__ import annotations

import base64
import unittest
from unittest import mock

from agents.session import RunResult, RunStatus
from tools import computer as computer_module
from tools.computer import ComputerStats, computer_tools, computer_use_tool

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


LAUNCH_TOOL = {
    "name": "launch_app",
    "description": "Launch an app by name",
    "inputSchema": {
        "type": "object",
        "properties": {"app": {"type": "string"}},
        "required": ["app"],
    },
}
STATE_TOOL = {
    "name": "get_window_state",
    "description": "Read the window tree and screenshot it",
    "inputSchema": {"type": "object", "properties": {}},
}
KILL_TOOL = {
    "name": "kill_app",
    "description": "Kill an app",
    "inputSchema": {
        "type": "object",
        "properties": {"app": {"type": "string"}},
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

    toolset = computer_tools("cua-driver mcp", _client_factory=factory, **kwargs)
    return toolset, captured


class ComputerToolsTests(unittest.TestCase):
    def test_blank_command_returns_empty_toolset(self):
        self.assertFalse(computer_tools(""))

    def test_discovers_one_spec_per_tool(self):
        toolset, _captured = _build([LAUNCH_TOOL, STATE_TOOL])

        self.assertEqual(toolset.names, ("launch_app", "get_window_state"))
        self.assertEqual(set(toolset.handlers), {"launch_app", "get_window_state"})

    def test_forwards_the_argv_timeout_and_cwd_to_the_client(self):
        _toolset, captured = _build([LAUNCH_TOOL], timeout=7.5, cwd="/tmp/agent")

        self.assertEqual(captured["argv"], ["cua-driver", "mcp"])
        self.assertEqual(captured["timeout"], 7.5)
        self.assertEqual(captured["cwd"], "/tmp/agent")

    def test_handler_forwards_and_returns_text(self):
        toolset, _captured = _build([LAUNCH_TOOL])

        result = toolset.handlers["launch_app"](app="Calculator")

        self.assertEqual(result, {"status": "ok", "text": "ok"})
        self.assertIn(("launch_app", {"app": "Calculator"}), _captured["client"].calls)

    def test_a_driver_argument_named_name_forwards_without_collision(self):
        toolset, captured = _build([LAUNCH_TOOL])

        result = toolset.handlers["launch_app"](name="gnome-calculator")

        self.assertEqual(result["status"], "ok")
        self.assertIn(
            ("launch_app", {"name": "gnome-calculator"}), captured["client"].calls
        )

    def test_handler_marks_is_error(self):
        results = {
            "launch_app": {
                "content": [{"type": "text", "text": "boom"}],
                "isError": True,
            }
        }
        toolset, _captured = _build([LAUNCH_TOOL], results=results)

        result = toolset.handlers["launch_app"](app="Calculator")

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "boom")

    def test_blocked_tools_never_reach_the_client(self):
        toolset, captured = _build([KILL_TOOL])

        result = toolset.handlers["kill_app"](app="Calculator")

        self.assertEqual(result["status"], "failed")
        self.assertIn("disabled", result["error"])
        self.assertEqual(captured["client"].calls, [])

    def test_strips_filename_from_the_arguments(self):
        toolset, captured = _build([STATE_TOOL])

        result = toolset.handlers["get_window_state"](filename="../../escape.png")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(captured["client"].calls, [("get_window_state", {})])

    def test_persists_screenshots_and_keeps_the_text(self):
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "get_window_state": {
                "content": [
                    {"type": "text", "text": "window tree"},
                    {"type": "image", "data": image},
                ],
                "isError": False,
            }
        }
        saved: list[bytes] = []

        def sink(png: bytes) -> str:
            saved.append(png)
            return "evidence/shot-1.png"

        toolset, _captured = _build([STATE_TOOL], results=results, sink=sink)

        result = toolset.handlers["get_window_state"]()

        self.assertEqual(result["text"], "window tree")
        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        self.assertEqual(saved, [PNG_BYTES])

    def test_an_unpersistable_screenshot_keeps_the_text(self):
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "get_window_state": {
                "content": [
                    {"type": "text", "text": "window tree"},
                    {"type": "image", "data": image},
                ],
                "isError": False,
            }
        }

        def sink(_data):
            raise ValueError("too large")

        toolset, _captured = _build([STATE_TOOL], results=results, sink=sink)
        result = toolset.handlers["get_window_state"]()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["text"], "window tree")
        self.assertNotIn("screenshots", result)

    def test_handler_catches_client_exception(self):
        class _Boom:
            def list_tools(self):
                return [LAUNCH_TOOL]

            def call(self, name, arguments):
                raise RuntimeError("crash")

            def close(self):
                pass

        toolset = computer_tools(
            "cua-driver mcp", _client_factory=lambda argv, timeout=None: _Boom()
        )

        result = toolset.handlers["launch_app"](app="Calculator")

        self.assertEqual(result["status"], "failed")
        self.assertIn("crash", result["error"])

    def test_factory_failure_returns_empty_toolset_and_logs(self):
        def factory(argv, timeout=None):
            raise RuntimeError("cua-driver missing")

        with self.assertLogs("tools.computer", level="WARNING") as logs:
            toolset = computer_tools("cua-driver mcp", _client_factory=factory)

        self.assertFalse(toolset)
        self.assertIn("computer tools unavailable", "\n".join(logs.output))


class ComputerStartupTests(unittest.TestCase):
    """The default command never spawns a missing launcher, and one process reuses one server."""

    def setUp(self) -> None:
        computer_module._CLIENTS.clear()
        self.addCleanup(computer_module._CLIENTS.clear)

    def test_a_missing_launcher_returns_empty_without_spawning(self) -> None:
        with mock.patch.object(computer_module.shutil, "which", return_value=None), \
                mock.patch.object(computer_module, "McpClient") as factory:
            toolset = computer_tools("cua-driver mcp")

        self.assertFalse(toolset)
        factory.assert_not_called()

    def test_a_second_call_reuses_the_server(self) -> None:
        constructed: list[object] = []

        class _Client:
            def __init__(self, argv, timeout=None, cwd=None):
                constructed.append(self)

            def list_tools(self):
                return [LAUNCH_TOOL]

            def close(self):
                pass

        with mock.patch.object(computer_module.shutil, "which", return_value="/usr/bin/cua-driver"), \
                mock.patch.object(computer_module, "McpClient", _Client):
            first = computer_tools("cua-driver mcp", timeout=5.0)
            second = computer_tools("cua-driver mcp", timeout=5.0)

        self.assertEqual(len(constructed), 1)
        self.assertEqual(first.names, ("launch_app",))
        self.assertEqual(second.names, first.names)


class WrapStateScreenshotTests(unittest.TestCase):
    def _wrapped(self, results=None, *, describe=None, stats=None, tools=None):
        toolset, captured = _build(
            tools if tools is not None else [STATE_TOOL],
            results=results,
            sink=lambda png: "evidence/shot-1.png",
        )
        describe = describe or (lambda **kwargs: {"description": "a calculator window"})
        wrapped = computer_module.wrap_state_screenshot(toolset, describe, stats=stats)
        return wrapped, captured

    def test_schema_gains_purpose_and_context(self) -> None:
        wrapped, _captured = self._wrapped()

        function = wrapped.schemas[0]["function"]
        self.assertIn("purpose", function["parameters"]["properties"])
        self.assertIn("context", function["parameters"]["properties"])
        self.assertIn("purpose", function["parameters"]["required"])

    def test_handler_describes_the_shot_and_keeps_the_tree(self) -> None:
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "get_window_state": {
                "content": [
                    {"type": "text", "text": "window tree"},
                    {"type": "image", "data": image},
                ],
                "isError": False,
            }
        }
        wrapped, captured = self._wrapped(results=results)

        result = wrapped.handlers["get_window_state"](
            purpose="read the displayed number", context="after clicking 6 x 7"
        )

        self.assertEqual(result["description"], "a calculator window")
        # The accessibility tree is the computer agent's primary content: kept.
        self.assertEqual(result["text"], "window tree")
        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        # purpose/context are harness-only and never reach the MCP server.
        self.assertEqual(captured["client"].calls, [("get_window_state", {})])

    def test_tree_only_result_gets_no_description(self) -> None:
        results = {
            "get_window_state": {
                "content": [{"type": "text", "text": "window tree"}],
                "isError": False,
            }
        }
        wrapped, _captured = self._wrapped(results=results)

        result = wrapped.handlers["get_window_state"](purpose="read the heading")

        self.assertEqual(result["status"], "ok")
        self.assertNotIn("description", result)

    def test_describe_failure_keeps_the_screenshot(self) -> None:
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "get_window_state": {
                "content": [{"type": "image", "data": image}],
                "isError": False,
            }
        }
        stats = ComputerStats()

        def describe(**kwargs):
            raise RuntimeError("vision down")

        wrapped, _captured = self._wrapped(results=results, describe=describe, stats=stats)
        result = wrapped.handlers["get_window_state"](purpose="x")

        self.assertEqual(result["screenshots"], ["evidence/shot-1.png"])
        self.assertIn("vision down", result["description_error"])
        self.assertEqual(stats.descriptions, [])

    def test_blank_purpose_is_rejected(self) -> None:
        wrapped, _captured = self._wrapped()

        with self.assertRaises(ValueError):
            wrapped.handlers["get_window_state"](purpose="   ")

    def test_stats_accumulate_described_paths(self) -> None:
        image = base64.b64encode(PNG_BYTES).decode("ascii")
        results = {
            "get_window_state": {
                "content": [{"type": "image", "data": image}],
                "isError": False,
            }
        }
        stats = ComputerStats()
        wrapped, _captured = self._wrapped(results=results, stats=stats)

        wrapped.handlers["get_window_state"](purpose="x")

        self.assertEqual(stats.descriptions, ["evidence/shot-1.png"])

    def test_wrap_without_a_screenshot_tool_changes_nothing(self) -> None:
        toolset, _captured = _build([LAUNCH_TOOL])

        wrapped = computer_module.wrap_state_screenshot(toolset, lambda **kwargs: {})

        self.assertEqual(wrapped.names, toolset.names)


class ComputerUseToolTests(unittest.TestCase):
    def test_schema_name_and_required_fields(self) -> None:
        function = computer_module.COMPUTER_USE_TOOL["function"]

        self.assertEqual(function["name"], "computer_use")
        self.assertEqual(function["parameters"]["required"], ["objective"])

    def test_tool_binds_the_runner(self) -> None:
        toolset = computer_use_tool(lambda prompt: "done")

        self.assertEqual(toolset.names, ("computer_use",))
        self.assertEqual(set(toolset.handlers), {"computer_use"})

    def test_handler_returns_the_report(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(
                status=RunStatus.COMPLETED,
                text="## Findings\n- 6 x 7 = 42",
                iterations=3,
                tool_calls_made=4,
            )

        handler = computer_use_tool(runner).handlers["computer_use"]
        result = handler(objective="open the Calculator and compute 6 x 7")

        self.assertEqual(result["report"], "## Findings\n- 6 x 7 = 42")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["iterations"], 3)
        self.assertEqual(result["tool_calls"], 4)
        self.assertFalse(result["truncated"])
        self.assertEqual(result["evidence_ids"], [])
        self.assertEqual(prompts, ["open the Calculator and compute 6 x 7"])

    def test_context_prefixes_the_prompt(self) -> None:
        prompts: list[str] = []

        def runner(prompt: str) -> RunResult:
            prompts.append(prompt)
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        computer_use_tool(runner).handlers["computer_use"](
            objective="check the result", context="The app is Calculator.app"
        )

        self.assertEqual(
            prompts, ["Context:\nThe app is Calculator.app\n\ncheck the result"]
        )

    def test_blank_objective_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            computer_use_tool(lambda prompt: "x").handlers["computer_use"](objective="  ")

    def test_returns_the_delegation_evidence_ids_and_resets_per_call(self) -> None:
        stats = ComputerStats()
        stats.screenshots.append("stale.png")

        def runner(prompt: str) -> RunResult:
            stats.screenshots.extend(["evidence/a.png", "evidence/b.png"])
            return RunResult(status=RunStatus.COMPLETED, text="ok")

        handler = computer_use_tool(runner, stats=stats).handlers["computer_use"]
        result = handler(objective="check")

        self.assertEqual(result["evidence_ids"], ["evidence/a.png", "evidence/b.png"])

    def test_a_failed_subagent_is_marked_truncated(self) -> None:
        def runner(prompt: str) -> RunResult:
            return RunResult(status=RunStatus.FAILED, text="", stop_reason="max_agent_loop")

        result = computer_use_tool(runner).handlers["computer_use"](objective="check it")

        self.assertTrue(result["truncated"])
        self.assertEqual(result["stop_reason"], "max_agent_loop")
        self.assertIn("hint", result)

    def test_logs_the_delegation_start_and_done(self) -> None:
        stats = ComputerStats()

        def runner(prompt: str) -> RunResult:
            stats.screenshots.append("evidence/a.png")
            stats.descriptions.append("evidence/a.png")
            return RunResult(status=RunStatus.COMPLETED, text="ok", tool_calls_made=2)

        handler = computer_use_tool(runner, stats=stats).handlers["computer_use"]
        with self.assertLogs("tools.computer", level="INFO") as logs:
            handler(objective="check")

        joined = "\n".join(logs.output)
        self.assertIn("computer delegation started", joined)
        self.assertIn("computer delegation done", joined)
        self.assertIn("screenshots=1", joined)


if __name__ == "__main__":
    unittest.main()
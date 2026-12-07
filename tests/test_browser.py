"""Tests for the MCP-backed browser toolset. No network, no subprocess."""

from __future__ import annotations

import base64
import unittest

from tools.browser import browser_tools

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


def _build(tools, results=None, **kwargs):
    captured = {}

    def factory(argv, timeout=None):
        captured["argv"] = argv
        captured["timeout"] = timeout
        return _FakeClient(tools, results)

    toolset = browser_tools("npx --yes @playwright/mcp@latest", _client_factory=factory, **kwargs)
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

    def test_factory_failure_returns_empty_toolset(self):
        def factory(argv, timeout=None):
            raise RuntimeError("npx missing")

        self.assertFalse(browser_tools("npx foo", _client_factory=factory))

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


if __name__ == "__main__":
    unittest.main()

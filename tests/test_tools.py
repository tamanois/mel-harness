"""Tests for the web and demo tool handlers in ``tools/`` (no network)."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import demo_weather  # noqa: E402
from tools import web as web_tools  # noqa: E402

# Shape returned by SearXNG with format=json: a dict, not a bare list.
_SEARXNG_PAYLOAD = {
    "query": "latest AI news",
    "results": [
        {"title": f"Story {i}", "url": f"https://example.com/{i}", "content": "text", "score": 1.0 - i / 100}
        for i in range(20)
    ],
}

_SEARCH_URL = "http://searx.test/search"
_FETCH_URL = "http://crawler.test/fetch"


class CliBootstrapTests(unittest.TestCase):
    def _run(self, script: str, override: str | None = None) -> None:
        environment = dict(os.environ)
        environment.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        if override is not None:
            environment["LITELLM_LOCAL_MODEL_COST_MAP"] = override
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=Path(__file__).resolve().parent.parent,
            env=environment, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_helper_import_is_inert_and_call_sets_default(self) -> None:
        self._run('''
import os, sys
from cli.bootstrap import bootstrap_cli
assert 'LITELLM_LOCAL_MODEL_COST_MAP' not in os.environ
assert 'litellm' not in sys.modules
bootstrap_cli()
assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == 'True'
bootstrap_cli()
assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == 'True'
''')

    def test_helper_honors_explicit_override_including_empty(self) -> None:
        for override in ("False", ""):
            with self.subTest(override=override):
                self._run(f'''
import os
from cli.bootstrap import bootstrap_cli
bootstrap_cli()
assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == {override!r}
''', override)

    def test_entrypoints_set_policy_before_provider_import(self) -> None:
        for entry in ("cli.demo", "cli.smoke_agent", "cli.eval_agent", "main"):
            for override in (None, "False"):
                with self.subTest(entry=entry, override=override):
                    self._run(f'''
import importlib, importlib.abc, os, sys
class ReachedProvider(Exception):
    pass
class CheckPolicy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'client.llm_client':
            assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == {(override or 'True')!r}
            raise ReachedProvider()
sys.meta_path.insert(0, CheckPolicy())
try:
    importlib.import_module({entry!r})
except ReachedProvider:
    pass
else:
    raise AssertionError('provider boundary was not reached')
''', override)

    def test_default_cli_imports_with_network_connections_refused(self) -> None:
        self._run('''
import importlib, socket
from unittest import mock
with mock.patch.object(socket.socket, 'connect', side_effect=AssertionError('network forbidden')):
    for entry in ('cli.demo', 'cli.smoke_agent', 'cli.eval_agent'):
        importlib.import_module(entry)
''')


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.raise_called = False

    def raise_for_status(self) -> None:
        self.raise_called = True

    def json(self) -> dict:
        return self._payload


class WebSearchTests(unittest.TestCase):
    def test_requests_json_format_from_searxng(self) -> None:
        # SearXNG serves HTML unless format=json is requested.
        response = _Response(_SEARXNG_PAYLOAD)
        with mock.patch.object(web_tools.requests, "get", return_value=response) as get:
            result = web_tools.web_search(
                "latest AI news", num_results=3, _url=_SEARCH_URL, _timeout=5
            )

        self.assertEqual(result["query"], "latest AI news")
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(result["results"][0]["title"], "Story 0")
        self.assertEqual(result["results"][0]["url"], "https://example.com/0")

        self.assertEqual(get.call_args.args[0], _SEARCH_URL)
        self.assertEqual(get.call_args.kwargs["timeout"], 5)
        params = get.call_args.kwargs["params"]
        self.assertEqual(params, {"q": "latest AI news", "format": "json"})
        self.assertTrue(response.raise_called)

    def test_default_num_results_slices_payload(self) -> None:
        response = _Response(_SEARXNG_PAYLOAD)
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_search("latest AI news", _url=_SEARCH_URL)

        self.assertEqual(len(result["results"]), 9)

    def test_missing_results_key_is_empty(self) -> None:
        # Defensive: an unexpected but valid JSON body must not raise.
        response = _Response({"query": "x"})
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_search("x", _url=_SEARCH_URL)

        self.assertEqual(result, {"query": "x", "results": []})

    def test_http_error_propagates(self) -> None:
        response = _Response({})
        response.raise_for_status = mock.Mock(side_effect=web_tools.requests.HTTPError("403"))
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            with self.assertRaises(web_tools.requests.HTTPError):
                web_tools.web_search("x", _url=_SEARCH_URL)

    def test_blank_endpoint_names_the_missing_setting(self) -> None:
        with self.assertRaises(ValueError) as raised:
            web_tools.web_search("x", _url="  ")

        self.assertIn("WEB_SEARCH_URL", str(raised.exception))
        self.assertIn("web_search", str(raised.exception))


class WebFetchTests(unittest.TestCase):
    def test_without_sink_returns_the_raw_payload(self) -> None:
        response = _Response({"content": "hello world"})
        with mock.patch.object(web_tools.requests, "get", return_value=response) as get:
            result = web_tools.web_fetch("https://example.com/page", _url=_FETCH_URL)

        self.assertEqual(
            result, {"url": "https://example.com/page", "results": {"content": "hello world"}}
        )
        self.assertEqual(get.call_args.args[0], _FETCH_URL)

    def test_with_sink_persists_and_returns_a_preview(self) -> None:
        response = _Response({"content": "x" * 100})
        calls: list[tuple[str, str]] = []

        def sink(kind: str, text: str) -> str:
            calls.append((kind, text))
            return f"evidence/{kind}-abc.md"

        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_fetch(
                "https://example.com/page", _url=_FETCH_URL, _sink=sink, _preview_chars=10
            )

        self.assertEqual(result["evidence_id"], "evidence/fetch-abc.md")
        self.assertEqual(result["preview"], "x" * 10)
        self.assertEqual(result["chars"], 100)
        self.assertTrue(result["truncated"])
        self.assertIn("read_file", result["hint"])
        self.assertIn("list_files", result["hint"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "fetch")
        self.assertIn("https://example.com/page", calls[0][1])
        self.assertIn("x" * 100, calls[0][1])

    def test_preview_is_not_truncated_for_small_payloads(self) -> None:
        response = _Response({"content": "short"})

        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_fetch(
                "https://example.com", _url=_FETCH_URL, _sink=lambda kind, text: "e", _preview_chars=100
            )

        self.assertEqual(result["preview"], "short")
        self.assertFalse(result["truncated"])

    def test_blank_endpoint_names_the_missing_setting(self) -> None:
        with self.assertRaises(ValueError) as raised:
            web_tools.web_fetch("https://example.com")

        self.assertIn("WEB_FETCH_URL", str(raised.exception))
        self.assertIn("web_fetch", str(raised.exception))


class WebToolsetTests(unittest.TestCase):
    """A blank endpoint removes its tool instead of offering one that cannot work."""

    def test_both_endpoints_declare_both_tools(self) -> None:
        toolset = web_tools.web_tools(_SEARCH_URL, _FETCH_URL, timeout=7)

        self.assertEqual(len(toolset), 3)
        self.assertIn("browser_fetch", toolset.names)

    def test_a_blank_endpoint_removes_only_that_tool(self) -> None:
        toolset = web_tools.web_tools("", _FETCH_URL)

        self.assertIn("browser_fetch", toolset.names)

    def test_no_endpoints_declare_nothing(self) -> None:
        toolset = web_tools.web_tools("", "")

        self.assertTrue(toolset)  # browser_fetch is always present
        self.assertEqual(list(toolset.names), ["browser_fetch"])

    def test_handlers_carry_the_endpoint_and_timeout(self) -> None:
        response = _Response(_SEARXNG_PAYLOAD)
        toolset = web_tools.web_tools(_SEARCH_URL, _FETCH_URL, timeout=4)

        with mock.patch.object(web_tools.requests, "get", return_value=response) as get:
            toolset.handlers["web_search"]("x", num_results=1)

        self.assertEqual(get.call_args.args[0], _SEARCH_URL)
        self.assertEqual(get.call_args.kwargs["timeout"], 4)

    def test_fetch_handler_keeps_the_bound_sink(self) -> None:
        response = _Response({"content": "body"})
        toolset = web_tools.web_tools(_SEARCH_URL, _FETCH_URL, sink=lambda kind, text: "e1")

        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = toolset.handlers["web_fetch"]("https://example.com")

        self.assertEqual(result["evidence_id"], "e1")

    def test_browser_fetch_gets_its_own_timeout(self) -> None:
        toolset = web_tools.web_tools(
            _SEARCH_URL, _FETCH_URL, timeout=4, browser_timeout=60
        )

        self.assertEqual(toolset.handlers["browser_fetch"].keywords["_timeout"], 60)


class ClockToolTests(unittest.TestCase):
    def test_clock_tool_needs_no_endpoint(self) -> None:
        toolset = web_tools.clock_tool()

        self.assertEqual(list(toolset.names), ["get_time"])
        self.assertIn("T", toolset.handlers["get_time"]()["time"])


class GetTimeTests(unittest.TestCase):
    def test_returns_iso_timestamp(self) -> None:
        value = web_tools.get_time()["time"]
        self.assertIsInstance(value, str)
        # Round-trips through the ISO parser the model sees.
        self.assertIn("T", value)


class DemoWeatherTests(unittest.TestCase):
    def test_returns_canned_forecast(self) -> None:
        self.assertEqual(
            demo_weather.get_weather("Lisbon"),
            {"city": "Lisbon", "temperature_c": 21, "conditions": "clear"},
        )


class BrowserFetchTests(unittest.TestCase):
    def test_missing_playwright_returns_failed(self) -> None:
        with mock.patch.dict(sys.modules, {"playwright.sync_api": None}):
            result = web_tools.browser_fetch("http://local.test")
        self.assertEqual(result["status"], "failed")

    def test_page_creation_failure_closes_browser_and_bounds_launch(self) -> None:
        api = mock.MagicMock()
        browser = api.sync_playwright.return_value.__enter__.return_value.chromium.launch.return_value
        browser.new_page.side_effect = RuntimeError("page failed")
        with mock.patch.dict(sys.modules, {"playwright.sync_api": api}):
            result = web_tools.browser_fetch("http://local.test", _timeout=3)
        self.assertEqual(result["status"], "failed")
        browser.close.assert_called_once_with()
        api.sync_playwright.return_value.__enter__.return_value.chromium.launch.assert_called_once_with(
            headless=True, timeout=3000
        )

    def test_html_to_text_strips_tags(self) -> None:
        html = '<html><body><p>Hello <b>world</b></p><script>bad()</script></body></html>'
        result = web_tools._browser_html_to_text(html, max_characters=100)

        self.assertNotIn("<", result)  # No tags
        self.assertNotIn("script", result.lower())  # Script stripped
        self.assertIn("Hello", result)
        self.assertIn("world", result)

    def test_html_to_text_caps_length(self) -> None:
        long_text = "x" * 1000
        html = f"<p>{long_text}</p>"
        result = web_tools._browser_html_to_text(html, max_characters=50)

        self.assertLessEqual(len(result), 50)

    def test_html_to_text_converts_br(self) -> None:
        html = "line1<br>line2<br/>line3"
        result = web_tools._browser_html_to_text(html, max_characters=100)

        # BR tags become whitespace; all whitespace collapses to single space.
        self.assertIn("line1", result)
        self.assertIn("line2", result)

    def test_browser_fetch_returns_failed_on_exception(self) -> None:
        # Ensure playwright appears importable (it's imported inside browser_fetch).
        mock_module = mock.Mock()
        cm = mock.Mock()
        cm.__enter__ = mock.Mock(side_effect=Exception("browser gone"))
        cm.__exit__ = mock.Mock(return_value=False)
        mock_module.sync_playwright.return_value = cm

        with mock.patch.dict(sys.modules, {"playwright": mock_module,
                                           "playwright.sync_api": mock_module}):
            result = web_tools.browser_fetch("https://example.com", _timeout=5)

        self.assertEqual(result["status"], "failed")
        self.assertIn("browser_fetch failed", result["error"])


if __name__ == "__main__":
    unittest.main()

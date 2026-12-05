"""Tests for the web and demo tool handlers in ``tools/`` (no network)."""

from __future__ import annotations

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

        self.assertEqual(list(toolset.names), ["web_search", "web_fetch"])
        self.assertEqual(set(toolset.handlers), {"web_search", "web_fetch"})

    def test_a_blank_endpoint_removes_only_that_tool(self) -> None:
        toolset = web_tools.web_tools("", _FETCH_URL)

        self.assertEqual(list(toolset.names), ["web_fetch"])

    def test_no_endpoints_declare_nothing(self) -> None:
        toolset = web_tools.web_tools("", "")

        self.assertFalse(toolset)
        self.assertEqual(toolset.schemas, [])
        self.assertEqual(toolset.handlers, {})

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


if __name__ == "__main__":
    unittest.main()

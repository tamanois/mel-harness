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
            result = web_tools.web_search("latest AI news", num_results=3)

        self.assertEqual(result["query"], "latest AI news")
        self.assertEqual(len(result["results"]), 3)
        self.assertEqual(result["results"][0]["title"], "Story 0")
        self.assertEqual(result["results"][0]["url"], "https://example.com/0")

        params = get.call_args.kwargs["params"]
        self.assertEqual(params, {"q": "latest AI news", "format": "json"})
        self.assertTrue(response.raise_called)

    def test_default_num_results_slices_payload(self) -> None:
        response = _Response(_SEARXNG_PAYLOAD)
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_search("latest AI news")

        self.assertEqual(len(result["results"]), 9)

    def test_missing_results_key_is_empty(self) -> None:
        # Defensive: an unexpected but valid JSON body must not raise.
        response = _Response({"query": "x"})
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            result = web_tools.web_search("x")

        self.assertEqual(result, {"query": "x", "results": []})

    def test_http_error_propagates(self) -> None:
        response = _Response({})
        response.raise_for_status = mock.Mock(side_effect=web_tools.requests.HTTPError("403"))
        with mock.patch.object(web_tools.requests, "get", return_value=response):
            with self.assertRaises(web_tools.requests.HTTPError):
                web_tools.web_search("x")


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

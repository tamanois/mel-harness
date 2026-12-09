"""Web and clock tools used by the agent and the demos."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime
from functools import partial
from typing import Any

import requests

from core.text import stringify
from tools.spec import ToolSet, ToolSpec

GET_TIME_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Return the current time.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def get_time() -> dict[str, Any]:
    """Return the current local time in ISO-8601 form."""
    return {"time": datetime.now().isoformat()}


def clock_tool() -> ToolSet:
    """The clock tool, which needs no endpoint or wiring."""
    return ToolSet.of(ToolSpec.from_schema(GET_TIME_TOOL, get_time))


WEB_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Perform a web search and return the top results.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "num_results": {
                    "type": "integer",
                    "description": "Max number of results to return",
                    "default": 9,
                },
            },
            "required": ["query"],
        },
    },
}


def _endpoint(url: str | None, env_key: str, tool: str) -> str:
    """The configured endpoint, or a message naming the setting that is missing.

    The endpoint is injected by the wiring rather than read from ``Settings`` here,
    so this module stays independent of the configuration layer.
    """
    endpoint = (url or "").strip()
    if not endpoint:
        raise ValueError(f"{tool} is not configured: set {env_key} to its endpoint URL")
    return endpoint


def web_search(
    query: str,
    num_results: int = 9,
    *,
    _url: str | None = None,
    _timeout: float | None = None,
) -> dict[str, Any]:
    """Perform a web search and return the top results."""
    endpoint = _endpoint(_url, "WEB_SEARCH_URL", "web_search")
    # SearXNG serves HTML unless format=json is requested explicitly.
    params = {"q": query, "format": "json"}
    response = requests.get(endpoint, params=params, timeout=_timeout)
    response.raise_for_status()

    # SearXNG returns {"query": ..., "results": [...]}, not a bare list.
    payload = response.json()
    return {
        "query": query,
        "results": [
            {
                "title": result.get("title"),
                "url": result.get("url"),
                "content": result.get("content"),
                "score": result.get("score"),
            }
            for result in payload.get("results", [])[:num_results]
        ],
    }


WEB_FETCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": "Fetch the content of a web page.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL of the web page to fetch"},
                "include_images": {
                    "type": "boolean",
                    "description": "Whether to return images URL discovered in an additional property of the response object",
                    "default": False,
                },
                "include_links": {
                    "type": "boolean",
                    "description": "Whether to include all discovered links in an additional property of the response object",
                    "default": False,
                },
                "max_characters": {
                    "type": "integer",
                    "description": "Maximum number of characters to fetch from the web page",
                    "default": 20000,
                },
                "output_format": {
                    "type": "string",
                    "description": "Format of the fetched content (e.g., 'markdown', 'html')",
                    "default": "markdown",
                },
            },
            "required": ["url"],
        },
    },
}


def web_fetch(
    url: str,
    include_images: bool = False,
    include_links: bool = False,
    max_characters: int = 20000,
    output_format: str = "markdown",
    *,
    _url: str | None = None,
    _sink: Callable[[str, str], str] | None = None,
    _preview_chars: int = 2000,
    _timeout: float | None = None,
) -> dict[str, Any]:
    """Fetch the content of a web page.

    When ``_sink`` is bound by the agent wiring, the full payload is persisted
    through it and only a bounded preview is returned, so a page survives context
    elision and compaction. ``_url`` and ``_timeout`` come from the configuration;
    the sink and endpoint are not part of the tool schema, so the model only
    supplies the declared arguments.
    """
    endpoint = _endpoint(_url, "WEB_FETCH_URL", "web_fetch")
    response = requests.get(
        endpoint,
        params={
            "url": url,
            "include_images": include_images,
            "include_links": include_links,
            "max_chars": max_characters,
            "output_type": output_format,
        },
        timeout=_timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if _sink is None:
        return {"url": url, "results": payload}

    body = _payload_text(payload)
    evidence_id = _sink("fetch", f"# {url}\n\n{body}")
    preview = body[:_preview_chars]
    return {
        "url": url,
        "evidence_id": evidence_id,
        "preview": preview,
        "chars": len(body),
        "truncated": len(body) > _preview_chars,
        "hint": (
            f"Full payload saved as {evidence_id}; re-read it with "
            f"read_file(path=\"{evidence_id}\"). If unsure of the name, call "
            "list_files('.task/evidence') first and copy it exactly."
        ),
    }


def _payload_text(payload: Any) -> str:
    """The crawler's human-readable body, falling back to its JSON envelope."""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("content", "markdown", "text", "results"):
            value = payload.get(key)
            if isinstance(value, str):
                return value
    return stringify(payload)


def _browser_html_to_text(html: str, max_characters: int = 20000) -> str:
    """Strip tags and scripts/styles from HTML; return clean text capped at max_characters."""
    html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<br\s*/?\s*>', '\n', html, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', html)
    text = re.sub(r'[ \t\n\r]+', ' ', text).strip()
    return text[:max_characters]


BROWSER_FETCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "browser_fetch",
        "description": (
            "Fetch a web page using a real Chromium browser (via Playwright). "
            "Uses when web_fetch is blocked by bot-detection (Cloudflare, DataDome, etc.). "
            "Slightly slower than web_fetch; results may be stale."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL of the web page to fetch"},
                "max_characters": {
                    "type": "integer",
                    "description": "Maximum number of characters to return from the page",
                    "default": 20000,
                },
            },
            "required": ["url"],
        },
    },
}


def browser_fetch(
    url: str,
    max_characters: int = 20000,
    *,
    _timeout: float | None = None,
) -> dict[str, Any]:
    """Fetch a page using Playwright's synchronous Chromium API.

    This bypasses bot-detection by running a real browser (same TLS fingerprint
    as Chrome). It is slower than web_fetch and should be used only when the
    latter returns a block/interstitial error or the agent cannot read the content.
    """
    timeout = int((_timeout if _timeout else 60) * 1000)  # ms for playwright

    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, timeout=timeout)
            try:
                page = browser.new_page()
                page.set_default_timeout(timeout)
                resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout)
                if resp is None or resp.status != 200:
                    return {
                        "url": url,
                        "error": f"HTTP {resp.status if resp else 'no response'}",
                        "status": "failed",
                    }
                # Wait a beat for JS rendering / SPA hydration.
                page.wait_for_timeout(1500)
                raw_html = page.content()
                text = _browser_html_to_text(raw_html, max_characters)
                return {
                    "url": url,
                    "content": text,
                    "status": "ok",
                    "chars": len(text),
                }
            finally:
                browser.close()
    except Exception as exc:
        # Timeout, network error, missing Chromium, etc.
        return {
            "url": url,
            "error": f"browser_fetch failed: {exc}",
            "status": "failed",
        }


def web_tools(
    search_url: str,
    fetch_url: str,
    *,
    timeout: float | None = None,
    browser_timeout: float | None = None,
    sink: Callable[[str, str], str] | None = None,
) -> ToolSet:
    """The web tools usable with these endpoints.

    ``browser_fetch`` is always included (it needs no endpoint); the other tools
    are dropped when their URLs are blank. ``timeout`` applies to ``web_search``
    and ``web_fetch``; ``browser_timeout`` applies to the slower ``browser_fetch``.

    Yield order matches PLANNER_TOOL_NAMES: web_search, web_fetch, then browser_fetch.
    """
    specs: list[ToolSpec] = []
    if search_url.strip():
        specs.append(
            ToolSpec.from_schema(
                WEB_SEARCH_TOOL,
                partial(web_search, _url=search_url.strip(), _timeout=timeout),
            )
        )
    if fetch_url.strip():
        specs.append(
            ToolSpec.from_schema(
                WEB_FETCH_TOOL,
                partial(web_fetch, _url=fetch_url.strip(), _timeout=timeout, _sink=sink),
            )
        )
    # browser_fetch is always last — it is the fallback, no endpoint needed.
    specs.append(
        ToolSpec.from_schema(
            BROWSER_FETCH_TOOL, partial(browser_fetch, _timeout=browser_timeout)
        ),
    )
    return ToolSet.of(*specs)

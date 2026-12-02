"""Web and clock tools used by the agent and the demos."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import requests

from core.text import stringify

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


def web_search(query: str, num_results: int = 9) -> dict[str, Any]:
    """Perform a web search and return the top results."""
    web_api_url = "http://10.0.0.78:8080/search"
    # SearXNG serves HTML unless format=json is requested explicitly.
    params = {"q": query, "format": "json"}
    response = requests.get(web_api_url, params=params)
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
    _sink: Callable[[str, str], str] | None = None,
    _preview_chars: int = 2000,
) -> dict[str, Any]:
    """Fetch the content of a web page.

    When ``_sink`` is bound by the agent wiring, the full payload is persisted
    through it and only a bounded preview is returned, so a page survives context
    elision and compaction. The sink is not part of the tool schema: the model
    only supplies the declared arguments.
    """
    crawler_api_url = "http://10.0.0.78:8000/fetch"
    response = requests.get(
        crawler_api_url,
        params={
            "url": url,
            "include_images": include_images,
            "include_links": include_links,
            "max_chars": max_characters,
            "output_type": output_format,
        },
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

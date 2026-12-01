"""Offline demo tool: a fake weather lookup used by the chat/tool demos."""

from __future__ import annotations

from typing import Any

WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def get_weather(city: str) -> dict[str, Any]:
    """Return a canned forecast so the demo never needs the network."""
    return {"city": city, "temperature_c": 21, "conditions": "clear"}

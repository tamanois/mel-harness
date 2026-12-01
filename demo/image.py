"""Vision demo: describe a local file, HTTP(S) URL or data URL."""

from __future__ import annotations

from client.llm_client import LLMClient
from demo.prompts import IMAGE_PROMPT
from demo.render import show_result


def run_image(client: LLMClient, source: str) -> None:
    show_result(client, client.complete(IMAGE_PROMPT, images=[source]))

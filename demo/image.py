"""Vision demo: describe a local file, HTTP(S) URL or data URL."""

from __future__ import annotations

from demo.prompts import IMAGE_PROMPT
from demo.render import show_result
from models.llm_client import LLMClient


def run_image(client: LLMClient, source: str) -> None:
    show_result(client, client.complete(IMAGE_PROMPT, images=[source]))

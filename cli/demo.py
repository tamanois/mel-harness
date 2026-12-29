"""Demo dispatch.

Selected by the ``LLM_DEMO_*`` settings, see ``.env.example``:
    python main.py                             # single chat completion
    LLM_DEMO_TOOLS=true python main.py         # multi-turn tool calling
    LLM_DEMO_STREAM=true python main.py        # streaming
    LLM_DEMO_IMAGE=<path|url> python main.py   # describe an image
    LLM_SHOW_THINKING=true python main.py      # print the reasoning block
"""

from __future__ import annotations

from core import bootstrap  # noqa: F401  (must precede every litellm import)
from client.llm_client import LLMClient
from core.config import Settings
from core.logging_setup import configure_logging
from core.stdio import use_utf8_streams
from demo.chat import run_chat
from demo.image import run_image
from demo.stream import run_stream
from demo.tools import run_tools


def main() -> None:
    use_utf8_streams()
    settings = Settings()
    configure_logging(settings)

    client = LLMClient(settings)
    if settings.llm_demo_stream:
        run_stream(client)
    elif settings.llm_demo_tools:
        run_tools(client)
    elif settings.llm_demo_image:
        run_image(client, settings.llm_demo_image)
    else:
        run_chat(
            client,
            prompt=settings.llm_prompt,
            system=settings.llm_system_prompt,
            images=settings.llm_images or None,
        )


if __name__ == "__main__":
    main()

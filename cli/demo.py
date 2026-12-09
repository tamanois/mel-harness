"""Demo dispatch.

Selected by the ``LLM_DEMO_*`` settings, see ``.env.example``:
    python main.py                             # single chat completion
    LLM_DEMO_TOOLS=true python main.py         # multi-turn tool calling
    LLM_DEMO_STREAM=true python main.py        # streaming
    LLM_DEMO_IMAGE=<path|url> python main.py   # describe an image
    LLM_SHOW_THINKING=true python main.py      # print the reasoning block
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli.bootstrap import bootstrap_cli
from cli.stdio import configure_stdio

bootstrap_cli()
configure_stdio()

from client.llm_client import LLMClient
from core.config import Settings
from core.logging_setup import configure_logging
from demo.chat import run_chat
from demo.image import run_image
from demo.stream import run_stream
from demo.tools import run_tools


def main() -> None:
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

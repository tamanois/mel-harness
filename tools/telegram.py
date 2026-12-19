"""The Telegram delivery tool: send one existing file to the user.

Deliberately narrow: the model calls it only when the user explicitly asked for a
file/report/existing artifact to be delivered (``send_file_to_user``), never as a
general-purpose uploader. Rejections (missing file, oversize, cap exhausted) are
plain ``ValueError``s that the tool loop feeds back as tool error messages, so a
refusal never aborts the run. The bot token lives inside the API URL on the client
side; nothing here logs or returns it.
"""

import logging
from typing import Any, Callable

from tools.files.paths import PathSandbox
from tools.files.router import RoutedSandbox
from tools.spec import ToolSet, ToolSpec

LOGGER = logging.getLogger(__name__)

# Telegram accepts 50 MiB per multipart upload; stay under it so large files fail
# with a clear local refusal instead of an API-side truncation.
MAX_SEND_BYTES = 48 * 1024 * 1024
CAPTION_MAX_CHARS = 1024

#: Prompt fragment for ``send_file_to_user``. It travels as an Agent tool fragment,
#: so a run that disables the tool never receives this text. Delivery on explicit
#: request only.
TELEGRAM_DELIVERY_INSTRUCTIONS = (
    "When and only when the user explicitly asks for a file, report or artifact to be sent, "
    "call send_file_to_user with its workspace path (or .task/... path) and a short caption; "
    "never upload logs, credentials or files that may contain secrets, and never send more "
    "than what was asked for. The user is told the file arrived; do not paste its contents "
    "into your reply as well."
)

TELEGRAM_SEND_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "send_file_to_user",
        "description": (
            "Deliver one existing file to the user over Telegram. Use ONLY when the user "
            "explicitly asked for a report, data file or an existing artifact to be sent; "
            "never send logs or anything that may contain secrets. Give the workspace path "
            "(or a .task/... path); attach a short caption explaining what the file is."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Path of the file to send, relative to the shared workspace, "
                        "or under .task/ for this task's evidence."
                    ),
                },
                "caption": {
                    "type": "string",
                    "description": f"Short caption for the file (max {CAPTION_MAX_CHARS} characters).",
                },
            },
            "required": ["path"],
        },
    },
}


def telegram_send_tool(
    send_fn: Callable[..., Any],
    *,
    resolver: PathSandbox | RoutedSandbox,
    max_sends: int = 5,
) -> ToolSet:
    """Build the ``send_file_to_user`` toolset bound to one client and destination.

    ``send_fn(filename=, payload=, caption=)`` performs one Telegram upload; this
    factory adds path confinement (through the sandbox ``resolver``), the 48 MiB
    read cap, caption truncation and a per-run send counter that refuses calls past
    ``max_sends`` so a confused model cannot spam the user.
    """
    state = {"sends": 0}

    def send_file_to_user(path: str, caption: str = "") -> dict[str, Any]:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string")
        cap = max(1, int(max_sends))
        if state["sends"] >= cap:
            raise ValueError(
                f"file send limit reached for this run ({cap}); do not retry"
            )

        _lexical, resolved = resolver.resolve(path.strip())
        if not resolved.is_file():
            raise ValueError(f"{path.strip()!r} is not an existing file")
        size = resolved.stat().st_size
        if size > MAX_SEND_BYTES:
            raise ValueError(
                f"file is too large to send ({size} bytes; limit {MAX_SEND_BYTES})"
            )

        payload = resolved.read_bytes()
        text = str(caption or "").strip()[:CAPTION_MAX_CHARS]
        result = send_fn(
            filename=resolved.name,
            payload=payload,
            caption=text or None,
        )
        state["sends"] += 1
        LOGGER.info(
            "telegram file sent file=%s bytes=%d sends=%d/%d",
            resolved.name,
            size,
            state["sends"],
            cap,
        )
        return {"sent": True, "filename": resolved.name, "bytes": size}

    return ToolSet.of(ToolSpec.from_schema(TELEGRAM_SEND_TOOL, send_file_to_user))
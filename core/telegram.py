"""Synchronous Telegram Bot API client (no asyncio, no new dependency).

Shared by :mod:`core.notify` (run-notification channel) and the
``send_file_to_user`` agent tool in ``tools/telegram.py``. Requests are plain
synchronous POSTs; every failure raises :class:`~core.errors.TelegramError`
whose message never echoes the bot token (the token rides inside the URL).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import requests

from core.errors import TelegramError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from core.config import Settings

LOGGER = logging.getLogger(__name__)

API_ROOT = "https://api.telegram.org/bot"
DEFAULT_TIMEOUT = 15.0


class TelegramBot:
    """Tiny sync wrapper over ``https://api.telegram.org/bot<token>/<method>``."""

    def __init__(self, *, token: str, timeout: float = DEFAULT_TIMEOUT) -> None:
        if not token.strip():
            raise ValueError("telegram bot token is required")
        self._token = token.strip()
        self._timeout = timeout

    # -- low level -------------------------------------------------------------
    def _call(self, method: str, *, data: dict[str, Any] | None = None, files: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{API_ROOT}{self._token}/{method}"
        try:
            response = requests.post(url, data=data, files=files, timeout=self._timeout)
            response.raise_for_status()
            payload = response.json()
        except TelegramError:
            raise
        except Exception as exc:  # noqa: BLE001 - never leak the token in messages
            LOGGER.warning("telegram %s call failed", method)
            # requests embeds the full URL (token included) in its own messages,
            # so every exception string is scrubbed before it can surface.
            detail = str(exc).replace(self._token, "***") or type(exc).__name__
            raise TelegramError(
                f"telegram {method} call failed: {detail}", original=exc
            ) from exc
        if not payload.get("ok", False):
            description = str(payload.get("description") or "unknown error")
            LOGGER.warning("telegram %s call rejected: %s", method, description)
            raise TelegramError(f"telegram {method} rejected: {description}")
        return payload

    # -- public helpers ----------------------------------------------------------
    def send_message(self, *, text: str, chat_id: str) -> dict[str, Any]:
        """Send a plain-text message (JSON-style form data, no upload)."""
        return self._call("sendMessage", data={"chat_id": chat_id, "text": text})

    def send_document(self, *, filename: str, payload: bytes, caption: str | None = None, chat_id: str) -> dict[str, Any]:
        """Upload a file as a document; ``caption`` (<=1024 chars) rides in the same call."""
        data: dict[str, Any] = {"chat_id": chat_id}
        if caption:
            data["caption"] = caption
        files = {"document": (filename, payload)}
        return self._call("sendDocument", data=data, files=files)


def telegram_configured(settings: "Settings") -> bool:
    """True when both the token and at least one destination chat are set."""
    return bool(
        settings.telegram_bot_token.strip()
        and (settings.telegram_chat_id.strip() or settings.telegram_file_chat_id.strip())
    )


def build_telegram_bot(settings: "Settings") -> TelegramBot | None:
    """Build a client when the token is set; ``None`` otherwise (never raises)."""
    token = settings.telegram_bot_token.strip()
    if not token:
        return None
    return TelegramBot(token=token)


def telegram_chat_for(settings: "Settings") -> str:
    """File destination, falling back to the message chat."""
    return settings.telegram_file_chat_id.strip() or settings.telegram_chat_id.strip()
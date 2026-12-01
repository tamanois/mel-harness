"""Run-boundary banners that keep several runs inside one daily log file apart."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from core.metrics import format_duration

RUN_LOGGER = "agent.run"
_BANNER_WIDTH = 100


@dataclass(slots=True)
class RunBanner:
    """Identity of one run, matched between its header and its footer."""

    run_id: str
    label: str
    started: float


def _banner(text: str, char: str = "=") -> str:
    padding = max(0, _BANNER_WIDTH - len(text) - 2)
    left = padding // 2
    return f"{char * left} {text} {char * (padding - left)}"


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_render(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{key}={_render(item)}" for key, item in value.items()) + "}"
    return str(value)


def _field_line(fields: Mapping[str, Any] | None) -> str | None:
    if not fields:
        return None
    return " ".join(f"{key}={_render(value)}" for key, value in fields.items())


def start_run(
    logger: logging.Logger,
    *,
    label: str,
    prompt: str | None = None,
    fields: Mapping[str, Any] | None = None,
) -> RunBanner:
    """Log a run header — including the initial prompt — and return its banner."""
    banner = RunBanner(run_id=uuid.uuid4().hex[:6], label=label, started=time.perf_counter())
    stamp = datetime.now().isoformat(timespec="seconds")
    logger.info(_banner(f"RUN {stamp} run_id={banner.run_id} label={label}"))
    if prompt:
        logger.info("prompt: %s", prompt.strip())
    line = _field_line(fields)
    if line:
        logger.info(line)
    return banner


def finish_run(
    logger: logging.Logger,
    banner: RunBanner,
    *,
    status: str,
    fields: Mapping[str, Any] | None = None,
) -> None:
    """Log the footer matching ``banner`` with the elapsed wall-clock time."""
    elapsed = time.perf_counter() - banner.started
    logger.info(
        _banner(f"RUN {banner.run_id} END status={status} elapsed={format_duration(elapsed)}", "-")
    )
    line = _field_line(fields)
    if line:
        logger.info(line)


def elapsed_ms(banner: RunBanner) -> float:
    """Wall-clock milliseconds since the banner was created."""
    return (time.perf_counter() - banner.started) * 1000

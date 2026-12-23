"""The web settings overlay: an editable-by-the-UI layer over the frozen Settings.

Console and CLI runs keep reading ``.env`` — untouched. What the settings page
edits lands in a single web-only JSON overlay (``.web-settings.json``, resolved
relative to the process CWD, the same rule ``.env`` follows), and worker
subprocesses always receive the fully resolved configuration through an explicit
spawn environment (``web.workers.build_worker_env``), so an edit applies to the
next run without any process re-reading a file it never had.

Validation is the Settings model itself: candidate values go through
``Settings(_cli_parse_args=[], _env_file=None, **updates)`` and only fields that
pass construction are applied, via ``model_copy`` (frozen-safe). Secrets are
write-only: the API never returns their value, only whether one is set.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import SecretStr, ValidationError

from core.config import Settings

LOGGER = logging.getLogger(__name__)

#: The overlay file, next to ``.env`` — resolved relative to the process CWD.
WEB_SETTINGS_FILE = ".web-settings.json"


@dataclass(frozen=True)
class FieldSpec:
    """How the settings page renders and validates one field."""

    name: str
    label: str
    kind: str  # text | int | float | bool | choice | secret
    group: str = "Model"
    options: tuple[str, ...] = ()
    help: str = ""
    common: bool = False  # offered on the quick (per-run) surface too
    restart: bool = False  # only takes effect after a server restart
    secret: bool = False  # write-only; the API never returns its value


EXEC_MODES = ("disabled", "manual", "review", "permissive", "dangerous")
PLAN_MODES = ("off", "only", "auto", "existing")
REVIEWER_MODES = ("off", "review", "fix")

#: The editable surface, in display order. Anything not listed here stays an
#: ``.env`` concern (planner overrides, notify, telegram, the task harness paths).
EDITABLE_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("model_name", "Model", "text", "Model", common=True),
    FieldSpec("api_base", "API base URL", "text", "Model"),
    FieldSpec("api_key", "API key", "secret", "Model", secret=True),
    FieldSpec("default_temperature", "Temperature", "float", "Model"),
    FieldSpec("default_max_tokens", "Max response tokens", "int", "Model"),
    FieldSpec("enable_thinking", "Thinking", "bool", "Model"),
    FieldSpec("timeout", "Request timeout (s)", "int", "Model"),
    FieldSpec("num_retries", "Retries", "int", "Model"),
    FieldSpec(
        "max_agent_loop", "Max agent turns", "int", "Agent loop", common=True
    ),
    FieldSpec("max_tool_calls_per_loop", "Max calls per turn", "int", "Agent loop"),
    FieldSpec(
        "llm_agent_exec_mode", "Execution mode", "choice", "Agent loop",
        options=EXEC_MODES, common=True,
    ),
    FieldSpec(
        "llm_agent_plan_mode", "Plan mode", "choice", "Agent loop",
        options=PLAN_MODES, common=True,
    ),
    FieldSpec(
        "llm_agent_task_reviewer_mode", "Task reviewer", "choice", "Agent loop",
        options=REVIEWER_MODES, common=True,
    ),
    FieldSpec("llm_agent_exec_approval_timeout", "Approval timeout (s)", "int", "Agent loop"),
    FieldSpec("llm_agent_max_seconds", "Max run seconds", "float", "Agent loop"),
    FieldSpec("llm_agent_max_tokens", "Max tokens per call", "int", "Agent loop"),
    FieldSpec("llm_agent_tools", "Agent tools", "bool", "Agent loop"),
    FieldSpec(
        "llm_agent_access_mode", "File access mode", "choice", "Agent loop",
        options=("limited", "full"),
    ),
    FieldSpec(
        "llm_context_tokens", "Context window (tokens)", "int", "Context", common=True
    ),
    FieldSpec("llm_context_compact_ratio", "Compact ratio", "float", "Context"),
    FieldSpec("llm_context_keep_last", "Keep last turns", "int", "Context"),
    FieldSpec("llm_tool_result_max_chars", "Tool result cap (chars)", "int", "Context"),
    FieldSpec("llm_agent_workspace", "Workspace", "text", "Tasks", restart=True),
    FieldSpec("llm_agent_dir", "Agent dir", "text", "Tasks", restart=True),
    FieldSpec("browser_mcp_command", "Browser MCP command", "text", "Tools", restart=True),
    FieldSpec("computer_mcp_command", "Computer MCP command", "text", "Tools", restart=True),
    FieldSpec(
        "log_level", "Console log level", "choice", "Server",
        options=("DEBUG", "INFO", "WARNING", "ERROR"), restart=True,
    ),
    FieldSpec("log_dir", "Log directory", "text", "Server", restart=True),
    FieldSpec("web_host", "Bind host", "text", "Server", restart=True),
    FieldSpec("web_port", "Port", "int", "Server", restart=True),
    FieldSpec("web_auth_token", "Access token", "secret", "Server", secret=True),
)

FIELD_BY_NAME = {spec.name: spec for spec in EDITABLE_FIELDS}

#: Groups in display order.
GROUPS = ("Model", "Agent loop", "Context", "Tasks", "Tools", "Server")


def overlay_path() -> Path:
    """The overlay file location (CWD-relative, like ``.env``)."""
    return Path.cwd() / WEB_SETTINGS_FILE


def load_overlay(path: Path | None = None) -> dict[str, Any]:
    """The overlay values; a missing or corrupt overlay reads as empty."""
    target = path if path is not None else overlay_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if key in FIELD_BY_NAME}


def write_overlay(values: dict[str, Any], path: Path | None = None) -> Path:
    """Atomically merge ``values`` into the overlay; returns its path."""
    target = path if path is not None else overlay_path()
    merged = load_overlay(target)
    merged.update(values)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)
    return target


def validate_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """The subset of ``updates`` the Settings model accepts, keyed by field.

    Unknown keys and model-level validation failures raise ``ValueError`` per
    field, phrased for the settings page. Coercion (str→int, "true"→bool, …) is
    pydantic's, same as an ``.env`` entry.
    """
    unknown = sorted(key for key in updates if key not in FIELD_BY_NAME)
    if unknown:
        raise ValueError(f"not editable here: {', '.join(unknown)}")
    if not updates:
        return {}
    try:
        candidate = Settings(_cli_parse_args=[], _env_file=None, **updates)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or 'settings'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise ValueError("; ".join(problems) or "invalid value") from exc
    validated = candidate.model_dump()
    return {key: validated[key] for key in updates}


def apply_overlay(settings: Settings) -> Settings:
    """``settings`` with the persisted overlay applied; a broken overlay is ignored."""
    overlay = load_overlay()
    if not overlay:
        return settings
    try:
        updates = validate_updates(overlay)
    except ValueError as exc:
        LOGGER.warning("web settings overlay ignored: %s", exc)
        return settings
    return settings.model_copy(update=updates)


def field_descriptors(settings: Settings) -> list[dict[str, Any]]:
    """The edit surface: one descriptor per field, with its value and provenance.

    Provenance is ``overlay`` / ``env`` / ``default`` so the page can say where a
    value came from; secret fields never carry a value, only ``value_set``.
    """
    overlay = load_overlay()
    current = settings.model_dump()
    descriptors: list[dict[str, Any]] = []
    for spec in EDITABLE_FIELDS:
        value = current.get(spec.name)
        entry: dict[str, Any] = {
            "name": spec.name,
            "label": spec.label,
            "kind": spec.kind,
            "group": spec.group,
            "options": list(spec.options),
            "help": spec.help,
            "common": spec.common,
            "restart": spec.restart,
            "source": (
                "overlay"
                if spec.name in overlay
                else "env"
                if os.environ.get(spec.name.upper())
                else "default"
            ),
        }
        if spec.secret:
            # Write-only: the value never leaves the server, only whether one exists.
            if isinstance(value, SecretStr):
                text = value.get_secret_value()
                entry["value_set"] = bool(text) and text != "none"
            else:
                entry["value_set"] = bool(value)
            entry["value"] = ""
        else:
            entry["value"] = value
            entry["value_set"] = False
        descriptors.append(entry)
    return descriptors
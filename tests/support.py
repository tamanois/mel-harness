"""Shared test helpers.

The only helper today is :func:`settings`: it builds a validated :class:`Settings`
without pydantic-settings rebuilding its CLI argument parser on every call.
``Settings`` enables ``cli_parse_args`` (needed by the real entry points), so each
plain ``Settings(...)`` re-registers an argparse parser for ~140 fields (~30 ms);
one reusable ``CliSettingsSource`` brings a construction down to ~9 ms with the
same validation, which matters because the unit suite builds hundreds of Settings.
"""

from __future__ import annotations

from typing import Any

from pydantic_settings.sources.providers.cli import CliSettingsSource

from core.config import Settings

#: Built once per process; the CLI source parses the per-call args, so it is safe to
#: reuse across constructions (and tests pass no CLI args at all).
_CLI_SOURCE = CliSettingsSource(Settings, cli_parse_args=[])


def settings(**values: Any) -> Settings:
    """``Settings(...)`` for tests: same validation, no CLI parser rebuilt per call.

    Callers still clear the environment (``mock.patch.dict(os.environ, {}, clear=True)``)
    so a developer's exported ``.env`` values cannot leak in; pass ``_env_file=...``
    explicitly when a test needs a dotenv file.
    """
    return Settings(_env_file=None, _cli_settings_source=_CLI_SOURCE, **values)

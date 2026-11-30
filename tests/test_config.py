"""Settings tests: every documented env key must exist as a field.

Regression guard: pydantic-settings raises ``Extra inputs are not permitted``
when .env contains a key that Settings does not declare.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from config import Settings

EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def _example_keys() -> set[str]:
    keys: set[str] = set()
    for raw in EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        keys.add(line.split("=", 1)[0].strip().lower())
    return keys


class EnvExampleTests(unittest.TestCase):
    def test_every_example_key_is_a_settings_field(self) -> None:
        self.assertEqual(_example_keys() - set(Settings.model_fields), set())

    def test_settings_accept_every_example_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            shutil.copy(EXAMPLE, env_file)
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertIsInstance(settings.llm_show_thinking, bool)


class DemoFlagTests(unittest.TestCase):
    def test_demo_flags_parse_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "API_KEY=none\nLLM_SHOW_THINKING=true\nLLM_DEMO_TOOLS=true\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertTrue(settings.llm_show_thinking)
        self.assertTrue(settings.llm_demo_tools)

    def test_demo_flags_default_off(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertFalse(settings.llm_show_thinking)
        self.assertFalse(settings.llm_demo_tools)

    def test_api_key_defaults_to_none_for_local_servers(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None)

        self.assertEqual(settings.api_key.get_secret_value(), "none")


class ChatScriptArgumentTests(unittest.TestCase):
    def test_chat_overrides_parse_from_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=[
                    "--llm_prompt",
                    "hello",
                    "--llm_system_prompt",
                    "be brief",
                    "--llm_images",
                    '["a.png", "https://example.com/b.jpg"]',
                ],
                _env_file=None,
            )

        self.assertEqual(settings.llm_prompt, "hello")
        self.assertEqual(settings.llm_system_prompt, "be brief")
        self.assertEqual(settings.llm_images, ["a.png", "https://example.com/b.jpg"])

    def test_chat_overrides_default_to_empty(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertIsNone(settings.llm_prompt)
        self.assertIsNone(settings.llm_system_prompt)
        self.assertEqual(settings.llm_images, [])


if __name__ == "__main__":
    unittest.main()

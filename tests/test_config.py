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

from pydantic import SecretStr, ValidationError

from core.config import (
    Settings,
    command_reviewer_settings,
    compaction_settings,
    computer_settings,
    planner_settings,
    resolve_exec_mode,
    task_reviewer_settings,
    vision_settings,
)

EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def _example_keys() -> set[str]:
    keys: set[str] = set()
    for raw in EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        keys.add(line.split("=", 1)[0].strip().lower())
    return keys


def _example_values() -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip().lower()] = value.strip()
    return values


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

    def test_example_values_match_config_defaults(self) -> None:
        """Every documented example value mirrors the value the code actually uses.

        Only exact formatting differences are absorbed here: bools render as
        ``true``/``false`` (pydantic accepts both cases) and floats compare
        numerically, so ``30`` equals ``30.0`` and ``0.90`` equals ``0.9``. Any
        other drift is a stale example and fails the test.
        """
        mismatches: dict[str, tuple[str, object]] = {}
        for name, value in _example_values().items():
            default = Settings.model_fields[name].get_default(call_default_factory=True)
            if isinstance(default, bool):
                expected: object = str(default).lower()
            elif isinstance(default, SecretStr):
                expected = default.get_secret_value()
            elif isinstance(default, float):
                try:
                    if float(value) == default:
                        continue
                except ValueError:
                    pass
                expected = str(default)
            else:
                expected = "" if default is None else str(default)
            if value != expected:
                mismatches[name] = (value, expected)

        self.assertEqual(mismatches, {})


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

    def test_agent_dir_defaults_to_dot_agent_dir(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_dir, Path(".agent-dir"))

    def test_agent_dir_parses_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("API_KEY=none\nLLM_AGENT_DIR=/tmp/agent-root\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.llm_agent_dir, Path("/tmp/agent-root"))

    def test_agent_workspace_defaults_to_auto(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertIsNone(settings.llm_agent_workspace)

    def test_agent_workspace_parses_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("API_KEY=none\nLLM_AGENT_WORKSPACE=/tmp/ws\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.llm_agent_workspace, Path("/tmp/ws"))

    def test_goal_file_defaults_to_empty(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_goal_file, "")

    def test_goal_file_parses_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("API_KEY=none\nLLM_AGENT_GOAL_FILE=brief.md\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.llm_agent_goal_file, "brief.md")

    def test_goal_file_limit_defaults_to_one_mebibyte(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_goal_file_max_bytes, 1024 * 1024)

    def test_goal_file_limit_must_be_positive(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(
                    _cli_parse_args=[],
                    _env_file=None,
                    api_key="none",
                    llm_agent_goal_file_max_bytes=0,
                )

    def test_web_settings_default_to_unset_endpoints(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.web_search_url, "")
        self.assertEqual(settings.web_fetch_url, "")
        self.assertEqual(settings.web_timeout, 30.0)

    def test_web_interface_binds_all_interfaces_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.web_host, "0.0.0.0")
        self.assertEqual(settings.web_port, 8300)

    def test_web_settings_parse_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "API_KEY=none\nWEB_SEARCH_URL=http://s/search\n"
                "WEB_FETCH_URL=http://f/fetch\nWEB_TIMEOUT=7\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.web_search_url, "http://s/search")
        self.assertEqual(settings.web_fetch_url, "http://f/fetch")
        self.assertEqual(settings.web_timeout, 7.0)

    def test_web_browser_timeout_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.web_browser_timeout, 60.0)

    def test_web_browser_timeout_parses_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "API_KEY=none\nWEB_BROWSER_TIMEOUT=120\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.web_browser_timeout, 120.0)

    def test_resume_defaults_to_a_new_task(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertFalse(settings.llm_agent_resume)
        self.assertEqual(settings.llm_agent_task_id, "")


class ChatScriptArgumentTests(unittest.TestCase):
    def test_chat_overrides_parse_from_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=[
                    "--llm-prompt",
                    "hello",
                    "--llm-system-prompt",
                    "be brief",
                    "--llm-images",
                    '["a.png", "https://example.com/b.jpg"]',
                    "--log-level",
                    "DEBUG",
                ],
                _env_file=None,
            )

        self.assertEqual(settings.llm_prompt, "hello")
        self.assertEqual(settings.llm_system_prompt, "be brief")
        self.assertEqual(settings.llm_images, ["a.png", "https://example.com/b.jpg"])
        self.assertEqual(settings.log_level, "DEBUG")

    def test_chat_overrides_default_to_empty(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertIsNone(settings.llm_prompt)
        self.assertIsNone(settings.llm_system_prompt)
        self.assertEqual(settings.llm_images, [])


class LoggingSettingsTests(unittest.TestCase):
    def test_log_level_defaults_to_info(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.log_level, "INFO")

    def test_log_dir_defaults_to_dated_rotating_file(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.log_dir, "logs")
        self.assertEqual(settings.log_file_prefix, "agent")
        self.assertEqual(settings.log_file, "")
        self.assertEqual(settings.log_file_level, "INFO")
        self.assertEqual(settings.log_rotate_max_bytes, 5 * 1024 * 1024)
        self.assertEqual(settings.log_rotate_backups, 5)


class PlanningSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_planning_defaults_to_off(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_plan_mode, "off")
        self.assertFalse(settings.llm_agent_replan)
        self.assertEqual(settings.llm_agent_plan_dir, "plans")
        self.assertEqual(settings.llm_agent_plan_file, "")
        self.assertEqual(settings.llm_agent_plan_max_loop, 20)
        self.assertEqual(settings.llm_agent_plan_max_calls, 20)

    def test_interactive_plan_defaults_to_on(self) -> None:
        settings = self._settings()

        self.assertTrue(settings.llm_agent_plan_interactive)
        self.assertEqual(settings.llm_agent_plan_max_questions, 5)
        self.assertEqual(settings.llm_agent_plan_answer_timeout, 600)
        self.assertEqual(settings.llm_agent_plan_history_chars, 24_000)

    def test_plan_summary_defaults_to_on(self) -> None:
        self.assertTrue(self._settings().llm_agent_plan_summary)

    def test_plan_summary_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-plan-summary=true"],
                _env_file=None,
                api_key="none",
            )

        self.assertTrue(settings.llm_agent_plan_summary)

    def test_plan_answer_timeout_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-plan-answer-timeout", "0"],
                _env_file=None,
                api_key="none",
            )

        self.assertEqual(settings.llm_agent_plan_answer_timeout, 0)

    def test_interactive_plan_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=[
                    "--llm-agent-plan-interactive=true",
                    "--llm-agent-plan-max-questions",
                    "3",
                ],
                _env_file=None,
                api_key="none",
            )

        self.assertTrue(settings.llm_agent_plan_interactive)
        self.assertEqual(settings.llm_agent_plan_max_questions, 3)

    def test_planner_overrides_default_to_empty(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_planner_model, "")
        self.assertEqual(settings.llm_agent_planner_api_base, "")
        self.assertEqual(settings.llm_agent_planner_api_key.get_secret_value(), "")
        self.assertIsNone(settings.llm_agent_planner_thinking)

    def test_plan_mode_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-plan-mode", "only"],
                _env_file=None,
                api_key="none",
            )

        self.assertEqual(settings.llm_agent_plan_mode, "only")

    def test_unknown_plan_mode_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(
                    _cli_parse_args=["--llm-agent-plan-mode", "sometimes"],
                    _env_file=None,
                    api_key="none",
                )

    def test_planner_settings_falls_back_to_the_base_config(self) -> None:
        settings = self._settings(
            api_base="http://base/v1",
            api_key=SecretStr("base-key"),
        )

        planner_config = planner_settings(settings)

        self.assertEqual(planner_config.model_name, "test-model")
        self.assertEqual(planner_config.api_base, "http://base/v1")
        self.assertEqual(planner_config.api_key.get_secret_value(), "base-key")

    def test_planner_settings_apply_every_override(self) -> None:
        settings = self._settings(
            llm_agent_planner_model="openai/planner",
            llm_agent_planner_api_base="http://planner/v1",
            llm_agent_planner_api_key="planner-key",
        )

        planner_config = planner_settings(settings)

        self.assertEqual(planner_config.model_name, "openai/planner")
        self.assertEqual(planner_config.api_base, "http://planner/v1")
        # The key stays a SecretStr so LLMClient can keep treating it as one.
        self.assertIsInstance(planner_config.api_key, SecretStr)
        self.assertEqual(planner_config.api_key.get_secret_value(), "planner-key")

    def test_planner_overrides_do_not_mutate_the_base_settings(self) -> None:
        settings = self._settings(llm_agent_planner_model="openai/planner")

        planner_settings(settings)

        self.assertEqual(settings.model_name, "test-model")

    def test_blank_overrides_keep_the_base_key(self) -> None:
        settings = self._settings(
            api_key=SecretStr("base-key"),
            llm_agent_planner_api_key="   ",
        )

        planner_config = planner_settings(settings)

        self.assertEqual(planner_config.api_key.get_secret_value(), "base-key")

    def test_planner_context_override_is_layered(self) -> None:
        settings = self._settings(llm_agent_planner_context_tokens=32_000)

        planner_config = planner_settings(settings)

        self.assertEqual(planner_config.llm_context_tokens, 32_000)

    def test_planner_context_zero_keeps_the_base_window(self) -> None:
        settings = self._settings(llm_context_tokens=65_536)

        planner_config = planner_settings(settings)

        self.assertEqual(planner_config.llm_context_tokens, 65_536)

    def test_planner_thinking_override_is_layered(self) -> None:
        settings = self._settings(enable_thinking=True, llm_agent_planner_thinking=False)

        planner_config = planner_settings(settings)

        self.assertFalse(planner_config.enable_thinking)

    def test_planner_thinking_unset_falls_back_to_the_executor(self) -> None:
        settings = self._settings(enable_thinking=True)

        planner_config = planner_settings(settings)

        self.assertTrue(planner_config.enable_thinking)


class CommandReviewerSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_command_reviewer_overrides_default_to_empty(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_command_reviewer_model, "")
        self.assertEqual(settings.llm_agent_command_reviewer_api_base, "")
        self.assertEqual(
            settings.llm_agent_command_reviewer_api_key.get_secret_value(), ""
        )
        self.assertEqual(settings.llm_agent_command_reviewer_context_tokens, 0)
        self.assertIsNone(settings.llm_agent_command_reviewer_thinking)

    def test_command_reviewer_settings_fall_back_to_the_base_config(self) -> None:
        settings = self._settings(
            api_base="http://base/v1",
            api_key=SecretStr("base-key"),
            llm_context_tokens=65_536,
        )

        config = command_reviewer_settings(settings)

        self.assertEqual(config.model_name, "test-model")
        self.assertEqual(config.api_base, "http://base/v1")
        self.assertEqual(config.api_key.get_secret_value(), "base-key")
        self.assertEqual(config.llm_context_tokens, 65_536)

    def test_command_reviewer_settings_apply_every_override(self) -> None:
        settings = self._settings(
            llm_agent_command_reviewer_model="openai/command-reviewer",
            llm_agent_command_reviewer_api_base="http://command-reviewer/v1",
            llm_agent_command_reviewer_api_key="command-reviewer-key",
            llm_agent_command_reviewer_context_tokens=16_000,
        )

        config = command_reviewer_settings(settings)

        self.assertEqual(config.model_name, "openai/command-reviewer")
        self.assertEqual(config.api_base, "http://command-reviewer/v1")
        self.assertIsInstance(config.api_key, SecretStr)
        self.assertEqual(
            config.api_key.get_secret_value(), "command-reviewer-key"
        )
        self.assertEqual(config.llm_context_tokens, 16_000)

    def test_command_reviewer_blank_overrides_keep_the_base_key(self) -> None:
        settings = self._settings(
            api_key=SecretStr("base-key"),
            llm_agent_command_reviewer_api_key="   ",
        )

        config = command_reviewer_settings(settings)

        self.assertEqual(config.api_key.get_secret_value(), "base-key")

    def test_command_reviewer_thinking_override_is_layered(self) -> None:
        settings = self._settings(
            enable_thinking=True, llm_agent_command_reviewer_thinking=False
        )

        config = command_reviewer_settings(settings)

        self.assertFalse(config.enable_thinking)

    def test_command_reviewer_thinking_unset_falls_back_to_the_executor(self) -> None:
        settings = self._settings(enable_thinking=False)

        config = command_reviewer_settings(settings)

        self.assertFalse(config.enable_thinking)

    def test_command_reviewer_overrides_do_not_mutate_the_base_settings(self) -> None:
        settings = self._settings(
            llm_agent_command_reviewer_model="openai/command-reviewer",
            llm_agent_command_reviewer_context_tokens=8_000,
        )

        command_reviewer_settings(settings)

        self.assertEqual(settings.model_name, "test-model")
        self.assertEqual(settings.llm_context_tokens, 131_072)


class TaskReviewerSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_task_reviewer_defaults(self) -> None:
        settings = self._settings()

        self.assertFalse(settings.llm_agent_task_review_only)
        self.assertEqual(settings.llm_agent_task_reviewer_mode, "off")
        self.assertEqual(settings.llm_agent_task_reviewer_model, "")
        self.assertEqual(settings.llm_agent_task_reviewer_api_base, "")
        self.assertEqual(settings.llm_agent_task_reviewer_api_key.get_secret_value(), "")
        self.assertEqual(settings.llm_agent_task_reviewer_context_tokens, 0)
        self.assertIsNone(settings.llm_agent_task_reviewer_thinking)
        self.assertEqual(settings.llm_agent_task_reviewer_max_tokens, 0)
        self.assertEqual(settings.llm_agent_task_reviewer_max_loop, 20)
        self.assertEqual(settings.llm_agent_task_reviewer_max_calls, 20)
        self.assertEqual(settings.llm_agent_task_reviewer_max_rounds, 1)

    def test_task_reviewer_settings_fall_back_to_the_base_config(self) -> None:
        settings = self._settings(
            api_base="http://base/v1",
            api_key=SecretStr("base-key"),
            llm_context_tokens=65_536,
            enable_thinking=True,
        )

        config = task_reviewer_settings(settings)

        self.assertEqual(config.model_name, "test-model")
        self.assertEqual(config.api_base, "http://base/v1")
        self.assertEqual(config.api_key.get_secret_value(), "base-key")
        self.assertEqual(config.llm_context_tokens, 65_536)
        self.assertTrue(config.enable_thinking)

    def test_task_reviewer_settings_apply_every_override(self) -> None:
        settings = self._settings(
            llm_agent_task_reviewer_model="openai/task-reviewer",
            llm_agent_task_reviewer_api_base="http://task-reviewer/v1",
            llm_agent_task_reviewer_api_key="task-key",
            llm_agent_task_reviewer_context_tokens=16_000,
            llm_agent_task_reviewer_thinking=False,
        )

        config = task_reviewer_settings(settings)

        self.assertEqual(config.model_name, "openai/task-reviewer")
        self.assertEqual(config.api_base, "http://task-reviewer/v1")
        self.assertIsInstance(config.api_key, SecretStr)
        self.assertEqual(config.api_key.get_secret_value(), "task-key")
        self.assertEqual(config.llm_context_tokens, 16_000)
        self.assertFalse(config.enable_thinking)

    def test_task_reviewer_blank_overrides_keep_the_base_key(self) -> None:
        settings = self._settings(
            api_key=SecretStr("base-key"),
            llm_agent_task_reviewer_api_key="   ",
        )

        config = task_reviewer_settings(settings)

        self.assertEqual(config.api_key.get_secret_value(), "base-key")

    def test_task_reviewer_overrides_do_not_mutate_the_base_settings(self) -> None:
        settings = self._settings(
            llm_agent_task_reviewer_model="openai/task-reviewer",
            llm_agent_task_reviewer_context_tokens=8_000,
        )

        task_reviewer_settings(settings)

        self.assertEqual(settings.model_name, "test-model")
        self.assertEqual(settings.llm_context_tokens, 131_072)


class VisionSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_vision_overrides_default_to_empty(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_vision_model, "")
        self.assertEqual(settings.llm_agent_vision_api_base, "")
        self.assertEqual(settings.llm_agent_vision_api_key.get_secret_value(), "")
        self.assertEqual(settings.llm_agent_vision_context_tokens, 0)
        self.assertIsNone(settings.llm_agent_vision_thinking)
        self.assertEqual(settings.llm_agent_vision_max_tokens, 0)
        self.assertEqual(settings.llm_agent_vision_max_images, 10)

    def test_vision_settings_fall_back_to_the_base_config(self) -> None:
        settings = self._settings(
            api_base="http://base/v1",
            api_key=SecretStr("base-key"),
            llm_context_tokens=65_536,
            enable_thinking=True,
        )

        config = vision_settings(settings)

        self.assertEqual(config.model_name, "test-model")
        self.assertEqual(config.api_base, "http://base/v1")
        self.assertEqual(config.api_key.get_secret_value(), "base-key")
        self.assertEqual(config.llm_context_tokens, 65_536)
        self.assertTrue(config.enable_thinking)

    def test_vision_settings_apply_every_override(self) -> None:
        settings = self._settings(
            llm_agent_vision_model="openai/vision",
            llm_agent_vision_api_base="http://vision/v1",
            llm_agent_vision_api_key="vision-key",
            llm_agent_vision_context_tokens=16_000,
            llm_agent_vision_thinking=False,
        )

        config = vision_settings(settings)

        self.assertEqual(config.model_name, "openai/vision")
        self.assertEqual(config.api_base, "http://vision/v1")
        self.assertIsInstance(config.api_key, SecretStr)
        self.assertEqual(config.api_key.get_secret_value(), "vision-key")
        self.assertEqual(config.llm_context_tokens, 16_000)
        self.assertFalse(config.enable_thinking)

    def test_vision_blank_overrides_keep_the_base_key(self) -> None:
        settings = self._settings(
            api_key=SecretStr("base-key"),
            llm_agent_vision_api_key="   ",
        )

        config = vision_settings(settings)

        self.assertEqual(config.api_key.get_secret_value(), "base-key")

    def test_vision_overrides_do_not_mutate_the_base_settings(self) -> None:
        settings = self._settings(
            llm_agent_vision_model="openai/vision",
            llm_agent_vision_context_tokens=8_000,
        )

        vision_settings(settings)

        self.assertEqual(settings.model_name, "test-model")
        self.assertEqual(settings.llm_context_tokens, 131_072)


class AgentMaxTokensDefaultsTests(unittest.TestCase):
    def test_per_agent_max_tokens_default_to_unlimited(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=[],
                _env_file=None,
                api_key="none",
                model_name="test-model",
            )

        self.assertEqual(settings.llm_agent_max_tokens, 0)
        self.assertEqual(settings.llm_agent_planner_max_tokens, 0)
        self.assertEqual(settings.llm_agent_subagent_max_tokens, 0)
        self.assertEqual(settings.llm_agent_task_reviewer_max_tokens, 0)
        self.assertEqual(settings.llm_agent_command_reviewer_max_tokens, 10_000)


class ExecSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_exec_defaults_to_the_mode_default(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_exec_mode, "review")
        self.assertEqual(resolve_exec_mode(settings), "review")
        self.assertEqual(settings.llm_agent_exec_timeout, 60)
        self.assertEqual(settings.llm_agent_exec_approval_timeout, 300)
        self.assertEqual(settings.llm_agent_exec_max_output_chars, 8_000)

    def test_limited_mode_also_defaults_exec_to_review(self) -> None:
        settings = self._settings(llm_agent_access_mode="limited")

        self.assertEqual(resolve_exec_mode(settings), "review")

    def test_exec_mode_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-exec-mode", "review"],
                _env_file=None,
                api_key="none",
            )

        self.assertEqual(settings.llm_agent_exec_mode, "review")

    def test_permissive_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-exec-mode", "permissive"],
                _env_file=None,
                api_key="none",
            )

        self.assertEqual(settings.llm_agent_exec_mode, "permissive")

    def test_full_mode_defaults_exec_to_review(self) -> None:
        settings = self._settings(llm_agent_access_mode="full")

        self.assertEqual(resolve_exec_mode(settings), "review")

    def test_explicit_exec_mode_wins_in_full_mode(self) -> None:
        settings = self._settings(
            llm_agent_access_mode="full", llm_agent_exec_mode="dangerous"
        )

        self.assertEqual(resolve_exec_mode(settings), "dangerous")

    def test_unknown_exec_mode_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(
                    _cli_parse_args=["--llm-agent-exec-mode", "sometimes"],
                    _env_file=None,
                    api_key="none",
                )


class AccessModeSettingsTests(unittest.TestCase):
    def test_access_mode_defaults_to_full(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(_cli_parse_args=[], _env_file=None, api_key="none")

        self.assertEqual(settings.llm_agent_access_mode, "full")

    def test_access_mode_parses_from_the_cli(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings(
                _cli_parse_args=["--llm-agent-access-mode", "full"],
                _env_file=None,
                api_key="none",
            )

        self.assertEqual(settings.llm_agent_access_mode, "full")

    def test_unknown_access_mode_is_rejected(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(
                    _cli_parse_args=["--llm-agent-access-mode", "half"],
                    _env_file=None,
                    api_key="none",
                )


class ContextSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_context_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_context_tokens, 131_072)
        self.assertEqual(settings.llm_context_reserve_tokens, 4_096)
        self.assertEqual(settings.llm_context_compact_ratio, 0.75)
        self.assertEqual(settings.llm_context_elide_ratio, 0.9)
        self.assertEqual(settings.llm_context_keep_last, 10)
        self.assertEqual(settings.llm_context_summary_max_words, 4000)
        self.assertEqual(settings.llm_context_summary_model, "")

    def test_the_summary_is_on_by_default(self) -> None:
        self.assertTrue(self._settings().llm_context_summary)

    def test_tool_result_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_tool_result_max_chars, 20_000)
        self.assertEqual(settings.llm_tool_result_keep_last, 20)
        self.assertEqual(settings.llm_tool_result_keep_bytes, 24_000)
        self.assertTrue(settings.llm_tool_result_dedupe)

    def test_working_memory_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_evidence_dir, "evidence")
        self.assertEqual(settings.llm_agent_task_memory_dir, "memory")
        self.assertEqual(settings.llm_agent_journal_dir, "journal")
        self.assertEqual(settings.llm_agent_subagent_max_loop, 20)
        self.assertEqual(settings.llm_agent_subagent_max_calls, 20)

    def test_global_memory_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_global_memory_dir, "global-memory")
        self.assertEqual(settings.llm_agent_global_memory_embedding_function, "local")
        self.assertEqual(settings.llm_agent_global_memory_embedding_model, "")
        self.assertTrue(settings.llm_agent_global_memory_auto_recall)
        self.assertEqual(settings.llm_agent_global_memory_recall_k, 5)
        self.assertEqual(settings.llm_agent_global_memory_recall_max_chars, 10_000)
        self.assertEqual(settings.llm_agent_global_memory_content_max_chars, 2_000)
        self.assertEqual(settings.llm_agent_global_memory_dedupe_threshold, 0.90)

    def test_skills_defaults(self) -> None:
        settings = self._settings()

        self.assertTrue(settings.llm_agent_skills)
        self.assertEqual(settings.llm_agent_skills_dir, "skills")
        self.assertEqual(settings.llm_agent_skill_creation, "on")
        self.assertFalse(settings.llm_agent_job_skill_creation)
        self.assertEqual(settings.llm_agent_skill_dedupe_threshold, 0.90)
        self.assertEqual(settings.llm_agent_skill_recall_k, 5)
        self.assertEqual(settings.llm_agent_skill_recall_max_chars, 10_000)
        self.assertEqual(settings.llm_agent_skill_author_max_loop, 30)

    def test_tool_disabled_defaults_to_builtin_list(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.llm_agent_tool_only, "")
        self.assertEqual(settings.llm_agent_tool_deny, "")
        self.assertEqual(
            settings.llm_agent_tool_disabled,
            "computer_use,create_directory,move_path,delete_path,search_names,"
            "search_content,investigate,browser_fetch",
        )

    def test_compact_ratio_must_be_a_fraction(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(llm_context_compact_ratio=1.5)

    def test_tool_result_cap_can_be_disabled(self) -> None:
        self.assertEqual(self._settings(llm_tool_result_max_chars=0).llm_tool_result_max_chars, 0)


class BrowserSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_browser_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(
            settings.browser_mcp_command,
            "npx --yes @playwright/mcp@0.0.86 --browser chromium",
        )
        self.assertTrue(settings.browser_headless)
        self.assertEqual(settings.browser_timeout, 120.0)
        self.assertTrue(settings.llm_agent_browser_auto_describe)
        self.assertEqual(settings.llm_agent_browser_max_loop, 20)
        self.assertEqual(settings.llm_agent_browser_max_calls, 15)

    def test_browser_settings_parse_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "API_KEY=none\nBROWSER_MCP_COMMAND=node /opt/mcp/cli.js\n"
                "BROWSER_HEADLESS=false\nBROWSER_TIMEOUT=30\n"
                "LLM_AGENT_BROWSER_AUTO_DESCRIBE=false\n"
                "LLM_AGENT_BROWSER_MAX_LOOP=9\n"
                "LLM_AGENT_BROWSER_MAX_CALLS=4\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.browser_mcp_command, "node /opt/mcp/cli.js")
        self.assertFalse(settings.browser_headless)
        self.assertEqual(settings.browser_timeout, 30.0)
        self.assertFalse(settings.llm_agent_browser_auto_describe)
        self.assertEqual(settings.llm_agent_browser_max_loop, 9)
        self.assertEqual(settings.llm_agent_browser_max_calls, 4)

    def test_browser_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(browser_timeout=0)


class ComputerSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_computer_defaults(self) -> None:
        settings = self._settings()

        self.assertEqual(
            settings.computer_mcp_command,
            "env CUA_DRIVER_RS_ENABLE_WAYLAND=1 cua-driver mcp",
        )
        self.assertEqual(settings.computer_timeout, 120.0)
        self.assertTrue(settings.llm_agent_computer_auto_describe)
        self.assertEqual(settings.llm_agent_computer_max_loop, 20)
        self.assertEqual(settings.llm_agent_computer_max_calls, 15)
        self.assertEqual(settings.llm_agent_computer_model, "")
        self.assertEqual(settings.llm_agent_computer_api_base, "")
        self.assertEqual(settings.llm_agent_computer_api_key.get_secret_value(), "")
        self.assertEqual(settings.llm_agent_computer_context_tokens, 0)
        self.assertIsNone(settings.llm_agent_computer_thinking)

    def test_computer_settings_parse_from_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "API_KEY=none\nCOMPUTER_MCP_COMMAND=cua-driver mcp\n"
                "COMPUTER_TIMEOUT=30\nLLM_AGENT_COMPUTER_AUTO_DESCRIBE=false\n"
                "LLM_AGENT_COMPUTER_MAX_LOOP=9\nLLM_AGENT_COMPUTER_MAX_CALLS=4\n"
                "LLM_AGENT_COMPUTER_MODEL=openai/cua-model\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.computer_mcp_command, "cua-driver mcp")
        self.assertEqual(settings.computer_timeout, 30.0)
        self.assertFalse(settings.llm_agent_computer_auto_describe)
        self.assertEqual(settings.llm_agent_computer_max_loop, 9)
        self.assertEqual(settings.llm_agent_computer_max_calls, 4)
        self.assertEqual(settings.llm_agent_computer_model, "openai/cua-model")

    def test_computer_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(computer_timeout=0)

    def test_computer_settings_fall_back_to_the_base_config(self) -> None:
        settings = self._settings(
            api_base="http://base/v1",
            api_key=SecretStr("base-key"),
            llm_context_tokens=65_536,
            enable_thinking=True,
        )

        config = computer_settings(settings)

        self.assertEqual(config.model_name, "test-model")
        self.assertEqual(config.api_base, "http://base/v1")
        self.assertEqual(config.api_key.get_secret_value(), "base-key")
        self.assertEqual(config.llm_context_tokens, 65_536)
        self.assertTrue(config.enable_thinking)

    def test_computer_settings_apply_every_override(self) -> None:
        settings = self._settings(
            llm_agent_computer_model="openai/cua",
            llm_agent_computer_api_base="http://computer/v1",
            llm_agent_computer_api_key="computer-key",
            llm_agent_computer_context_tokens=16_000,
            llm_agent_computer_thinking=False,
        )

        config = computer_settings(settings)

        self.assertEqual(config.model_name, "openai/cua")
        self.assertEqual(config.api_base, "http://computer/v1")
        self.assertIsInstance(config.api_key, SecretStr)
        self.assertEqual(config.api_key.get_secret_value(), "computer-key")
        self.assertEqual(config.llm_context_tokens, 16_000)
        self.assertFalse(config.enable_thinking)


class CompactionSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_falls_back_to_the_base_config(self) -> None:
        settings = self._settings(api_base="http://base/v1", api_key=SecretStr("base-key"))

        config = compaction_settings(settings)

        self.assertEqual(config.model_name, "test-model")
        self.assertEqual(config.api_base, "http://base/v1")
        self.assertEqual(config.api_key.get_secret_value(), "base-key")

    def test_applies_every_override(self) -> None:
        settings = self._settings(
            llm_context_summary_model="openai/summarizer",
            llm_context_summary_api_base="http://summary/v1",
            llm_context_summary_api_key="summary-key",
            llm_context_summary_context_tokens=16_000,
            llm_context_summary_thinking=False,
        )

        config = compaction_settings(settings)

        self.assertEqual(config.model_name, "openai/summarizer")
        self.assertEqual(config.api_base, "http://summary/v1")
        self.assertEqual(config.api_key.get_secret_value(), "summary-key")
        self.assertEqual(config.llm_context_tokens, 16_000)
        self.assertFalse(config.enable_thinking)

    def test_blank_overrides_keep_the_base_key(self) -> None:
        settings = self._settings(
            api_key=SecretStr("base-key"), llm_context_summary_api_key="   "
        )

        self.assertEqual(
            compaction_settings(settings).api_key.get_secret_value(), "base-key"
        )


class NotifySettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_notify_defaults_to_auto_with_every_event(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.notify_enabled, "auto")
        self.assertEqual(settings.notify_min_seconds, 300)

    def test_notify_settings_parse_from_the_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "NOTIFY_ENABLED=on\n"
                "NOTIFY_EVENTS=approval,failure\n"
                "NOTIFY_MIN_SECONDS=900\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.notify_enabled, "on")
        self.assertEqual(settings.notify_events, "approval,failure")
        self.assertEqual(settings.notify_min_seconds, 900)

    def test_unknown_notify_mode_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(notify_enabled="loud")

    def test_negative_min_seconds_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(notify_min_seconds=-1)


class TelegramSettingsTests(unittest.TestCase):
    def _settings(self, **overrides: object) -> Settings:
        values: dict[str, object] = {"api_key": "none", "model_name": "test-model"}
        values.update(overrides)
        with mock.patch.dict(os.environ, {}, clear=True):
            return Settings(_cli_parse_args=[], _env_file=None, **values)

    def test_telegram_defaults_are_off(self) -> None:
        settings = self._settings()

        self.assertEqual(settings.telegram_bot_token, "")
        self.assertEqual(settings.telegram_chat_id, "")
        self.assertEqual(settings.telegram_file_chat_id, "")
        self.assertEqual(settings.telegram_max_sends, 5)

    def test_telegram_settings_parse_from_the_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "TELEGRAM_BOT_TOKEN=123456:abc\n"
                "TELEGRAM_CHAT_ID=42\n"
                "TELEGRAM_FILE_CHAT_ID=-7\n"
                "TELEGRAM_MAX_SENDS=2\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = Settings(_cli_parse_args=[], _env_file=env_file)

        self.assertEqual(settings.telegram_bot_token, "123456:abc")
        self.assertEqual(settings.telegram_chat_id, "42")
        self.assertEqual(settings.telegram_file_chat_id, "-7")
        self.assertEqual(settings.telegram_max_sends, 2)

    def test_zero_send_cap_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            self._settings(telegram_max_sends=0)


if __name__ == "__main__":
    unittest.main()

"""Logging setup tests: console plus rotating dated file output (no network)."""

from __future__ import annotations

import logging
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import core.logging_setup as logging_setup
from core.config import Settings


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"api_key": "none", "log_level": "INFO"}
    values.update(overrides)
    with mock.patch.dict(os.environ, {}, clear=True):
        return Settings(_cli_parse_args=[], _env_file=None, **values)


class LogPathTests(unittest.TestCase):
    def test_default_path_uses_the_date_and_not_the_time(self) -> None:
        path = logging_setup.log_path(
            _settings(log_dir="/tmp/logs"),
            today=datetime(2026, 11, 30, 16, 42, 7),
        )
        self.assertEqual(path, Path("/tmp/logs/agent-2026-11-30.log"))

    def test_prefix_is_configurable(self) -> None:
        path = logging_setup.log_path(
            _settings(log_dir="/tmp/logs", log_file_prefix="run"),
            today=datetime(2026, 1, 2),
        )
        self.assertEqual(path.name, "run-2026-01-02.log")

    def test_exact_file_overrides_the_directory(self) -> None:
        path = logging_setup.log_path(_settings(log_dir="/tmp/logs", log_file="/tmp/exact.log"))
        self.assertEqual(path, Path("/tmp/exact.log"))

    def test_empty_log_dir_disables_file_logging(self) -> None:
        self.assertIsNone(logging_setup.log_path(_settings(log_dir="")))


class LoggingSetupTests(unittest.TestCase):
    def test_rotating_file_handler_is_configured_at_info(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(log_dir=tmp, log_rotate_max_bytes=2048, log_rotate_backups=3)
            with mock.patch.object(logging_setup.logging, "basicConfig") as basic_config:
                path = logging_setup.configure_logging(settings)

            kwargs = basic_config.call_args.kwargs
            self.assertEqual(kwargs["level"], logging.INFO)
            handlers = kwargs["handlers"]
            rotating = [
                handler
                for handler in handlers
                if isinstance(handler, logging.handlers.RotatingFileHandler)
            ]
            self.assertEqual(len(rotating), 1)
            handler = rotating[0]
            self.assertEqual(handler.maxBytes, 2048)
            self.assertEqual(handler.backupCount, 3)
            self.assertEqual(Path(handler.baseFilename), path)
            self.assertEqual(path.name, f"agent-{datetime.now().strftime('%Y-%m-%d')}.log")
            self.assertTrue(path.exists())
            for candidate in handlers:
                candidate.close()

    def test_empty_log_dir_disables_file_handler(self) -> None:
        with mock.patch.object(logging_setup.logging, "basicConfig") as basic_config:
            self.assertIsNone(logging_setup.configure_logging(_settings(log_dir="")))

        handlers = basic_config.call_args.kwargs["handlers"]
        self.assertFalse(any(isinstance(handler, logging.FileHandler) for handler in handlers))
        for handler in handlers:
            handler.close()

    def test_file_level_is_independent_of_the_console_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(log_dir=tmp, log_level="WARNING", log_file_level="INFO")
            with mock.patch.object(logging_setup.logging, "basicConfig") as basic_config:
                logging_setup.configure_logging(settings)

            kwargs = basic_config.call_args.kwargs
            # The root must admit INFO so the file handler can still emit it,
            # while the console handler filters it out.
            self.assertEqual(kwargs["level"], logging.INFO)
            console, rotating = kwargs["handlers"]
            self.assertEqual(console.level, logging.WARNING)
            self.assertEqual(rotating.level, logging.INFO)
            for handler in kwargs["handlers"]:
                handler.close()

    def test_unknown_level_names_fall_back_to_info(self) -> None:
        with mock.patch.object(logging_setup.logging, "basicConfig") as basic_config:
            logging_setup.configure_logging(_settings(log_dir="", log_level="chatty"))

        self.assertEqual(basic_config.call_args.kwargs["level"], logging.INFO)
        for handler in basic_config.call_args.kwargs["handlers"]:
            handler.close()


if __name__ == "__main__":
    unittest.main()

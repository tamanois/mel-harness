"""Run banner tests: every run in a shared daily log file is bracketed (no network)."""

from __future__ import annotations

import logging
import unittest

from core import run_log


class RunLogTests(unittest.TestCase):
    def test_header_and_footer_share_the_run_id_and_show_the_prompt(self) -> None:
        logger = logging.getLogger("test.run_log.banner")
        with self.assertLogs(logger, level="INFO") as logs:
            banner = run_log.start_run(
                logger,
                label="agent goal",
                prompt="find five promising stocks",
                fields={"model": "openai/test", "max_agent_loop": 200},
            )
            run_log.finish_run(
                logger,
                banner,
                status="completed",
                fields={"iterations": 3, "tool_calls": 4},
            )

        text = "\n".join(logs.output)
        self.assertEqual(text.count(banner.run_id), 2)
        self.assertIn("label=agent goal", text)
        self.assertIn("prompt: find five promising stocks", text)
        self.assertIn("model=openai/test max_agent_loop=200", text)
        self.assertIn("status=completed", text)
        self.assertIn("elapsed=", text)
        self.assertIn("iterations=3 tool_calls=4", text)

    def test_each_run_gets_a_unique_short_id(self) -> None:
        logger = logging.getLogger("test.run_log.ids")
        with self.assertLogs(logger, level="INFO"):
            first = run_log.start_run(logger, label="first")
            second = run_log.start_run(logger, label="second")

        self.assertEqual(len(first.run_id), 6)
        self.assertNotEqual(first.run_id, second.run_id)

    def test_elapsed_ms_is_non_negative(self) -> None:
        logger = logging.getLogger("test.run_log.elapsed")
        with self.assertLogs(logger, level="INFO"):
            banner = run_log.start_run(logger, label="timed")
        self.assertGreaterEqual(run_log.elapsed_ms(banner), 0.0)


if __name__ == "__main__":
    unittest.main()

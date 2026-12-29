"""Tests for the run-scoped cancel scope: one flag, and the kills it runs."""

from __future__ import annotations

import unittest

from core.cancel import CancelScope


class CancelScopeTests(unittest.TestCase):
    def test_a_fresh_scope_is_not_cancelled(self) -> None:
        scope = CancelScope()

        self.assertFalse(scope.cancelled)

    def test_cancel_sets_the_flag_and_runs_registered_kills_once(self) -> None:
        scope = CancelScope()
        killed: list[str] = []
        scope.register(lambda: killed.append("first"))
        scope.register(lambda: killed.append("second"))

        scope.cancel()
        scope.cancel()  # idempotent: nothing runs a second time

        self.assertTrue(scope.cancelled)
        self.assertEqual(sorted(killed), ["first", "second"])

    def test_register_after_cancel_runs_the_kill_immediately(self) -> None:
        scope = CancelScope()
        scope.cancel()
        killed: list[str] = []

        unregister = scope.register(lambda: killed.append("late"))
        unregister()  # a no-op, not an error

        self.assertEqual(killed, ["late"])

    def test_unregister_prevents_the_kill(self) -> None:
        scope = CancelScope()
        killed: list[str] = []
        unregister = scope.register(lambda: killed.append("gone"))

        unregister()
        scope.cancel()

        self.assertEqual(killed, [])

    def test_a_raising_kill_does_not_stop_the_rest(self) -> None:
        scope = CancelScope()
        killed: list[str] = []

        def boom() -> None:
            raise RuntimeError("dead already")

        scope.register(boom)
        scope.register(lambda: killed.append("still runs"))

        with self.assertLogs("core.cancel", level="WARNING") as logs:
            scope.cancel()

        self.assertEqual(killed, ["still runs"])
        self.assertIn("cancel kill failed", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()

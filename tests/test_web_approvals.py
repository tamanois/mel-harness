"""The web approval channel: cards, decisions, timeouts and cancel-on-stop. No threads leak."""

from __future__ import annotations

import threading
import unittest
from typing import Any

from web import events
from web.approvals import (
    APPROVED,
    DEFAULT_TIMEOUT_SECONDS,
    DENIED,
    TIMEOUT,
    WebApprover,
    normalize_decision,
)


class _Collector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.condition = threading.Condition()

    def __call__(self, payload: dict[str, Any]) -> None:
        with self.condition:
            self.events.append(payload)
            self.condition.notify_all()

    def kinds(self) -> list[str]:
        return [payload["type"] for payload in self.events]


def _request() -> dict[str, Any]:
    return {
        "command": "make all",
        "purpose": "build the project",
        "cwd": ".",
        "narration": "I will build it now",
        "risk": "MEDIUM",
        "justification": "plain build",
        "on_timeout": "deny",
    }


class NormalizeDecisionTests(unittest.TestCase):
    def test_the_wire_forms_map_onto_the_outcomes(self):
        for value in ("approved", "approve", "yes", "Y", " allow "):
            self.assertEqual(normalize_decision(value), APPROVED)
        for value in ("denied", "deny", "no", "N", "REJECT"):
            self.assertEqual(normalize_decision(value), DENIED)

    def test_an_unknown_decision_is_a_value_error(self):
        with self.assertRaises(ValueError):
            normalize_decision("maybe")
        with self.assertRaises(ValueError):
            normalize_decision("")


class WebApproverTests(unittest.TestCase):
    def test_ask_emits_a_full_card_and_resolve_lands_the_decision(self):
        collector = _Collector()
        approver = WebApprover(collector)
        approver.run_id = "run-9"
        outcomes: list[str] = []
        asker = threading.Thread(
            target=lambda: outcomes.append(approver.ask(_request(), timeout=10)), daemon=True
        )
        asker.start()
        self.addCleanup(asker.join, 10)
        # The card carries the command's context and nothing that was not asked for.
        deadline_card = None
        for _ in range(100):
            cards = [
                payload
                for payload in collector.events
                if payload["type"] == events.KIND_APPROVAL_REQUIRED and not payload.get("resolved")
            ]
            if cards:
                deadline_card = cards[0]
                break
            with collector.condition:
                collector.condition.wait(timeout=0.1)
        self.assertIsNotNone(deadline_card)
        self.assertEqual(deadline_card["run_id"], "run-9")
        self.assertEqual(deadline_card["command"], "make all")
        self.assertEqual(deadline_card["purpose"], "build the project")
        self.assertEqual(deadline_card["risk"], "MEDIUM")
        self.assertEqual(deadline_card["timeout_seconds"], 10)
        self.assertEqual(deadline_card["on_timeout"], "deny")

        self.assertTrue(approver.resolve(deadline_card["nonce"], APPROVED))
        asker.join(timeout=10)
        self.assertEqual(outcomes, [APPROVED])
        resolved = [
            payload
            for payload in collector.events
            if payload.get("resolved") and payload["nonce"] == deadline_card["nonce"]
        ]
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["decision"], APPROVED)
        # The resolved nonce is dropped: a second resolve for it is unknown.
        self.assertFalse(approver.resolve(deadline_card["nonce"], DENIED))

    def test_resolve_rejects_invalid_decisions_and_unknown_nonces(self):
        collector = _Collector()
        approver = WebApprover(collector)
        with self.assertRaises(ValueError):
            approver.resolve("abc123", "hmm")
        self.assertFalse(approver.resolve("deadbeef", APPROVED))

    def test_an_elapsed_deadline_times_out_without_an_answer(self):
        collector = _Collector()
        approver = WebApprover(collector)
        self.assertEqual(approver.ask(_request(), timeout=1), TIMEOUT)
        cards = [
            payload
            for payload in collector.events
            if payload["type"] == events.KIND_APPROVAL_REQUIRED and not payload.get("resolved")
        ]
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["timeout_seconds"], 1)
        self.assertGreater(cards[0]["expires_at"], 0)
        # The timeout resolves the card so the UI can close it right away.
        resolved = [
            payload
            for payload in collector.events
            if payload["type"] == events.KIND_APPROVAL_REQUIRED and payload.get("resolved")
        ]
        self.assertEqual(len(resolved), 1)
        self.assertTrue(resolved[0]["timed_out"])
        self.assertEqual(resolved[0]["decision"], TIMEOUT)
        # The default the card documents for requests that carry no timeout.
        self.assertEqual(DEFAULT_TIMEOUT_SECONDS, 300)

    def test_cancel_before_ask_denies_without_opening_a_card(self):
        collector = _Collector()
        approver = WebApprover(collector)
        self.assertEqual(approver.cancel_all(), 0)
        # A stop that landed before the question registered never blocks or shows a card.
        self.assertEqual(approver.ask(_request(), timeout=10), DENIED)
        self.assertEqual(collector.events, [])
        self.assertFalse(approver.resolve("abc123", APPROVED))

    def test_cancel_all_denies_every_waiting_card(self):
        collector = _Collector()
        approver = WebApprover(collector)
        outcomes: list[str] = []
        asker = threading.Thread(target=lambda: outcomes.append(approver.ask(_request(), 10)))
        asker.start()
        self.addCleanup(asker.join, 10)
        # Wait until the card exists, then stop the run it belongs to.
        for _ in range(100):
            if collector.events:
                break
            with collector.condition:
                collector.condition.wait(timeout=0.1)
        self.assertEqual(collector.events[0]["type"], events.KIND_APPROVAL_REQUIRED)
        self.assertEqual(approver.cancel_all(), 1)
        asker.join(timeout=10)
        self.assertEqual(outcomes, [DENIED])
        self.assertFalse(asker.is_alive())


if __name__ == "__main__":
    unittest.main()
"""The web interactive-plan question channel: emit, answer, timeout, cancel. No network."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

from agents.planner import PlanOption, PlanQuestion
from web import events
from web.plan_questions import PlanQuestioner


def _questions() -> list[PlanQuestion]:
    return [
        PlanQuestion(
            question="Which format?",
            options=(PlanOption("Markdown", True), PlanOption("JSON")),
        ),
        PlanQuestion(
            question="How many files?",
            options=(PlanOption("one", True), PlanOption("several")),
        ),
    ]


def _wait_emitted(emitted: list[dict[str, Any]]) -> dict[str, Any]:
    for _ in range(150):
        if emitted:
            return emitted[0]
        time.sleep(0.02)
    raise AssertionError("no plan questions event was emitted")


class PlanQuestionerTests(unittest.TestCase):
    def test_ask_emits_a_card_and_resolve_returns_the_answers(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        questioner.run_id = "run-1"
        result: list[Any] = []
        thread = threading.Thread(
            target=lambda: result.append(questioner.ask(_questions(), timeout=10))
        )
        thread.start()
        self.addCleanup(thread.join, 10)

        card = _wait_emitted(emitted)
        self.assertEqual(card["type"], events.KIND_PLAN_QUESTIONS)
        self.assertFalse(card.get("resolved", False))
        self.assertEqual(card["run_id"], "run-1")
        self.assertEqual(
            card["questions"][0]["options"][0], {"text": "Markdown", "recommended": True}
        )
        self.assertTrue(
            questioner.resolve(
                card["nonce"],
                [
                    {"question": "Which format?", "answer": "JSON", "source": "option"},
                    {"question": "How many files?", "answer": "one", "source": "recommended"},
                ],
            )
        )
        thread.join(5)
        answers = result[0]
        self.assertEqual([answer.answer for answer in answers], ["JSON", "one"])
        self.assertTrue(answers[0].changed)
        self.assertFalse(answers[1].changed)
        # A resolved marker mirrors the answers back to the UI.
        self.assertTrue(emitted[-1]["resolved"])
        self.assertEqual(len(emitted[-1]["answers"]), 2)
        # The nonce is single-use.
        self.assertFalse(questioner.resolve(card["nonce"], []))

    def test_timeout_accepts_the_recommended_answers(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        answers = questioner.ask(_questions(), timeout=1)
        self.assertIsNotNone(answers)
        self.assertEqual([answer.answer for answer in answers or []], ["Markdown", "one"])
        self.assertTrue(all(answer.source == "recommended" for answer in answers or []))
        card = emitted[0]
        self.assertGreater(card["expires_at"], 0)
        # The timeout resolves the card so the UI hides it without waiting for the run.
        self.assertTrue(emitted[-1]["resolved"])
        self.assertTrue(emitted[-1]["timed_out"])
        self.assertEqual(
            [answer["source"] for answer in emitted[-1]["answers"]],
            ["recommended", "recommended"],
        )

    def test_zero_timeout_waits_for_the_answer_instead_of_using_the_default(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        result: list[Any] = []
        thread = threading.Thread(
            target=lambda: result.append(questioner.ask(_questions(), timeout=0))
        )
        thread.start()
        self.addCleanup(thread.join, 10)
        card = _wait_emitted(emitted)
        self.assertEqual(card["timeout_seconds"], 0)
        self.assertEqual(card["expires_at"], 0.0)
        self.assertTrue(
            questioner.resolve(
                card["nonce"],
                [
                    {"question": "Which format?", "answer": "JSON", "source": "option"},
                    {"question": "How many files?", "answer": "several", "source": "option"},
                ],
            )
        )
        thread.join(5)
        self.assertEqual([answer.answer for answer in result[0]], ["JSON", "several"])

    def test_missing_timeout_falls_back_to_the_default(self) -> None:
        from web.plan_questions import DEFAULT_TIMEOUT_SECONDS, _timeout_seconds

        self.assertEqual(DEFAULT_TIMEOUT_SECONDS, 600)
        self.assertEqual(_timeout_seconds(None), 600)
        self.assertEqual(_timeout_seconds(45), 45)
        self.assertEqual(_timeout_seconds(0), 0)

    def test_cancel_all_wakes_with_no_answers(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        result: list[Any] = []
        thread = threading.Thread(
            target=lambda: result.append(questioner.ask(_questions(), timeout=30))
        )
        thread.start()
        self.addCleanup(thread.join, 10)
        _wait_emitted(emitted)
        self.assertEqual(questioner.cancel_all(), 1)
        thread.join(5)
        self.assertIsNone(result[0])
        self.assertTrue(emitted[-1]["cancelled"])

    def test_cancel_before_ask_never_opens_a_card(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        self.assertEqual(questioner.cancel_all(), 0)
        self.assertIsNone(questioner.ask(_questions(), timeout=30))
        self.assertEqual(emitted, [])

    def test_resolve_after_cancel_is_refused(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        result: list[Any] = []
        thread = threading.Thread(
            target=lambda: result.append(questioner.ask(_questions(), timeout=30))
        )
        thread.start()
        self.addCleanup(thread.join, 10)
        card = _wait_emitted(emitted)
        questioner.cancel_all()
        thread.join(5)
        self.assertIsNone(result[0])
        self.assertFalse(questioner.resolve(card["nonce"], []))

    def test_no_questions_returns_none_without_emitting(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        self.assertIsNone(questioner.ask([], timeout=5))
        self.assertEqual(emitted, [])

    def test_missing_answers_fall_back_to_the_recommended_option(self) -> None:
        emitted: list[dict[str, Any]] = []
        questioner = PlanQuestioner(emitted.append)
        result: list[Any] = []
        thread = threading.Thread(
            target=lambda: result.append(questioner.ask(_questions(), timeout=10))
        )
        thread.start()
        self.addCleanup(thread.join, 10)
        card = _wait_emitted(emitted)
        questioner.resolve(
            card["nonce"], [{"question": "Which format?", "answer": "JSON"}]
        )
        thread.join(5)
        self.assertEqual([answer.answer for answer in result[0]], ["JSON", "one"])


if __name__ == "__main__":
    unittest.main()

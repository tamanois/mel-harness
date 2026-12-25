"""Interactive-plan question channel for the web interface: the browser replaces stdin.

:class:`PlanQuestioner` mirrors :class:`web.approvals.WebApprover` for the planner's
clarifying questions: it emits a ``plan_questions`` event carrying the batch, blocks
until the user answers through the API (``resolve``), accepts the recommended option
for each question when the timeout passes, and skips the refinement when the run stops
(``cancel_all``). The questionnaire is client-side: the batch and the answers never
enter the planner's transcript or the executor's payload.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Literal

from agents.planner import PlanAnswer, PlanQuestion
from web import events

#: How long one question batch waits when the request carries no timeout.
DEFAULT_TIMEOUT_SECONDS = 120

#: Answer sources accepted on the wire.
_SOURCES = frozenset({"recommended", "option", "custom"})


class PlanQuestioner:
    """One run's clarifying-question cards: emit, wait, resolve (or timeout)."""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit
        self._lock = threading.Lock()
        self._pending: dict[
            str, tuple[threading.Event, list[list[PlanAnswer] | None], Sequence[PlanQuestion]]
        ] = {}
        # Once a run stops, no card may open again (a stop can land while the
        # questions are still being generated, before ``ask`` registers one).
        self._cancelled = False
        #: Set by the Runner once the run record exists; rides every event.
        self.run_id: str = ""

    def ask(
        self, questions: Sequence[PlanQuestion], timeout: int
    ) -> list[PlanAnswer] | None:
        """Emit one questions card and wait for the answer.

        Returns the answers (timeout accepts the recommended option of each question),
        or ``None`` when there were no questions, the run stopped first, or the card
        was cancelled — the caller keeps the draft plan either way.
        """
        if not questions:
            return None
        nonce = uuid.uuid4().hex[:12]
        batch: list[list[PlanAnswer] | None] = []
        waited = threading.Event()
        with self._lock:
            if self._cancelled:
                return None
            self._pending[nonce] = (waited, batch, questions)
        seconds = int(timeout or DEFAULT_TIMEOUT_SECONDS)
        self._emit(
            events.event(
                events.KIND_PLAN_QUESTIONS,
                self.run_id,
                nonce=nonce,
                questions=[
                    {
                        "question": question.question,
                        "options": [
                            {"text": option.text, "recommended": option.recommended}
                            for option in question.options
                        ],
                    }
                    for question in questions
                ],
                timeout_seconds=seconds,
            )
        )
        answered = waited.wait(seconds if seconds > 0 else None)
        with self._lock:
            self._pending.pop(nonce, None)
            cancelled = self._cancelled
        if cancelled:
            return None
        if answered:
            return batch[0] if batch else None
        return [_recommended_answer(question) for question in questions]

    def resolve(self, nonce: str, answers: Sequence[Mapping[str, Any]]) -> bool:
        """Land one wait's answers on a pending card; ``False`` when the nonce is unknown."""
        with self._lock:
            if self._cancelled:
                return False
            entry = self._pending.get(nonce)
        if entry is None:
            return False
        waited, batch, questions = entry
        provided = {
            str(answer.get("question") or ""): answer
            for answer in answers
            if isinstance(answer, Mapping)
        }
        parsed: list[PlanAnswer] = []
        for question in questions:
            raw = provided.get(question.question)
            if raw is None:
                parsed.append(_recommended_answer(question))
                continue
            text = str(raw.get("answer") or "").strip()
            if not text:
                parsed.append(_recommended_answer(question))
                continue
            matched = next((option for option in question.options if option.text == text), None)
            source = str(raw.get("source") or "")
            if source not in _SOURCES:
                source = "option" if matched is not None else "custom"
            parsed.append(
                PlanAnswer(
                    question=question.question,
                    answer=text,
                    source=_source_literal(source),
                    changed=not (matched.recommended if matched is not None else False),
                )
            )
        batch.append(parsed)
        self._emit(
            events.event(
                events.KIND_PLAN_QUESTIONS,
                self.run_id,
                nonce=nonce,
                resolved=True,
                answers=[
                    {
                        "question": answer.question,
                        "answer": answer.answer,
                        "source": answer.source,
                    }
                    for answer in parsed
                ],
            )
        )
        waited.set()
        return True

    def cancel_all(self) -> int:
        """Cancel every waiting card and refuse any later one (the run stopped)."""
        with self._lock:
            self._cancelled = True
            entries = list(self._pending.items())
            self._pending.clear()
        for nonce, (waited, batch, _questions) in entries:
            batch.append(None)
            self._emit(
                events.event(
                    events.KIND_PLAN_QUESTIONS,
                    self.run_id,
                    nonce=nonce,
                    resolved=True,
                    answers=[],
                    cancelled=True,
                )
            )
            waited.set()
        return len(entries)


def _source_literal(value: str) -> Literal["recommended", "option", "custom"]:
    if value == "recommended":
        return "recommended"
    if value == "option":
        return "option"
    return "custom"


def _recommended_answer(question: PlanQuestion) -> PlanAnswer:
    chosen = next(
        (option for option in question.options if option.recommended),
        question.options[0] if question.options else None,
    )
    return PlanAnswer(
        question=question.question,
        answer=chosen.text if chosen is not None else "",
        source="recommended",
        changed=False,
    )

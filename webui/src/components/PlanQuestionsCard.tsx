/** The interactive-plan card: the planner's clarifying questions with proposed
 *  answers, asked one at a time. Back/Next move between numbered questions while
 *  keeping each answer; the last question submits all answers and refines the plan.
 *  "Use recommendations" accepts every recommended option. The card closes on the
 *  resolved event, like the command-approval card. */

import { useState } from "react";
import type { PlanAnswerPayload } from "../api";
import type { PlanQuestionsCard as Card, PlanQuestion } from "../state";
import { formatCountdown, useCountdown } from "../useCountdown";

function recommendedText(question: PlanQuestion): string {
  const recommended = question.options.find((option) => option.recommended);
  return recommended?.text ?? question.options[0]?.text ?? "";
}

export function PlanQuestionsCard({
  card,
  onResolve,
}: {
  card: Card;
  onResolve: (nonce: string, answers: PlanAnswerPayload[]) => Promise<void>;
}) {
  const [index, setIndex] = useState(0);
  const [selected, setSelected] = useState<Record<number, string>>(() =>
    Object.fromEntries(card.questions.map((question, i) => [i, recommendedText(question)])),
  );
  const [custom, setCustom] = useState<Record<number, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const remaining = useCountdown(card.expiresAt ?? 0, card.timeoutSeconds);

  const total = card.questions.length;
  const question = card.questions[index];
  if (!question) return null;
  // The countdown hit 0: the server is accepting the recommendations and emits
  // the resolved event; hide now instead of showing a dead card on a slow link.
  if (remaining !== null && remaining <= 0) return null;

  async function submit(useRecommendations: boolean) {
    if (busy) return;
    setBusy(true);
    setError("");
    const answers: PlanAnswerPayload[] = card.questions.map((item, i) => {
      const customText = useRecommendations ? "" : (custom[i] ?? "").trim();
      const fallback = selected[i] ?? recommendedText(item);
      const answer = customText || (useRecommendations ? recommendedText(item) : fallback);
      const matched = item.options.find((option) => option.text === answer);
      const source = customText ? "custom" : matched?.recommended ? "recommended" : "option";
      return { question: item.question, answer, source };
    });
    try {
      await onResolve(card.nonce, answers);
      // Stay busy: the shell dismisses the card on success, and a second click
      // before then must not race the resolved event with a second POST.
    } catch (err) {
      setBusy(false);
      /* A raced or late answer (the card timed out) is muted: the resolved event,
         not this response, closes the card. */
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  const isLast = index >= total - 1;

  return (
    <section className="plan-questions-card" data-testid="plan-questions-card">
      <header className="approval-head">
        <span className="approval-title">plan clarification questions</span>
        <span className="plan-question-counter" data-testid="plan-question-counter">
          Question {index + 1}/{total}
        </span>
        {card.timeoutSeconds > 0 && remaining !== null && (
          <span className="approval-timeout" data-testid="plan-questions-timeout" role="timer">
            auto-accepts recommendations in {formatCountdown(remaining)}
          </span>
        )}
      </header>
      <fieldset
        className="plan-question"
        key={`${question.question}-${index}`}
        data-testid={`plan-question-${index}`}
      >
        <legend>{question.question}</legend>
        {question.options.map((option, optionIndex) => (
          <label className="plan-option" key={option.text}>
            <span className="plan-option-number">{optionIndex + 1}.</span>
            <input
              type="radio"
              name={`plan-question-${index}`}
              data-testid={`plan-option-${index}-${option.text}`}
              checked={!(custom[index] ?? "").trim() && selected[index] === option.text}
              onChange={() => {
                setSelected((current) => ({ ...current, [index]: option.text }));
                setCustom((current) => ({ ...current, [index]: "" }));
              }}
            />
            <span className="plan-option-text">{option.text}</span>
            {option.recommended && <span className="badge">recommended</span>}
          </label>
        ))}
        <input
          type="text"
          className="plan-custom"
          placeholder="Or type your own answer…"
          aria-label={`Custom answer for question ${index + 1}`}
          data-testid={`plan-custom-${index}`}
          value={custom[index] ?? ""}
          onChange={(event) =>
            setCustom((current) => ({ ...current, [index]: event.target.value }))
          }
        />
      </fieldset>
      <div className="approval-actions plan-questions-actions">
        {index > 0 && (
          <button
            type="button"
            data-testid="plan-prev"
            disabled={busy}
            onClick={() => setIndex((current) => Math.max(0, current - 1))}
          >
            Back
          </button>
        )}
        <button
          type="button"
          data-testid="plan-questions-recommended"
          disabled={busy}
          onClick={() => void submit(true)}
        >
          Use recommendations
        </button>
        <span className="plan-actions-spacer" />
        {isLast ? (
          <button
            type="button"
            className="primary"
            data-testid="plan-questions-submit"
            disabled={busy}
            onClick={() => void submit(false)}
          >
            {busy ? "sending…" : "Submit answers"}
          </button>
        ) : (
          <button
            type="button"
            className="primary"
            data-testid="plan-next"
            disabled={busy}
            onClick={() => setIndex((current) => Math.min(total - 1, current + 1))}
          >
            Next
          </button>
        )}
      </div>
      {error && (
        <p className="plan-questions-error" data-testid="plan-questions-error">
          {error}
        </p>
      )}
    </section>
  );
}

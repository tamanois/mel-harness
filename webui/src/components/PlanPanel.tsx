/** The task plan: step checklist from the state file plus the plan document. */

import { useEffect, useState } from "react";
import { getPlan, type PlanInfo } from "../api";
import { Markdown } from "./Markdown";

export function PlanPanel({
  taskId,
  refreshKey,
}: {
  taskId: string;
  /** Any state change that could move a tick or a plan phase. */
  refreshKey: string;
}) {
  const [plan, setPlan] = useState<PlanInfo | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    getPlan(taskId)
      .then((found) => {
        if (!live) return;
        setPlan(found);
        setFailed(false);
      })
      .catch(() => {
        if (live) setFailed(true);
      });
    return () => {
      live = false;
    };
  }, [taskId, refreshKey]);

  if (failed) {
    return (
      <p className="plan-loading" data-testid="plan-empty">
        No plan for this task — the planner was off, or the run never wrote one.
      </p>
    );
  }
  if (!plan) {
    return (
      <p className="plan-loading" data-testid="plan-panel">
        loading plan…
      </p>
    );
  }

  const nextStep = plan.steps.find((step) => !step.checked);
  return (
    <section className="plan-panel" data-testid="plan-panel" data-total={plan.total}>
      <details>
        <summary data-testid="plan-summary">
          plan · {plan.done}/{plan.total} steps
          {nextStep ? <span className="plan-next"> next: {nextStep.text}</span> : null}
        </summary>
        {plan.total > 0 && (
          <ol className="plan-steps" data-testid="plan-steps">
            {plan.steps.map((step, position) => (
              <li
                key={step.index}
                className={step.checked ? "plan-step plan-step-done" : "plan-step"}
                data-checked={step.checked ? "true" : "false"}
              >
                <span className="plan-step-number" aria-hidden>
                  {step.index || position + 1}
                </span>
                <span className="plan-check" aria-hidden>
                  {step.checked ? "✓" : "○"}
                </span>
                <span className="plan-step-text">{step.text}</span>
              </li>
            ))}
          </ol>
        )}
        <div className="plan-text plan-document" data-testid="plan-text">
          <Markdown text={plan.text.content} />
        </div>
        {plan.text.truncated && (
          <p className="plan-truncated" data-testid="plan-truncated">
            showing lines {plan.text.start_line}–{plan.text.end_line} of{" "}
            {plan.text.total_lines}
          </p>
        )}
      </details>
    </section>
  );
}
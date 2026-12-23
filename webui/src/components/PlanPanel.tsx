/** The task plan: step checklist from the state file plus the plan document. */

import { useEffect, useState } from "react";
import { getPlan, type PlanInfo } from "../api";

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
          <ul className="plan-steps" data-testid="plan-steps">
            {plan.steps.map((step) => (
              <li key={step.index} className={step.checked ? "plan-step-done" : undefined}>
                <span className="plan-check" aria-hidden>
                  {step.checked ? "☑" : "☐"}
                </span>{" "}
                {step.text}
              </li>
            ))}
          </ul>
        )}
        <pre className="plan-text" data-testid="plan-text">
          {plan.text.content}
        </pre>
      </details>
    </section>
  );
}
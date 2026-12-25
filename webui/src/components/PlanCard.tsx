/** The merged plan card: the planning summary as lead, the full plan collapsed
 *  behind a disclosure. One plan produced exactly one card in the timeline. */

import { CopyButton } from "./CopyButton";
import { Markdown } from "./Markdown";

export interface PlanCardPayload {
  text: string;
  summary?: string;
  revised?: boolean;
  planFile?: string;
  /** The newest plan document: open by default when there is no summary. */
  latest?: boolean;
}

export function PlanCard({ plan }: { plan: PlanCardPayload }) {
  // No summary to lead the card: the newest plan card opens with the full plan
  // visible; older cards (resumed tasks) stay collapsed.
  const open = !plan.summary && Boolean(plan.latest);
  return (
    <section className="review-block plan-card" data-testid="plan-card" data-kind="plan">
      <header className="review-head">
        plan{plan.revised ? " · revised" : ""}
        {plan.planFile ? (
          <span className="plan-card-file" title={plan.planFile}>
            {" "}{plan.planFile}
          </span>
        ) : null}
      </header>
      {plan.summary ? (
        <div className="plan-card-summary" data-testid="plan-card-summary">
          <Markdown text={plan.summary} />
        </div>
      ) : null}
      <details className="plan-card-details" data-testid="plan-card-details" open={open}>
        <summary>full plan</summary>
        <div className="plan-card-text" data-testid="plan-card-text">
          <Markdown text={plan.text} />
        </div>
      </details>
      <footer className="message-actions">
        {plan.summary ? (
          <CopyButton text={plan.summary} label="copy summary" testId="copy-plan-summary-text" />
        ) : null}
        <CopyButton text={plan.text} label="copy plan" testId="copy-plan" />
      </footer>
    </section>
  );
}
/** The command-approval card: risk, purpose and narration with Approve/Deny. */

import { useState } from "react";
import type { ApprovalCard as Card } from "../state";
import { formatCountdown, useCountdown } from "../useCountdown";

const RISK_TONE: Record<string, string> = {
  SAFE: "ok",
  MEDIUM: "warn",
  RISKY: "fail",
};

export function ApprovalCard({
  card,
  onResolve,
}: {
  card: Card;
  onResolve: (nonce: string, decision: string) => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const tone = RISK_TONE[card.risk.toUpperCase()] ?? "warn";
  const remaining = useCountdown(card.expiresAt ?? 0, card.timeoutSeconds);
  if (remaining !== null && remaining <= 0) return null;

  async function decide(decision: string) {
    setBusy(true);
    try {
      await onResolve(card.nonce, decision);
      // Stay busy until the shell dismisses the card on success.
    } catch {
      setBusy(false);
      /* A raced or late click (e.g. the decision already timed out) is muted:
         the resolved event, not this response, closes the card. */
    }
  }

  return (
    <section className="approval-card" data-testid="approval-card" data-risk={card.risk}>
      <header className="approval-head">
        <span className={`approval-risk approval-risk-${tone}`}>
          {card.risk ? card.risk.toUpperCase() : "REVIEW"}
        </span>
        <span className="approval-title">command approval requested</span>
        {remaining !== null && (
          <span className="approval-timeout" data-testid="approval-timeout" role="timer">
            {card.onTimeout === "approve" ? "auto-approves" : "auto-denies"} in{" "}
            {formatCountdown(remaining)}
          </span>
        )}
      </header>
      {card.narration && (
        <p className="approval-narration" data-testid="approval-narration">
          {card.narration}
        </p>
      )}
      <code className="approval-command" data-testid="approval-command">
        {card.command}
      </code>
      <dl className="approval-meta">
        {card.purpose && (
          <div>
            <dt>purpose</dt>
            <dd data-testid="approval-purpose">{card.purpose}</dd>
          </div>
        )}
        {card.cwd && (
          <div>
            <dt>cwd</dt>
            <dd>{card.cwd}</dd>
          </div>
        )}
        {card.justification && (
          <div>
            <dt>reviewer</dt>
            <dd data-testid="approval-justification">{card.justification}</dd>
          </div>
        )}
      </dl>
      <div className="approval-actions">
        <button
          type="button"
          data-testid="approval-approve"
          disabled={busy}
          onClick={() => void decide("approved")}
        >
          Approve
        </button>
        <button
          type="button"
          className="danger"
          data-testid="approval-deny"
          disabled={busy}
          onClick={() => void decide("denied")}
        >
          Deny
        </button>
      </div>
    </section>
  );
}
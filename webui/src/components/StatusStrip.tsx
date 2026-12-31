/** The one-row status strip: a live beacon, the turn, tokens, wall clock and compactions. */

import { formatElapsed, formatUsage } from "../format";
import { phaseLabel, type RunState } from "../state";

const STATUS_LABEL: Record<RunState["status"], string> = {
  starting: "starting",
  running: "running",
  paused: "paused",
  completed: "completed",
  failed: "failed",
  stopped: "stopped",
};

function speed(value: number | null): string {
  return value === null || !Number.isFinite(value) ? "" : `${Math.round(value)}/s`;
}

export function StatusStrip({ state, compact = false }: { state: RunState; compact?: boolean }) {
  const totals = {
    prompt_tokens: state.cumulative.prompt_tokens || null,
    completion_tokens: state.cumulative.completion_tokens || null,
    total_tokens: state.cumulative.total_tokens || null,
  };
  const prefill = speed(state.prefillTokPerSec);
  const decode = speed(state.decodeTokPerSec);
  const elapsed = formatElapsed(state.elapsedMs);
  const elapsedTitle = state.metricsFromPrevious
    ? "Previous run duration — shown until this run reports its own"
    : "Total run duration from start to now (all phases)";
  const tokensTitle = state.metricsFromPrevious
    ? "Total tokens reported by the previous run — shown until this run reports its own"
    : "Total tokens across every request in this run (all phases and turns)";
  const speedTitle = state.metricsFromPrevious
    ? "Prefill/decode speed from the previous run — shown until this run finishes"
    : "Prefill/decode tok/s reported by the provider";
  const hasTokens = Boolean(
    totals.total_tokens || totals.prompt_tokens || totals.completion_tokens,
  );
  const activePhase =
    (state.status === "running" || state.status === "starting") &&
    state.phase &&
    state.phase.status === "started"
      ? phaseLabel(state.phase)
      : "";
  const chipLabel = activePhase || STATUS_LABEL[state.status];
  return (
    <div
      className={`status-strip ${compact ? "status-strip-compact" : ""}`}
      data-testid="status-strip"
      data-carried={state.metricsFromPrevious ? "true" : undefined}
    >
      <span className={`chip chip-${state.status}`} data-testid="status-chip">
        <i className={`beacon beacon-${state.status}`} data-testid="status-beacon" aria-hidden />
        {chipLabel}
      </span>
      {!compact && state.phase && (
        <span className="status-metric status-phase" data-testid="status-phase">
          {phaseLabel(state.phase)}
        </span>
      )}
      <span className="status-metric" data-testid="status-turn">
        turn {state.iteration}
        {state.limit > 0 ? `/${state.limit}` : ""}
      </span>
      {hasTokens &&
        (compact ? (
          <span
            className="status-metric status-tokens"
            data-testid="status-tokens"
            title={tokensTitle}
          >
            {totals.total_tokens ? `${totals.total_tokens} total tok` : formatUsage(totals)}
          </span>
        ) : (
          <span
            className="status-metric status-tokens"
            data-testid="status-tokens"
            title={tokensTitle}
          >
            {formatUsage(totals)}
          </span>
        ))}
      {!compact && state.context && state.context.limit !== null && state.context.limit > 0 && (
        <span className="status-metric" data-testid="status-context">
          ctx {Math.min(100, Math.round((state.context.tokens / state.context.limit) * 100))}%
        </span>
      )}
      {elapsed && (
        <span className="status-metric" data-testid="status-elapsed" title={elapsedTitle}>
          {elapsed}
        </span>
      )}
      {(prefill || decode) && (
        <span
          className="status-metric status-speed"
          data-testid="status-speed"
          title={speedTitle}
        >
          {prefill ? `prefill ${prefill}` : ""}
          {prefill && decode ? " · " : ""}
          {decode ? `decode ${decode}` : ""}
        </span>
      )}
      {!compact && state.compactions > 0 && (
        <span className="status-metric" data-testid="status-compactions">
          compacted ×{state.compactions}
        </span>
      )}
      {!compact && state.stepsTotal > 0 && (
        <span className="status-metric" data-testid="status-steps">
          {state.stepsDone}/{state.stepsTotal} steps
        </span>
      )}
      {compact && state.everConnected && !state.connected && !state.hydrated && (
        <span className="status-metric status-offline" data-testid="status-offline">
          offline
        </span>
      )}
    </div>
  );
}

/** The bottom-of-chat "working…" pulse: phase label, elapsed, connection. */

import { formatElapsed } from "../format";
import type { RunState } from "../state";

export function WorkingIndicator({ state }: { state: RunState }) {
  const busy = state.status === "running" || state.status === "starting";
  if (!busy && state.status !== "paused") return null;
  return (
    <div
      className={`working-indicator working-${state.status}`}
      data-testid="working-indicator"
      data-status={state.status}
    >
      <span className="working-dots" aria-hidden>
        <i /> <i /> <i />
      </span>
      <span className="working-label" data-testid="working-label">
        {state.status === "paused"
          ? "paused — send a message to continue"
          : state.phase?.status === "working" && state.phase.label
            ? `${state.phase.label}`
            : "working"}
        {state.iteration > 0 ? ` · turn ${state.iteration}` : ""}
      </span>
      <span className="working-elapsed" data-testid="working-elapsed">
        {formatElapsed(state.elapsedMs)}
      </span>
      {!state.connected && (
        <span className="working-offline" data-testid="working-offline">
          reconnecting…
        </span>
      )}
    </div>
  );
}
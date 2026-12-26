/** Context usage: a percentage bar for the live measurement and the last
 * compaction's before → after detail. */

import type { CompactionDetail, ContextInfo } from "../state";
import { formatDuration } from "../format";

function compactTokens(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000) return `${Math.round(value / 1_000)}k`;
  return String(value);
}

export function ContextPanel({
  context,
  lastCompaction,
}: {
  context: ContextInfo | null;
  lastCompaction: CompactionDetail | null;
}) {
  if (!context && !lastCompaction) return null;
  const limit = context?.limit ?? lastCompaction?.limit ?? null;
  const percent =
    context && limit && limit > 0 ? Math.min(100, Math.round((context.tokens / limit) * 100)) : 0;
  const tone = percent >= 85 ? "fail" : percent >= 60 ? "warn" : "ok";
  return (
    <div className="context-panel" data-testid="context-panel">
      {context && limit !== null && limit > 0 && (
        <>
          <div className="context-bar" role="presentation">
            <div className={`context-fill context-fill-${tone}`} data-testid="context-fill" style={{ width: `${percent}%` }} />
          </div>
          <span className="context-label" data-testid="context-label">
            context {compactTokens(context.tokens)}/{compactTokens(limit)} ({percent}% ·{" "}
            {context.source})
          </span>
        </>
      )}
      {context && limit === null && (
        <span className="context-label" data-testid="context-label">
          context ~{compactTokens(context.tokens)} ({context.source})
        </span>
      )}
      {lastCompaction && (
        <span className="context-compaction" data-testid="context-compaction">
          compacted {compactTokens(lastCompaction.before)} → ~{compactTokens(lastCompaction.after)} (
          {lastCompaction.source}, {formatDuration(lastCompaction.elapsedMs / 1000)})
        </span>
      )}
    </div>
  );
}
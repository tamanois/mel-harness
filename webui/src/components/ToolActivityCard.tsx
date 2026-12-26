/** One tool call as a quiet activity card: name + a derived summary by
 *  default; arguments and result open on demand (or globally via the
 *  persisted showToolArgs / showToolResults toggles). */

import { useState } from "react";
import { copyText } from "../clipboard";
import { useToolVisibility } from "../toolVisibility";

export interface ToolCallLike {
  id?: string;
  name: string;
  args?: string;
}

/** First informative argument value, for the collapsed one-liner. */
export function summarizeArgs(args?: string): string {
  if (!args) return "";
  try {
    const parsed: unknown = JSON.parse(args);
    if (parsed && typeof parsed === "object") {
      const record = parsed as Record<string, unknown>;
      for (const key of ["purpose", "query", "objective", "path", "goal", "command"]) {
        const value = record[key];
        if (typeof value === "string" && value.trim()) {
          const trimmed = value.trim();
          return trimmed.length > 120 ? `${trimmed.slice(0, 120)}…` : trimmed;
        }
      }
    }
  } catch {
    /* args are not JSON: fall through */
  }
  const flat = args.trim();
  return flat.length > 120 ? `${flat.slice(0, 120)}…` : flat;
}

function prettify(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

export function ToolActivityCard({
  call,
  result,
}: {
  call: ToolCallLike;
  /** The paired tool result, or undefined while it is still running. */
  result?: string;
}) {
  const [expanded, setExpanded] = useState(false);
  const { showArgs, showResults } = useToolVisibility();
  const summary = summarizeArgs(call.args);
  const running = result === undefined;
  const showArgsNow = expanded || showArgs;
  const showResultNow = expanded || (showResults && result !== undefined);
  const copy = () => {
    const text = `# ${call.name}\n// args\n${call.args ?? ""}\n// result\n${result ?? "(running)"}`;
    void copyText(text);
  };

  return (
    <div
      className="tool-card"
      data-testid="tool-card"
      data-tool={call.name}
      data-done={running ? "false" : "true"}
    >
      <div className="tool-card-head">
        <span className={`tool-card-dot ${running ? "tool-card-dot-running" : ""}`} aria-hidden />
        <span className="tool-card-name" data-testid="tool-card-name">
          {call.name}
        </span>
        {summary && (
          <span className="tool-card-summary" data-testid="tool-card-summary">
            {summary}
          </span>
        )}
        <span className="tool-card-actions">
          <button
            type="button"
            className="link"
            data-testid="tool-card-toggle"
            aria-expanded={expanded}
            onClick={() => setExpanded((open) => !open)}
          >
            {expanded ? "hide" : "details"}
          </button>
          <button type="button" className="link" data-testid="tool-card-copy" onClick={copy}>
            copy
          </button>
        </span>
      </div>
      {showArgsNow && call.args !== undefined && call.args !== "" && (
        <pre className="tool-card-args" data-testid="tool-card-args">
          {prettify(call.args)}
        </pre>
      )}
      {showResultNow && (
        <pre
          className={`tool-card-result ${running ? "tool-card-result-running" : ""}`}
          data-testid="tool-card-result"
        >
          {running ? "running…" : result}
        </pre>
      )}
    </div>
  );
}
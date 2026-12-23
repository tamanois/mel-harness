/** The logs modal: a smooth dialog over the live log ring (or a finished
 *  run's log file), level filter, copy, auto-scroll unless the user took
 *  over. Esc and the backdrop close it. */

import { useEffect, useMemo, useRef, useState } from "react";
import type { LogLine } from "../state";

const LEVELS = ["ALL", "INFO", "WARNING", "ERROR"] as const;

function clock(ts: number): string {
  if (!ts) return "";
  // Event timestamps are unix seconds; mock/fixture values may be milliseconds.
  const ms = ts < 1e12 ? ts * 1000 : ts;
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function LogsModal({
  lines,
  runId,
  live,
  onClose,
}: {
  /** Initial/static lines (a finished run, preloaded from its log file). */
  lines: LogLine[];
  runId: string;
  /** True while live events feed the ring. */
  live: boolean;
  onClose: () => void;
}) {
  const [level, setLevel] = useState<(typeof LEVELS)[number]>("ALL");
  const [pinned, setPinned] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const shown = useMemo(
    () => (level === "ALL" ? lines : lines.filter((line) => line.level === level)),
    [lines, level],
  );

  useEffect(() => {
    function onKey(event: globalThis.KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    if (pinned) bottomRef.current?.scrollIntoView({ block: "end" });
  }, [shown.length, pinned]);

  function onScroll() {
    const node = scrollRef.current;
    if (!node) return;
    setPinned(node.scrollHeight - node.scrollTop - node.clientHeight < 60);
  }

  function copyAll() {
    const text = shown
      .map((line) => `${clock(line.ts)} ${line.level.padEnd(7)} ${line.logger} ${line.text}`)
      .join("\n");
    void navigator.clipboard?.writeText(text);
  }

  return (
    <div
      className="dialog-backdrop"
      data-testid="logs-backdrop"
      onMouseDown={onClose}
    >
      <div
        className="dialog dialog-logs"
        role="dialog"
        aria-modal="true"
        aria-label="Run logs"
        data-testid="logs-modal"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="logs-head">
          <h3>
            Logs{" "}
            {live && <span className="logs-live-dot" data-testid="logs-live-dot" aria-label="live" />}
          </h3>
          <span className="logs-run" data-testid="logs-run-id">
            {runId ? runId.slice(0, 12) : ""}
          </span>
          <span className="logs-filter" role="group" aria-label="level filter">
            {LEVELS.map((entry) => (
              <button
                key={entry}
                type="button"
                className={entry === level ? "logs-filter-active" : undefined}
                data-testid={`logs-filter-${entry}`}
                onClick={() => setLevel(entry)}
              >
                {entry}
              </button>
            ))}
          </span>
          <button type="button" className="link" data-testid="logs-copy" onClick={copyAll}>
            copy
          </button>
          <button type="button" data-testid="logs-close" onClick={onClose}>
            ✕
          </button>
        </header>
        <div className="logs-body" ref={scrollRef} onScroll={onScroll} data-testid="logs-body">
          {shown.length === 0 && (
            <p className="logs-empty" data-testid="logs-empty">
              No log lines yet.
            </p>
          )}
          {shown.map((line, index) => (
            <div className={`log-line log-${line.level.toLowerCase()}`} key={index}>
              <span className="log-time">{clock(line.ts)}</span>
              <span className={`log-level log-level-${line.level.toLowerCase()}`}>
                {line.level}
              </span>
              <span className="log-logger">{line.logger}</span>
              <span className="log-text" data-testid="log-text">
                {line.text}
              </span>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>
      </div>
    </div>
  );
}
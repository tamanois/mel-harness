/** The task logs modal: live lines stream in while a run is attached, and when
 *  that run finishes, fails or is stopped the persisted run log file takes over
 *  with the complete lines. A run picker reaches every other invocation of the
 *  task. Level filter, copy, auto-scroll unless the user took over. Esc and the
 *  backdrop close it. */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, getRunLog, getTaskRuns, type RunLogEntry, type TaskRunInfo } from "../api";
import { copyText } from "../clipboard";
import type { LogLine } from "../state";

const LEVELS = ["ALL", "INFO", "WARNING", "ERROR"] as const;

const STATUS_LABEL: Record<string, string> = {
  completed: "completed",
  failed: "failed",
  stopped: "stopped",
  aborted: "aborted",
  running: "running",
};

function clock(ts: number): string {
  if (!ts) return "";
  // Event timestamps are unix seconds; fixture values may be milliseconds.
  const ms = ts < 1e12 ? ts * 1000 : ts;
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

/** The line's display time: the recorded clock (file) or the event timestamp. */
function lineClock(line: LogLine): string {
  return line.clock || clock(line.ts);
}

/** A persisted entry, normalized to the filter's uppercase level vocabulary. */
function toLogLines(entries: RunLogEntry[]): LogLine[] {
  return entries.map((entry) => ({
    level: entry.level.toUpperCase(),
    text: entry.text,
    logger: entry.logger,
    ts: 0,
    clock: entry.clock,
  }));
}

export function LogsModal({
  taskId,
  live,
  liveRunId,
  liveLines,
  onClose,
}: {
  taskId: string;
  /** True while a live run is attached to this task (non-terminal). */
  live: boolean;
  /** The attached (or latest) run whose log the modal persists. */
  liveRunId: string;
  /** Live ring from the reducer, used while the watched run is live. */
  liveLines: LogLine[];
  onClose: () => void;
}) {
  const [runs, setRuns] = useState<TaskRunInfo[]>([]);
  const [selectedRun, setSelectedRun] = useState(liveRunId);
  const [fileLines, setFileLines] = useState<LogLine[]>([]);
  const [loading, setLoading] = useState(false);
  const [missing, setMissing] = useState(false);
  const [level, setLevel] = useState<(typeof LEVELS)[number]>("ALL");
  const [pinned, setPinned] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  // The watched run: the live one while it runs, otherwise the picker's choice.
  const liveSelected = live && (!selectedRun || selectedRun === liveRunId);
  const selected = liveSelected ? liveRunId : selectedRun;

  // Run picker: the task's invocation records (oldest first from the server).
  useEffect(() => {
    let current = true;
    getTaskRuns(taskId)
      .then((loaded) => {
        if (!current) return;
        setRuns(loaded);
        setSelectedRun((run) => {
          if (run) return run;
          return liveRunId || (loaded.length ? loaded[loaded.length - 1].run_id : "");
        });
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskId]);

  // While the run is live, keep the watched selection pinned to it.
  useEffect(() => {
    if (live && liveRunId) setSelectedRun(liveRunId);
  }, [live, liveRunId]);

  const loadFile = useCallback(
    async (runId: string) => {
      setLoading(true);
      setMissing(false);
      try {
        const result = await getRunLog(taskId, runId);
        let entries = result.entries;
        if (entries.length === 0) {
          // The worker may not have closed the file yet (the run just ended):
          // one delayed retry, then show what exists.
          await new Promise((resolve) => setTimeout(resolve, 400));
          entries = (await getRunLog(taskId, runId)).entries;
        }
        setFileLines(toLogLines(entries));
      } catch (err) {
        // A run aborted before its first flushed line has no file: keep the
        // live lines on screen instead of going blank.
        if (err instanceof ApiError && err.status === 404) {
          setMissing(true);
        } else if (!liveSelected) {
          setFileLines([]);
          setMissing(true);
        }
      } finally {
        setLoading(false);
      }
    },
    [taskId, liveSelected],
  );

  // Load the persisted file whenever the watched run is not live.
  useEffect(() => {
    if (!liveSelected && selected) void loadFile(selected);
  }, [liveSelected, selected, loadFile]);

  // The live ring just ended: hand over to the complete persisted log once.
  const wasLiveRef = useRef(false);
  useEffect(() => {
    if (liveSelected) {
      wasLiveRef.current = true;
      return;
    }
    if (wasLiveRef.current) {
      wasLiveRef.current = false;
      void getTaskRuns(taskId).then(setRuns).catch(() => undefined);
    }
  }, [liveSelected, taskId]);

  // Live lines while watching the live run; otherwise the persisted file.
  const lines: LogLine[] = liveSelected
    ? liveLines.map((line) => ({ ...line, level: line.level.toUpperCase() }))
    : fileLines;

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
      .map((line) => `${lineClock(line)} ${line.level} ${line.logger} ${line.text}`)
      .join("\n");
    void copyText(text);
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
            {liveSelected && (
              <span className="logs-live-dot" data-testid="logs-live-dot" aria-label="live" />
            )}
          </h3>
          {runs.length > 1 && (
            <select
              className="input logs-run-select"
              aria-label="run"
              data-testid="logs-run-select"
              value={selectedRun}
              onChange={(event) => setSelectedRun(event.target.value)}
            >
              {runs.map((run) => (
                <option key={run.run_id} value={run.run_id}>
                  {run.run_id} · {STATUS_LABEL[run.status] ?? run.status}
                  {run.has_log ? "" : " (no log)"}
                </option>
              ))}
            </select>
          )}
          <span className="muted logs-run" data-testid="logs-run-id">
            {selected ? selected.slice(0, 12) : ""}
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
          {!liveSelected && (
            <button
              type="button"
              className="link"
              data-testid="logs-refresh"
              disabled={loading}
              onClick={() => void loadFile(selectedRun)}
            >
              {loading ? "refreshing…" : "refresh"}
            </button>
          )}
          <button type="button" data-testid="logs-close" onClick={onClose}>
            close
          </button>
        </header>
        <div className="logs-body" ref={scrollRef} onScroll={onScroll} data-testid="logs-body">
          {loading && (
            <p className="logs-empty" data-testid="logs-loading">
              loading…
            </p>
          )}
          {!loading && shown.length === 0 && (
            <p className="logs-empty" data-testid="logs-empty">
              {missing ? "No log lines captured for this run." : "No log lines yet."}
            </p>
          )}
          {!loading &&
            shown.map((line, index) => (
              <div className={`log-line log-${line.level.toLowerCase()}`} key={index}>
                <span className="log-time">{lineClock(line)}</span>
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

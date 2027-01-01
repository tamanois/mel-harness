/** The scheduled jobs page (`#/jobs`): job list, create/edit form, execution
 *  history, and each run's expected result + execution report + log. Jobs never
 *  appear in the chat/task list; live state refreshes by polling while open. */

import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteJob,
  getJobRun,
  getJobRunLog,
  listJobRuns,
  listJobs,
  patchJob,
  runJobNow,
  stopJob,
  type JobInfo,
  type JobRunDetail,
  type JobRunSummary,
  type JobsSurface,
  type RunLogEntry,
} from "../api";
import { JobEditor } from "./JobEditor";
import { Markdown } from "./Markdown";

const POLL_MS = 4000;

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function formatWhen(iso: string): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

function formatDuration(ms: number | null): string {
  if (ms == null) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}m${String(Math.round(seconds % 60)).padStart(2, "0")}s`;
}

function statusLabel(job: JobInfo): string {
  if (job.running) return "running";
  if (!job.enabled && job.status === "active") return "paused";
  return job.status;
}

function statusKey(job: JobInfo): string {
  return statusLabel(job).toLowerCase();
}

function originTitle(job: JobInfo): string {
  const parts: string[] = ["Created by the agent"];
  if (job.origin.task_id) parts.push(`in task ${job.origin.task_id}`);
  if (job.origin.run_id) parts.push(`(run ${job.origin.run_id})`);
  if (job.origin.created_at) parts.push(`on ${formatWhen(String(job.origin.created_at))}`);
  return parts.join(" ");
}

function originSummary(origin: JobInfo["origin"]): string {
  const parts: string[] = [];
  if (origin.task_id) parts.push(`task ${origin.task_id}`);
  if (origin.run_id) parts.push(`run ${origin.run_id}`);
  return parts.join(" · ") || "unknown";
}

function formatUsage(usage: Record<string, unknown> | undefined): string {
  if (!usage) return "—";
  const total = usage.total_tokens;
  const prompt = usage.prompt_tokens;
  const completion = usage.completion_tokens;
  if (total == null && prompt == null && completion == null) return "—";
  return `prompt ${prompt ?? "?"} · completion ${completion ?? "?"} · total ${total ?? "?"}`;
}

export function JobsPage({
  onBack,
  onOpenTask,
}: {
  onBack: () => void;
  /** Jump to the task that created an agent-created job. */
  onOpenTask: (taskId: string) => void;
}) {
  const [surface, setSurface] = useState<JobsSurface | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [runs, setRuns] = useState<JobRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [runDetail, setRunDetail] = useState<JobRunDetail | null>(null);
  const [logEntries, setLogEntries] = useState<RunLogEntry[] | null>(null);
  const [confirmDelete, setConfirmDelete] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [runsVersion, setRunsVersion] = useState(0);
  const aliveRef = useRef(true);

  const loadJobs = useCallback(async () => {
    try {
      const loaded = await listJobs();
      if (aliveRef.current) setSurface(loaded);
    } catch (err) {
      if (aliveRef.current) setError(message(err));
    }
  }, []);

  useEffect(() => {
    aliveRef.current = true;
    void loadJobs();
    const timer = setInterval(() => {
      void loadJobs();
    }, POLL_MS);
    return () => {
      aliveRef.current = false;
      clearInterval(timer);
    };
  }, [loadJobs]);

  const selectedJob = surface?.jobs.find((job) => job.id === selectedId) ?? null;
  const editingJob =
    editing !== null && editing !== "new"
      ? (surface?.jobs.find((job) => job.id === editing) ?? null)
      : null;

  // Default selection: the first job in the list.
  useEffect(() => {
    if (!surface) return;
    if (selectedId && surface.jobs.some((job) => job.id === selectedId)) return;
    setSelectedId(surface.jobs.length ? surface.jobs[0].id : "");
  }, [surface, selectedId]);

  // Switching jobs drops the previous job's runs/detail immediately, so a stale
  // run id is never requested against the newly selected job.
  useEffect(() => {
    setRuns([]);
    setSelectedRunId("");
    setRunDetail(null);
    setLogEntries(null);
  }, [selectedId]);

  // Reload the selected job's runs when the job changes or its latest run changes.
  const selectedLastRun = selectedJob?.last_run_id ?? "";
  const selectedRunning = selectedJob?.running ?? false;
  useEffect(() => {
    if (!selectedId) {
      setRuns([]);
      return;
    }
    let live = true;
    listJobRuns(selectedId)
      .then((loaded) => {
        if (live) setRuns(loaded);
      })
      .catch(() => {
        if (live) setRuns([]);
      });
    return () => {
      live = false;
    };
  }, [selectedId, selectedLastRun, selectedRunning, runsVersion]);

  // Keep the selected run pointing at an existing run of this job.
  useEffect(() => {
    if (!runs.length) {
      setSelectedRunId("");
      return;
    }
    if (!selectedRunId || !runs.some((run) => run.run_id === selectedRunId)) {
      setSelectedRunId(runs[0].run_id);
    }
  }, [runs, selectedRunId]);

  const selectedRunStatus =
    runs.find((run) => run.run_id === selectedRunId)?.status ?? "";

  const loadRun = useCallback(async () => {
    if (!selectedId || !selectedRunId) {
      setRunDetail(null);
      setLogEntries(null);
      return;
    }
    try {
      const detail = await getJobRun(selectedId, selectedRunId);
      setRunDetail(detail);
      if (detail.has_log) {
        const log = await getJobRunLog(selectedId, selectedRunId);
        setLogEntries(log.entries);
      } else {
        setLogEntries(null);
      }
    } catch {
      setRunDetail(null);
      setLogEntries(null);
    }
  }, [selectedId, selectedRunId]);

  useEffect(() => {
    void loadRun();
  }, [loadRun, selectedRunStatus, runsVersion]);

  async function refresh() {
    await loadJobs();
    setRunsVersion((value) => value + 1);
  }

  async function act(run: () => Promise<unknown>, success: string) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await run();
      setNotice(success);
      await refresh();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleRunNow(job: JobInfo) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await runJobNow(job.id);
      setNotice(`Started ${job.name}.`);
      setSelectedId(job.id);
      setSelectedRunId(result.run_id);
      await refresh();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(job: JobInfo) {
    setConfirmDelete("");
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await deleteJob(job.id);
      setNotice(`Deleted ${job.name}.`);
      if (selectedId === job.id) {
        setRuns([]);
        setSelectedRunId("");
        setSelectedId("");
        await loadJobs();
      } else {
        await refresh();
      }
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  function selectJob(jobId: string) {
    setSelectedId(jobId);
    setSelectedRunId("");
    setRunDetail(null);
    setLogEntries(null);
  }

  async function onSaved(job: JobInfo) {
    setEditing(null);
    setSelectedRunId("");
    setNotice(`Saved ${job.name}.`);
    // Refresh before selecting so the new job is already in the list (otherwise
    // the default-selection effect would snap back to the previous first job).
    await loadJobs();
    setSelectedId(job.id);
    setRunsVersion((value) => value + 1);
  }

  const detailJob = selectedJob;

  return (
    <div className="jobs-page" data-testid="jobs-page">
      <header className="jobs-head">
        <button type="button" className="link" data-testid="jobs-back" onClick={onBack}>
          ← back
        </button>
        <h2>Scheduled jobs</h2>
        {surface && (
          <span className="muted" data-testid="jobs-count">
            {surface.jobs.length} job{surface.jobs.length === 1 ? "" : "s"}
          </span>
        )}
        <button
          type="button"
          className="primary jobs-new"
          data-testid="jobs-new"
          onClick={() => setEditing("new")}
        >
          New job
        </button>
      </header>
      {error && (
        <p className="error-banner" data-testid="jobs-error">
          {error}{" "}
          <button type="button" className="link" onClick={() => setError("")}>
            ✕
          </button>
        </p>
      )}
      {notice && (
        <p className="jobs-notice" data-testid="jobs-notice" role="status">
          {notice}
        </p>
      )}

      {editing !== null ? (
        <JobEditor
          key={editing}
          job={editing === "new" ? null : editingJob}
          execModes={surface?.exec_modes ?? ["disabled", "job", "dangerous"]}
          defaults={{
            retention_runs: surface?.defaults.retention_runs ?? 20,
            retention_days: surface?.defaults.retention_days ?? 30,
          }}
          onSaved={onSaved}
          onCancel={() => setEditing(null)}
        />
      ) : !surface ? (
        <p>loading…</p>
      ) : (
        <div className="jobs-layout">
          <ul className="jobs-list" data-testid="jobs-list">
            {surface.jobs.length === 0 && (
              <li className="jobs-empty muted" data-testid="jobs-empty">
                No scheduled jobs yet. Create one here, or ask the agent to schedule a job.
              </li>
            )}
            {surface.jobs.map((job) => (
              <li
                key={job.id}
                className={`job-row${job.id === selectedId ? " job-row-active" : ""}`}
                data-testid={`job-row-${job.id}`}
              >
                <div className="job-row-top">
                  <button
                    type="button"
                    className="job-row-title"
                    data-testid={`job-select-${job.id}`}
                    onClick={() => selectJob(job.id)}
                  >
                    {job.name}
                  </button>
                  {job.source === "agent" && (
                    <span
                      className="agent-badge"
                      data-testid={`job-agent-badge-${job.id}`}
                      title={originTitle(job)}
                    >
                      agent
                    </span>
                  )}
                  <span
                    className={`job-status job-status-${statusKey(job)}`}
                    data-testid={`job-status-${job.id}`}
                  >
                    {statusLabel(job)}
                  </span>
                </div>
                <div className="job-row-meta muted">
                  <span data-testid={`job-schedule-${job.id}`}>{job.human}</span>
                  <span data-testid={`job-next-${job.id}`}>
                    next:{" "}
                    {job.enabled && job.status === "active" && job.next_run_at
                      ? formatWhen(job.next_run_at)
                      : "—"}
                  </span>
                  <span>
                    last:{" "}
                    {job.last_status
                      ? `${job.last_status} · ${formatWhen(job.last_run_at)}`
                      : "never"}
                  </span>
                </div>
                <div className="job-row-actions">
                  <label className="job-check">
                    <input
                      type="checkbox"
                      data-testid={`job-enable-${job.id}`}
                      checked={job.enabled}
                      onChange={() =>
                        void act(
                          () =>
                            patchJob(job.id, { enabled: !job.enabled }),
                          job.enabled ? `Paused ${job.name}.` : `Enabled ${job.name}.`,
                        )
                      }
                    />
                    <span>enabled</span>
                  </label>
                  {job.running ? (
                    <button
                      type="button"
                      data-testid={`job-stop-${job.id}`}
                      disabled={busy}
                      onClick={() => void act(() => stopJob(job.id), `Stopping ${job.name}.`)}
                    >
                      Stop
                    </button>
                  ) : (
                    <button
                      type="button"
                      data-testid={`job-run-${job.id}`}
                      disabled={busy}
                      onClick={() => void handleRunNow(job)}
                    >
                      Run now
                    </button>
                  )}
                  <button
                    type="button"
                    data-testid={`job-edit-${job.id}`}
                    onClick={() => setEditing(job.id)}
                  >
                    Edit
                  </button>
                  {confirmDelete === job.id ? (
                    <>
                      <button
                        type="button"
                        className="danger"
                        data-testid={`job-delete-confirm-${job.id}`}
                        disabled={busy}
                        onClick={() => void handleDelete(job)}
                      >
                        Confirm delete
                      </button>
                      <button type="button" onClick={() => setConfirmDelete("")}>
                        Cancel
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      data-testid={`job-delete-${job.id}`}
                      onClick={() => setConfirmDelete(job.id)}
                    >
                      Delete
                    </button>
                  )}
                </div>
              </li>
            ))}
          </ul>

          <section className="jobs-detail" data-testid="jobs-detail">
            {!detailJob ? (
              <p className="muted">Select a job to inspect its configuration and runs.</p>
            ) : (
              <>
                <header className="jobs-detail-head">
                  <h3>{detailJob.name}</h3>
                  {detailJob.source === "agent" && (
                    <span
                      className="agent-badge"
                      data-testid="job-detail-agent-badge"
                      title={originTitle(detailJob)}
                    >
                      agent
                    </span>
                  )}
                  <span className={`job-status job-status-${statusKey(detailJob)}`}>
                    {statusLabel(detailJob)}
                  </span>
                  <button
                    type="button"
                    className="link"
                    data-testid="job-detail-edit"
                    onClick={() => setEditing(detailJob.id)}
                  >
                    edit
                  </button>
                </header>
                {detailJob.source === "agent" && (
                  <p className="job-origin muted" data-testid="job-origin">
                    Created by the agent · {originSummary(detailJob.origin)}
                    {detailJob.origin.task_id ? (
                      <>
                        {" "}
                        <button
                          type="button"
                          className="link"
                          data-testid="job-origin-task-link"
                          onClick={() => onOpenTask(String(detailJob.origin.task_id))}
                        >
                          open task →
                        </button>
                      </>
                    ) : null}
                  </p>
                )}
                <p className="job-goal-label">Goal</p>
                <pre className="job-goal-text" data-testid="job-detail-goal">
                  {detailJob.goal}
                </pre>
                <dl className="job-facts" data-testid="job-facts">
                  <div>
                    <dt>Schedule</dt>
                    <dd>{detailJob.human}</dd>
                  </div>
                  <div>
                    <dt>Next run</dt>
                    <dd>
                      {detailJob.enabled && detailJob.status === "active"
                        ? formatWhen(detailJob.next_run_at)
                        : "—"}
                    </dd>
                  </div>
                  <div>
                    <dt>Exec mode</dt>
                    <dd>{detailJob.options.exec_mode}</dd>
                  </div>
                  <div>
                    <dt>Notify</dt>
                    <dd>{detailJob.options.notify ? "on" : "off"}</dd>
                  </div>
                  <div>
                    <dt>Overlap / catch-up</dt>
                    <dd>
                      {detailJob.options.overlap} / {detailJob.options.catch_up}
                    </dd>
                  </div>
                  <div>
                    <dt>Retention</dt>
                    <dd>
                      last {detailJob.options.retention_runs} runs,{" "}
                      {detailJob.options.retention_days > 0
                        ? `${detailJob.options.retention_days} days`
                        : "no age limit"}
                    </dd>
                  </div>
                  <div>
                    <dt>Limits</dt>
                    <dd>
                      {detailJob.max_runs > 0 ? `max ${detailJob.max_runs} runs` : "no run cap"}
                      {detailJob.expires_at ? ` · expires ${formatWhen(detailJob.expires_at)}` : ""}
                    </dd>
                  </div>
                  <div>
                    <dt>Created</dt>
                    <dd>{formatWhen(detailJob.created_at)}</dd>
                  </div>
                </dl>

                <h4 className="jobs-section-title">Runs</h4>
                {runs.length === 0 ? (
                  <p className="muted" data-testid="jobs-no-runs">
                    This job has not run yet.
                  </p>
                ) : (
                  <table className="jobs-runs-table" data-testid="jobs-runs-table">
                    <thead>
                      <tr>
                        <th>Started</th>
                        <th>Status</th>
                        <th>Duration</th>
                        <th>Tools</th>
                        <th>Summary</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((run) => (
                        <tr
                          key={run.run_id}
                          className={run.run_id === selectedRunId ? "job-run-active" : undefined}
                          data-testid={`job-run-row-${run.run_id}`}
                        >
                          <td>
                            <button
                              type="button"
                              className="link"
                              data-testid={`job-run-select-${run.run_id}`}
                              onClick={() => setSelectedRunId(run.run_id)}
                            >
                              {formatWhen(run.started_at)}
                            </button>
                            <div className="muted job-run-trigger">{run.trigger}</div>
                          </td>
                          <td data-testid={`job-run-status-${run.run_id}`}>{run.status}</td>
                          <td>{formatDuration(run.elapsed_ms)}</td>
                          <td>{run.tool_calls}</td>
                          <td className="job-run-summary">
                            {run.summary || run.error || "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}

                {selectedRunId && (
                  <div className="job-run-detail" data-testid="job-run-detail">
                    <header className="jobs-detail-head">
                      <h4>Run {selectedRunId}</h4>
                      {runDetail && (
                        <span className={`job-status job-status-${runDetail.status}`}>
                          {runDetail.status}
                        </span>
                      )}
                      <button
                        type="button"
                        className="link"
                        data-testid="job-run-refresh"
                        onClick={() => void loadRun()}
                      >
                        refresh
                      </button>
                    </header>
                    {!runDetail ? (
                      <p className="muted" data-testid="job-run-loading">
                        loading run…
                      </p>
                    ) : (
                      <>
                        <h5 className="jobs-section-title">Result</h5>
                        {runDetail.result?.text ? (
                          <div data-testid="job-run-result">
                            <Markdown text={runDetail.result.text} />
                          </div>
                        ) : (
                          <p className="muted" data-testid="job-run-no-result">
                            No result text was produced.
                          </p>
                        )}

                        <h5 className="jobs-section-title">Execution report</h5>
                        <p className="job-report-summary" data-testid="job-report-summary">
                          {runDetail.report?.summary || "No report summary."}
                        </p>
                        <dl className="job-facts">
                          <div>
                            <dt>Duration</dt>
                            <dd>{formatDuration(runDetail.report?.elapsed_ms ?? runDetail.elapsed_ms)}</dd>
                          </div>
                          <div>
                            <dt>Iterations</dt>
                            <dd>{runDetail.report?.iterations ?? runDetail.iterations}</dd>
                          </div>
                          <div>
                            <dt>Tool calls</dt>
                            <dd>{runDetail.report?.tool_calls ?? runDetail.tool_calls}</dd>
                          </div>
                          <div>
                            <dt>Tools used</dt>
                            <dd data-testid="job-run-tools-used">
                              {Object.entries(runDetail.tools_used ?? {})
                                .map(([name, count]) => `${name} x${count}`)
                                .join(", ") || "—"}
                            </dd>
                          </div>
                          <div>
                            <dt>Usage</dt>
                            <dd>{formatUsage(runDetail.report?.usage ?? runDetail.usage)}</dd>
                          </div>
                          <div>
                            <dt>Model</dt>
                            <dd>{runDetail.model || "—"}</dd>
                          </div>
                        </dl>
                        {runDetail.error && (
                          <p className="error-banner" data-testid="job-run-error">
                            {runDetail.error}
                          </p>
                        )}

                        <h5 className="jobs-section-title">Log</h5>
                        {logEntries === null ? (
                          <p className="muted" data-testid="jobs-log-empty">
                            No log captured for this run.
                          </p>
                        ) : logEntries.length === 0 ? (
                          <p className="muted" data-testid="jobs-log-empty">
                            The log is empty.
                          </p>
                        ) : (
                          <div className="jobs-log" data-testid="jobs-log">
                            {logEntries.map((entry, index) => (
                              <div
                                className={`log-line log-${entry.level}`}
                                key={index}
                              >
                                <span className="log-time">{entry.clock}</span>
                                <span className={`log-level log-level-${entry.level}`}>
                                  {entry.level.toUpperCase()}
                                </span>
                                <span className="log-logger">{entry.logger}</span>
                                <span className="log-text">{entry.text}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

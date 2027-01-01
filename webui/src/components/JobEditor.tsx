/** The scheduled-job editor: name, goal, schedule (cron or one-shot) with a live
 *  next-run preview, and the non-interactive execution/retention options. */

import { useEffect, useState } from "react";
import {
  createJob,
  patchJob,
  previewJobSchedule,
  type JobInfo,
  type JobPayload,
  type JobSchedulePreview,
} from "../api";

/** One-line help for the unattended exec modes a job may use. */
export const EXEC_MODE_HELP: Record<string, string> = {
  disabled: "No shell commands are offered to the job.",
  job: "Unattended (default): the command reviewer auto-approves safe and medium-risk commands and rejects risky ones. It never asks.",
  dangerous: "Every command runs without review. Only for a sandboxed machine.",
};

const CRON_PRESETS: Array<{ label: string; cron: string }> = [
  { label: "Hourly", cron: "0 * * * *" },
  { label: "Daily 08:00", cron: "0 8 * * *" },
  { label: "Weekdays 08:00", cron: "0 8 * * 1-5" },
  { label: "Weekly Mon 08:00", cron: "0 8 * * 1" },
];

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

/** ISO timestamp -> `datetime-local` value in the browser's timezone. */
export function toLocalInput(iso: string): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}`
  );
}

/** `datetime-local` value -> ISO timestamp (UTC). */
export function fromLocalInput(value: string): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toISOString();
}

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function JobEditor({
  job,
  execModes,
  defaults,
  onSaved,
  onCancel,
}: {
  /** The job being edited, or `null` for a new job. */
  job: JobInfo | null;
  execModes: string[];
  defaults: { retention_runs: number; retention_days: number };
  onSaved: (job: JobInfo) => void;
  onCancel: () => void;
}) {
  const [name, setName] = useState(job?.name ?? "");
  const [goal, setGoal] = useState(job?.goal ?? "");
  const [kind, setKind] = useState<"cron" | "once">(
    job?.schedule.kind === "once" ? "once" : "cron",
  );
  const [cron, setCron] = useState(job?.schedule.cron || "0 8 * * *");
  const [timezone, setTimezone] = useState(job?.schedule.timezone ?? "");
  const [runAt, setRunAt] = useState(job ? toLocalInput(job.schedule.run_at) : "");
  const [execMode, setExecMode] = useState(job?.options.exec_mode || "job");
  const [notify, setNotify] = useState(job?.options.notify ?? true);
  const [overlap, setOverlap] = useState(job?.options.overlap || "skip");
  const [catchUp, setCatchUp] = useState(job?.options.catch_up || "skip");
  const [retentionRuns, setRetentionRuns] = useState(
    String(job?.options.retention_runs ?? defaults.retention_runs),
  );
  const [retentionDays, setRetentionDays] = useState(
    String(job?.options.retention_days ?? defaults.retention_days),
  );
  const [expiresAt, setExpiresAt] = useState(job ? toLocalInput(job.expires_at) : "");
  const [maxRuns, setMaxRuns] = useState(String(job?.max_runs ?? 0));
  const [preview, setPreview] = useState<JobSchedulePreview | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const modes = execModes.includes(execMode) ? execModes : [...execModes, execMode];

  useEffect(() => {
    if (kind === "once" && !runAt) {
      setPreview(null);
      return;
    }
    let live = true;
    previewJobSchedule({
      kind,
      cron: kind === "cron" ? cron : "",
      timezone,
      run_at: kind === "once" ? fromLocalInput(runAt) : "",
    })
      .then((result) => {
        if (live) setPreview(result);
      })
      .catch((err) => {
        if (live) setPreview({ ok: false, error: message(err), human: "", next_runs: [] });
      });
    return () => {
      live = false;
    };
  }, [kind, cron, timezone, runAt]);

  async function save() {
    setError("");
    const trimmedName = name.trim();
    const trimmedGoal = goal.trim();
    if (!trimmedName) {
      setError("Name must not be empty.");
      return;
    }
    if (!trimmedGoal) {
      setError("Goal must not be empty.");
      return;
    }
    const runsNumber = Number(retentionRuns);
    const daysNumber = Number(retentionDays);
    const maxRunsNumber = Number(maxRuns);
    if (!Number.isInteger(runsNumber) || runsNumber < 1) {
      setError("Keep last runs must be a whole number of at least 1.");
      return;
    }
    if (!Number.isInteger(daysNumber) || daysNumber < 0) {
      setError("Retention days must be 0 or more.");
      return;
    }
    if (!Number.isInteger(maxRunsNumber) || maxRunsNumber < 0) {
      setError("Max runs must be 0 or more.");
      return;
    }
    if (kind === "once" && !runAt) {
      setError("Pick a date and time for a one-shot job.");
      return;
    }
    const payload: JobPayload = {
      name: trimmedName,
      goal: trimmedGoal,
      schedule: {
        kind,
        cron: kind === "cron" ? cron.trim() : "",
        timezone: timezone.trim(),
        run_at: kind === "once" ? fromLocalInput(runAt) : "",
      },
      options: {
        exec_mode: execMode,
        notify,
        overlap,
        catch_up: catchUp,
        retention_runs: runsNumber,
        retention_days: daysNumber,
      },
      expires_at: expiresAt ? fromLocalInput(expiresAt) : "",
      max_runs: maxRunsNumber,
    };
    setBusy(true);
    try {
      const saved = job ? await patchJob(job.id, payload) : await createJob(payload);
      onSaved(saved);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form
      className="job-editor"
      data-testid="job-form"
      onSubmit={(event) => {
        event.preventDefault();
        void save();
      }}
    >
      <header className="jobs-detail-head">
        <h3>{job ? `Edit job: ${job.name}` : "New job"}</h3>
      </header>
      {error && (
        <p className="error-banner" data-testid="job-form-error">
          {error}
        </p>
      )}
      <label className="job-field">
        <span>Name</span>
        <input
          type="text"
          data-testid="job-name"
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder="Morning CI digest"
        />
      </label>
      <label className="job-field">
        <span>Goal (the full prompt for each run)</span>
        <textarea
          data-testid="job-goal"
          rows={5}
          value={goal}
          onChange={(event) => setGoal(event.target.value)}
          placeholder="Summarize overnight CI failures into reports/ci.md"
        />
      </label>

      <fieldset className="job-fieldset">
        <legend>Schedule</legend>
        <div className="jobs-kind-toggle" role="group" aria-label="schedule kind">
          <button
            type="button"
            className={kind === "cron" ? "mode-chip mode-chip-active" : "mode-chip"}
            data-testid="job-schedule-kind-cron"
            onClick={() => setKind("cron")}
          >
            Recurring
          </button>
          <button
            type="button"
            className={kind === "once" ? "mode-chip mode-chip-active" : "mode-chip"}
            data-testid="job-schedule-kind-once"
            onClick={() => setKind("once")}
          >
            Once
          </button>
        </div>
        {kind === "cron" ? (
          <>
            <label className="job-field">
              <span>Cron expression (minute hour day month weekday)</span>
              <input
                type="text"
                data-testid="job-cron"
                value={cron}
                onChange={(event) => setCron(event.target.value)}
                placeholder="0 8 * * 1-5"
              />
            </label>
            <div className="jobs-presets">
              {CRON_PRESETS.map((preset) => (
                <button
                  key={preset.cron}
                  type="button"
                  data-testid={`job-preset-${preset.label}`}
                  onClick={() => {
                    setKind("cron");
                    setCron(preset.cron);
                  }}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </>
        ) : (
          <label className="job-field">
            <span>Run once at (your local time)</span>
            <input
              type="datetime-local"
              data-testid="job-run-at"
              value={runAt}
              onChange={(event) => setRunAt(event.target.value)}
            />
          </label>
        )}
        <label className="job-field">
          <span>Timezone (IANA name; empty = server local)</span>
          <input
            type="text"
            data-testid="job-timezone"
            value={timezone}
            onChange={(event) => setTimezone(event.target.value)}
            placeholder="UTC or Europe/Berlin"
          />
        </label>
        <p className="job-preview" data-testid="job-preview">
          {preview === null
            ? "Enter a schedule to preview the next runs."
            : preview.ok
              ? `${preview.human} — next: ${preview.next_runs.join(", ") || "—"}`
              : `Invalid schedule: ${preview.error}`}
        </p>
      </fieldset>

      <fieldset className="job-fieldset">
        <legend>Options</legend>
        <label className="job-field">
          <span>Execution mode (unattended)</span>
          <select
            data-testid="job-exec-mode"
            value={execMode}
            onChange={(event) => setExecMode(event.target.value)}
          >
            {modes.map((mode) => (
              <option key={mode} value={mode}>
                {mode}
              </option>
            ))}
          </select>
          <small className="muted">{EXEC_MODE_HELP[execMode] ?? ""}</small>
        </label>
        <div className="jobs-option-row">
          <label className="job-check">
            <input
              type="checkbox"
              data-testid="job-notify"
              checked={notify}
              onChange={(event) => setNotify(event.target.checked)}
            />
            <span>Notify on completion/failure</span>
          </label>
        </div>
        <div className="jobs-option-grid">
          <label className="job-field">
            <span>If a previous run is still active</span>
            <select
              data-testid="job-overlap"
              value={overlap}
              onChange={(event) => setOverlap(event.target.value)}
            >
              <option value="skip">skip</option>
              <option value="queue">queue</option>
              <option value="allow">allow</option>
            </select>
          </label>
          <label className="job-field">
            <span>Missed runs while server was down</span>
            <select
              data-testid="job-catch-up"
              value={catchUp}
              onChange={(event) => setCatchUp(event.target.value)}
            >
              <option value="skip">skip</option>
              <option value="once">run once</option>
            </select>
          </label>
          <label className="job-field">
            <span>Keep last runs</span>
            <input
              type="number"
              min={1}
              data-testid="job-retention-runs"
              value={retentionRuns}
              onChange={(event) => setRetentionRuns(event.target.value)}
            />
          </label>
          <label className="job-field">
            <span>Retention days (0 = no age limit)</span>
            <input
              type="number"
              min={0}
              data-testid="job-retention-days"
              value={retentionDays}
              onChange={(event) => setRetentionDays(event.target.value)}
            />
          </label>
          <label className="job-field">
            <span>Expires at (optional)</span>
            <input
              type="datetime-local"
              data-testid="job-expires-at"
              value={expiresAt}
              onChange={(event) => setExpiresAt(event.target.value)}
            />
          </label>
          <label className="job-field">
            <span>Max runs (0 = unlimited)</span>
            <input
              type="number"
              min={0}
              data-testid="job-max-runs"
              value={maxRuns}
              onChange={(event) => setMaxRuns(event.target.value)}
            />
          </label>
        </div>
      </fieldset>

      <div className="job-form-actions">
        <button type="button" data-testid="job-cancel" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
        <button
          type="submit"
          className="primary"
          data-testid="job-save"
          disabled={busy || (preview !== null && !preview.ok)}
        >
          {busy ? "Saving…" : job ? "Save changes" : "Create job"}
        </button>
      </div>
    </form>
  );
}

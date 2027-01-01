import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createJob,
  deleteJob,
  getJobRun,
  getJobRunLog,
  listJobRuns,
  listJobs,
  patchJob,
  previewJobSchedule,
  runJobNow,
  stopJob,
  type JobInfo,
  type JobRunDetail,
  type JobRunSummary,
  type JobsSurface,
} from "./api";
import { JobEditor } from "./components/JobEditor";
import { JobsPage } from "./components/JobsPage";
import { parseHash, routeToHash } from "./routes";

vi.mock("./api", () => ({
  createJob: vi.fn(),
  deleteJob: vi.fn(),
  getJobRun: vi.fn(),
  getJobRunLog: vi.fn(),
  listJobRuns: vi.fn(),
  listJobs: vi.fn(),
  patchJob: vi.fn(),
  previewJobSchedule: vi.fn(),
  runJobNow: vi.fn(),
  stopJob: vi.fn(),
}));

function jobFixture(over: Partial<JobInfo> = {}): JobInfo {
  return {
    id: "job_1",
    name: "Morning digest",
    goal: "Summarize overnight failures",
    schedule: { kind: "cron", cron: "0 8 * * *", timezone: "UTC", run_at: "" },
    options: {
      exec_mode: "job",
      notify: true,
      overlap: "skip",
      catch_up: "skip",
      retention_runs: 20,
      retention_days: 30,
    },
    enabled: true,
    status: "active",
    source: "user",
    origin: {},
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    next_run_at: "2026-01-02T08:00:00+00:00",
    last_run_at: "",
    last_status: "",
    last_run_id: "",
    expires_at: "",
    max_runs: 0,
    runs_count: 0,
    human: "Daily at 08:00 (UTC)",
    upcoming: [],
    running: false,
    live_run_id: "",
    live_trigger: "",
    ...over,
  };
}

function surfaceFixture(jobs: JobInfo[]): JobsSurface {
  return {
    jobs,
    exec_modes: ["disabled", "job", "dangerous"],
    defaults: { exec_mode: "job", retention_runs: 20, retention_days: 30 },
  };
}

const runSummary: JobRunSummary = {
  run_id: "run_1",
  job_id: "job_1",
  trigger: "schedule",
  status: "completed",
  started_at: "2026-01-02T08:00:00+00:00",
  finished_at: "2026-01-02T08:00:05+00:00",
  elapsed_ms: 5000,
  iterations: 2,
  tool_calls: 1,
  summary: "Did the thing.",
  error: "",
  has_log: true,
};

const runDetail: JobRunDetail = {
  ...runSummary,
  tools_used: { read_file: 1 },
  usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
  model: "test-model",
  result: { text: "The expected result" },
  report: {
    summary: "Did the thing.",
    elapsed_ms: 5000,
    iterations: 2,
    tool_calls: 1,
    tools_used: { read_file: 1 },
    usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
    model: "test-model",
    error: "",
  },
};

beforeEach(() => {
  vi.mocked(listJobs).mockReset();
  vi.mocked(listJobRuns).mockReset();
  vi.mocked(getJobRun).mockReset();
  vi.mocked(getJobRunLog).mockReset();
  vi.mocked(patchJob).mockReset();
  vi.mocked(runJobNow).mockReset();
  vi.mocked(stopJob).mockReset();
  vi.mocked(deleteJob).mockReset();
  vi.mocked(createJob).mockReset();
  vi.mocked(previewJobSchedule).mockReset();
  vi.mocked(listJobs).mockResolvedValue(surfaceFixture([jobFixture()]));
  vi.mocked(listJobRuns).mockResolvedValue([]);
  vi.mocked(previewJobSchedule).mockResolvedValue({
    ok: true,
    error: "",
    human: "Daily at 08:00 (UTC)",
    next_runs: ["2026-01-02T08:00:00+00:00"],
  });
});

afterEach(() => {
  cleanup();
});

describe("jobs route", () => {
  it("parses and formats the jobs hash route", () => {
    expect(parseHash("#/jobs")).toEqual({ name: "jobs" });
    expect(routeToHash({ name: "jobs" })).toBe("#/jobs");
  });
});

describe("JobsPage", () => {
  it("lists jobs and shows the empty state", async () => {
    vi.mocked(listJobs).mockResolvedValue(surfaceFixture([]));
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);
    expect(await screen.findByTestId("jobs-empty")).toBeInTheDocument();
    expect(screen.getByTestId("jobs-count")).toHaveTextContent("0 jobs");
  });

  it("shows job details, runs, result, report and log", async () => {
    vi.mocked(listJobs).mockResolvedValue(
      surfaceFixture([jobFixture({ last_status: "completed", last_run_id: "run_1" })]),
    );
    vi.mocked(listJobRuns).mockResolvedValue([runSummary]);
    vi.mocked(getJobRun).mockResolvedValue(runDetail);
    vi.mocked(getJobRunLog).mockResolvedValue({
      job_id: "job_1",
      run_id: "run_1",
      entries: [
        { clock: "08:00:00", level: "info", logger: "web.job_runner", text: "job run started" },
      ],
      truncated: false,
    });
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);

    expect(await screen.findByTestId("job-row-job_1")).toBeInTheDocument();
    expect(screen.getByTestId("job-schedule-job_1")).toHaveTextContent("Daily at 08:00");
    expect(await screen.findByTestId("job-detail-goal")).toHaveTextContent(
      "Summarize overnight failures",
    );
    expect(await screen.findByTestId("jobs-runs-table")).toBeInTheDocument();
    expect(await screen.findByTestId("job-report-summary")).toHaveTextContent("Did the thing.");
    expect(screen.getByTestId("job-run-result")).toHaveTextContent("The expected result");
    expect(await screen.findByTestId("jobs-log")).toHaveTextContent("job run started");
    expect(screen.getByTestId("job-run-tools-used")).toHaveTextContent("read_file x1");
  });

  it("badges agent-created jobs and links to the origin task", async () => {
    const onOpenTask = vi.fn();
    vi.mocked(listJobs).mockResolvedValue(
      surfaceFixture([
        jobFixture({
          source: "agent",
          origin: { task_id: "task_1", run_id: "run_0", created_at: "2026-01-01T00:00:00+00:00" },
        }),
      ]),
    );
    render(<JobsPage onBack={vi.fn()} onOpenTask={onOpenTask} />);
    expect(await screen.findByTestId("job-agent-badge-job_1")).toHaveTextContent("agent");
    expect(await screen.findByTestId("job-detail-agent-badge")).toBeInTheDocument();
    fireEvent.click(await screen.findByTestId("job-origin-task-link"));
    expect(onOpenTask).toHaveBeenCalledWith("task_1");
  });

  it("runs a job now, stops a running job and toggles enabled", async () => {
    vi.mocked(runJobNow).mockResolvedValue({ ok: true, job_id: "job_1", run_id: "run_2" });
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);
    fireEvent.click(await screen.findByTestId("job-run-job_1"));
    await waitFor(() => expect(runJobNow).toHaveBeenCalledWith("job_1"));

    vi.mocked(listJobs).mockResolvedValue(
      surfaceFixture([jobFixture({ running: true, live_run_id: "run_2" })]),
    );
    cleanup();
    vi.mocked(stopJob).mockResolvedValue({ ok: true, job_id: "job_1" });
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);
    fireEvent.click(await screen.findByTestId("job-stop-job_1"));
    await waitFor(() => expect(stopJob).toHaveBeenCalledWith("job_1"));
    cleanup();

    vi.mocked(listJobs).mockResolvedValue(surfaceFixture([jobFixture()]));
    vi.mocked(patchJob).mockResolvedValue(jobFixture({ enabled: false }));
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);
    const toggle = await screen.findByTestId("job-enable-job_1");
    fireEvent.click(toggle);
    await waitFor(() => expect(patchJob).toHaveBeenCalledWith("job_1", { enabled: false }));
  });

  it("confirms before deleting a job", async () => {
    vi.mocked(deleteJob).mockResolvedValue({ ok: true, job_id: "job_1" });
    render(<JobsPage onBack={vi.fn()} onOpenTask={vi.fn()} />);
    fireEvent.click(await screen.findByTestId("job-delete-job_1"));
    fireEvent.click(screen.getByTestId("job-delete-confirm-job_1"));
    await waitFor(() => expect(deleteJob).toHaveBeenCalledWith("job_1"));
  });
});

describe("JobEditor", () => {
  const defaults = { retention_runs: 20, retention_days: 30 };
  const execModes = ["disabled", "job", "dangerous"];

  it("creates a job with the default unattended exec mode", async () => {
    const onSaved = vi.fn();
    vi.mocked(createJob).mockResolvedValue(jobFixture());
    render(
      <JobEditor
        job={null}
        execModes={execModes}
        defaults={defaults}
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByTestId("job-name"), { target: { value: "Morning digest" } });
    fireEvent.change(screen.getByTestId("job-goal"), { target: { value: "Do the thing" } });
    expect(await screen.findByTestId("job-preview")).toHaveTextContent("Daily at 08:00");
    fireEvent.click(screen.getByTestId("job-save"));
    await waitFor(() => expect(createJob).toHaveBeenCalled());
    const payload = vi.mocked(createJob).mock.calls[0][0];
    expect(payload.name).toBe("Morning digest");
    expect(payload.goal).toBe("Do the thing");
    expect(payload.schedule).toEqual({
      kind: "cron",
      cron: "0 8 * * *",
      timezone: "",
      run_at: "",
    });
    expect(payload.options?.exec_mode).toBe("job");
    expect(payload.options?.retention_runs).toBe(20);
    expect(onSaved).toHaveBeenCalled();
  });

  it("shows an invalid schedule preview and disables save", async () => {
    vi.mocked(previewJobSchedule).mockResolvedValue({
      ok: false,
      error: "cron must have 5 fields",
      human: "",
      next_runs: [],
    });
    render(
      <JobEditor
        job={null}
        execModes={execModes}
        defaults={defaults}
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(await screen.findByTestId("job-preview")).toHaveTextContent(
      "Invalid schedule: cron must have 5 fields",
    );
    expect(screen.getByTestId("job-save")).toBeDisabled();
  });

  it("edits a job and converts it to a one-shot schedule", async () => {
    const onSaved = vi.fn();
    vi.mocked(patchJob).mockResolvedValue(jobFixture());
    render(
      <JobEditor
        job={jobFixture()}
        execModes={execModes}
        defaults={defaults}
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId("job-schedule-kind-once"));
    fireEvent.change(screen.getByTestId("job-run-at"), {
      target: { value: "2026-12-31T09:30" },
    });
    fireEvent.click(screen.getByTestId("job-save"));
    await waitFor(() => expect(patchJob).toHaveBeenCalled());
    const [jobId, payload] = vi.mocked(patchJob).mock.calls[0];
    expect(jobId).toBe("job_1");
    expect(payload.schedule?.kind).toBe("once");
    expect(payload.schedule?.run_at).toMatch(/^2026-12-31T/);
    expect(payload.options?.exec_mode).toBe("job");
    expect(onSaved).toHaveBeenCalled();
  });

  it("rejects an empty name or goal before calling the API", async () => {
    render(
      <JobEditor
        job={null}
        execModes={execModes}
        defaults={defaults}
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId("job-save"));
    expect(await screen.findByTestId("job-form-error")).toHaveTextContent(
      "Name must not be empty",
    );
    expect(createJob).not.toHaveBeenCalled();
  });
});

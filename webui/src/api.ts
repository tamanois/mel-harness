/** REST + SSE client. The bearer token rides every /api call (single user). */

import { parseEvent, type RunEvent } from "./events";
import type { RunOptions as ModeOptions } from "./runOptions";

const TOKEN_KEY = "webui.auth_token";

export interface TaskInfo {
  task_id: string;
  goal: string;
  created_at: string;
  updated_at: string;
  latest_run: string;
  plan_file: string;
  /** The live worker for this task, or "" when nothing is running. */
  active_worker_id: string;
  /** Live run state: "running" | "paused" | "" (nothing executing). */
  status?: string;
  /** The live run's phase label (plan, goal, task-review, reconcile), when reported. */
  activity?: string;
}

/** The paginated task list envelope (`GET /api/tasks`). */
export interface TaskPage {
  tasks: TaskInfo[];
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
}

/** One run summary inside a merged transcript (`runs[]`). */
export interface TranscriptRunMeta {
  run_id: string;
  started_at: string;
  status: string;
  messages: number;
}

export interface TranscriptMessage {
  role: string;
  content?: string | unknown;
  tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
  tool_call_id?: string;
  ts?: string;
  /** Which run of the task produced this message. */
  run_id?: string;
  meta?: { kind?: string; label?: string } & Record<string, unknown>;
  truncated?: boolean;
}

/** The merged task transcript (`GET /api/tasks/{id}/transcript`). */
export interface TaskTranscript {
  task_id: string;
  messages: TranscriptMessage[];
  runs: TranscriptRunMeta[];
  /** A pre-checkpoint task: only its newest run is present. */
  legacy: boolean;
  /** Older messages exist before the oldest message in this page. */
  has_more: boolean;
  /** Cursor for the next older page (`before=`), "" when there is none. */
  next_before: string;
  /** Single-page compatibility name for `has_more`. */
  truncated: boolean;
}

/** One settings field descriptor (`GET /api/settings` → `fields[]`). */
export interface SettingsField {
  name: string;
  label: string;
  kind: "text" | "int" | "float" | "bool" | "choice" | "secret";
  group: string;
  /** Sub-heading inside the group (grouped by purpose). */
  section: string;
  options: string[];
  option_help: Record<string, string>;
  help: string;
  common: boolean;
  restart: boolean;
  nullable: boolean;
  min: number | null;
  max: number | null;
  step: number | null;
  source: "overlay" | "env" | "default";
  value: unknown;
  value_set: boolean;
}

export interface SettingsSurface {
  fields: SettingsField[];
  groups: string[];
  overlay_path: string;
  overlay_active: boolean;
}

/** The `GET /api/health` payload. */
export interface HealthInfo {
  ok: boolean;
  name: string;
  model: string;
  api_base: string;
  api_key_set: boolean;
  /** False when no model endpoint looks configured yet (fresh default setup). */
  model_configured?: boolean;
  spa_built?: boolean;
  auth_required: boolean;
  workspace: string;
  agent_dir: string;
  tasks_dir: string;
  log_path: string;
  overlay_active: boolean;
  schema_version: number;
}

/** One plan step from the task plan endpoint. */
export interface PlanStep {
  index: number;
  checked: boolean;
  text: string;
}

/** The `GET /api/tasks/{id}/plan` payload. */
export interface PlanInfo {
  task_id: string;
  plan_file: string;
  plan_state: string;
  text: FileContent;
  steps: PlanStep[];
  done: number;
  total: number;
}

/** The `read_file` sandbox result, shared by the plan and file endpoints. */
export interface FileContent {
  path: string;
  content: string;
  start_line: number;
  end_line: number;
  total_lines: number;
  truncated: boolean;
  size_bytes: number;
  binary: boolean;
}

/** One entry of `list_files`; the relative location rides the `path` key. */
export interface FileEntry {
  path: string;
  type: string;
  [key: string]: unknown;
}

/** The `GET /api/tasks/{id}/files` payload. */
export interface FileList {
  path: string;
  entries: FileEntry[];
  truncated: boolean;
}

/** Per-run autonomy overrides, validated server-side against fixed tuples. */
export interface RunOptions extends ModeOptions {
  replan?: boolean;
  review_only?: boolean;
}

export class ApiError extends Error {
  status: number;
  /** The parsed error body's `detail` when it is an object (e.g. a 409's worker_id). */
  payload: Record<string, unknown> | null;
  constructor(status: number, message: string, payload: Record<string, unknown> | null = null) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

export function getAuthToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? "";
}

export function setAuthToken(token: string): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function authHeaders(init?: RequestInit): Headers {
  const headers = new Headers(init?.headers);
  if (init?.body) headers.set("Content-Type", "application/json");
  const token = getAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return headers;
}

async function errorFromResponse(response: Response): Promise<ApiError> {
  let message = `request failed (${response.status})`;
  let payload: Record<string, unknown> | null = null;
  try {
    const body = (await response.json()) as { detail?: unknown; error?: string };
    if (typeof body.detail === "string") message = body.detail || message;
    else if (body.detail && typeof body.detail === "object") {
      payload = body.detail as Record<string, unknown>;
      if (typeof payload.message === "string") message = payload.message;
    } else if (body.error) message = body.error;
  } catch {
    /* non-JSON error body */
  }
  return new ApiError(response.status, message, payload);
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...init, headers: authHeaders(init) });
  if (!response.ok) throw await errorFromResponse(response);
  return (await response.json()) as T;
}

export const listTasks = (limit = 8, offset = 0) =>
  apiFetch<TaskPage>(`/api/tasks?limit=${limit}&offset=${offset}`);
export const deleteTask = (taskId: string) =>
  apiFetch<{ ok: boolean; task_id: string; stopped_runs: number }>(
    `/api/tasks/${encodeURIComponent(taskId)}`,
    { method: "DELETE" },
  );
export const getTaskTranscript = (
  taskId: string,
  options: { limit?: number; before?: string } = {},
) => {
  const query = new URLSearchParams();
  if (options.limit !== undefined) query.set("limit", String(options.limit));
  if (options.before) query.set("before", options.before);
  const suffix = query.size ? `?${query}` : "";
  return apiFetch<TaskTranscript>(
    `/api/tasks/${encodeURIComponent(taskId)}/transcript${suffix}`,
  );
};
/** One structured line of a persisted run log (`GET /api/tasks/{id}/runs/{run}/log`). */
export interface RunLogEntry {
  clock: string;
  level: string;
  logger: string;
  text: string;
}

/** A completed run's persisted log; `truncated` says more lines exist in the file. */
export interface RunLog {
  task_id: string;
  run_id: string;
  entries: RunLogEntry[];
  truncated: boolean;
}

export const getRunLog = (taskId: string, runId: string, tail = 2000) =>
  apiFetch<RunLog>(
    `/api/tasks/${encodeURIComponent(taskId)}/runs/${encodeURIComponent(runId)}/log?tail=${tail}`,
  );

/** One invocation record of a task (`GET /api/tasks/{id}/runs`, oldest first). */
export interface TaskRunInfo {
  run_id: string;
  status: string;
  started_at: string;
  elapsed_ms: number | null;
  has_log: boolean;
}

export const getTaskRuns = (taskId: string) =>
  apiFetch<TaskRunInfo[]>(`/api/tasks/${encodeURIComponent(taskId)}/runs`);

/** The latest run's persisted summary (`GET /api/tasks/{id}/status`). */
export interface TaskStatusSummary {
  task_id: string;
  run_id: string;
  status: string;
  elapsed_ms: number | null;
  iteration: number;
  tool_calls_made?: number;
  context_messages?: number;
  cumulative_usage: Record<string, number>;
  steps_done: number;
  steps_total: number;
  plan_file: string;
  phase?: { label: string; status: string; text?: string } | null;
}

export const getTaskStatus = (taskId: string) =>
  apiFetch<TaskStatusSummary>(`/api/tasks/${encodeURIComponent(taskId)}/status`);
export const getPlan = (taskId: string) =>
  apiFetch<PlanInfo>(`/api/tasks/${encodeURIComponent(taskId)}/plan`);

/** What the model would see on a resume: the context pointer and its checkpoint. */
export interface TaskContext {
  task_id: string;
  pointer: {
    run_id: string;
    status: string;
    summary: string;
    updated_at: string;
    schema_version: number;
  } | null;
  snapshot: {
    run_id: string;
    status: string;
    summary: string;
    messages: number;
    iterations: number;
    tool_calls_made: number;
    cumulative_usage: Record<string, number>;
    prompt_usage: Record<string, unknown>;
    plan_file: string;
    plan_state: string;
  } | null;
}

export const getTaskContext = (taskId: string) =>
  apiFetch<TaskContext>(`/api/tasks/${encodeURIComponent(taskId)}/context`);
export const listFiles = (taskId: string, path = ".", recursive = false) =>
  apiFetch<FileList>(
    `/api/tasks/${encodeURIComponent(taskId)}/files?path=${encodeURIComponent(path)}&recursive=${recursive}`,
  );
export const readFile = (taskId: string, path: string, startLine = 1, maxLines = 200) =>
  apiFetch<FileContent>(
    `/api/tasks/${encodeURIComponent(taskId)}/file?path=${encodeURIComponent(path)}&start_line=${startLine}&max_lines=${maxLines}`,
  );

/** A downloaded file: its exact bytes and the filename the server proposed. */
export interface DownloadResult {
  blob: Blob;
  filename: string;
}

/** The filename from a `Content-Disposition` header, with sensible fallbacks. */
export function filenameFromDisposition(header: string | null, fallbackPath: string): string {
  const fallback = fallbackPath.split("/").pop() || "download";
  if (header) {
    const utf8 = /filename\*=UTF-8''([^;]+)/i.exec(header);
    if (utf8?.[1]) {
      try {
        return decodeURIComponent(utf8[1].trim());
      } catch {
        /* malformed escape: fall through to the plain name */
      }
    }
    const quoted = /filename="([^"]*)"/i.exec(header);
    if (quoted?.[1]) return quoted[1];
  }
  return fallback;
}

/** `GET /api/tasks/{id}/download`: raw bytes; the JSON-only apiFetch cannot carry them. */
export async function downloadFile(taskId: string, path: string): Promise<DownloadResult> {
  const url = `/api/tasks/${encodeURIComponent(taskId)}/download?path=${encodeURIComponent(path)}`;
  const response = await fetch(url, { headers: authHeaders() });
  if (!response.ok) throw await errorFromResponse(response);
  return {
    blob: await response.blob(),
    filename: filenameFromDisposition(response.headers.get("Content-Disposition"), path),
  };
}

/** Fetch a file as a blob for inline display (auth-aware, unlike a plain img src). */
export async function fetchInlineFile(taskId: string, path: string): Promise<Blob> {
  const url =
    `/api/tasks/${encodeURIComponent(taskId)}/download` +
    `?path=${encodeURIComponent(path)}&inline=true`;
  const response = await fetch(url, { headers: authHeaders() });
  if (!response.ok) throw await errorFromResponse(response);
  return response.blob();
}
export const getSettingsSurface = () => apiFetch<SettingsSurface>("/api/settings");
export const patchSettings = (values: Record<string, unknown>) =>
  apiFetch<{ ok: boolean; fields: SettingsField[] }>("/api/settings", {
    method: "PATCH",
    body: JSON.stringify({ values }),
  });
export const getHealth = () => apiFetch<HealthInfo>("/api/health");
export const tailLogs = (lines = 100) =>
  apiFetch<{ path: string; lines: string[] }>(`/api/logs/tail?lines=${lines}`);

/** One probed dependency (`GET /api/dependencies` → `probe.items[]`). */
export interface DependencyItem {
  id: string;
  label: string;
  category: string;
  needed_for: string;
  status: string;
  detail: string;
  version: string;
  path: string;
  setting: string;
  actions: string[];
  install_hint: string;
}

/** One whitelisted install action; `available` false means `reason` says why. */
export interface DependencyAction {
  id: string;
  label: string;
  description: string;
  available: boolean;
  reason: string;
}

/** One whitelisted install job; `output` is the bounded tail of its lines. */
export interface DependencyJob {
  job_id: string;
  action_id: string;
  status: string;
  exit_code: number | null;
  started_at: number;
  finished_at: number | null;
  output: string[];
}

export interface DependencyProbe {
  checked_at: number;
  summary: { ok: number; attention: number; optional: number; total: number };
  items: DependencyItem[];
}

export const getDependencies = () =>
  apiFetch<{ probe: DependencyProbe; actions: DependencyAction[]; job: DependencyJob | null }>(
    "/api/dependencies",
  );
export const startDependencyInstall = (actionId: string) =>
  apiFetch<DependencyJob>(`/api/dependencies/actions/${encodeURIComponent(actionId)}`, {
    method: "POST",
  });
export const getDependencyJob = (jobId: string) =>
  apiFetch<DependencyJob>(`/api/dependencies/actions/${encodeURIComponent(jobId)}`);

/** One live worker for a task, or `null` when nothing is running. */
export interface LiveRun {
  worker_id: string;
  task_id: string;
  alive: boolean;
  done: boolean;
  events: number;
}

/** One staged upload from `POST /api/uploads`; the id rides the run/inject body. */
export interface AttachmentInfo {
  upload_id: string;
  name: string;
  size: number;
  kind: string;
}

/** Upload one file's raw bytes to the staging area; returns the id the send carries. */
export async function uploadAttachment(file: File): Promise<AttachmentInfo> {
  const headers = new Headers();
  const token = getAuthToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  headers.set("Content-Type", "application/octet-stream");
  const response = await fetch(`/api/uploads?name=${encodeURIComponent(file.name)}`, {
    method: "POST",
    headers,
    body: file,
  });
  if (!response.ok) throw await errorFromResponse(response);
  return (await response.json()) as AttachmentInfo;
}

export const getTaskRun = (taskId: string) =>
  apiFetch<LiveRun[]>(`/api/runs?task_id=${encodeURIComponent(taskId)}`).then(
    (runs) => runs.find((run) => run.alive && !run.done) ?? null,
  );

export const createRun = (
  goal: string,
  taskId = "",
  resume = false,
  options: RunOptions = {},
  attachments: string[] = [],
  /** Client request id: a server retry with the same key returns the same run. */
  requestId = "",
) =>
  apiFetch<{ worker_id: string }>("/api/runs", {
    method: "POST",
    headers: requestId ? { "Idempotency-Key": requestId } : undefined,
    body: JSON.stringify({ goal, task_id: taskId, resume, ...options, attachments }),
  });
export const resolveApproval = (workerId: string, nonce: string, decision: string) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/approvals`, {
    method: "POST",
    body: JSON.stringify({ nonce, decision }),
  });
/** One answer to a planner clarifying question. */
export interface PlanAnswerPayload {
  question: string;
  answer: string;
  source?: string;
}
export const resolvePlanAnswers = (
  workerId: string,
  nonce: string,
  answers: PlanAnswerPayload[],
) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/plan-answers`, {
    method: "POST",
    body: JSON.stringify({ nonce, answers }),
  });
export const injectMessage = (
  workerId: string,
  text: string,
  attachments: string[] = [],
  /** Client request id: a retried send is not injected twice. */
  requestId = "",
) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/messages`, {
    method: "POST",
    headers: requestId ? { "Idempotency-Key": requestId } : undefined,
    body: JSON.stringify({ text, attachments }),
  });
export const pauseRun = (workerId: string) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/pause`, { method: "POST" });
export const resumeRun = (workerId: string) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/resume`, { method: "POST" });
export const stopRun = (workerId: string) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}/stop`, { method: "POST" });
export const deleteRun = (workerId: string) =>
  apiFetch<{ ok: boolean }>(`/api/runs/${workerId}`, { method: "DELETE" });

// --- Scheduled jobs --------------------------------------------------------

/** One job's schedule: a cron expression or a single future timestamp. */
export interface JobSchedule {
  kind: "cron" | "once" | string;
  cron: string;
  timezone: string;
  run_at: string;
}

/** Per-job execution and retention settings (exec mode is non-interactive only). */
export interface JobOptions {
  exec_mode: string;
  notify: boolean;
  overlap: string;
  catch_up: string;
  retention_runs: number;
  retention_days: number;
}

export interface JobOrigin {
  task_id?: string;
  run_id?: string;
  created_at?: string;
  [key: string]: unknown;
}

/** One scheduled job (`GET /api/jobs` → `jobs[]`). */
export interface JobInfo {
  id: string;
  name: string;
  goal: string;
  schedule: JobSchedule;
  options: JobOptions;
  enabled: boolean;
  status: string;
  source: string;
  origin: JobOrigin;
  created_at: string;
  updated_at: string;
  next_run_at: string;
  last_run_at: string;
  last_status: string;
  last_run_id: string;
  expires_at: string;
  max_runs: number;
  runs_count: number;
  human: string;
  upcoming: string[];
  running: boolean;
  live_run_id: string;
  live_trigger: string;
}

export interface JobsSurface {
  jobs: JobInfo[];
  exec_modes: string[];
  defaults: { exec_mode: string; retention_runs: number; retention_days: number };
}

/** The editable job fields (`POST /api/jobs`, `PATCH /api/jobs/{id}`). */
export interface JobPayload {
  name?: string;
  goal?: string;
  schedule?: Partial<JobSchedule>;
  enabled?: boolean;
  options?: Partial<JobOptions>;
  expires_at?: string;
  max_runs?: number;
}

export interface JobSchedulePreview {
  ok: boolean;
  error: string;
  human: string;
  next_runs: string[];
}

/** One execution in a job's run list (`GET /api/jobs/{id}/runs`). */
export interface JobRunSummary {
  run_id: string;
  job_id: string;
  trigger: string;
  status: string;
  started_at: string;
  finished_at: string;
  elapsed_ms: number | null;
  iterations: number;
  tool_calls: number;
  summary: string;
  error: string;
  has_log: boolean;
}

/** One run with its expected result and execution report. */
export interface JobRunDetail extends JobRunSummary {
  tools_used: Record<string, number>;
  usage: Record<string, unknown>;
  model: string;
  result: { text?: string; files?: string[] };
  report: {
    summary?: string;
    elapsed_ms?: number;
    iterations?: number;
    tool_calls?: number;
    tools_used?: Record<string, number>;
    usage?: Record<string, unknown>;
    model?: string;
    error?: string;
  };
}

/** Parsed lines of a job run's log file. */
export interface JobRunLog {
  job_id: string;
  run_id: string;
  entries: RunLogEntry[];
  truncated: boolean;
}

export const listJobs = () => apiFetch<JobsSurface>("/api/jobs");
export const createJob = (payload: JobPayload) =>
  apiFetch<JobInfo>("/api/jobs", { method: "POST", body: JSON.stringify(payload) });
export const getJob = (jobId: string) =>
  apiFetch<JobInfo>(`/api/jobs/${encodeURIComponent(jobId)}`);
export const patchJob = (jobId: string, payload: JobPayload) =>
  apiFetch<JobInfo>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
export const deleteJob = (jobId: string) =>
  apiFetch<{ ok: boolean; job_id: string }>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
export const previewJobSchedule = (schedule: Partial<JobSchedule>) =>
  apiFetch<JobSchedulePreview>("/api/jobs/preview", {
    method: "POST",
    body: JSON.stringify({ schedule }),
  });
export const runJobNow = (jobId: string) =>
  apiFetch<{ ok: boolean; job_id: string; run_id: string }>(
    `/api/jobs/${encodeURIComponent(jobId)}/run`,
    { method: "POST" },
  );
export const stopJob = (jobId: string) =>
  apiFetch<{ ok: boolean; job_id: string }>(
    `/api/jobs/${encodeURIComponent(jobId)}/stop`,
    { method: "POST" },
  );
export const listJobRuns = (jobId: string) =>
  apiFetch<JobRunSummary[]>(`/api/jobs/${encodeURIComponent(jobId)}/runs`);
export const getJobRun = (jobId: string, runId: string) =>
  apiFetch<JobRunDetail>(
    `/api/jobs/${encodeURIComponent(jobId)}/runs/${encodeURIComponent(runId)}`,
  );
export const getJobRunLog = (jobId: string, runId: string, tail = 2000) =>
  apiFetch<JobRunLog>(
    `/api/jobs/${encodeURIComponent(jobId)}/runs/${encodeURIComponent(runId)}/log?tail=${tail}`,
  );

export interface StreamHandlers {
  onEvent: (event: RunEvent) => void;
  onDrop?: () => void;
  /** The server's `id:` line — the event's seq — for reconnect replay. */
  onId?: (seq: number) => void;
  /** The stream ended normally (the run finished and its worker exited). */
  onFinish?: () => void;
}

/** Subscribe to one run's SSE stream; returns an AbortController to tear it
 *  down. `after` replays only the events the client is missing. */
export function streamRun(
  workerId: string,
  handlers: StreamHandlers,
  options: { after?: number | null } = {},
): AbortController {
  const controller = new AbortController();
  const headers: Record<string, string> = {};
  const token = getAuthToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const query = new URLSearchParams();
  if (options.after !== null && options.after !== undefined)
    query.set("after", String(options.after));
  const suffix = query.size ? `?${query}` : "";
  void (async () => {
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(workerId)}/events${suffix}`, {
        signal: controller.signal,
        headers,
      });
      if (!response.body) return;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith("id:")) {
            const seq = Number(trimmed.slice(3).trim());
            if (Number.isFinite(seq) && seq > 0) handlers.onId?.(seq);
            continue;
          }
          if (!trimmed.startsWith("data:")) continue;
          const event = parseEvent(trimmed.slice(5).trim());
          if (event) handlers.onEvent(event);
        }
      }
      handlers.onFinish?.();
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        handlers.onDrop?.();
      }
    }
  })();
  return controller;
}

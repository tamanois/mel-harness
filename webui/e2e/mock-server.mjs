/** Mock API + static server for Playwright e2e: no model, no network.
 *  Speaks the real v3 contract: paged tasks, merged transcript, live-run SSE
 *  with server-stamped `id:`/seq, settings overlay, run log, health, delete. */

import { createReadStream, existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { join, normalize } from "node:path";

const PORT = Number(process.env.PORT || 4173);
const DIST = new URL("../dist", import.meta.url).pathname;

// ---- static fixtures ----------------------------------------------------------------

const DEMO_TASK = "2026-12-22-1200-demo";
const OLD_TASK = "2026-12-21-0930-old";
const PAGED_TASK = "2026-12-20-0900-paged";

const TASKS = [
  { task_id: DEMO_TASK, goal: "summarize the workspace", created_at: "2026-12-22T12:00:00", updated_at: "2026-12-22T12:05:00", latest_run: "demo-run-b", plan_file: "plans/plan-demo.md" },
  { task_id: OLD_TASK, goal: "older goal", created_at: "2026-12-21T09:30:00", updated_at: "2026-12-21T09:35:00", latest_run: "old-run", plan_file: "" },
  ...Array.from({ length: 8 }, (_, i) => ({
    task_id: `2026-12-1${i}-filler-filler-task-${i}`,
    goal: `filler task ${i}: a longer goal used to page the sidebar`,
    created_at: `2026-12-1${i}T08:0${i}:00`,
    updated_at: `2026-12-1${i}T08:1${i}:00`,
    latest_run: `filler-run-${i}`,
    plan_file: "",
  })),
];

/** The merged transcript: two runs, an orientation opener, tool pairing. */
const TRANSCRIPT = {
  [DEMO_TASK]: {
    task_id: DEMO_TASK,
    messages: [
      { role: "user", content: "summarize the workspace", run_id: "demo-run-a" },
      { role: "assistant", content: "I'll start by inspecting the workspace.", tool_calls: [{ id: "c1", function: { name: "list_files", arguments: "{}" } }], run_id: "demo-run-a" },
      { role: "tool", tool_call_id: "c1", content: "3 files found", run_id: "demo-run-a" },
      { role: "user", content: "you were working on the workspace summary; the plan has 1 of 3 steps ticked.", run_id: "demo-run-b", meta: { kind: "orientation" } },
      { role: "assistant", content: "# Draft plan\n\n## Steps\n1. list the documents\n", run_id: "demo-run-b", meta: { kind: "plan", attempt: "draft" } },
      { role: "assistant", content: "# Demo plan\n\n## Steps\n1. list the documents\n2. inspect the workspace\n3. write the summary\n", run_id: "demo-run-b", meta: { kind: "plan", attempt: "draft", final: true } },
      { role: "assistant", content: "**Plan ready**: three steps covering the listing, the inspection and the summary.", run_id: "demo-run-b", meta: { kind: "plan_summary", plan_file: "plans/plan-demo.md" } },
      { role: "assistant", content: "Workspace summarized: 3 documents.", run_id: "demo-run-b" },
    ],
    runs: [
      { run_id: "demo-run-a", started_at: "2026-12-22T12:01:00", status: "stopped", messages: 3 },
      { run_id: "demo-run-b", started_at: "2026-12-22T12:04:00", status: "completed", messages: 2 },
    ],
    legacy: false,
    has_more: false,
    next_before: "",
    truncated: false,
  },
  [OLD_TASK]: {
    task_id: OLD_TASK,
    messages: [{ role: "user", content: "older goal", run_id: "old-run" }],
    runs: [{ run_id: "old-run", started_at: "2026-12-21T09:31:00", status: "completed", messages: 1 }],
    legacy: true,
    has_more: false,
    next_before: "",
    truncated: false,
  },
  [PAGED_TASK]: {
    task_id: PAGED_TASK,
    messages: Array.from({ length: 40 }, (_, index) => ({
      role: index % 2 === 0 ? "user" : "assistant",
      content: `paged message ${index}`,
      run_id: "paged-run",
    })),
    runs: [
      {
        run_id: "paged-run",
        started_at: "2026-12-20T09:00:00",
        status: "completed",
        messages: 40,
      },
    ],
    legacy: false,
    has_more: false,
    next_before: "",
    truncated: false,
  },
};

const RUN_LOG_ENTRIES = [
  { clock: "12:05:01", level: "info", logger: "runner", text: "run demo-run-b started" },
  { clock: "12:05:02", level: "info", logger: "tool", text: "list_files -> 3 files found" },
  { clock: "12:05:03", level: "warning", logger: "context", text: "context above 50% budget" },
  { clock: "12:05:04", level: "info", logger: "runner", text: "finished status=completed" },
];
const RUN_LOG_LINES = RUN_LOG_ENTRIES.map(
  (entry) => `${entry.clock} ${entry.level.toUpperCase().padEnd(7)} ${entry.logger} ${entry.text}`,
);

const DEMO_PLAN = {
  task_id: DEMO_TASK,
  plan_file: "plans/plan-demo.md",
  plan_state: "plans/plan-demo.state.md",
  text: {
    path: "plans/plan-demo.md",
    content: "# Plan\n\n## Steps\n- [x] list the documents\n- [ ] inspect the workspace\n- [ ] write the summary\n",
    start_line: 1,
    end_line: 7,
    total_lines: 7,
    truncated: false,
    size_bytes: 140,
    binary: false,
  },
  steps: [
    { index: 1, checked: true, text: "list the documents" },
    { index: 2, checked: false, text: "inspect the workspace" },
    { index: 3, checked: false, text: "write the summary" },
  ],
  done: 1,
  total: 3,
};

const DEMO_FILES = {
  path: ".",
  truncated: false,
  entries: [
    { path: "notes.txt", type: "file", size_bytes: 42 },
    { path: "plot.bin", type: "file", size_bytes: 12 },
    { path: "photo.png", type: "file", size_bytes: 12 },
    { path: ".env", type: "file", size_bytes: 28 },
    { path: "docs", type: "directory" },
  ],
};

/** Byte-for-byte download fixtures (the real endpoint serves octet-stream). */
const DOWNLOADS = {
  "notes.txt": Buffer.from("demo workspace notes\n"),
  "plot.bin": Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 1, 2, 3]),
  "photo.png": Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 1, 2, 3]),
};

const DEMO_FILE_CONTENT = {
  path: "notes.txt",
  content: "demo workspace notes\n",
  start_line: 1,
  end_line: 2,
  total_lines: 2,
  truncated: false,
  size_bytes: 23,
  binary: false,
};

const EXEC_MODES = ["disabled", "manual", "review", "permissive", "dangerous"];
const PLAN_MODES = ["off", "only", "auto"];
const REVIEWER_MODES = ["off", "review", "fix"];

/** In-memory settings overlay, mutated by PATCH /api/settings. */
const settingsOverlay = {};

/** Fixed dependency probe fixtures (mirrors what the real server reports). */
const DEPENDENCY_ACTIONS = [
  {
    id: "install-python-deps",
    label: "Install Python dependencies",
    description: "Runs: pip install -r requirements.txt into this server's environment.",
    available: true,
    reason: "",
  },
  {
    id: "install-mcp-browser",
    label: "Install MCP browser",
    description: "Runs: npx @playwright/mcp install-browser chrome-for-testing.",
    available: false,
    reason: "npx is not installed",
  },
];

const DEPENDENCY_ITEMS = [
  {
    id: "python", label: "Python", category: "Runtime", needed_for: "the whole harness",
    status: "ok", detail: "3.10.12", version: "3.10", path: ".venv/bin/python",
    setting: "", actions: [], install_hint: "",
  },
  {
    id: "pip-fastapi", label: "fastapi", category: "Runtime", needed_for: "the whole harness",
    status: "ok", detail: "version 0.115.0", version: "0.115.0", path: "",
    setting: "", actions: [], install_hint: "",
  },
  {
    id: "pip-tenacity", label: "tenacity", category: "Runtime", needed_for: "the whole harness",
    status: "missing", detail: "not installed in this environment", version: "", path: "",
    setting: "", actions: ["install-python-deps"],
    install_hint: ".venv/bin/python -m pip install -r requirements.txt",
  },
  {
    id: "browser-mcp", label: "Browser MCP + Chromium", category: "Browsing", needed_for: "browser_explore",
    status: "missing", detail: "browser_mcp_command is set but npx is not on PATH",
    version: "", path: "", setting: "browser_mcp_command",
    actions: ["install-mcp-browser"],
    install_hint: "npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing",
  },
  {
    id: "model-endpoint", label: "Model endpoint", category: "Model", needed_for: "every run",
    status: "ok", detail: "openai/mock-model via http://mock", version: "", path: "",
    setting: "model_name", actions: [], install_hint: "",
  },
];

/** The single mock install job slot (POST starts it, it "finishes" after 1.2s). */
let DEPS_JOB = null;
let DEPS_JOB_SEQ = 0;

const FIELD_VALUES = {
  model_name: "openai/mock-model",
  default_temperature: 0.3,
  max_agent_loop: 20,
  llm_agent_exec_mode: "review",
  llm_agent_plan_mode: "off",
  llm_agent_task_reviewer_mode: "off",
  llm_context_tokens: 200000,
  web_port: 8300,
};

function fieldDescriptors() {
  const specs = [
    { name: "model_name", label: "Model", kind: "text", group: "Model", section: "Connection", common: true, restart: false, secret: false, help: "Which model to use, with a provider prefix." },
    { name: "default_temperature", label: "Temperature", kind: "float", group: "Model", section: "Generation", common: false, restart: false, secret: false, help: "Sampling temperature.", min: 0, max: 2, step: 0.1 },
    { name: "api_key", label: "API key", kind: "secret", group: "Model", section: "Connection", common: false, restart: false, secret: true, help: "Key for the API endpoint." },
    { name: "max_agent_loop", label: "Max agent turns", kind: "int", group: "Agent", section: "Loop limits", common: true, restart: false, secret: false, help: "How many assistant turns a run may take.", min: 1 },
    { name: "llm_agent_exec_timeout", label: "Command timeout (s)", kind: "int", group: "Agent", section: "Execution", common: true, restart: false, secret: false, help: "Maximum seconds one shell command may run.", min: 1 },
    { name: "llm_agent_exec_mode", label: "Execution mode", kind: "choice", group: "Agent", section: "Autonomy", options: EXEC_MODES, common: true, restart: false, secret: false, help: "How shell commands are authorised.", option_help: { disabled: "The agent never gets a command tool.", manual: "Every command asks you first.", review: "A reviewer approves safe ones, asks for medium, rejects risky.", permissive: "Safe and medium run on their own.", dangerous: "Everything runs. Sandbox only." } },
    { name: "llm_agent_plan_mode", label: "Plan mode", kind: "choice", group: "Agent", section: "Autonomy", options: PLAN_MODES, common: true, restart: false, secret: false, help: "Whether the agent writes a plan first.", option_help: { off: "No plan.", only: "Write or revise a plan, then stop.", auto: "Write a plan, then execute it." } },
    { name: "llm_agent_task_reviewer_mode", label: "Task reviewer", kind: "choice", group: "Agent", section: "Autonomy", options: REVIEWER_MODES, common: true, restart: false, secret: false, help: "Audit the work against the plan or goal.", option_help: { off: "No audit.", review: "Read-only review.", fix: "Review, then feed back and re-verify." } },
    { name: "llm_context_tokens", label: "Context window (tokens)", kind: "int", group: "Context", section: "Window & compaction", common: true, restart: false, secret: false, help: "The model's maximum context length.", min: 1 },
    { name: "browser_mcp_command", label: "Browser MCP command", kind: "text", group: "Tools", section: "Browser", common: true, restart: false, secret: false, help: "Command starting the browser MCP server; empty disables it." },
    { name: "web_port", label: "Port", kind: "int", group: "Server", section: "Binding", common: false, restart: true, secret: false, help: "TCP port for the web UI.", min: 1, max: 65535 },
    { name: "web_auth_token", label: "Access token", kind: "secret", group: "Server", section: "Security", common: false, restart: true, secret: true, help: "Bearer token clients must send." },
  ];
  return specs.map((spec) => {
    const entry = {
      options: [],
      option_help: {},
      help: "",
      common: spec.common,
      restart: spec.restart,
      secret: spec.secret,
      nullable: false,
      min: null,
      max: null,
      step: null,
      source: spec.name in settingsOverlay ? "overlay" : "default",
      value: spec.name in settingsOverlay ? settingsOverlay[spec.name] : FIELD_VALUES[spec.name] ?? "",
      value_set: false,
      ...spec,
    };
    if (entry.secret) {
      entry.value_set = entry.name === "api_key";
      entry.value = "";
    }
    return entry;
  });
}

// ---- live runs -----------------------------------------------------------------------

/** worker_id -> { id, taskId, items:[{delay, seq, event, end, sent}], seq, closed, done, startedAt } */
const WORKERS = new Map();
let runCounter = 0;

function scriptFor(goal, attachments = []) {
  const items = [];
  let seq = 0;
  const at = (delay, event, end = false) =>
    items.push({ delay, seq: ++seq, event, end, sent: false });
  const descriptors = attachmentDescriptors(attachments);
  const note = attachmentNote(descriptors);
  at(0, { v: 3, type: "run_started", goal });
  at(100, { v: 3, type: "log", level: "INFO", text: "2026 run started", logger: "agent.runner" });
  at(200, {
    v: 3,
    type: "transcript",
    role: "user",
    content: note ? `${goal}\n\n${note}` : goal,
    meta: attachmentMeta(descriptors, goal),
  });
  at(400, { v: 3, type: "message", text: "I'll start by inspecting the workspace.", tool_names: ["list_files"] });
  at(500, { v: 3, type: "transcript", role: "assistant", content: "I'll start by inspecting the workspace.", tool_calls: [{ id: "lc1", function: { name: "list_files", arguments: "{}" } }] });
  at(700, { v: 3, type: "loop", iteration: 1, limit: 20, cumulative_usage: { prompt_tokens: 100, completion_tokens: 50, total_tokens: 150 }, total_elapsed_ms: 700, text: "", tool_names: ["list_files"] });
  at(800, { v: 3, type: "transcript", role: "tool", tool_call_id: "lc1", content: "3 files found" });
  at(1000, { v: 3, type: "checklist_tick", steps_total: 3, steps_done: 1, next_text: "inspect the workspace" });
  at(1200, { v: 3, type: "approval_required", nonce: "demo-nonce", command: "rm -rf /tmp/scratch", purpose: "remove the scratch build directory", cwd: "/tmp", narration: "Cleaning up before the rebuild.", risk: "RISKY", justification: "Deletes a directory tree permanently.", on_timeout: "deny", timeout_seconds: 300 });
  at(1300, { v: 3, type: "run_paused" });
  at(2000, { v: 3, type: "approval_required", nonce: "demo-nonce", decision: "approved", resolved: true });
  at(2100, { v: 3, type: "log", level: "WARNING", text: "2026 retrying after transient error", logger: "litellm" });
  at(2200, { v: 3, type: "loop", iteration: 2, limit: 20, cumulative_usage: { prompt_tokens: 118000, completion_tokens: 120, total_tokens: 118120 }, total_elapsed_ms: 2200, text: "", tool_names: ["read_file"], context_tokens: 118000, context_limit: 200000, context_source: "provider" });
  at(2400, { v: 3, type: "checklist_tick", steps_total: 3, steps_done: 2, next_text: "write the summary" });
  at(2600, { v: 3, type: "compaction_start", before: 118000, source: "provider", limit: 200000, ratio: 0.59 });
  at(2700, { v: 3, type: "compaction_finish", before: 118000, after: 42000, source: "provider", limit: 200000, ratio: 0.59, elapsed_ms: 12300, checkpoint: "progress: 2 of 3 steps done" });
  at(2900, { v: 3, type: "loop", iteration: 3, limit: 20, cumulative_usage: { prompt_tokens: 130000, completion_tokens: 190, total_tokens: 130190 }, total_elapsed_ms: 2900, text: "", tool_names: [], context_tokens: 42000, context_limit: 200000, context_source: "provider" });
  at(3200, { v: 3, type: "transcript", role: "assistant", content: "**Workspace summarized**: 3 documents." });
  at(3400, { v: 3, type: "run_finished", status: "completed", text: "Workspace summarized: 3 documents.", iterations: 3, tool_calls_made: 2, elapsed_ms: 3400, usage: { prompt_tokens: 130000, completion_tokens: 190, total_tokens: 130190 }, prefill_tokens_per_second: 120.5, decode_tokens_per_second: 30.2 }, true);
  return items;
}

function spawnWorker(taskId, goal, attachments = []) {
  const id = `run-${String(++runCounter).padStart(3, "0")}`;
  const worker = { id, taskId, items: scriptFor(goal, attachments), seq: 0, closed: false, done: false, startedAt: Date.now() };
  WORKERS.set(id, worker);
  return worker;
}

/** Drain one scripted worker into a single SSE connection (`after` skips old seqs). */
function streamWorker(worker, response, after) {
  response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
  for (const item of worker.items) {
    if (item.seq <= after) item.sent = true;
  }
  const timer = setInterval(() => {
    const elapsed = Date.now() - worker.startedAt;
    for (const item of worker.items) {
      if (item.sent || elapsed < item.delay) continue;
      item.sent = true;
      const payload = { ...item.event, run_id: worker.id, ts: elapsed, seq: item.seq };
      if (payload.type === "run_started" && worker.taskId && !payload.task_id) payload.task_id = worker.taskId;
      response.write(`id: ${item.seq}\ndata: ${JSON.stringify(payload)}\n\n`);
      if (item.end) {
        worker.done = true;
        WORKERS.delete(worker.id);
        clearInterval(timer);
        setTimeout(() => response.end(), 50);
        return;
      }
    }
    if (worker.closed && worker.items.every((item) => item.sent)) {
      clearInterval(timer);
      response.end();
    }
  }, 40);
  response.on("close", () => clearInterval(timer));
}

// ---- helpers ---------------------------------------------------------------------------

function json(response, status, payload) {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(payload));
}

function readBody(request) {
  return new Promise((resolve) => {
    let data = "";
    request.on("data", (chunk) => (data += chunk));
    request.on("end", () => {
      try {
        resolve(JSON.parse(data || "{}"));
      } catch {
        resolve({});
      }
    });
  });
}

function readRawBody(request) {
  return new Promise((resolve) => {
    const chunks = [];
    request.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    request.on("end", () => resolve(Buffer.concat(chunks)));
  });
}

function attachmentKind(name) {
  const suffix = String(name).toLowerCase().match(/\.[^.]+$/)?.[0] ?? "";
  if ([".png", ".jpg", ".jpeg", ".gif", ".webp"].includes(suffix)) return "image";
  if ([".txt", ".md", ".json", ".csv", ".log", ".py", ".ts"].includes(suffix)) return "text";
  return "binary";
}

let uploadCounter = 0;
/** upload_id -> {name, size, kind}, so a run's attachment ids resolve like the server's. */
const UPLOADS = new Map();

/** The bound descriptors of a request's upload ids (unknown ids are dropped, as on the server). */
function attachmentDescriptors(ids) {
  const out = [];
  for (const id of Array.isArray(ids) ? ids : []) {
    const staged = UPLOADS.get(String(id));
    if (!staged) continue;
    out.push({
      name: staged.name,
      path: `.task/uploads/${staged.name}`,
      size: staged.size,
      kind: staged.kind,
    });
  }
  return out;
}

/** The pointer note appended to the model-facing content (never shown in a bubble). */
function attachmentNote(descriptors) {
  if (!descriptors.length) return "";
  const lines = ["Attached files (saved inside the workspace):"];
  for (const item of descriptors) {
    const hint =
      item.kind === "image"
        ? "inspect with describe_image."
        : item.kind === "text"
          ? "read it as needed."
          : "inspect it as needed.";
    lines.push(`- \`${item.path}\` (${item.size} B, ${item.kind}) — ${hint}`);
  }
  return lines.join("\n");
}

/** The journal meta a user turn with attachments carries (typed text + files). */
function attachmentMeta(descriptors, text) {
  if (!descriptors.length) return {};
  return { user_text: text, attachments: descriptors };
}

const server = createServer(async (request, response) => {
  const url = new URL(request.url, `http://127.0.0.1:${PORT}`);
  const path = url.pathname;

  if (path === "/healthz") return json(response, 200, { ok: true });

  if (path === "/api/health") {
    return json(response, 200, {
      ok: true,
      name: "Mel-harness",
      model: settingsOverlay.model_name ?? FIELD_VALUES.model_name,
      api_base: "http://mock",
      api_key_set: true,
      model_configured: true,
      spa_built: true,
      auth_required: false,
      workspace: ".agent-dir/shared-workspace",
      agent_dir: ".agent-dir",
      tasks_dir: ".agent-dir/tasks",
      log_path: "logs/agent-2026-12-22.log",
      overlay_active: Object.keys(settingsOverlay).length > 0,
      schema_version: 3,
    });
  }

  if (path === "/api/settings") {
    if (request.method === "PATCH") {
      const body = await readBody(request);
      const values = body.values ?? {};
      const known = fieldDescriptors();
      for (const name of Object.keys(values)) {
        if (!known.some((field) => field.name === name)) {
          return json(response, 422, { detail: `not editable here: ${name}` });
        }
      }
      if ("model_name" in values && !String(values.model_name).trim()) {
        return json(response, 422, { detail: "settings.model_name: value must not be empty" });
      }
      if ("llm_agent_exec_mode" in values && !EXEC_MODES.includes(values.llm_agent_exec_mode)) {
        return json(response, 422, { detail: `${JSON.stringify(values.llm_agent_exec_mode)} is not a valid llm_agent_exec_mode; expected one of ${EXEC_MODES.join(", ")}` });
      }
      if ("max_agent_loop" in values && (!/^\d+$/.test(String(values.max_agent_loop)) || Number(values.max_agent_loop) < 1)) {
        return json(response, 422, { detail: "settings.max_agent_loop: value must be a positive integer" });
      }
      for (const [name, value] of Object.entries(values)) {
        if (name !== "api_key" && name !== "web_auth_token") settingsOverlay[name] = value;
      }
      return json(response, 200, { ok: true, fields: fieldDescriptors() });
    }
    return json(response, 200, {
      fields: fieldDescriptors(),
      groups: ["Model", "Agent", "Context", "Tools", "Server"],
      overlay_path: ".web-settings.json",
      overlay_active: Object.keys(settingsOverlay).length > 0,
    });
  }

  if (path === "/api/dependencies") {
    return json(response, 200, {
      probe: {
        checked_at: Date.now() / 1000,
        summary: {
          ok: DEPENDENCY_ITEMS.filter((item) => item.status === "ok").length,
          attention: DEPENDENCY_ITEMS.filter((item) => ["missing", "misconfigured"].includes(item.status)).length,
          optional: DEPENDENCY_ITEMS.filter((item) => ["optional", "disabled"].includes(item.status)).length,
          total: DEPENDENCY_ITEMS.length,
        },
        items: DEPENDENCY_ITEMS,
      },
      actions: DEPENDENCY_ACTIONS,
      job: DEPS_JOB,
    });
  }

  const depActionMatch = path.match(/^\/api\/dependencies\/actions\/([^/]+)$/);
  if (depActionMatch) {
    const id = decodeURIComponent(depActionMatch[1]);
    if (request.method === "GET") {
      if (!DEPS_JOB || DEPS_JOB.job_id !== id) return json(response, 404, { detail: "unknown install job" });
      return json(response, 200, DEPS_JOB);
    }
    if (!DEPENDENCY_ACTIONS.some((action) => action.id === id)) {
      return json(response, 404, { detail: "unknown dependency action" });
    }
    if (DEPS_JOB && DEPS_JOB.status === "running") {
      return json(response, 409, { detail: "an install is already running" });
    }
    DEPS_JOB = {
      job_id: `job-${++DEPS_JOB_SEQ}`,
      action_id: id,
      status: "running",
      exit_code: null,
      started_at: Date.now() / 1000,
      finished_at: null,
      output: ["Collecting requirements…"],
    };
    setTimeout(() => {
      DEPS_JOB.status = "ok";
      DEPS_JOB.exit_code = 0;
      DEPS_JOB.finished_at = Date.now() / 1000;
      DEPS_JOB.output.push("Successfully installed everything");
    }, 1200);
    return json(response, 200, DEPS_JOB);
  }

  if (path === "/api/tasks") {
    const limit = Math.max(1, Math.min(Number(url.searchParams.get("limit") || 8), 100));
    const offset = Math.max(0, Number(url.searchParams.get("offset") || 0));
    const live = new Map();
    for (const worker of WORKERS.values()) live.set(worker.taskId, worker.id);
    const tasks = TASKS.map((task) => ({ ...task, active_worker_id: live.get(task.task_id) ?? "" }));
    const page = tasks.slice(offset, offset + limit);
    return json(response, 200, {
      tasks: page,
      total: tasks.length,
      offset,
      limit: page.length,
      has_more: offset + page.length < tasks.length,
    });
  }

  const taskDeleteMatch = path.match(/^\/api\/tasks\/([^/]+)$/);
  if (taskDeleteMatch && request.method === "DELETE") {
    const taskId = decodeURIComponent(taskDeleteMatch[1]);
    let stopped = 0;
    for (const [id, worker] of WORKERS) {
      if (worker.taskId === taskId) {
        worker.closed = true;
        WORKERS.delete(id);
        stopped += 1;
      }
    }
    const index = TASKS.findIndex((task) => task.task_id === taskId);
    if (index < 0) return json(response, 404, { detail: `no such task: ${taskId}` });
    TASKS.splice(index, 1);
    return json(response, 200, { ok: true, task_id: taskId, stopped_runs: stopped });
  }

  const statusMatch = path.match(/^\/api\/tasks\/([^/]+)\/status$/);
  if (statusMatch && request.method === "GET") {
    const taskId = decodeURIComponent(statusMatch[1]);
    const base = TRANSCRIPT[taskId];
    if (!base) return json(response, 404, { detail: `no such task: ${taskId}` });
    const latest = base.runs[base.runs.length - 1];
    return json(response, 200, {
      task_id: taskId,
      run_id: latest?.run_id ?? "",
      status: latest?.status ?? "idle",
      elapsed_ms: 42000,
      iteration: 2,
      cumulative_usage: { prompt_tokens: 1200, completion_tokens: 300, total_tokens: 1500 },
      steps_done: 1,
      steps_total: 3,
      plan_file: taskId === DEMO_TASK ? ".task/plans/plan-demo.md" : "",
    });
  }

  const transcriptMatch = path.match(/^\/api\/tasks\/([^/]+)\/transcript$/);
  if (transcriptMatch && request.method === "GET") {
    const taskId = decodeURIComponent(transcriptMatch[1]);
    const base = TRANSCRIPT[taskId];
    if (!base) return json(response, 404, { detail: `no transcript for ${taskId}` });
    const rawLimit = Number(url.searchParams.get("limit") || 2000);
    const limit = Math.max(1, Math.min(Number.isFinite(rawLimit) ? rawLimit : 2000, 10000));
    const before = url.searchParams.get("before") || "";
    let end = base.messages.length;
    if (before) {
      // Cursor is `<run_id>:<index within that run>` (keyset, not an offset).
      const [runId, rawIndex] = before.split(":");
      const index = Number(rawIndex);
      const counts = {};
      end = 0;
      for (let i = 0; i < base.messages.length; i += 1) {
        const id = base.messages[i].run_id || "";
        const within = counts[id] ?? 0;
        counts[id] = within + 1;
        if (id === runId && within === index) {
          end = i;
          break;
        }
      }
    }
    const start = Math.max(0, end - limit);
    const page = base.messages.slice(start, end);
    let nextBefore = "";
    if (start > 0 && page.length > 0) {
      const firstRun = page[0].run_id || "";
      let within = 0;
      for (let i = 0; i < start; i += 1) {
        if ((base.messages[i].run_id || "") === firstRun) within += 1;
      }
      nextBefore = `${firstRun}:${within}`;
    }
    return json(response, 200, {
      ...base,
      messages: page,
      has_more: start > 0,
      next_before: nextBefore,
      truncated: start > 0,
    });
  }

  const taskRunsMatch = path.match(/^\/api\/tasks\/([^/]+)\/runs$/);
  if (taskRunsMatch && request.method === "GET") {
    const taskId = decodeURIComponent(taskRunsMatch[1]);
    const base = TRANSCRIPT[taskId];
    if (!base) return json(response, 404, { detail: `no such task: ${taskId}` });
    return json(
      response,
      200,
      base.runs.map((run) => ({
        run_id: run.run_id,
        status: run.status,
        started_at: run.started_at,
        elapsed_ms: 42000,
        has_log: run.status !== "stopped" || run.run_id !== "demo-run-a",
      })),
    );
  }

  const runLogMatch = path.match(/^\/api\/tasks\/([^/]+)\/runs\/([^/]+)\/log$/);
  if (runLogMatch && request.method === "GET") {
    const tail = Math.max(1, Math.min(Number(url.searchParams.get("tail") || 400), 2000));
    const lines = RUN_LOG_ENTRIES.slice(-tail);
    if (decodeURIComponent(runLogMatch[2]) === "ghost-run") {
      return json(response, 404, { detail: "no log for this run" });
    }
    return json(response, 200, {
      task_id: decodeURIComponent(runLogMatch[1]),
      run_id: decodeURIComponent(runLogMatch[2]),
      entries: lines,
      truncated: false,
    });
  }

  const planMatch = path.match(/^\/api\/tasks\/([^/]+)\/plan$/);
  if (planMatch && request.method === "GET") {
    const taskId = decodeURIComponent(planMatch[1]);
    if (taskId !== DEMO_TASK) return json(response, 404, { detail: "this task has no plan" });
    return json(response, 200, DEMO_PLAN);
  }

  const filesMatch = path.match(/^\/api\/tasks\/([^/]+)\/files$/);
  if (filesMatch && request.method === "GET") {
    const taskId = decodeURIComponent(filesMatch[1]);
    if (taskId !== DEMO_TASK) return json(response, 404, { detail: "unknown task" });
    const at = url.searchParams.get("path") || ".";
    if (at === ".task/evidence") {
      return json(response, 200, {
        path: ".task/evidence",
        truncated: false,
        entries: [{ path: ".task/evidence/page.txt", type: "file", size_bytes: 18 }],
      });
    }
    return json(response, 200, DEMO_FILES);
  }

  const fileMatch = path.match(/^\/api\/tasks\/([^/]+)\/file$/);
  if (fileMatch && request.method === "GET") {
    const query = url.searchParams.get("path") || "";
    if (query === "notes.txt") return json(response, 200, DEMO_FILE_CONTENT);
    if (query === ".task/evidence/page.txt") {
      return json(response, 200, {
        path: ".task/evidence/page.txt",
        content: "evidence page body\n",
        start_line: 1,
        end_line: 2,
        total_lines: 2,
        truncated: false,
        size_bytes: 19,
        binary: false,
      });
    }
    return json(response, 400, { detail: "unknown file" });
  }

  const downloadMatch = path.match(/^\/api\/tasks\/([^/]+)\/download$/);
  if (downloadMatch && request.method === "GET") {
    const taskId = decodeURIComponent(downloadMatch[1]);
    if (taskId !== DEMO_TASK) return json(response, 404, { detail: "unknown task" });
    const rel = decodeURIComponent(url.searchParams.get("path") || "");
    const fixture = DOWNLOADS[rel];
    if (!fixture) return json(response, 400, { detail: `file not found: ${rel}` });
    const name = rel.split("/").pop() || "download";
    const inline = url.searchParams.get("inline") === "true";
    const image = inline && /\.(png|jpe?g|gif|webp|bmp|avif|ico)$/i.test(name);
    response.writeHead(200, {
      "content-type": image ? "image/png" : "application/octet-stream",
      "content-disposition": `${image ? "inline" : "attachment"}; filename="${name}"; filename*=UTF-8''${encodeURIComponent(name)}`,
      "x-content-type-options": "nosniff",
      "content-length": String(fixture.length),
    });
    response.end(fixture);
    return;
  }

  if (path === "/api/logs/tail") {
    return json(response, 200, { path: "logs/agent-2026-12-22.log", lines: RUN_LOG_LINES });
  }

  if (path === "/api/uploads" && request.method === "POST") {
    const name = url.searchParams.get("name") ?? "";
    if (!name.trim()) return json(response, 400, { detail: "name must not be empty" });
    const bytes = await readRawBody(request);
    const id = `a${String(++uploadCounter).padStart(11, "0")}`;
    const staged = { name, size: bytes.length, kind: attachmentKind(name) };
    UPLOADS.set(id, staged);
    return json(response, 201, { upload_id: id, ...staged });
  }

  if (path === "/api/runs" && request.method === "POST") {
    const body = await readBody(request);
    const attachments = Array.isArray(body.attachments) ? body.attachments : [];
    if (!body.goal?.trim() && !attachments.length && !body.resume && !body.review_only) return json(response, 400, { detail: "a run needs a goal, or resume" });
    const taskId = String(body.task_id ?? "");
    if (taskId) {
      for (const worker of WORKERS.values()) {
        if (worker.taskId === taskId && !worker.done) {
          return json(response, 409, { detail: { message: "this task already has a live run", worker_id: worker.id } });
        }
      }
    }
    for (const [field, value, valid] of [
      ["llm_agent_exec_mode", body.exec_mode, EXEC_MODES],
      ["llm_agent_plan_mode", body.plan_mode, PLAN_MODES],
      ["llm_agent_task_reviewer_mode", body.task_reviewer_mode, REVIEWER_MODES],
    ]) {
      if (value && !valid.includes(value)) {
        return json(response, 422, { detail: `${JSON.stringify(value)} is not a valid ${field}; expected one of ${valid.join(", ")}` });
      }
    }
    const worker = spawnWorker(taskId, body.goal ?? "", attachments);
    return json(response, 201, { worker_id: worker.id });
  }

  if (path === "/api/runs" && request.method === "GET") {
    const taskId = url.searchParams.get("task_id") ?? "";
    return json(
      response,
      200,
      [...WORKERS.values()]
        .filter((worker) => !taskId || worker.taskId === taskId)
        .map((worker) => ({ worker_id: worker.id, task_id: worker.taskId, alive: !worker.done, done: worker.done, events: worker.seq })),
    );
  }

  const eventsMatch = path.match(/^\/api\/runs\/([^/]+)\/events$/);
  if (eventsMatch && request.method === "GET") {
    const worker = WORKERS.get(decodeURIComponent(eventsMatch[1]));
    if (!worker) return json(response, 404, { detail: "unknown run" });
    const after = Number(url.searchParams.get("after") || 0);
    return streamWorker(worker, response, Number.isFinite(after) ? after : 0);
  }

  const approvalsMatch = path.match(/^\/api\/runs\/([^/]+)\/approvals$/);
  if (approvalsMatch && request.method === "POST") {
    const body = await readBody(request);
    if (!body.nonce?.trim()) return json(response, 400, { detail: "nonce must not be empty" });
    if (!["approved", "denied", "approve", "deny", "allow", "reject"].includes(body.decision)) {
      return json(response, 400, { detail: "decision must be 'approved' or 'denied'" });
    }
    if (body.nonce !== "demo-nonce") return json(response, 404, { detail: "unknown approval nonce" });
    return json(response, 200, { ok: true });
  }

  const planAnswersMatch = path.match(/^\/api\/runs\/([^/]+)\/plan-answers$/);
  if (planAnswersMatch && request.method === "POST") {
    const body = await readBody(request);
    if (!body.nonce?.trim()) return json(response, 400, { detail: "nonce must not be empty" });
    return json(response, 200, { ok: true });
  }

  const commandMatch = path.match(/^\/api\/runs\/([^/]+)\/(messages|pause|resume|stop)$/);
  if (commandMatch && request.method === "POST") {
    const worker = WORKERS.get(decodeURIComponent(commandMatch[1]));
    if (!worker) return json(response, 409, { detail: "this run has already ended" });
    const body = await readBody(request);
    if (commandMatch[2] === "messages" && !body.text?.trim() && !(Array.isArray(body.attachments) && body.attachments.length)) return json(response, 400, { detail: "text must not be empty" });
    if (commandMatch[2] === "messages") {
      // The injected user turn rides the transcript a beat later (the run picks
      // it up at the next turn boundary), so the queued chip has a visible life.
      const descriptors = attachmentDescriptors(body.attachments);
      const note = attachmentNote(descriptors);
      worker.items.push({
        delay: Date.now() - worker.startedAt + 600,
        seq: ++worker.seq,
        sent: false,
        end: false,
        event: {
          v: 3,
          type: "transcript",
          role: "user",
          content: `${body.text ?? ""}${note ? `\n\n${note}` : ""}`,
          meta: attachmentMeta(descriptors, body.text ?? ""),
        },
      });
    }
    if (commandMatch[2] === "stop") {
      worker.closed = true;
      worker.items.push({
        delay: Date.now() - worker.startedAt,
        seq: ++worker.seq,
        sent: false,
        end: true,
        event: { v: 3, type: "run_stopped", task_id: worker.taskId },
      });
    }
    return json(response, 200, { ok: true });
  }

  // Static SPA serving (dist) with an extensionless → index.html fallback.
  const file = normalize(join(DIST, path === "/" ? "index.html" : path)).replace(/^([A-Za-z]:)?\\/, (m) => (m ? m : "/"));
  if (file.startsWith(DIST)) {
    if (existsSync(file)) {
      response.writeHead(200, { "content-type": file.endsWith(".html") ? "text/html" : file.endsWith(".js") ? "text/javascript" : file.endsWith(".css") ? "text/css" : "application/octet-stream" });
      return createReadStream(file).pipe(response);
    }
    if (existsSync(join(DIST, "index.html"))) {
      response.writeHead(200, { "content-type": "text/html" });
      return response.end(readFileSync(join(DIST, "index.html")));
    }
  }
  json(response, 404, { detail: "not found" });
});

server.listen(PORT, "127.0.0.1", () => {
  // eslint-disable-next-line no-console
  console.log(`mock server on http://127.0.0.1:${PORT}`);
});
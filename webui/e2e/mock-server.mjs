/** Mock API + static server for Playwright e2e: no model, no network.
 *  Speaks the real v2 contract: paged tasks, merged transcript, live-run SSE
 *  with server-stamped `id:`/seq, settings overlay, run log, health, delete. */

import { createReadStream, existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { join, normalize } from "node:path";

const PORT = Number(process.env.PORT || 4173);
const DIST = new URL("../dist", import.meta.url).pathname;

// ---- static fixtures ----------------------------------------------------------------

const DEMO_TASK = "2026-12-22-1200-demo";
const OLD_TASK = "2026-12-21-0930-old";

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
      { role: "assistant", content: "Workspace summarized: 3 documents.", run_id: "demo-run-b" },
    ],
    runs: [
      { run_id: "demo-run-a", started_at: "2026-12-22T12:01:00", status: "stopped", messages: 3 },
      { run_id: "demo-run-b", started_at: "2026-12-22T12:04:00", status: "completed", messages: 2 },
    ],
    legacy: false,
    truncated: false,
  },
  [OLD_TASK]: {
    task_id: OLD_TASK,
    messages: [{ role: "user", content: "older goal", run_id: "old-run" }],
    runs: [{ run_id: "old-run", started_at: "2026-12-21T09:31:00", status: "completed", messages: 1 }],
    legacy: true,
    truncated: false,
  },
};

const RUN_LOG_LINES = [
  "2026-12-22 12:05:01 INFO runner run demo-run-b started",
  "2026-12-22 12:05:02 INFO tool list_files -> 3 files found",
  "2026-12-22 12:05:03 WARNING context above 50% budget",
  "2026-12-22 12:05:04 INFO runner finished status=completed",
];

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
    { path: "docs", type: "directory" },
  ],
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
const PLAN_MODES = ["off", "only", "auto", "existing"];
const REVIEWER_MODES = ["off", "review", "fix"];

/** In-memory settings overlay, mutated by PATCH /api/settings. */
const settingsOverlay = {};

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
    { name: "model_name", label: "Model", kind: "text", group: "Model", common: true, restart: false, secret: false },
    { name: "default_temperature", label: "Temperature", kind: "float", group: "Model", common: false, restart: false, secret: false },
    { name: "api_key", label: "API key", kind: "secret", group: "Model", common: false, restart: false, secret: true },
    { name: "max_agent_loop", label: "Max agent turns", kind: "int", group: "Agent loop", common: true, restart: false, secret: false },
    { name: "llm_agent_exec_mode", label: "Execution mode", kind: "choice", group: "Agent loop", options: EXEC_MODES, common: true, restart: false, secret: false },
    { name: "llm_agent_plan_mode", label: "Plan mode", kind: "choice", group: "Agent loop", options: PLAN_MODES, common: true, restart: false, secret: false },
    { name: "llm_agent_task_reviewer_mode", label: "Task reviewer", kind: "choice", group: "Agent loop", options: REVIEWER_MODES, common: true, restart: false, secret: false },
    { name: "llm_context_tokens", label: "Context window (tokens)", kind: "int", group: "Context", common: true, restart: false, secret: false },
    { name: "web_port", label: "Port", kind: "int", group: "Server", common: false, restart: true, secret: false },
    { name: "web_auth_token", label: "Access token", kind: "secret", group: "Server", common: false, restart: true, secret: true },
  ];
  return specs.map((spec) => {
    const entry = {
      options: [],
      help: "",
      common: spec.common,
      restart: spec.restart,
      secret: spec.secret,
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

function scriptFor(goal) {
  const items = [];
  let seq = 0;
  const at = (delay, event, end = false) =>
    items.push({ delay, seq: ++seq, event, end, sent: false });
  at(0, { v: 2, type: "run_started", goal });
  at(100, { v: 2, type: "log", level: "INFO", text: "2026 run started", logger: "agent.runner" });
  at(200, { v: 2, type: "transcript", role: "user", content: goal });
  at(400, { v: 2, type: "message", text: "I'll start by inspecting the workspace.", tool_names: ["list_files"] });
  at(500, { v: 2, type: "transcript", role: "assistant", content: "I'll start by inspecting the workspace.", tool_calls: [{ id: "lc1", function: { name: "list_files", arguments: "{}" } }] });
  at(700, { v: 2, type: "loop", iteration: 1, limit: 20, cumulative_usage: { prompt_tokens: 100, completion_tokens: 50, total_tokens: 150 }, total_elapsed_ms: 700, text: "", tool_names: ["list_files"] });
  at(800, { v: 2, type: "transcript", role: "tool", tool_call_id: "lc1", content: "3 files found" });
  at(1000, { v: 2, type: "checklist_tick", steps_total: 3, steps_done: 1, next_text: "inspect the workspace" });
  at(1200, { v: 2, type: "approval_required", nonce: "demo-nonce", command: "rm -rf /tmp/scratch", purpose: "remove the scratch build directory", cwd: "/tmp", narration: "Cleaning up before the rebuild.", risk: "RISKY", justification: "Deletes a directory tree permanently.", on_timeout: "deny", timeout_seconds: 300 });
  at(1300, { v: 2, type: "run_paused" });
  at(2000, { v: 2, type: "approval_required", nonce: "demo-nonce", decision: "approved", resolved: true });
  at(2100, { v: 2, type: "log", level: "WARNING", text: "2026 retrying after transient error", logger: "litellm" });
  at(2200, { v: 2, type: "loop", iteration: 2, limit: 20, cumulative_usage: { prompt_tokens: 118000, completion_tokens: 120, total_tokens: 118120 }, total_elapsed_ms: 2200, text: "", tool_names: ["read_file"], context_tokens: 118000, context_limit: 200000, context_source: "provider" });
  at(2400, { v: 2, type: "checklist_tick", steps_total: 3, steps_done: 2, next_text: "write the summary" });
  at(2600, { v: 2, type: "compaction_start", before: 118000, source: "provider", limit: 200000, ratio: 0.59 });
  at(2700, { v: 2, type: "compaction_finish", before: 118000, after: 42000, source: "provider", limit: 200000, ratio: 0.59, elapsed_ms: 12300, checkpoint: "progress: 2 of 3 steps done" });
  at(2900, { v: 2, type: "loop", iteration: 3, limit: 20, cumulative_usage: { prompt_tokens: 130000, completion_tokens: 190, total_tokens: 130190 }, total_elapsed_ms: 2900, text: "", tool_names: [], context_tokens: 42000, context_limit: 200000, context_source: "provider" });
  at(3200, { v: 2, type: "transcript", role: "assistant", content: "**Workspace summarized**: 3 documents." });
  at(3400, { v: 2, type: "run_finished", status: "completed", text: "Workspace summarized: 3 documents.", iterations: 3, tool_calls_made: 2, elapsed_ms: 3400, usage: { prompt_tokens: 130000, completion_tokens: 190, total_tokens: 130190 }, prefill_tokens_per_second: 120.5, decode_tokens_per_second: 30.2 }, true);
  return items;
}

function spawnWorker(taskId, goal) {
  const id = `run-${String(++runCounter).padStart(3, "0")}`;
  const worker = { id, taskId, items: scriptFor(goal), seq: 0, closed: false, done: false, startedAt: Date.now() };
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

const server = createServer(async (request, response) => {
  const url = new URL(request.url, `http://127.0.0.1:${PORT}`);
  const path = url.pathname;

  if (path === "/healthz") return json(response, 200, { ok: true });

  if (path === "/api/health") {
    return json(response, 200, {
      ok: true,
      model: settingsOverlay.model_name ?? FIELD_VALUES.model_name,
      api_base: "http://mock",
      api_key_set: true,
      auth_required: false,
      workspace: ".agent-dir/shared-workspace",
      agent_dir: ".agent-dir",
      tasks_dir: ".agent-dir/tasks",
      log_path: "logs/agent-2026-12-22.log",
      overlay_active: Object.keys(settingsOverlay).length > 0,
      schema_version: 2,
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
      groups: ["Model", "Agent loop", "Context", "Tasks", "Tools", "Server"],
      overlay_path: ".web-settings.json",
      overlay_active: Object.keys(settingsOverlay).length > 0,
    });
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

  const transcriptMatch = path.match(/^\/api\/tasks\/([^/]+)\/transcript$/);
  if (transcriptMatch && request.method === "GET") {
    const taskId = decodeURIComponent(transcriptMatch[1]);
    const base = TRANSCRIPT[taskId];
    if (!base) return json(response, 404, { detail: `no transcript for ${taskId}` });
    return json(response, 200, base);
  }

  const runLogMatch = path.match(/^\/api\/tasks\/([^/]+)\/runs\/([^/]+)\/log$/);
  if (runLogMatch && request.method === "GET") {
    const tail = Math.max(1, Math.min(Number(url.searchParams.get("tail") || 400), 2000));
    return json(response, 200, {
      task_id: decodeURIComponent(runLogMatch[1]),
      run_id: decodeURIComponent(runLogMatch[2]),
      lines: RUN_LOG_LINES.slice(-tail),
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

  if (path === "/api/logs/tail") {
    return json(response, 200, { path: "logs/agent-2026-12-22.log", lines: RUN_LOG_LINES });
  }

  if (path === "/api/runs" && request.method === "POST") {
    const body = await readBody(request);
    if (!body.goal?.trim() && !body.resume && !body.review_only) return json(response, 400, { detail: "a run needs a goal, or resume" });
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
    const worker = spawnWorker(taskId, body.goal ?? "");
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

  const commandMatch = path.match(/^\/api\/runs\/([^/]+)\/(messages|pause|resume|stop)$/);
  if (commandMatch && request.method === "POST") {
    const worker = WORKERS.get(decodeURIComponent(commandMatch[1]));
    if (!worker) return json(response, 409, { detail: "this run has already ended" });
    const body = await readBody(request);
    if (commandMatch[2] === "messages" && !body.text?.trim()) return json(response, 400, { detail: "text must not be empty" });
    if (commandMatch[2] === "messages") {
      // The injected user turn rides the transcript a beat later (the run picks
      // it up at the next turn boundary), so the queued chip has a visible life.
      worker.items.push({
        delay: Date.now() - worker.startedAt + 600,
        seq: ++worker.seq,
        sent: false,
        end: false,
        event: { v: 2, type: "transcript", role: "user", content: body.text },
      });
    }
    if (commandMatch[2] === "stop") {
      worker.closed = true;
      worker.items.push({
        delay: Date.now() - worker.startedAt,
        seq: ++worker.seq,
        sent: false,
        end: true,
        event: { v: 2, type: "run_stopped", task_id: worker.taskId },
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
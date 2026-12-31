/** Pure run-state reducer: one watched run's live status, driven by SSE events.
 *  Beyond the run metrics it accumulates the transcript (`messages`) and the
 *  log ring (`logs`) live, so the chat and the logs modal are fed from one
 *  reducer while the run is being watched. */

import type { RunEvent } from "./events";

export type RunStatus = "starting" | "running" | "paused" | "completed" | "failed" | "stopped";

/** Caps that keep a long watch memory-safe. */
export const MAX_MESSAGES = 1000;
export const MAX_LOGS = 500;

/** One live transcript message, appended from `transcript` events. */
export interface LiveMessage {
  role: string;
  content: string;
  tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
  tool_call_id?: string;
  run_id: string;
  ts: number;
  meta?: Record<string, unknown>;
  truncated?: boolean;
}

/** One log line: live from `log` events (`ts`, unix seconds) or persisted from a
 *  run log file (`clock` "HH:MM:SS", no `ts`). Levels are normalized uppercase. */
export interface LogLine {
  level: string;
  text: string;
  logger: string;
  ts: number;
  clock?: string;
}

/** One open command-approval card; mirrored by the `approval_required` event. */
export interface ApprovalCard {
  nonce: string;
  command: string;
  purpose: string;
  cwd: string;
  narration: string;
  risk: string;
  justification: string;
  onTimeout: string;
  timeoutSeconds: number;
  /** Unix seconds when the card auto-resolves; 0 when it waits indefinitely. */
  expiresAt: number;
}

/** The context measurement the provider (or the estimator) reports per loop. */
export interface ContextInfo {
  tokens: number;
  limit: number | null;
  source: string;
}

/** The finished `compaction_finish` snapshot, kept for the context panel. */
export interface CompactionDetail {
  before: number;
  after: number;
  source: string;
  limit: number;
  ratio: number;
  elapsedMs: number;
  checkpoint: string;
}

export interface ResolvedApproval {
  nonce: string;
  decision: string;
}

/** One option of a planner clarifying question. */
export interface PlanQuestionOption {
  text: string;
  recommended: boolean;
}

/** One planner clarifying question with its proposed answers. */
export interface PlanQuestion {
  question: string;
  options: PlanQuestionOption[];
}

/** One open interactive-plan question card; mirrored by the `plan_questions` event. */
export interface PlanQuestionsCard {
  nonce: string;
  questions: PlanQuestion[];
  timeoutSeconds: number;
  /** Unix seconds when the card auto-accepts the recommendations; 0 = no deadline. */
  expiresAt: number;
}

export interface RunPhase {
  label: string;
  status: string;
  text?: string;
}

/** Friendly active label for the status chip and working indicator. */
export function phaseLabel(phase: RunPhase | null): string {
  if (!phase) return "";
  if (phase.status !== "started") return `${phase.label} ${phase.status}`.trim();
  const label = phase.label.toLowerCase();
  const text = (phase.text ?? "").toLowerCase();
  if (label === "plan") {
    if (text.includes("summar")) return "summarizing the plan";
    if (text.includes("refin")) return "refining plan";
    if (text.includes("waiting")) return "waiting for answers";
    return "planning";
  }
  if (label === "goal") return "running";
  if (label === "reconcile") return "reconciling";
  if (label === "task-review" || label === "task_review") return "reviewing";
  return phase.label;
}

export interface RunState {
  status: RunStatus;
  runId: string;
  taskId: string;
  goal: string;
  iteration: number;
  limit: number;
  cumulative: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
  elapsedMs: number | null;
  compactions: number;
  stepsTotal: number;
  stepsDone: number;
  nextText: string;
  phase: RunPhase | null;
  context: ContextInfo | null;
  lastCompaction: CompactionDetail | null;
  /** Model-context messages of the last loop, when the server reported them. */
  contextMessages: number | null;
  /** Run-wide tool calls reported by the last loop event, when reported. */
  toolCallsMade: number | null;
  approval: ApprovalCard | null;
  resolvedApprovals: ResolvedApproval[];
  planQuestions: PlanQuestionsCard | null;
  error: string;
  finalText: string;
  events: RunEvent[];
  /** Live transcript, oldest first, capped at `MAX_MESSAGES`. */
  messages: LiveMessage[];
  /** Live log ring, oldest first, capped at `MAX_LOGS`. */
  logs: LogLine[];
  /** True while the SSE connection to the run is open. */
  connected: boolean;
  /** True once the SSE stream has connected for this watched run: suppresses
   *  "reconnecting" before the first connection (including optimistic starts). */
  everConnected: boolean;
  /** True when rebuilt from a persisted task summary (no live worker). */
  hydrated: boolean;
  /** Prefill/decode speed from the terminal `run_finished` (tok/s), if sent. */
  prefillTokPerSec: number | null;
  decodeTokPerSec: number | null;
  /** True while the visible metrics are the previous run's snapshot, carried
   *  over until this run emits its own first `loop`/`run_finished`. */
  metricsFromPrevious: boolean;
}

function str(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function totals(value: unknown): RunState["cumulative"] {
  const source = (value && typeof value === "object" ? value : {}) as Record<string, unknown>;
  return {
    prompt_tokens: num(source.prompt_tokens) ?? 0,
    completion_tokens: num(source.completion_tokens) ?? 0,
    total_tokens: num(source.total_tokens) ?? 0,
  };
}

/** Rebuild a display state for a task with no live worker from its persisted summary. */
export function hydrateRunState(
  taskId: string,
  summary: {
    run_id?: string;
    status?: string;
    elapsed_ms?: number | null;
    iteration?: number;
    tool_calls_made?: number;
    context_messages?: number;
    cumulative_usage?: Record<string, number>;
    steps_done?: number;
    steps_total?: number;
    phase?: { label?: string; status?: string; text?: string } | null;
  },
): RunState | null {
  const status = str(summary.status);
  if (!status || status === "idle") return null;
  const mapped: RunStatus =
    status === "completed" || status === "failed" || status === "paused"
      ? status
      : "stopped";
  const rawPhase = summary.phase;
  const phase: RunPhase | null =
    rawPhase && typeof rawPhase === "object" && str(rawPhase.label)
      ? {
          label: str(rawPhase.label),
          status: str(rawPhase.status),
          ...(str(rawPhase.text) ? { text: str(rawPhase.text) } : {}),
        }
      : null;
  return {
    ...initialRunState(),
    status: mapped,
    runId: str(summary.run_id),
    taskId,
    iteration: num(summary.iteration) ?? 0,
    toolCallsMade: num(summary.tool_calls_made),
    contextMessages: num(summary.context_messages),
    cumulative: totals(summary.cumulative_usage),
    elapsedMs: num(summary.elapsed_ms),
    stepsDone: num(summary.steps_done) ?? 0,
    stepsTotal: num(summary.steps_total) ?? 0,
    phase,
    hydrated: true,
  };
}

export function initialRunState(): RunState {
  return {
    status: "starting",
    runId: "",
    taskId: "",
    goal: "",
    iteration: 0,
    limit: 0,
    cumulative: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
    elapsedMs: null,
    compactions: 0,
    stepsTotal: 0,
    stepsDone: 0,
    nextText: "",
    phase: null,
    context: null,
    lastCompaction: null,
    contextMessages: null,
    toolCallsMade: null,
    approval: null,
    resolvedApprovals: [],
    planQuestions: null,
    error: "",
    finalText: "",
    events: [],
    messages: [],
    logs: [],
    connected: false,
    everConnected: false,
    hydrated: false,
    prefillTokPerSec: null,
    decodeTokPerSec: null,
    metricsFromPrevious: false,
  };
}

/** Start a new watched run while keeping the previous run's visible metrics in
 *  the header until the new run reports its own. Callers must pass a previous
 *  state only when it belongs to the same task. */
export function seedRunState(previous: RunState | null): RunState {
  const next = initialRunState();
  if (!previous) return next;
  return {
    ...next,
    iteration: previous.iteration,
    limit: previous.limit,
    cumulative: { ...previous.cumulative },
    elapsedMs: previous.elapsedMs,
    context: previous.context ? { ...previous.context } : null,
    compactions: previous.compactions,
    stepsTotal: previous.stepsTotal,
    stepsDone: previous.stepsDone,
    nextText: previous.nextText,
    prefillTokPerSec: previous.prefillTokPerSec,
    decodeTokPerSec: previous.decodeTokPerSec,
    metricsFromPrevious: true,
  };
}

function transcriptMessage(ev: RunEvent): LiveMessage {
  const meta =
    ev.meta && typeof ev.meta === "object" ? (ev.meta as Record<string, unknown>) : undefined;
  return {
    role: typeof ev.role === "string" ? ev.role : "unknown",
    content: typeof ev.content === "string" ? ev.content : "",
    tool_calls: Array.isArray(ev.tool_calls)
      ? (ev.tool_calls as LiveMessage["tool_calls"])
      : undefined,
    tool_call_id: typeof ev.tool_call_id === "string" ? ev.tool_call_id : undefined,
    run_id: String(ev.run_id ?? ""),
    ts: Number(ev.ts) || 0,
    meta,
    truncated: ev.truncated === true,
  };
}

function approvalCard(ev: RunEvent): ApprovalCard | null {
  const nonce = str(ev.nonce);
  if (!nonce) return null;
  return {
    nonce,
    command: str(ev.command),
    purpose: str(ev.purpose),
    cwd: str(ev.cwd),
    narration: str(ev.narration),
    risk: str(ev.risk),
    justification: str(ev.justification),
    onTimeout: str(ev.on_timeout) || "deny",
    timeoutSeconds: num(ev.timeout_seconds) ?? 0,
    expiresAt: num(ev.expires_at) ?? 0,
  };
}

export function applyEvent(state: RunState, ev: RunEvent): RunState {
  const events = state.events.length >= MAX_MESSAGES ? state.events.slice(1) : state.events;
  const next = { ...state, events: [...events, ev] };
  switch (ev.type) {
    case "transcript": {
      const messages = [...next.messages, transcriptMessage(ev)];
      return { ...next, messages: messages.slice(-MAX_MESSAGES) };
    }
    case "log": {
      const logs = [
        ...next.logs,
        {
          level: (typeof ev.level === "string" ? ev.level : "INFO").toUpperCase(),
          text: typeof ev.text === "string" ? ev.text : "",
          logger: typeof ev.logger === "string" ? ev.logger : "",
          ts: Number(ev.ts) || 0,
        },
      ];
      return { ...next, logs: logs.slice(-MAX_LOGS) };
    }
    case "run_started":
      next.status = "running";
      next.runId = str(ev.run_id);
      next.taskId = str(ev.task_id);
      next.goal = str(ev.goal);
      return next;
    case "phase": {
      const status = str(ev.status);
      const text = status === "started" ? str(ev.text) : "";
      next.phase = { label: str(ev.label), status, ...(text ? { text } : {}) };
      return next;
    }
    case "loop": {
      const iteration = num(ev.iteration) ?? next.iteration;
      const cumulative = ev.cumulative_usage !== undefined ? totals(ev.cumulative_usage) : next.cumulative;
      const totalElapsed = num(ev.total_elapsed_ms);
      const runElapsed = num(ev.run_elapsed_ms);
      const contextLimit = num(ev.context_limit);
      const contextTokens = num(ev.context_tokens);
      const contextMessages = num(ev.context_messages);
      const toolCalls = num(ev.run_tool_calls_made) ?? num(ev.tool_calls_made);
      const context =
        contextTokens !== null && ev.context_source !== undefined
          ? { tokens: contextTokens, limit: contextLimit, source: str(ev.context_source) || "estimate" }
          : next.context;
      return {
        ...next,
        // A loop event means the run is executing again: a resume cleared the pause.
        status: next.status === "paused" || next.status === "starting" ? "running" : next.status,
        iteration,
        limit: num(ev.limit) ?? next.limit,
        cumulative,
        elapsedMs: runElapsed ?? totalElapsed ?? next.elapsedMs,
        context,
        contextMessages: contextMessages ?? next.contextMessages,
        toolCallsMade: toolCalls ?? next.toolCallsMade,
        metricsFromPrevious: false,
      };
    }
    case "checklist_tick": {
      if (typeof ev.steps_total === "number" && typeof ev.steps_done === "number") {
        return {
          ...next,
          stepsTotal: ev.steps_total,
          stepsDone: ev.steps_done,
          nextText: str(ev.next_text),
        };
      }
      const checked = ev.checked !== false;
      return {
        ...next,
        stepsTotal: Math.max(next.stepsTotal, next.stepsDone + 1),
        stepsDone: checked ? next.stepsDone + 1 : Math.max(0, next.stepsDone - 1),
        nextText: str(ev.next_text),
      };
    }
    case "approval_required": {
      const nonce = str(ev.nonce);
      if (ev.resolved === true) {
        const approvals = [...next.resolvedApprovals, { nonce, decision: str(ev.decision) }];
        const approval = next.approval && next.approval.nonce === nonce ? null : next.approval;
        return { ...next, approval, resolvedApprovals: approvals };
      }
      const card = approvalCard(ev);
      return card ? { ...next, approval: card } : next;
    }
    case "plan_questions": {
      const nonce = str(ev.nonce);
      if (!nonce) return next;
      if (ev.resolved === true) {
        const card =
          next.planQuestions && next.planQuestions.nonce === nonce ? null : next.planQuestions;
        return { ...next, planQuestions: card };
      }
      const rawQuestions = Array.isArray(ev.questions) ? ev.questions : [];
      const questions: PlanQuestion[] = rawQuestions.map((item) => {
        const row = (item && typeof item === "object" ? item : {}) as Record<string, unknown>;
        const options = Array.isArray(row.options) ? row.options : [];
        return {
          question: str(row.question),
          options: options.map((option) => {
            const entry = (option && typeof option === "object" ? option : {}) as Record<
              string,
              unknown
            >;
            return { text: str(entry.text), recommended: entry.recommended === true };
          }),
        };
      });
      return {
        ...next,
        planQuestions: {
          nonce,
          questions,
          timeoutSeconds: num(ev.timeout_seconds) ?? 0,
          expiresAt: num(ev.expires_at) ?? 0,
        },
      };
    }
    case "compaction_start":
      return next;
    case "compaction_finish": {
      const before = num(ev.before);
      const after = num(ev.after);
      const limit = num(ev.limit);
      const ratio = num(ev.ratio);
      const elapsed = num(ev.elapsed_ms);
      const lastCompaction =
        before !== null && after !== null && limit !== null && ratio !== null
          ? {
              before,
              after,
              source: str(ev.source) || "estimate",
              limit,
              ratio,
              elapsedMs: elapsed ?? 0,
              checkpoint: str(ev.checkpoint),
            }
          : next.lastCompaction;
      return { ...next, compactions: next.compactions + 1, lastCompaction };
    }
    case "run_paused":
      return { ...next, status: "paused" };
    case "run_stopped":
      // A stopped run must never leave a card (approval or question) on screen.
      return { ...next, status: "stopped", approval: null, planQuestions: null };
    case "run_finished": {
      const status = str(ev.status) as RunStatus;
      const cumulative = ev.usage !== undefined ? totals(ev.usage) : next.cumulative;
      const iteration = num(ev.iterations);
      const toolCalls = num(ev.tool_calls_made);
      return {
        ...next,
        status: status === "completed" || status === "failed" || status === "stopped" ? status : next.status,
        runId: str(ev.run_id) || next.runId,
        taskId: str(ev.task_id) || next.taskId,
        cumulative,
        elapsedMs: num(ev.elapsed_ms) ?? next.elapsedMs,
        iteration: iteration !== null ? iteration : next.iteration,
        toolCallsMade: toolCalls !== null ? toolCalls : next.toolCallsMade,
        error: str(ev.error),
        finalText: str(ev.text),
        approval: null,
        planQuestions: null,
        prefillTokPerSec: num(ev.prefill_tokens_per_second) ?? next.prefillTokPerSec,
        decodeTokPerSec: num(ev.decode_tokens_per_second) ?? next.decodeTokPerSec,
        metricsFromPrevious: false,
      };
    }
    default:
      return next;
  }
}

/** Close an open plan-questions card locally (the answer POST succeeded, or the
 *  card already timed out): a later SSE resolved event stays idempotent. */
export function dismissPlanQuestions(state: RunState, nonce: string): RunState {
  if (!state.planQuestions || state.planQuestions.nonce !== nonce) return state;
  return { ...state, planQuestions: null };
}

/** Close an open approval card locally for the same reasons. */
export function dismissApproval(state: RunState, nonce: string): RunState {
  if (!state.approval || state.approval.nonce !== nonce) return state;
  return { ...state, approval: null };
}

/** Apply a batch of streamed events in order (the shell coalesces per frame). */
export function applyEvents(state: RunState, events: RunEvent[]): RunState {
  return events.reduce(applyEvent, state);
}

/** Mark the SSE connection state without an event round-trip. The first
 *  successful connection raises `everConnected`; a later drop marks connected
 *  false while keeping that flag so only a real reconnect shows the hint. */
export function withConnected(state: RunState, connected: boolean): RunState {
  if (connected) {
    if (state.connected && state.everConnected) return state;
    return { ...state, connected: true, everConnected: true };
  }
  return state.connected ? { ...state, connected: false } : state;
}

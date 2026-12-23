/** Mirror of `web/events.py` — the versioned SSE schema both sides share. */

export const SCHEMA_VERSION = 3;

export const ALL_KINDS = [
  "run_started",
  "phase",
  "message",
  "transcript",
  "loop",
  "checklist_tick",
  "compaction_start",
  "compaction_finish",
  "approval_required",
  "plan_questions",
  "run_paused",
  "run_stopped",
  "run_finished",
  "log",
] as const;

export type EventKind = (typeof ALL_KINDS)[number];

export interface RunEvent {
  v: number;
  type: EventKind;
  run_id: string;
  ts: number;
  /** Server-assigned monotonic per-run number (also the SSE `id` line); the
   *  server stamps every buffered event, so it double-duties as a dedup key. */
  seq?: number;
  [field: string]: unknown;
}

export function isEvent(data: unknown): data is RunEvent {
  if (typeof data !== "object" || data === null) return false;
  const record = data as Record<string, unknown>;
  if (record.v !== SCHEMA_VERSION) return false;
  if (!(ALL_KINDS as readonly string[]).includes(String(record.type))) return false;
  if (typeof record.run_id !== "string") return false;
  const ts = Number(record.ts);
  return Number.isFinite(ts);
}

export function parseEvent(raw: string): RunEvent | null {
  try {
    const data: unknown = JSON.parse(raw);
    return isEvent(data) ? data : null;
  } catch {
    return null;
  }
}

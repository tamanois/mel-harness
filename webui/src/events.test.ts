import { describe, expect, it } from "vitest";
import { isEvent, parseEvent, SCHEMA_VERSION } from "./events";

function ev(type: string, fields: Record<string, unknown> = {}) {
  return { v: SCHEMA_VERSION, type, run_id: "run-1", ts: 1, ...fields };
}

describe("isEvent", () => {
  it("accepts every known kind", () => {
    for (const kind of ["run_started", "phase", "message", "transcript", "loop", "checklist_tick", "compaction_start", "compaction_finish", "approval_required", "plan_questions", "run_paused", "run_stopped", "run_finished", "log"]) {
      expect(isEvent(ev(kind))).toBe(true);
    }
  });

  it("rejects a stale or missing version", () => {
    expect(isEvent({ ...ev("loop"), v: 0 })).toBe(false);
    expect(isEvent({ type: "loop", run_id: "r", ts: 1 })).toBe(false);
  });

  it("rejects an unknown kind and a missing run_id", () => {
    expect(isEvent(ev("nope"))).toBe(false);
    expect(isEvent({ v: SCHEMA_VERSION, type: "loop", ts: 1 })).toBe(false);
  });
});

describe("parseEvent", () => {
  it("round-trips a valid payload", () => {
    expect(parseEvent(JSON.stringify(ev("loop", { iteration: 3 })))?.iteration).toBe(3);
  });
  it("returns null for garbage", () => {
    expect(parseEvent("not json")).toBeNull();
    expect(parseEvent(JSON.stringify({ hello: "world" }))).toBeNull();
  });
});

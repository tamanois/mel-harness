import { describe, expect, it } from "vitest";
import type { RunEvent } from "./events";
import {
  applyEvent,
  applyEvents,
  dismissApproval,
  dismissPlanQuestions,
  hydrateRunState,
  initialRunState,
  phaseLabel,
  seedRunState,
  withConnected,
  MAX_LOGS,
  MAX_MESSAGES,
} from "./state";

function ev(type: string, fields: Record<string, unknown> = {}): RunEvent {
  return { v: 3, type, run_id: "run-1", ts: 1, ...fields } as RunEvent;
}

describe("seedRunState", () => {
  it("keeps the previous run's visible metrics until the new run reports", () => {
    const previous = {
      ...applyEvent(initialRunState(), ev("run_started", { task_id: "t-1", goal: "g" })),
      cumulative: { prompt_tokens: 600, completion_tokens: 400, total_tokens: 1000 },
      elapsedMs: 65000,
      iteration: 20,
      limit: 40,
      prefillTokPerSec: 800,
      decodeTokPerSec: 42,
      context: { tokens: 50000, limit: 200000, source: "provider" },
      compactions: 2,
      stepsTotal: 5,
      stepsDone: 3,
      nextText: "next step",
    };
    const seeded = seedRunState(previous);
    expect(seeded.metricsFromPrevious).toBe(true);
    expect(seeded.status).toBe("starting");
    expect(seeded.cumulative.total_tokens).toBe(1000);
    expect(seeded.elapsedMs).toBe(65000);
    expect(seeded.iteration).toBe(20);
    expect(seeded.prefillTokPerSec).toBe(800);
    expect(seeded.decodeTokPerSec).toBe(42);
    expect(seeded.stepsDone).toBe(3);
    const fresh = applyEvent(seeded, ev("loop", { iteration: 1, cumulative_usage: { total_tokens: 50 } }));
    expect(fresh.metricsFromPrevious).toBe(false);
    expect(fresh.cumulative.total_tokens).toBe(50);
    expect(fresh.iteration).toBe(1);
  });

  it("starts clean without a previous state and clears the flag at run_finished", () => {
    expect(seedRunState(null).metricsFromPrevious).toBe(false);
    const seeded = seedRunState({ ...initialRunState(), prefillTokPerSec: 500 });
    expect(seeded.metricsFromPrevious).toBe(true);
    const finished = applyEvent(seeded, ev("run_finished", { status: "completed" }));
    expect(finished.metricsFromPrevious).toBe(false);
  });
});

describe("applyEvent", () => {
  it("starts a run with its goal and task", () => {
    const state = applyEvent(initialRunState(), ev("run_started", { task_id: "t-1", goal: "do it" }));
    expect(state.status).toBe("running");
    expect(state.taskId).toBe("t-1");
    expect(state.goal).toBe("do it");
    expect(state.runId).toBe("run-1");
  });

  it("overwrites cumulative usage from a loop (no double add)", () => {
    let state = applyEvent(initialRunState(), ev("loop", { iteration: 1, cumulative_usage: { total_tokens: 100 } }));
    state = applyEvent(state, ev("loop", { iteration: 2, cumulative_usage: { total_tokens: 250 } }));
    expect(state.cumulative.total_tokens).toBe(250);
    expect(state.iteration).toBe(2);
  });

  it("reaches terminal states with final text and error", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(state, ev("run_finished", { status: "failed", error: "boom", text: "" }));
    expect(state.status).toBe("failed");
    expect(state.error).toBe("boom");
  });

  it("counts compactions on finish events", () => {
    let state = applyEvent(initialRunState(), ev("compaction_finish", { before: 100, after: 50 }));
    expect(state.compactions).toBe(1);
  });

  it("tracks the current phase and its active hint text", () => {
    let state = applyEvent(
      initialRunState(),
      ev("phase", { label: "plan", status: "started", text: "waiting for your answers" }),
    );
    expect(state.phase).toEqual({
      label: "plan",
      status: "started",
      text: "waiting for your answers",
    });
    state = applyEvent(
      state,
      ev("phase", { label: "goal", status: "completed", text: "huge final plan" }),
    );
    // Completed phase text is not kept: it can be the whole plan document.
    expect(state.phase).toEqual({ label: "goal", status: "completed" });
  });

  it("maps active phases to friendly labels", () => {
    expect(phaseLabel({ label: "plan", status: "started" })).toBe("planning");
    expect(
      phaseLabel({ label: "plan", status: "started", text: "waiting for your answers" }),
    ).toBe("waiting for answers");
    expect(
      phaseLabel({ label: "plan", status: "started", text: "refining the plan with your answers" }),
    ).toBe("refining plan");
    expect(phaseLabel({ label: "goal", status: "started" })).toBe("running");
    expect(phaseLabel({ label: "task-review", status: "started" })).toBe("reviewing");
    expect(phaseLabel({ label: "plan", status: "completed" })).toBe("plan completed");
    expect(phaseLabel(null)).toBe("");
  });

  it("keeps the measured context from a loop event", () => {
    let state = applyEvent(
      initialRunState(),
      ev("loop", { context_tokens: 65_000, context_limit: 200_000, context_source: "provider" }),
    );
    expect(state.context).toEqual({ tokens: 65_000, limit: 200_000, source: "provider" });
    // A loop without the fields leaves the last measurement standing.
    state = applyEvent(state, ev("loop", { iteration: 2 }));
    expect(state.context?.tokens).toBe(65_000);
  });

  it("carries the next step text on a checklist tick", () => {
    const state = applyEvent(
      initialRunState(),
      ev("checklist_tick", { steps_total: 4, steps_done: 1, next_text: "write the tests" }),
    );
    expect(state.stepsDone).toBe(1);
    expect(state.nextText).toBe("write the tests");
  });

  it("opens an approval card and clears it on the resolved marker", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(
      state,
      ev("approval_required", {
        nonce: "abc123",
        command: "rm -rf /tmp/x",
        purpose: "clean up",
        cwd: "/tmp",
        narration: "removing the scratch dir",
        risk: "RISKY",
        justification: "deletes a directory",
        on_timeout: "deny",
        timeout_seconds: 300,
      }),
    );
    expect(state.approval).toEqual({
      nonce: "abc123",
      command: "rm -rf /tmp/x",
      purpose: "clean up",
      cwd: "/tmp",
      narration: "removing the scratch dir",
      risk: "RISKY",
      justification: "deletes a directory",
      onTimeout: "deny",
      timeoutSeconds: 300,
      expiresAt: 0,
    });
    state = applyEvent(state, ev("approval_required", { nonce: "abc123", decision: "approved", resolved: true }));
    expect(state.approval).toBeNull();
    expect(state.resolvedApprovals).toEqual([{ nonce: "abc123", decision: "approved" }]);
  });

  it("ignores a resolved marker for a card that is not open", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(state, ev("approval_required", { nonce: "gone", decision: "denied", resolved: true }));
    expect(state.approval).toBeNull();
    expect(state.resolvedApprovals).toEqual([{ nonce: "gone", decision: "denied" }]);
  });

  it("records the compaction detail from the finish snapshot", () => {
    const state = applyEvent(
      initialRunState(),
      ev("compaction_finish", {
        before: 118_000,
        after: 42_000,
        source: "provider",
        limit: 200_000,
        ratio: 0.59,
        elapsed_ms: 12_300,
        checkpoint: "progress: 3 of 5 steps",
      }),
    );
    expect(state.lastCompaction).toEqual({
      before: 118_000,
      after: 42_000,
      source: "provider",
      limit: 200_000,
      ratio: 0.59,
      elapsedMs: 12_300,
      checkpoint: "progress: 3 of 5 steps",
    });
  });

  it("adopts the task id and closes an open card when the run finishes", () => {
    let state = applyEvent(initialRunState(), ev("run_started", { task_id: "t-9" }));
    state = applyEvent(state, ev("approval_required", { nonce: "n1", command: "ls" }));
    state = applyEvent(state, ev("run_finished", { status: "completed", task_id: "t-9", text: "done" }));
    expect(state.taskId).toBe("t-9");
    expect(state.approval).toBeNull();
    expect(state.finalText).toBe("done");
  });

  it("returns a paused run to running when the next loop lands", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(state, ev("run_paused"));
    expect(state.status).toBe("paused");
    state = applyEvent(state, ev("loop", { iteration: 3 }));
    expect(state.status).toBe("running");
  });

  it("never revives a terminal status from a late loop", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(state, ev("run_finished", { status: "stopped" }));
    state = applyEvent(state, ev("loop", { iteration: 4 }));
    expect(state.status).toBe("stopped");
  });

  it("appends live transcript messages with their metadata", () => {
    let state = applyEvent(
      initialRunState(),
      ev("transcript", { role: "assistant", content: "hello", meta: { kind: "task_review" }, ts: 7 }),
    );
    state = applyEvent(state, ev("transcript", { role: "tool", content: "result", tool_call_id: "c1", ts: 8 }));
    expect(state.messages).toHaveLength(2);
    expect(state.messages[0]).toMatchObject({ role: "assistant", content: "hello", run_id: "run-1", ts: 7 });
    expect(state.messages[0]?.meta).toEqual({ kind: "task_review" });
    expect(state.messages[1]?.tool_call_id).toBe("c1");
  });

  it("caps the live message list", () => {
    let state = initialRunState();
    for (let i = 0; i < MAX_MESSAGES + 25; i++) {
      state = applyEvent(state, ev("transcript", { role: "user", content: `m${i}`, ts: i }));
    }
    expect(state.messages).toHaveLength(MAX_MESSAGES);
    expect(state.messages.at(-1)?.content).toBe(`m${MAX_MESSAGES + 24}`);
    expect(state.messages[0]?.content).toBe("m25");
  });

  it("appends log lines and caps the ring", () => {
    let state = applyEvent(
      initialRunState(),
      ev("log", { level: "WARNING", text: "careful", logger: "web.runner", ts: 3 }),
    );
    expect(state.logs).toEqual([{ level: "WARNING", text: "careful", logger: "web.runner", ts: 3 }]);
    for (let i = 0; i < MAX_LOGS + 10; i++) {
      state = applyEvent(state, ev("log", { level: "INFO", text: `l${i}`, ts: i }));
    }
    expect(state.logs).toHaveLength(MAX_LOGS);
    expect(state.logs.at(-1)?.text).toBe(`l${MAX_LOGS + 9}`);
  });

  it("carries the tok/s metrics onto the finished state", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(
      state,
      ev("run_finished", { status: "completed", prefill_tokens_per_second: 812.5, decode_tokens_per_second: 43.2 }),
    );
    expect(state.prefillTokPerSec).toBe(812.5);
    expect(state.decodeTokPerSec).toBe(43.2);
  });

  it("withConnected is idempotent and only marks reconnection after a first connect", () => {
    const state = initialRunState();
    expect(state.everConnected).toBe(false);
    expect(withConnected(state, false)).toBe(state);
    const live = withConnected(state, true);
    expect(live.connected).toBe(true);
    expect(live.everConnected).toBe(true);
    expect(withConnected(live, true)).toBe(live);
    const dropped = withConnected(live, false);
    expect(dropped.connected).toBe(false);
    expect(dropped.everConnected).toBe(true);
  });

  it("opens and clears the interactive-plan question card", () => {
    let state = applyEvent(
      initialRunState(),
      ev("plan_questions", {
        nonce: "q1",
        timeout_seconds: 120,
        expires_at: 1_900_000_000,
        questions: [
          {
            question: "Which format?",
            options: [
              { text: "Markdown", recommended: true },
              { text: "CSV", recommended: false },
            ],
          },
        ],
      }),
    );
    expect(state.planQuestions).toEqual({
      nonce: "q1",
      timeoutSeconds: 120,
      expiresAt: 1_900_000_000,
      questions: [
        {
          question: "Which format?",
          options: [
            { text: "Markdown", recommended: true },
            { text: "CSV", recommended: false },
          ],
        },
      ],
    });
    // A local dismiss (answer POST succeeded / card timed out) closes it too.
    expect(dismissPlanQuestions(state, "other")).toBe(state);
    expect(dismissPlanQuestions(state, "q1").planQuestions).toBeNull();
    state = applyEvent(state, ev("plan_questions", { nonce: "q1", resolved: true, answers: [] }));
    expect(state.planQuestions).toBeNull();
  });

  it("dismisses an approval card locally and applies event batches in order", () => {
    let state = initialRunState();
    state = applyEvent(state, ev("run_started", { task_id: "t-1" }));
    state = applyEvents(state, [
      ev("approval_required", { nonce: "a1", command: "ls", timeout_seconds: 10, expires_at: 99 }),
      ev("transcript", { role: "assistant", content: "hello" }),
    ]);
    expect(state.approval?.expiresAt).toBe(99);
    expect(state.messages).toHaveLength(1);
    expect(dismissApproval(state, "nope")).toBe(state);
    expect(dismissApproval(state, "a1").approval).toBeNull();
  });
});

describe("hydrateRunState", () => {
  it("rebuilds a terminal run summary for the status strip", () => {
    const state = hydrateRunState("t-1", {
      run_id: "run-1",
      status: "completed",
      elapsed_ms: 4200,
      iteration: 3,
      cumulative_usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
      steps_done: 1,
      steps_total: 2,
    });
    expect(state).toMatchObject({
      status: "completed",
      runId: "run-1",
      taskId: "t-1",
      elapsedMs: 4200,
      iteration: 3,
      stepsDone: 1,
      stepsTotal: 2,
      messages: [],
      hydrated: true,
    });
    expect(state?.cumulative.total_tokens).toBe(120);
  });

  it("carries the persisted phase into the hydrated state", () => {
    const state = hydrateRunState("t-1", {
      run_id: "run-1",
      status: "completed",
      phase: { label: "plan", status: "completed" },
    });
    expect(state?.phase).toEqual({ label: "plan", status: "completed" });
  });

  it("maps an aborted run to stopped and an idle task to no state", () => {
    expect(hydrateRunState("t-1", { status: "aborted" })?.status).toBe("stopped");
    expect(hydrateRunState("t-1", { status: "idle" })).toBeNull();
  });
});

describe("run-wide accounting and stop settling", () => {
  it("uses the run-wide elapsed and context facts from a loop event", () => {
    const state = applyEvent(
      initialRunState(),
      ev("loop", {
        iteration: 3,
        run_elapsed_ms: 93_000,
        total_elapsed_ms: 5_000,
        context_messages: 42,
        run_tool_calls_made: 7,
        tool_calls_made: 2,
        cumulative_usage: { total_tokens: 519_729 },
      }),
    );
    expect(state.elapsedMs).toBe(93_000);
    expect(state.contextMessages).toBe(42);
    expect(state.toolCallsMade).toBe(7);
    expect(state.cumulative.total_tokens).toBe(519_729);
  });

  it("falls back to the loop-local elapsed when no run total is sent", () => {
    const state = applyEvent(initialRunState(), ev("loop", { total_elapsed_ms: 5_000 }));
    expect(state.elapsedMs).toBe(5_000);
  });

  it("run_stopped clears any open question or approval card", () => {
    let state = applyEvent(initialRunState(), ev("run_started"));
    state = applyEvent(
      state,
      ev("plan_questions", {
        nonce: "q1",
        questions: [{ question: "Which?", options: [{ text: "A", recommended: true }] }],
        timeout_seconds: 120,
      }),
    );
    expect(state.planQuestions?.nonce).toBe("q1");
    state = applyEvent(state, ev("run_stopped"));
    expect(state.status).toBe("stopped");
    expect(state.planQuestions).toBeNull();
    expect(state.approval).toBeNull();
  });

  it("run_finished keeps the run-wide iteration, tool calls and totals", () => {
    const state = applyEvent(
      initialRunState(),
      ev("run_finished", {
        status: "completed",
        iterations: 19,
        tool_calls_made: 40,
        elapsed_ms: 120_000,
        usage: { total_tokens: 500_000 },
      }),
    );
    expect(state.status).toBe("completed");
    expect(state.iteration).toBe(19);
    expect(state.toolCallsMade).toBe(40);
    expect(state.elapsedMs).toBe(120_000);
    expect(state.cumulative.total_tokens).toBe(500_000);
  });
});

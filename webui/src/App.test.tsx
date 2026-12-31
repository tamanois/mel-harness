import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";

const api = vi.hoisted(() => {
  const state = {
    onEvent: (_ev: unknown) => undefined as void,
    onFinish: () => undefined as void,
    live: true,
    serverMessages: [] as unknown[],
    tasks: [] as unknown[],
    taskTotal: 0,
    hasMore: false,
    transcripts: {} as Record<string, unknown[]>,
    created: [] as unknown[][],
    injected: [] as unknown[][],
    stopped: [] as string[],
    listCalls: 0,
    transcriptCalls: [] as Array<Record<string, unknown>>,
    /** When set, `getTaskStatus` waits for it before answering. */
    statusGate: null as Promise<void> | null,
    /** When set, `createRun` waits for it before resolving. */
    createGate: null as Promise<void> | null,
  };
  return { state };
});

vi.mock("./api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./api")>();
  return {
    ...actual,
    getAuthToken: () => "",
    setAuthToken: () => undefined,
    getHealth: async () => ({ ok: true, model_configured: true }),
    getSettingsSurface: async () => ({ fields: [], groups: [], overlay_path: "", overlay_active: false }),
    listTasks: async (limit = 8, offset = 0) => {
      api.state.listCalls += 1;
      return {
        tasks: [...api.state.tasks],
        total: api.state.taskTotal || api.state.tasks.length,
        offset,
        limit,
        has_more: api.state.hasMore,
      };
    },
    uploadAttachment: async (file: File) => ({
      upload_id: "a000000000001",
      name: file.name,
      size: file.size,
      kind: "text",
    }),
    createRun: async (...args: unknown[]) => {
      api.state.created.push(args);
      if (api.state.createGate) await api.state.createGate;
      return { worker_id: "w1" };
    },
    injectMessage: async (...args: unknown[]) => {
      api.state.injected.push(args);
      return { ok: true };
    },
    stopRun: async (id: string) => {
      api.state.stopped.push(id);
      return { ok: true };
    },
    pauseRun: async () => ({ ok: true }),
    resumeRun: async () => ({ ok: true }),
    deleteTask: async () => ({ ok: true, task_id: "T", stopped_runs: 0 }),
    getTaskRun: async () =>
      api.state.live
        ? { worker_id: "w1", task_id: "T", alive: true, done: false, events: 0 }
        : null,
    getTaskStatus: async () => {
      if (api.state.statusGate) await api.state.statusGate;
      return {
        task_id: "T",
        run_id: "r1",
        status: "completed",
        elapsed_ms: 10,
        iteration: 1,
        cumulative_usage: {},
        steps_done: 0,
        steps_total: 0,
        plan_file: "",
        plan_state: "",
      };
    },
    getTaskTranscript: async (
      taskId: string,
      options: { limit?: number; before?: string } = {},
    ) => {
      api.state.transcriptCalls.push({ taskId, ...options });
      const all = [...(api.state.transcripts[taskId] ?? api.state.serverMessages)];
      const limit = options.limit ?? 2000;
      let end = all.length;
      if (options.before) {
        const parsed = Number(options.before.split(":")[1]);
        if (Number.isFinite(parsed)) end = parsed;
      }
      const start = Math.max(0, end - limit);
      return {
        task_id: taskId,
        messages: all.slice(start, end),
        runs: [],
        legacy: false,
        has_more: start > 0,
        next_before: start > 0 ? `idx:${start}` : "",
        truncated: start > 0,
      };
    },
    streamRun: (_id: string, handlers: typeof api.state) => {
      api.state.onEvent = handlers.onEvent as (ev: unknown) => void;
      api.state.onFinish = handlers.onFinish as () => void;
      return new AbortController();
    },
  };
});

function ev(type: string, fields: Record<string, unknown> = {}) {
  return { v: 3, type, run_id: "r1", ts: 1, ...fields };
}

const userMessage = { role: "user", content: "Salut", run_id: "r1" };
const assistantMessage = { role: "assistant", content: "Salut Joel !", run_id: "r1" };

describe("App message sending", () => {
  beforeEach(() => {
    window.location.hash = "#/";
    api.state.onEvent = () => undefined;
    api.state.onFinish = () => undefined;
    api.state.live = true;
    api.state.serverMessages = [];
    api.state.tasks = [];
    api.state.transcripts = {};
    api.state.created = [];
    api.state.injected = [];
    api.state.stopped = [];
    api.state.listCalls = 0;
    api.state.taskTotal = 0;
    api.state.hasMore = false;
    api.state.statusGate = null;
    api.state.createGate = null;
  });

  it("forwards the uploaded attachment ids with the message", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.upload(
      screen.getByTestId("composer-file-input"),
      new File(["hello"], "notes.md", { type: "text/markdown" }),
    );
    await waitFor(() =>
      expect(screen.getByTestId("composer-attachment")).toHaveAttribute("data-state", "ready"),
    );
    await user.type(screen.getByLabelText("Message"), "read the notes");
    await user.click(screen.getByTestId("composer-submit"));
    await waitFor(() => expect(api.state.created).toHaveLength(1));
    const call = api.state.created[0];
    expect(call[0]).toBe("read the notes");
    expect(call[4]).toEqual(["a000000000001"]);
  });

  it("forwards attachment ids when injecting into a live run", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "first goal");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "first goal" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await user.upload(
      screen.getByTestId("composer-file-input"),
      new File(["hello"], "notes.md", { type: "text/markdown" }),
    );
    await waitFor(() =>
      expect(screen.getByTestId("composer-attachment")).toHaveAttribute("data-state", "ready"),
    );
    await user.type(screen.getByLabelText("Message"), "more context");
    await user.click(screen.getByTestId("composer-submit"));
    await waitFor(() => expect(api.state.injected).toHaveLength(1));
    expect(api.state.injected[0][0]).toBe("w1");
    expect(api.state.injected[0][1]).toBe("more context");
    expect(api.state.injected[0][2]).toEqual(["a000000000001"]);
  });

  it("clears the pending bubble for an attached turn whose content carries the note", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.upload(
      screen.getByTestId("composer-file-input"),
      new File(["hello"], "notes.md", { type: "text/markdown" }),
    );
    await waitFor(() =>
      expect(screen.getByTestId("composer-attachment")).toHaveAttribute("data-state", "ready"),
    );
    await user.type(screen.getByLabelText("Message"), "read the notes");
    await user.click(screen.getByTestId("composer-submit"));
    // The optimistic bubble shows the typed text and its chip.
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("read the notes")).toHaveLength(1),
    );
    const journaled = {
      role: "user",
      content:
        "read the notes\n\nAttached files (saved inside the workspace):\n- `.task/uploads/notes.md` (5 B, text) — read it as needed.",
      meta: {
        user_text: "read the notes",
        attachments: [{ name: "notes.md", path: ".task/uploads/notes.md", size: 5, kind: "text" }],
      },
      run_id: "r1",
    };
    api.state.serverMessages = [journaled];
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "read the notes" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(
        ev("transcript", { role: "user", content: journaled.content, meta: journaled.meta }),
      );
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed" }));
    });
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("read the notes")).toHaveLength(1),
    );
    // The bubble shows the chip and the typed text — never the pointer note.
    expect(screen.getByTestId("bubble-attachment")).toHaveTextContent("notes.md");
    expect(screen.queryByText(/Attached files \(saved inside the workspace\)/)).toBeNull();
  });

  it("shows a sent message once after the run completes", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "Salut");
    await user.click(screen.getByTestId("composer-submit"));
    await waitFor(() => expect(screen.getByLabelText("Message")).toBeInTheDocument());

    api.state.serverMessages = [userMessage];
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "Salut" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "user", content: "Salut" }));
    });
    await act(async () => {
      api.state.serverMessages = [userMessage, assistantMessage];
      api.state.onEvent(ev("transcript", { role: "assistant", content: "Salut Joel !" }));
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed" }));
    });

    await waitFor(() => expect(screen.getByText("Salut Joel !")).toBeInTheDocument());
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("Salut")).toHaveLength(1),
    );
  });

  it("does not duplicate when the previous task had the same message", async () => {
    api.state.tasks = [
      {
        task_id: "T0",
        goal: "Salut",
        created_at: "2026-12-22T12:00:00",
        updated_at: "2026-12-22T12:05:00",
        latest_run: "r0",
        plan_file: "",
        active_worker_id: "",
      },
    ];
    api.state.transcripts = {
      T0: [
        { role: "user", content: "Salut", run_id: "r0" },
        { role: "assistant", content: "Salut Joel !", run_id: "r0" },
      ],
      T: [
        { role: "user", content: "Salut", run_id: "r1" },
        { role: "assistant", content: "Salut Joel !", run_id: "r1" },
      ],
    };
    api.state.live = false;
    const user = userEvent.setup();
    render(<App />);
    await waitFor(() => expect(screen.getByTestId("task-row")).toBeInTheDocument());
    await user.click(screen.getByTestId("task-row"));
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T0"));
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("Salut")).toHaveLength(1),
    );
    await user.click(screen.getByTestId("new-task"));
    await waitFor(() => expect(window.location.hash).toBe("#/"));
    await user.type(screen.getByLabelText("Message"), "Salut");
    api.state.serverMessages = [];
    api.state.live = true;
    await user.click(screen.getByTestId("composer-submit"));

    api.state.serverMessages = [{ role: "user", content: "Salut", run_id: "r1" }];
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "Salut" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "user", content: "Salut" }));
    });
    await act(async () => {
      api.state.serverMessages = [
        { role: "user", content: "Salut", run_id: "r1" },
        { role: "assistant", content: "Salut Joel !", run_id: "r1" },
      ];
      api.state.onEvent(ev("transcript", { role: "assistant", content: "Salut Joel !" }));
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed" }));
    });

    await waitFor(() => expect(screen.getByText("Salut Joel !")).toBeInTheDocument());
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("Salut")).toHaveLength(1),
    );
  });

  it("clears the pending bubble when a resumed run completes", async () => {
    const user = userEvent.setup();
    render(<App />);
    // First run creates the task.
    await user.type(screen.getByLabelText("Message"), "first goal");
    await user.click(screen.getByTestId("composer-submit"));
    api.state.serverMessages = [{ role: "user", content: "first goal", run_id: "r0" }];
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "first goal" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "user", content: "first goal" }));
    });
    api.state.serverMessages = [
      { role: "user", content: "first goal", run_id: "r0" },
      { role: "assistant", content: "done one", run_id: "r0" },
    ];
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "assistant", content: "done one" }));
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed" }));
    });
    await waitFor(() => expect(screen.getByText("done one")).toBeInTheDocument());

    // Follow-up (resumed) run on the same task.
    api.state.live = true;
    await user.type(screen.getByLabelText("Message"), "second goal");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "second goal" }));
    });
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "user", content: "second goal" }));
    });
    api.state.serverMessages = [
      { role: "user", content: "first goal", run_id: "r0" },
      { role: "assistant", content: "done one", run_id: "r0" },
      { role: "user", content: "second goal", run_id: "r1" },
      { role: "assistant", content: "done two", run_id: "r1" },
    ];
    await act(async () => {
      api.state.onEvent(ev("transcript", { role: "assistant", content: "done two" }));
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed" }));
    });
    await waitFor(() => expect(screen.getByText("done two")).toBeInTheDocument());
    await waitFor(() =>
      expect(within(screen.getByTestId("message-list")).getAllByText("second goal")).toHaveLength(1),
    );
  });
});

describe("App optimistic sending and carried metrics", () => {
  beforeEach(() => {
    window.location.hash = "#/";
    api.state.onEvent = () => undefined;
    api.state.onFinish = () => undefined;
    api.state.live = true;
    api.state.serverMessages = [];
    api.state.tasks = [];
    api.state.taskTotal = 0;
    api.state.hasMore = false;
    api.state.transcripts = {};
    api.state.created = [];
    api.state.injected = [];
    api.state.stopped = [];
    api.state.listCalls = 0;
    api.state.createGate = null;
  });

  it("clears the composer and shows working dots before createRun resolves", async () => {
    let finish: () => void = () => undefined;
    api.state.createGate = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const user = userEvent.setup();
    render(<App />);
    const box = screen.getByLabelText("Message");
    await user.type(box, "first goal");
    await user.click(screen.getByTestId("composer-submit"));
    expect(box).toHaveValue("");
    expect(within(screen.getByTestId("message-list")).getByText("first goal")).toBeInTheDocument();
    expect(screen.getByTestId("working-indicator")).toBeInTheDocument();
    expect(screen.queryByTestId("working-offline")).toBeNull();
    expect(screen.getByTestId("composer-stop")).toBeInTheDocument();
    await act(async () => {
      finish();
    });
    await waitFor(() => expect(api.state.created).toHaveLength(1));
  });

  it("queues a second message while the first create is in flight", async () => {
    let finish: () => void = () => undefined;
    api.state.createGate = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const user = userEvent.setup();
    render(<App />);
    const box = screen.getByLabelText("Message");
    await user.type(box, "first");
    await user.click(screen.getByTestId("composer-submit"));
    await user.type(box, "second");
    await user.click(screen.getByTestId("composer-submit"));
    expect(api.state.created).toHaveLength(1);
    const list = screen.getByTestId("message-list");
    expect(within(list).getByText("first")).toBeInTheDocument();
    expect(within(list).getByText("second")).toBeInTheDocument();
    await act(async () => {
      finish();
    });
    await waitFor(() => expect(api.state.injected).toHaveLength(1));
    expect(api.state.injected[0][0]).toBe("w1");
    expect(api.state.injected[0][1]).toBe("second");
  });

  it("applies a Stop clicked during an optimistic create once the worker attaches", async () => {
    let finish: () => void = () => undefined;
    api.state.createGate = new Promise<void>((resolve) => {
      finish = resolve;
    });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "first goal");
    await user.click(screen.getByTestId("composer-submit"));
    await user.click(screen.getByTestId("composer-stop"));
    expect(api.state.stopped).toHaveLength(0);
    expect(screen.getByTestId("composer-note")).toBeInTheDocument();
    await act(async () => {
      finish();
    });
    await waitFor(() => expect(api.state.stopped).toEqual(["w1"]));
  });

  it("keeps the previous run metrics visible while a follow-up starts", async () => {
    const user = userEvent.setup();
    render(<App />);
    const box = screen.getByLabelText("Message");
    await user.type(box, "first goal");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "first goal" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("loop", { iteration: 20, cumulative_usage: { total_tokens: 1000 } }));
    });
    await act(async () => {
      api.state.live = false;
      api.state.onEvent(
        ev("run_finished", {
          task_id: "T",
          status: "completed",
          usage: { total_tokens: 1000 },
          iterations: 20,
          elapsed_ms: 65000,
          prefill_tokens_per_second: 800,
          decode_tokens_per_second: 40,
        }),
      );
    });
    await waitFor(() =>
      expect(screen.getByTestId("status-tokens")).toHaveTextContent("1000 total tok"),
    );
    expect(screen.getByTestId("status-speed")).toHaveTextContent("prefill 800/s");

    api.state.live = true;
    let finish: () => void = () => undefined;
    api.state.createGate = new Promise<void>((resolve) => {
      finish = resolve;
    });
    await user.type(box, "second goal");
    await user.click(screen.getByTestId("composer-submit"));
    expect(screen.getByTestId("status-tokens")).toHaveTextContent("1000 total tok");
    expect(screen.getByTestId("status-speed")).toHaveTextContent("prefill 800/s");
    expect(screen.getByTestId("status-strip")).toHaveAttribute("data-carried", "true");
    await act(async () => {
      finish();
    });
    // The attached run is seeded from the same task's previous snapshot too.
    expect(screen.getByTestId("status-tokens")).toHaveTextContent("1000 total tok");
  });

  it("refreshes a live sidebar silently without flashing See more loading", async () => {
    api.state.tasks = [
      {
        task_id: "T0",
        goal: "live task",
        created_at: "2026-12-22T12:00:00",
        updated_at: "2026-12-22T12:05:00",
        latest_run: "r0",
        plan_file: "",
        active_worker_id: "w0",
        status: "running",
        activity: "goal",
      },
    ];
    api.state.taskTotal = 20;
    api.state.hasMore = true;
    const callbacks: Array<() => void> = [];
    const intervalSpy = vi.spyOn(window, "setInterval").mockImplementation((handler) => {
      if (typeof handler === "function") callbacks.push(handler as () => void);
      return 1 as unknown as ReturnType<typeof window.setInterval>;
    });
    const clearSpy = vi.spyOn(window, "clearInterval").mockImplementation(() => undefined);
    try {
      render(<App />);
      const seeMore = await screen.findByTestId("see-more");
      expect(seeMore).toHaveTextContent("See more (19)");
      expect(seeMore).not.toBeDisabled();
      await waitFor(() => expect(callbacks.length).toBeGreaterThan(0));
      const before = api.state.listCalls;
      act(() => {
        callbacks.forEach((callback) => callback());
      });
      await waitFor(() => expect(api.state.listCalls).toBeGreaterThan(before));
      await waitFor(() =>
        expect(screen.getByTestId("see-more")).toHaveTextContent("See more (19)"),
      );
      expect(screen.getByTestId("see-more")).not.toBeDisabled();
    } finally {
      intervalSpy.mockRestore();
      clearSpy.mockRestore();
    }
  });
});

describe("App stop settling and browser notifications", () => {
  beforeEach(() => {
    window.location.hash = "#/";
    api.state.onEvent = () => undefined;
    api.state.onFinish = () => undefined;
    api.state.live = true;
    api.state.serverMessages = [];
    api.state.tasks = [];
    api.state.transcripts = {};
    localStorage.clear();
  });

  it("settles the stopping state when the stream closes without a terminal event", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "Salut");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "Salut" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await user.click(screen.getByTestId("composer-stop"));
    await waitFor(() => expect(screen.getByTestId("composer-note")).toBeInTheDocument());

    // The worker was killed before it could emit run_finished: the stream closes.
    await act(async () => {
      api.state.live = false;
      api.state.onFinish();
    });
    await waitFor(() => expect(screen.queryByTestId("composer-note")).toBeNull());
    await waitFor(() => expect(screen.queryByTestId("composer-stop")).toBeNull());
  });

  it("notifies the browser once when a live run completes while the tab is hidden", async () => {
    const notifications: Array<{ title: string; body?: string }> = [];
    class FakeNotification {
      static permission = "granted";
      static requestPermission = vi.fn().mockResolvedValue("granted");
      constructor(title: string, options?: NotificationOptions) {
        notifications.push({ title, body: options?.body });
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    localStorage.setItem("webui.browserNotify", "true");
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "Salut");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "Salut" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed", text: "all done" }));
    });
    await waitFor(() => expect(notifications).toHaveLength(1));
    expect(notifications[0]).toEqual({ title: "Task completed", body: "all done" });

    Object.defineProperty(document, "hidden", { value: false, configurable: true });
    vi.unstubAllGlobals();
  });

  it("loads the newest transcript page on open and prepends older pages", async () => {
    const history = Array.from({ length: 35 }, (_, index) => ({
      role: index % 2 === 0 ? "user" : "assistant",
      content: `m${index}`,
      run_id: "r1",
    }));
    api.state.transcripts["T-long"] = history;
    api.state.live = false;
    api.state.transcriptCalls = [];
    window.location.hash = "#/tasks/T-long";
    // Keep the list taller than the viewport so paging waits for the scroll/click.
    const heightDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "scrollHeight");
    const clientDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "clientHeight");
    Object.defineProperty(Element.prototype, "scrollHeight", { configurable: true, value: 1200 });
    Object.defineProperty(Element.prototype, "clientHeight", { configurable: true, value: 400 });
    try {
      const user = userEvent.setup();
      render(<App />);
      await waitFor(() => expect(screen.getByText("m34")).toBeInTheDocument());
      // Only the last 30 messages (m5..m34) are loaded by default.
      expect(screen.queryByText("m4")).toBeNull();
      expect(api.state.transcriptCalls[0]).toMatchObject({ taskId: "T-long", limit: 30 });

      await user.click(screen.getByTestId("load-earlier"));
      await waitFor(() => expect(screen.getByText("m0")).toBeInTheDocument());
      const olderCall = api.state.transcriptCalls.find((call) => Boolean(call.before));
      expect(olderCall).toMatchObject({
        taskId: "T-long",
        limit: 30,
        before: "idx:5",
      });
      expect(screen.queryByTestId("load-earlier")).toBeNull();
    } finally {
      if (heightDescriptor) Object.defineProperty(Element.prototype, "scrollHeight", heightDescriptor);
      else Reflect.deleteProperty(Element.prototype, "scrollHeight");
      if (clientDescriptor) Object.defineProperty(Element.prototype, "clientHeight", clientDescriptor);
      else Reflect.deleteProperty(Element.prototype, "clientHeight");
    }
  });

  it("keeps an older page that loaded before the saved status hydrated", async () => {
    const history = Array.from({ length: 35 }, (_, index) => ({
      role: index % 2 === 0 ? "user" : "assistant",
      content: `m${index}`,
      run_id: "r1",
    }));
    api.state.transcripts["T-long"] = history;
    api.state.live = false;
    api.state.transcriptCalls = [];
    let releaseStatus: () => void = () => undefined;
    api.state.statusGate = new Promise<void>((resolve) => {
      releaseStatus = resolve;
    });
    window.location.hash = "#/tasks/T-long";
    const heightDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "scrollHeight");
    const clientDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "clientHeight");
    Object.defineProperty(Element.prototype, "scrollHeight", { configurable: true, value: 1200 });
    Object.defineProperty(Element.prototype, "clientHeight", { configurable: true, value: 400 });
    try {
      const user = userEvent.setup();
      render(<App />);
      await waitFor(() => expect(screen.getByText("m34")).toBeInTheDocument());
      await user.click(screen.getByTestId("load-earlier"));
      await waitFor(() => expect(screen.getByText("m0")).toBeInTheDocument());

      // The saved status resolves late (slow link): the already loaded window
      // must survive the hydration instead of being replaced by one page.
      api.state.statusGate = null;
      await act(async () => {
        releaseStatus();
        await Promise.resolve();
      });
      // Give the hydration's follow-up effects every chance to run.
      await waitFor(() => expect(screen.getByTestId("status-strip")).toBeInTheDocument());
      expect(screen.getByText("m0")).toBeInTheDocument();
      expect(screen.getByText("m34")).toBeInTheDocument();
      expect(api.state.transcriptCalls.filter((call) => !call.before)).toHaveLength(1);
    } finally {
      api.state.statusGate = null;
      if (heightDescriptor) Object.defineProperty(Element.prototype, "scrollHeight", heightDescriptor);
      else Reflect.deleteProperty(Element.prototype, "scrollHeight");
      if (clientDescriptor) Object.defineProperty(Element.prototype, "clientHeight", clientDescriptor);
      else Reflect.deleteProperty(Element.prototype, "clientHeight");
    }
  });

  it("keeps paged-back history when a live run finishes", async () => {
    const history = Array.from({ length: 35 }, (_, index) => ({
      role: index % 2 === 0 ? "user" : "assistant",
      content: `m${index}`,
      run_id: "r0",
    }));
    api.state.transcripts["T-long"] = history;
    api.state.live = true;
    api.state.transcriptCalls = [];
    window.location.hash = "#/tasks/T-long";
    const heightDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "scrollHeight");
    const clientDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "clientHeight");
    Object.defineProperty(Element.prototype, "scrollHeight", { configurable: true, value: 1200 });
    Object.defineProperty(Element.prototype, "clientHeight", { configurable: true, value: 400 });
    try {
      const user = userEvent.setup();
      render(<App />);
      await waitFor(() => expect(screen.getByText("m34")).toBeInTheDocument());
      await user.click(screen.getByTestId("load-earlier"));
      await waitFor(() => expect(screen.getByText("m0")).toBeInTheDocument());

      await act(async () => {
        api.state.onEvent(ev("run_started", { task_id: "T-long", goal: "follow-up" }));
      });
      await act(async () => {
        api.state.onEvent(ev("transcript", { role: "user", content: "follow-up" }));
      });
      await act(async () => {
        api.state.onEvent(ev("transcript", { role: "assistant", content: "live answer" }));
      });
      await act(async () => {
        api.state.onEvent(ev("run_finished", { task_id: "T-long", status: "completed" }));
      });

      await waitFor(() => expect(screen.getByText("live answer")).toBeInTheDocument());
      // The paged-back top stays on screen beside the finished run's answer.
      expect(screen.getByText("m0")).toBeInTheDocument();
      expect(screen.getByText("m34")).toBeInTheDocument();
      expect(api.state.transcriptCalls.filter((call) => !call.before)).toHaveLength(1);
    } finally {
      if (heightDescriptor) Object.defineProperty(Element.prototype, "scrollHeight", heightDescriptor);
      else Reflect.deleteProperty(Element.prototype, "scrollHeight");
      if (clientDescriptor) Object.defineProperty(Element.prototype, "clientHeight", clientDescriptor);
      else Reflect.deleteProperty(Element.prototype, "clientHeight");
    }
  });

  it("does not notify when the preference is off", async () => {
    const notifications: string[] = [];
    class FakeNotification {
      static permission = "granted";
      constructor(title: string) {
        notifications.push(title);
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText("Message"), "Salut");
    await user.click(screen.getByTestId("composer-submit"));
    await act(async () => {
      api.state.onEvent(ev("run_started", { task_id: "T", goal: "Salut" }));
    });
    await waitFor(() => expect(window.location.hash).toBe("#/tasks/T"));
    await act(async () => {
      api.state.onEvent(ev("run_finished", { task_id: "T", status: "completed", text: "all done" }));
    });
    expect(notifications).toEqual([]);
    Object.defineProperty(document, "hidden", { value: false, configurable: true });
    vi.unstubAllGlobals();
  });
});

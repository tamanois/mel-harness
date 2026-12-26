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
    transcripts: {} as Record<string, unknown[]>,
    created: [] as unknown[][],
    injected: [] as unknown[][],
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
    listTasks: async () => ({
      tasks: [...api.state.tasks],
      total: api.state.tasks.length,
      offset: 0,
      limit: 8,
      has_more: false,
    }),
    uploadAttachment: async (file: File) => ({
      upload_id: "a000000000001",
      name: file.name,
      size: file.size,
      kind: "text",
    }),
    createRun: async (...args: unknown[]) => {
      api.state.created.push(args);
      return { worker_id: "w1" };
    },
    injectMessage: async (...args: unknown[]) => {
      api.state.injected.push(args);
      return { ok: true };
    },
    stopRun: async () => ({ ok: true }),
    pauseRun: async () => ({ ok: true }),
    resumeRun: async () => ({ ok: true }),
    deleteTask: async () => ({ ok: true, task_id: "T", stopped_runs: 0 }),
    getTaskRun: async () =>
      api.state.live
        ? { worker_id: "w1", task_id: "T", alive: true, done: false, events: 0 }
        : null,
    getTaskStatus: async () => ({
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
    }),
    getTaskTranscript: async (taskId: string) => ({
      task_id: taskId,
      messages: [...(api.state.transcripts[taskId] ?? api.state.serverMessages)],
      runs: [],
      legacy: false,
      truncated: false,
    }),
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

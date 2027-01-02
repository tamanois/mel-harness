import { act } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApprovalCard } from "./components/ApprovalCard";
import { Composer } from "./components/Composer";
import { ContextPanel } from "./components/ContextPanel";
import { PlanQuestionsCard } from "./components/PlanQuestionsCard";
import { WorkingIndicator } from "./components/WorkingIndicator";
import { DisplayToggles, ToolVisibilityFields } from "./components/DisplayToggles";
import { Menu } from "./components/Menu";
import { MessageList, type ChatMessage } from "./components/MessageList";
import { PlanPanel } from "./components/PlanPanel";
import { StatusStrip } from "./components/StatusStrip";
import { TaskDrawer } from "./components/TaskDrawer";
import { TaskSidebar } from "./components/TaskSidebar";
import { ToolActivityCard, summarizeArgs } from "./components/ToolActivityCard";
import { WorkspacePanel } from "./components/WorkspacePanel";
import { initialRunState, type ApprovalCard as Card, type RunState } from "./state";
import { getToolVisibility, setToolVisibility } from "./toolVisibility";
import { setRunOptions } from "./runOptions";
import { SettingsPage } from "./components/SettingsPage";
import {
  getSettingsSurface,
  patchSettings,
  getPlan,
  getTaskContext,
  listFiles,
  readFile,
  downloadFile,
  fetchInlineFile,
  type SettingsField,
  type SettingsSurface,
} from "./api";
import { saveBlob } from "./download";

vi.mock("./api", () => ({
  getSettingsSurface: vi.fn(),
  patchSettings: vi.fn(),
  getPlan: vi.fn(),
  getTaskContext: vi.fn(),
  listFiles: vi.fn(),
  readFile: vi.fn(),
  downloadFile: vi.fn(),
  fetchInlineFile: vi.fn(),
}));

vi.mock("./download", () => ({
  saveBlob: vi.fn(),
}));

/** One fixture field; `over` overrides any descriptor key. */
function settingsField(name: string, over: Partial<SettingsField> = {}): SettingsField {
  return {
    name,
    label: name,
    kind: "text",
    group: "Model",
    section: "",
    options: [],
    option_help: {},
    help: `help for ${name}`,
    common: true,
    restart: false,
    nullable: false,
    min: null,
    max: null,
    step: null,
    source: "default",
    value: "",
    value_set: false,
    ...over,
  };
}

function settingsSurfaceFixture(): SettingsSurface {
  return {
    fields: [
      settingsField("model_name", { label: "Model name", section: "Connection" }),
      settingsField("enable_thinking", {
        kind: "bool",
        section: "Generation",
        nullable: true,
        value: true,
        value_set: true,
      }),
      settingsField("llm_agent_plan_mode", {
        kind: "choice",
        group: "Agent",
        section: "Autonomy",
        options: ["off", "only", "auto"],
        option_help: { off: "No plan.", auto: "Write a plan, then execute it." },
        value: "off",
      }),
      settingsField("llm_agent_exec_mode", {
        kind: "choice",
        group: "Agent",
        section: "Autonomy",
        options: ["disabled", "review", "dangerous"],
        option_help: {
          disabled: "No command tool.",
          review: "asks a reviewer agent",
          dangerous: "skips approval",
        },
        value: "review",
      }),
      settingsField("llm_agent_task_reviewer_mode", {
        kind: "choice",
        group: "Agent",
        section: "Autonomy",
        options: ["off", "review", "fix"],
        option_help: { off: "No audit.", review: "Read-only review." },
        value: "off",
      }),
      settingsField("web_port", {
        kind: "int",
        group: "Server",
        section: "Binding",
        common: false,
        min: 1,
        max: 65535,
        value: 8300,
        restart: true,
      }),
    ],
    groups: ["Model", "Agent", "Server"],
    overlay_path: ".web-settings.json",
    overlay_active: false,
  };
}

beforeEach(() => {
  localStorage.clear();
  setRunOptions({});
  setToolVisibility({ showCalls: true, showArgs: false, showResults: false });
});

afterEach(() => {
  cleanup();
});

/** Make ``matchMedia`` report a coarse (touch) primary pointer; returns a restore. */
function stubTouchKeyboard(): () => void {
  const original = window.matchMedia;
  window.matchMedia = ((query: string) =>
    ({
      matches: query === "(pointer: coarse)",
      media: query,
      onchange: null,
      addListener: () => undefined,
      removeListener: () => undefined,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      dispatchEvent: () => false,
    }) as unknown as MediaQueryList) as typeof window.matchMedia;
  return () => {
    window.matchMedia = original;
  };
}

describe("Composer", () => {
  it("creates a task from a fresh draft", async () => {
    const onSubmit = vi.fn();
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "  do the thing  ");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onSubmit).toHaveBeenCalledWith("do the thing", {}, []);
    expect(box).toHaveValue("");
  });

  it("injects text into a running run without creating one", async () => {
    const onSubmit = vi.fn();
    const onInject = vi.fn();
    render(
      <Composer mode="inject" running onSubmit={onSubmit} onInject={onInject} onStop={vi.fn()} />,
    );
    await userEvent.type(screen.getByLabelText("Message"), "more context");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onInject).toHaveBeenCalledWith("more context", []);
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("renders a separate icon-only Stop button while running", async () => {
    const onStop = vi.fn();
    render(
      <Composer mode="inject" running onSubmit={vi.fn()} onInject={vi.fn()} onStop={onStop} />,
    );
    const stop = screen.getByTestId("composer-stop");
    expect(stop).toHaveAttribute("aria-label", "Stop");
    expect(stop).toHaveTextContent("");
    expect(screen.getByTestId("composer-submit")).toHaveAttribute("aria-label", "Send");
    expect(screen.getByTestId("composer-submit")).toHaveTextContent("");
    await userEvent.click(stop);
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("hides Stop when idle and ignores Enter in an empty box", async () => {
    const onStop = vi.fn();
    const onSubmit = vi.fn();
    const { rerender } = render(
      <Composer mode="inject" onSubmit={onSubmit} onInject={vi.fn()} onStop={onStop} />,
    );
    expect(screen.queryByTestId("composer-stop")).toBeNull();
    const box = screen.getByLabelText("Message");
    await userEvent.click(box);
    await userEvent.type(box, "{Enter}");
    expect(onSubmit).not.toHaveBeenCalled();
    rerender(
      <Composer mode="inject" running onSubmit={onSubmit} onInject={vi.fn()} onStop={onStop} />,
    );
    await userEvent.click(box);
    await userEvent.type(box, "{Enter}");
    expect(onStop).not.toHaveBeenCalled();
  });

  it("Enter sends and Shift+Enter does not", async () => {
    const onSubmit = vi.fn();
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "line one{Shift>}{Enter}{/Shift}two");
    expect(onSubmit).not.toHaveBeenCalled();
    await userEvent.type(box, "{Enter}");
    expect(onSubmit).toHaveBeenCalledWith("line one\ntwo", {}, []);
  });

  it("touch keyboards get a newline from Enter and send through the button", async () => {
    const restore = stubTouchKeyboard();
    try {
      const onSubmit = vi.fn();
      render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
      const box = screen.getByLabelText("Message");
      await userEvent.type(box, "line one{Enter}two");
      expect(onSubmit).not.toHaveBeenCalled();
      expect(box).toHaveValue("line one\ntwo");
      await userEvent.click(screen.getByTestId("composer-submit"));
      expect(onSubmit).toHaveBeenCalledWith("line one\ntwo", {}, []);
    } finally {
      restore();
    }
  });

  it("does not send while an IME is composing", () => {
    const onSubmit = vi.fn();
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    fireEvent.change(box, { target: { value: "にほん" } });
    fireEvent.keyDown(box, { key: "Enter", isComposing: true });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("disables the send button without text when not running", () => {
    render(<Composer mode="resume" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    expect(screen.getByTestId("composer-submit")).toBeDisabled();
  });

  it("clears immediately and stays ready while the send is in flight", async () => {
    let finish: () => void = () => undefined;
    const onSubmit = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    );
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "do it");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(box).toHaveValue("");
    // The next message can be typed and sent before the first request resolves.
    await userEvent.type(box, "next");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onSubmit).toHaveBeenCalledTimes(2);
    expect(box).toHaveValue("");
    await act(async () => {
      finish();
    });
  });

  it("keeps the draft when sending fails", async () => {
    const onSubmit = vi.fn().mockRejectedValue(new Error("offline"));
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "keep me");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(box).toHaveValue("keep me");
    expect(screen.getByTestId("composer-submit")).not.toBeDisabled();
  });

  it("submits once even when two click events fire before the next render", async () => {
    let finish: () => void = () => undefined;
    const onSubmit = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    );
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "once");
    const button = screen.getByTestId("composer-submit");
    // Two triggers in the same task: the state update has not flushed yet.
    act(() => {
      button.click();
      button.click();
    });
    expect(onSubmit).toHaveBeenCalledTimes(1);
    await act(async () => {
      finish();
    });
  });
});

describe("ToolActivityCard", () => {
  const call = { id: "c1", name: "exec_command", args: JSON.stringify({ command: "ls -la", purpose: "inspect the files" }) };

  it("summarizes the most informative argument", () => {
    expect(summarizeArgs(JSON.stringify({ purpose: "inspect" }))).toBe("inspect");
    expect(summarizeArgs(JSON.stringify({ query: "weather" }))).toBe("weather");
    expect(summarizeArgs("plain text")).toBe("plain text");
    expect(summarizeArgs(undefined)).toBe("");
  });

  it("hides arguments and results by default and reveals them via toggles", async () => {
    render(<ToolActivityCard call={call} result='{"ok": true}' />);
    expect(screen.getByTestId("tool-card-name")).toHaveTextContent("exec_command");
    expect(screen.getByTestId("tool-card-summary")).toHaveTextContent("inspect the files");
    expect(screen.queryByTestId("tool-card-args")).toBeNull();
    expect(screen.queryByTestId("tool-card-result")).toBeNull();

    act(() => setToolVisibility({ showArgs: true, showResults: true }));
    expect(screen.getByTestId("tool-card-args")).toHaveTextContent("ls -la");
    expect(screen.getByTestId("tool-card-result")).toHaveTextContent("ok");

    // The global toggles persist.
    expect(getToolVisibility()).toEqual({ showCalls: true, showArgs: true, showResults: true });
  });

  it("the details button expands even with the toggles off", async () => {
    render(<ToolActivityCard call={{ id: "c2", name: "read_file", args: "{}" }} />);
    expect(screen.queryByTestId("tool-card-args")).toBeNull();
    await userEvent.click(screen.getByTestId("tool-card-toggle"));
    expect(screen.getByTestId("tool-card-args")).toBeInTheDocument();
    expect(screen.getByTestId("tool-card-result")).toHaveTextContent("running…");
  });
});

describe("MessageList paging", () => {
  const heightDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "scrollHeight");
  const clientDescriptor = Object.getOwnPropertyDescriptor(Element.prototype, "clientHeight");
  beforeEach(() => {
    // Make the list taller than the viewport so auto-fill does not fire on mount.
    Object.defineProperty(Element.prototype, "scrollHeight", { configurable: true, value: 1200 });
    Object.defineProperty(Element.prototype, "clientHeight", { configurable: true, value: 400 });
  });
  afterEach(() => {
    if (heightDescriptor) Object.defineProperty(Element.prototype, "scrollHeight", heightDescriptor);
    else Reflect.deleteProperty(Element.prototype, "scrollHeight");
    if (clientDescriptor) Object.defineProperty(Element.prototype, "clientHeight", clientDescriptor);
    else Reflect.deleteProperty(Element.prototype, "clientHeight");
  });
  const page: Omit<ChatMessage, "key">[] = [
    { role: "user", content: "loaded turn", runId: "r1" },
    { role: "assistant", content: "loaded answer", runId: "r1" },
  ];

  it("shows bubble skeletons while the first page loads", () => {
    render(<MessageList messages={[]} loading />);
    expect(screen.getByTestId("message-skeleton")).toBeInTheDocument();
    expect(screen.queryByTestId("chat-empty")).toBeNull();
  });

  it("shows an earlier-page control and a loader while it fetches", async () => {
    const onLoadOlder = vi.fn();
    const { rerender } = render(
      <MessageList messages={page} hasOlder onLoadOlder={onLoadOlder} />,
    );
    await userEvent.click(screen.getByTestId("load-earlier"));
    expect(onLoadOlder).toHaveBeenCalledTimes(1);
    rerender(<MessageList messages={page} hasOlder loadingOlder onLoadOlder={onLoadOlder} />);
    expect(screen.getByTestId("loading-older")).toBeInTheDocument();
    expect(screen.getByTestId("loading-older")).toHaveTextContent(
      "loading earlier messages…",
    );
    expect(screen.queryByTestId("message-skeleton")).toBeNull();
    expect(screen.queryByTestId("load-earlier")).toBeNull();
  });

  it("requests older messages when the person scrolls up near the top", () => {
    const onLoadOlder = vi.fn();
    render(<MessageList messages={page} hasOlder onLoadOlder={onLoadOlder} />);
    const scroller = screen.getByTestId("chat-scroll");
    // Moving down (or starting from the top) never asks for history...
    scroller.scrollTop = 10;
    fireEvent.scroll(scroller);
    expect(onLoadOlder).not.toHaveBeenCalled();
    // ...but scrolling back up into the top threshold does.
    scroller.scrollTop = 600;
    fireEvent.scroll(scroller);
    scroller.scrollTop = 10;
    fireEvent.scroll(scroller);
    expect(onLoadOlder).toHaveBeenCalledTimes(1);
  });

  it("does not pull older pages when the initial bottom jump scrolls through the top", () => {
    const onLoadOlder = vi.fn();
    render(<MessageList messages={page} hasOlder onLoadOlder={onLoadOlder} />);
    const scroller = screen.getByTestId("chat-scroll");
    // The instant follow to the bottom moves down from 0: no upward trigger.
    scroller.scrollTop = 0;
    fireEvent.scroll(scroller);
    scroller.scrollTop = 1100;
    fireEvent.scroll(scroller);
    expect(onLoadOlder).not.toHaveBeenCalled();
  });

  it("never asks for older messages when there is no older history", () => {
    const onLoadOlder = vi.fn();
    render(<MessageList messages={page} onLoadOlder={onLoadOlder} />);
    const scroller = screen.getByTestId("chat-scroll");
    scroller.scrollTop = 0;
    fireEvent.scroll(scroller);
    expect(onLoadOlder).not.toHaveBeenCalled();
  });

  it("keeps the reading position and does not jump down when an older page prepends", () => {
    let height = 1200;
    Object.defineProperty(Element.prototype, "scrollHeight", {
      configurable: true,
      get: () => height,
    });
    const onLoadOlder = vi.fn();
    const older: Omit<ChatMessage, "key">[] = [
      { role: "user", content: "older question", runId: "r0" },
      { role: "assistant", content: "older answer", runId: "r0" },
    ];
    const scrollSpy = vi.spyOn(Element.prototype, "scrollIntoView");
    const { rerender } = render(
      <MessageList messages={page} hasOlder onLoadOlder={onLoadOlder} />,
    );
    scrollSpy.mockClear();
    const scroller = screen.getByTestId("chat-scroll");
    // Scroll up to the top: the anchor is captured at scrollTop 0.
    scroller.scrollTop = 600;
    fireEvent.scroll(scroller);
    scroller.scrollTop = 0;
    fireEvent.scroll(scroller);
    expect(onLoadOlder).toHaveBeenCalledTimes(1);

    height = 1500; // the prepended page added 300px
    rerender(<MessageList messages={[...older, ...page]} onLoadOlder={onLoadOlder} />);
    // The former top message stays put (0 + 300), and nothing jumped to the bottom.
    expect(scroller.scrollTop).toBe(300);
    expect(scrollSpy).not.toHaveBeenCalled();
    scrollSpy.mockRestore();
  });
});

describe("MessageList", () => {
  const messages: Omit<ChatMessage, "key">[] = [
    { role: "user", content: "do the thing", runId: "r1" },
    {
      role: "assistant",
      content: "on it",
      tool_calls: [{ id: "c1", function: { name: "exec_command", arguments: '{"command":"ls"}' } }],
      runId: "r1",
    },
    { role: "tool", content: "file1 file2", tool_call_id: "c1", runId: "r1" },
    { role: "assistant", content: "**done**", runId: "r1" },
  ];

  it("renders user and assistant bubbles with the tool result paired in", () => {
    render(<MessageList messages={messages} />);
    expect(screen.getByText("do the thing")).toBeInTheDocument();
    expect(screen.getByTestId("tool-card-name")).toHaveTextContent("exec_command");
    // Results are hidden by default; the pair is wired, so expanding shows it.
    expect(screen.queryByTestId("tool-card-result")).toBeNull();
  });

  it("renders a run divider when the run id changes", () => {
    render(
      <MessageList
        messages={[
          ...messages,
          { role: "user", content: "again", runId: "r2" },
        ]}
      />,
    );
    expect(screen.getByTestId("run-divider")).toBeInTheDocument();
  });

  it("hides the resume orientation entry completely", () => {
    render(
      <MessageList
        messages={[
          { role: "user", content: "you were working on...", runId: "r1", meta: { kind: "orientation" } },
          { role: "user", content: "the visible goal", runId: "r1" },
        ]}
      />,
    );
    expect(screen.queryByTestId("orientation-block")).toBeNull();
    expect(screen.queryByText(/context restored from the previous session/)).toBeNull();
    expect(screen.queryByText("you were working on...")).toBeNull();
    expect(screen.getByText("the visible goal")).toBeInTheDocument();
  });

  it("hides a legacy orientation entry that carries no meta tag", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content: "You are resuming task `t-1` from an earlier run. The workspace may already contain completed work.",
            runId: "r1",
          },
        ]}
      />,
    );
    expect(screen.queryByTestId("orientation-block")).toBeNull();
    expect(screen.queryByText(/context restored/)).toBeNull();
  });

  it("shows the empty state", () => {
    render(<MessageList messages={[]} />);
    expect(screen.getByTestId("chat-empty")).toBeInTheDocument();
  });

  it("renders an attached user turn as the typed text plus chips, not the pointer note", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content:
              "read the notes\n\nAttached files (saved inside the workspace):\n- `.task/uploads/notes.md` (5 B, text) — read it as needed.",
            runId: "r1",
            meta: {
              user_text: "read the notes",
              attachments: [
                { name: "notes.md", path: ".task/uploads/notes.md", size: 5, kind: "text" },
              ],
            },
          },
        ]}
      />,
    );
    expect(screen.getByTestId("bubble-text")).toHaveTextContent(/^read the notes$/);
    expect(screen.queryByText(/Attached files/)).toBeNull();
    expect(screen.queryByText(/read it as needed/)).toBeNull();
    expect(screen.getByTestId("bubble-attachment")).toHaveTextContent("notes.md");
  });

  it("renders an attachment-only turn as chips alone", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content:
              "Attached files (saved inside the workspace):\n- `.task/uploads/plot.png` (2 B, image) — inspect with describe_image.",
            runId: "r1",
            meta: {
              user_text: "",
              attachments: [
                { name: "plot.png", path: ".task/uploads/plot.png", size: 2, kind: "image" },
              ],
            },
          },
        ]}
      />,
    );
    expect(screen.queryByTestId("bubble-text")).toBeNull();
    expect(screen.getByTestId("bubble-attachment")).toHaveTextContent("plot.png");
  });

  it("falls back to the content for an older attached turn without typed text", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content:
              "old turn\n\nAttached files (saved inside the workspace):\n- `.task/uploads/old.md` (1 B, text) — read it as needed.",
            runId: "r1",
            meta: {
              attachments: [
                { name: "old.md", path: ".task/uploads/old.md", size: 1, kind: "text" },
              ],
            },
          },
        ]}
      />,
    );
    expect(screen.getByTestId("bubble-text")).toHaveTextContent(
      /Attached files \(saved inside the workspace\)/,
    );
    expect(screen.getByTestId("bubble-attachment")).toHaveTextContent("old.md");
  });

  it("renders an internal notice as a centered warning card, not a user bubble", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content: "[tool-loop guard] the same cycle repeated",
            runId: "r1",
            meta: { kind: "notice", subtype: "guard", label: "guard" },
          },
        ]}
      />,
    );
    const notice = screen.getByTestId("notice-block");
    expect(notice).toHaveTextContent("the same cycle repeated");
    expect(notice).toHaveAttribute("data-notice", "guard");
    expect(screen.queryByTestId("bubble-text")).toBeNull();
  });

  it("folds a legacy guard message into the notice styling too", () => {
    render(
      <MessageList
        messages={[
          {
            role: "user",
            content: "[tool-loop guard] max_seconds was exceeded",
            runId: "r1",
          },
        ]}
      />,
    );
    expect(screen.getByTestId("notice-block")).toHaveAttribute("data-notice", "guard");
  });

  it("renders a failed run's error notice as an alert block", () => {
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "context length exceeded: 9000 > 6000",
            runId: "r1",
            meta: { kind: "run_error" },
          },
        ]}
      />,
    );
    expect(screen.getByTestId("run-error-block")).toHaveTextContent("run failed");
    expect(screen.getByTestId("run-error-text")).toHaveTextContent("context length exceeded");
  });

  it("renders the planner-written summary as a dedicated card", () => {
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "**Summary** covering every step and key decision.",
            runId: "r1",
            meta: { kind: "plan_summary", label: "planning summary" },
          },
        ]}
      />,
    );
    const summary = screen.getByTestId("plan-summary-block");
    expect(summary).toHaveTextContent("planning summary");
    expect(summary).toHaveTextContent("Summary covering every step and key decision");
    expect(summary).toHaveAttribute("data-kind", "plan_summary");
    expect(screen.queryByTestId("bubble-text")).toBeNull();
  });

  it("merges the plan document and its summary into one card", () => {
    render(
      <MessageList
        messages={[
          { role: "user", content: "plan it", runId: "r1" },
          {
            role: "assistant",
            content: "# Plan doc\n\n## Steps\n1. step A\n",
            runId: "r1",
            meta: { kind: "plan", attempt: "draft", final: true },
          },
          {
            role: "assistant",
            content: "**Summary** leads the card.",
            runId: "r1",
            meta: {
              kind: "plan_summary",
              revised: true,
              plan_file: ".task/plans/plan-1.md",
            },
          },
        ]}
      />,
    );
    expect(screen.getAllByTestId("plan-card")).toHaveLength(1);
    expect(screen.getByTestId("plan-card")).toHaveTextContent("plan · revised");
    expect(screen.getByTestId("plan-card")).toHaveTextContent(".task/plans/plan-1.md");
    expect(screen.getByTestId("plan-card-summary")).toHaveTextContent("Summary leads the card.");
    // The full plan stays available, collapsed behind the disclosure.
    const details = screen.getByTestId("plan-card-details");
    expect(details).not.toHaveAttribute("open");
    expect(screen.getByTestId("plan-card-text")).toHaveTextContent("step A");
    expect(screen.queryByTestId("plan-summary-block")).toBeNull();
  });

  it("opens the full plan on the newest card when there is no summary", () => {
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "# Plan\n\n## Steps\n1. only step\n",
            runId: "r1",
            meta: { kind: "plan", attempt: "draft", final: true },
          },
        ]}
      />,
    );
    expect(screen.getByTestId("plan-card-details")).toHaveAttribute("open");
    expect(screen.getByTestId("plan-card-text")).toHaveTextContent("only step");
  });

  it("hides the draft document and shows only the refined final one", () => {
    render(
      <MessageList
        messages={[
          { role: "assistant", content: "# Draft", runId: "r1", meta: { kind: "plan", attempt: "draft" } },
          {
            role: "assistant",
            content: "# Final plan",
            runId: "r1",
            meta: { kind: "plan", attempt: "refine", final: true },
          },
        ]}
      />,
    );
    expect(screen.getAllByTestId("plan-card")).toHaveLength(1);
    expect(screen.queryByText("Draft")).toBeNull();
    expect(screen.getByTestId("plan-card-text")).toHaveTextContent("Final plan");
  });

  it("hides the earlier document of a legacy two-document run", () => {
    render(
      <MessageList
        messages={[
          { role: "assistant", content: "# Old plan", runId: "r1", meta: { kind: "plan" } },
          { role: "assistant", content: "# New plan", runId: "r1", meta: { kind: "plan", final: true } },
        ]}
      />,
    );
    expect(screen.getAllByTestId("plan-card")).toHaveLength(1);
    expect(screen.queryByText("Old plan")).toBeNull();
    expect(screen.getByTestId("plan-card-text")).toHaveTextContent("New plan");
  });

  it("pairs the summary with the same-run plan document of another run", () => {
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "# Plan one",
            runId: "r1",
            meta: { kind: "plan", final: true },
          },
          {
            role: "assistant",
            content: "**Summary one** for run one.",
            runId: "r1",
            meta: { kind: "plan_summary" },
          },
          {
            role: "assistant",
            content: "# Plan two",
            runId: "r2",
            meta: { kind: "plan", final: true },
          },
        ]}
      />,
    );
    expect(screen.getAllByTestId("plan-card")).toHaveLength(2);
    // The summary of run one rides its own card, never twice in the timeline.
    expect(screen.getByTestId("plan-card-summary")).toHaveTextContent("Summary one");
    expect(screen.queryByTestId("plan-summary-block")).toBeNull();
  });
});

describe("PlanPanel", () => {
  const planText = "## Steps\n1. first step\n2. second step\n";

  it("renders the plan document as Markdown, not raw text", async () => {
    vi.mocked(getPlan).mockResolvedValue({
      task_id: "t-1",
      plan_file: ".task/plans/plan-x.md",
      plan_state: "",
      text: {
        path: ".task/plans/plan-x.md",
        content: planText,
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        truncated: false,
        size_bytes: planText.length,
        binary: false,
      },
      steps: [],
      done: 0,
      total: 0,
    });
    render(<PlanPanel taskId="t-1" refreshKey="1" />);
    const body = await screen.findByTestId("plan-text");
    expect(body.querySelector("h2")?.textContent).toBe("Steps");
    expect(body.querySelectorAll("ol li")).toHaveLength(2);
    expect(screen.queryByText("## Steps")).toBeNull();
    expect(screen.queryByTestId("plan-truncated")).toBeNull();
  });

  it("shows the truncation note when the document is cut", async () => {
    vi.mocked(getPlan).mockResolvedValue({
      task_id: "t-1",
      plan_file: ".task/plans/plan-x.md",
      plan_state: "",
      text: {
        path: ".task/plans/plan-x.md",
        content: "## Steps\n",
        start_line: 1,
        end_line: 1,
        total_lines: 40,
        truncated: true,
        size_bytes: 400,
        binary: false,
      },
      steps: [],
      done: 0,
      total: 0,
    });
    render(<PlanPanel taskId="t-1" refreshKey="1" />);
    expect(await screen.findByTestId("plan-truncated")).toHaveTextContent("1–1 of 40");
  });
});

describe("WorkspacePanel", () => {
  function fileListing() {
    vi.mocked(listFiles).mockResolvedValue({
      path: ".",
      entries: [
        { path: "notes.txt", type: "file" },
        { path: "plot.bin", type: "file" },
        { path: "photo.png", type: "file" },
        { path: "nested", type: "directory" },
      ],
      truncated: false,
    });
  }

  async function openFiles() {
    await userEvent.click(screen.getByText("files"));
  }

  it("offers a download icon per file but not per directory", async () => {
    fileListing();
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    expect(screen.getByTestId("workspace-download-notes.txt")).toBeInTheDocument();
    expect(screen.getByTestId("workspace-download-plot.bin")).toBeInTheDocument();
    expect(screen.queryByTestId("workspace-download-nested")).toBeNull();
  });

  it("downloads a file through the API and saves the blob", async () => {
    fileListing();
    vi.mocked(downloadFile).mockResolvedValue({ blob: new Blob(["data"]), filename: "notes.txt" });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-download-notes.txt"));
    expect(downloadFile).toHaveBeenCalledWith("t-1", "notes.txt");
    expect(saveBlob).toHaveBeenCalled();
    expect(screen.queryByTestId("workspace-error")).toBeNull();
  });

  it("reports a failed download", async () => {
    fileListing();
    vi.mocked(downloadFile).mockRejectedValue(new Error("too large to download"));
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-download-notes.txt"));
    expect(screen.getByTestId("workspace-error")).toHaveTextContent("too large to download");
  });

  it("opens a text file in the preview modal with its own download action", async () => {
    fileListing();
    vi.mocked(readFile).mockResolvedValue({
      path: "notes.txt",
      content: "alpha\nbeta",
      start_line: 1,
      end_line: 2,
      total_lines: 2,
      truncated: false,
      size_bytes: 9,
      binary: false,
    });
    vi.mocked(downloadFile).mockResolvedValue({ blob: new Blob(["alpha"]), filename: "notes.txt" });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-entry-notes.txt"));
    expect(await screen.findByTestId("file-preview-content")).toHaveTextContent("alpha");
    expect(screen.getByTestId("file-preview-path")).toHaveTextContent("notes.txt");
    expect(screen.queryByTestId("workspace-content")).toBeNull();
    await userEvent.click(screen.getByTestId("file-preview-download"));
    expect(downloadFile).toHaveBeenCalledWith("t-1", "notes.txt");
    await userEvent.click(screen.getByTestId("file-preview-close"));
    expect(screen.queryByTestId("file-preview-modal")).toBeNull();
  });

  it("shows a binary placeholder in the preview modal", async () => {
    fileListing();
    vi.mocked(readFile).mockResolvedValue({
      path: "plot.bin",
      content: "\u0000\u0001",
      start_line: 1,
      end_line: 1,
      total_lines: 1,
      truncated: false,
      size_bytes: 2,
      binary: true,
    });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-entry-plot.bin"));
    expect(await screen.findByTestId("file-preview-binary")).toHaveTextContent(
      "binary file — download to view",
    );
  });

  it("shows raster images in the preview modal through an inline blob", async () => {
    fileListing();
    vi.mocked(fetchInlineFile).mockResolvedValue(new Blob(["png"], { type: "image/png" }));
    const createObjectURL = vi.fn(() => "blob:preview-image");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { ...URL, createObjectURL, revokeObjectURL });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-entry-photo.png"));
    const image = await screen.findByTestId("file-preview-image");
    expect(fetchInlineFile).toHaveBeenCalledWith("t-1", "photo.png");
    expect(image).toHaveAttribute("src", "blob:preview-image");
    await userEvent.click(screen.getByTestId("file-preview-close"));
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:preview-image");
    vi.unstubAllGlobals();
  });

  it("closes the preview modal with Escape and the backdrop", async () => {
    fileListing();
    vi.mocked(readFile).mockResolvedValue({
      path: "notes.txt",
      content: "hello",
      start_line: 1,
      end_line: 1,
      total_lines: 1,
      truncated: false,
      size_bytes: 5,
      binary: false,
    });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    await userEvent.click(screen.getByTestId("workspace-entry-notes.txt"));
    expect(await screen.findByTestId("file-preview-modal")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByTestId("file-preview-modal")).toBeNull();
    await userEvent.click(screen.getByTestId("workspace-entry-notes.txt"));
    expect(await screen.findByTestId("file-preview-modal")).toBeInTheDocument();
    await userEvent.click(screen.getByTestId("file-preview-backdrop"));
    expect(screen.queryByTestId("file-preview-modal")).toBeNull();
  });

  it("hides dotfiles until the show-hidden toggle is on, and remembers it", async () => {
    localStorage.removeItem("webui.showHiddenFiles");
    vi.mocked(listFiles).mockResolvedValue({
      path: ".",
      entries: [
        { path: ".env", type: "file" },
        { path: "notes.txt", type: "file" },
      ],
      truncated: false,
    });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    expect(await screen.findByTestId("workspace-entry-notes.txt")).toBeInTheDocument();
    expect(screen.queryByTestId("workspace-entry-.env")).toBeNull();
    await userEvent.click(screen.getByTestId("workspace-show-hidden"));
    expect(screen.getByTestId("workspace-entry-.env")).toBeInTheDocument();
    expect(localStorage.getItem("webui.showHiddenFiles")).toBe("true");
    localStorage.removeItem("webui.showHiddenFiles");
  });

  it("explains when the directory only holds hidden files", async () => {
    localStorage.removeItem("webui.showHiddenFiles");
    vi.mocked(listFiles).mockResolvedValue({
      path: ".",
      entries: [{ path: ".env", type: "file" }],
      truncated: false,
    });
    render(<WorkspacePanel taskId="t-1" />);
    await openFiles();
    expect(await screen.findByTestId("workspace-hidden-hint")).toHaveTextContent(
      "1 hidden file",
    );
  });
});

describe("Menu", () => {
  it("marks radio items with aria-checked and selects directly", async () => {
    const onSelect = vi.fn();
    const onClose = vi.fn();
    render(
      <Menu
        items={[
          { label: "Theme: System", checked: false, onSelect },
          { label: "Theme: Dark", checked: true, onSelect },
          { label: "Plain", onSelect },
        ]}
        onClose={onClose}
      />,
    );
    const dark = screen.getByTestId("menu-item-Theme: Dark");
    expect(dark).toHaveAttribute("role", "menuitemradio");
    expect(dark).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("menu-item-Theme: System")).toHaveAttribute("aria-checked", "false");
    expect(screen.getByTestId("menu-item-Plain")).toHaveAttribute("role", "menuitem");
    await userEvent.click(dark);
    expect(onSelect).toHaveBeenCalled();
    expect(onClose).toHaveBeenCalled();
  });
});

describe("filenameFromDisposition", () => {
  it("prefers the UTF-8 filename, then the quoted one, then the path fallback", async () => {
    const { filenameFromDisposition } = await vi.importActual<typeof import("./api")>("./api");
    expect(
      filenameFromDisposition(
        "attachment; filename=\"plot.bin\"; filename*=UTF-8''rapport%20final.bin",
        "nested/plot.bin",
      ),
    ).toBe("rapport final.bin");
    expect(filenameFromDisposition('attachment; filename="notes.txt"', "notes.txt")).toBe(
      "notes.txt",
    );
    expect(filenameFromDisposition(null, "nested/notes.txt")).toBe("notes.txt");
  });
});

const card: Card = {
  nonce: "abc123",
  command: "rm -rf /tmp/scratch",
  purpose: "remove the scratch build directory",
  cwd: "/tmp",
  narration: "Cleaning up before the rebuild.",
  risk: "RISKY",
  justification: "Deletes a directory tree permanently.",
  onTimeout: "deny",
  timeoutSeconds: 300,
  expiresAt: 0,
};

describe("ApprovalCard", () => {
  it("shows the risk, command and the reviewer's justification", () => {
    render(<ApprovalCard card={card} onResolve={vi.fn()} />);
    expect(screen.getByTestId("approval-card")).toHaveAttribute("data-risk", "RISKY");
    expect(screen.getByTestId("approval-command")).toHaveTextContent("rm -rf /tmp/scratch");
    expect(screen.getByTestId("approval-purpose")).toHaveTextContent("scratch build directory");
  });

  it("sends the decision with the nonce", async () => {
    const onResolve = vi.fn().mockResolvedValue(undefined);
    render(<ApprovalCard card={card} onResolve={onResolve} />);
    await userEvent.click(screen.getByTestId("approval-approve"));
    expect(onResolve).toHaveBeenCalledWith("abc123", "approved");
  });

  it("a failing resolve stays quiet and re-enables the buttons", async () => {
    const onResolve = vi.fn().mockRejectedValue(new Error("unknown approval nonce"));
    render(<ApprovalCard card={card} onResolve={onResolve} />);
    await userEvent.click(screen.getByTestId("approval-deny"));
    expect(onResolve).toHaveBeenCalledWith("abc123", "denied");
    expect(screen.getByTestId("approval-approve")).not.toBeDisabled();
  });
});

describe("ContextPanel", () => {
  it("stays hidden without a measurement or a compaction", () => {
    const { container } = render(<ContextPanel context={null} lastCompaction={null} />);
    expect(container.firstChild).toBeNull();
  });

  it("renders the percentage bar and the compaction detail", () => {
    render(
      <ContextPanel
        context={{ tokens: 118_000, limit: 200_000, source: "provider" }}
        lastCompaction={{
          before: 118_000,
          after: 42_000,
          source: "provider",
          limit: 200_000,
          ratio: 0.59,
          elapsedMs: 12_300,
          checkpoint: "",
        }}
      />,
    );
    expect(screen.getByTestId("context-label")).toHaveTextContent("context 118k/200k (59% · provider)");
    expect(screen.getByTestId("context-fill")).toHaveStyle({ width: "59%" });
  });
});

describe("DisplayToggles", () => {
  it("edits the shared tool-visibility store from the header popover", async () => {
    render(<DisplayToggles />);
    await userEvent.click(screen.getByTestId("display-toggles"));
    await userEvent.click(screen.getByTestId("toggle-show-args"));
    expect(getToolVisibility().showArgs).toBe(true);
    expect(getToolVisibility().showResults).toBe(false);
    await userEvent.click(screen.getByTestId("toggle-show-results"));
    expect(getToolVisibility()).toEqual({ showCalls: true, showArgs: true, showResults: true });
    // Escape closes the popover.
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByTestId("display-popover")).toBeNull();
  });

  it("the settings fields share the same store", async () => {
    render(<ToolVisibilityFields />);
    await userEvent.click(screen.getByTestId("toggle-show-args"));
    expect(getToolVisibility().showArgs).toBe(true);
  });
});

describe("StatusStrip", () => {
  function stateWith(patch: Partial<RunState>): RunState {
    return { ...initialRunState(), status: "running", ...patch };
  }

  it("shows the friendly phase and the context percentage when known", () => {
    render(
      <StatusStrip
        state={stateWith({
          phase: { label: "goal", status: "started" },
          context: { tokens: 50_000, limit: 200_000, source: "provider" },
        })}
      />,
    );
    expect(screen.getByTestId("status-phase")).toHaveTextContent("running");
    expect(screen.getByTestId("status-context")).toHaveTextContent("ctx 25%");
  });

  it("the compact variant shows planning in the status chip and keeps tok/s", () => {
    render(
      <StatusStrip
        compact
        state={stateWith({
          phase: { label: "plan", status: "started" },
          prefillTokPerSec: 800,
        })}
      />,
    );
    expect(screen.queryByTestId("status-phase")).toBeNull();
    expect(screen.getByTestId("status-chip")).toHaveTextContent("planning");
    expect(screen.getByTestId("status-speed")).toHaveTextContent("prefill 800/s");
  });

  it("shows refining and waiting hints in the active phase", () => {
    const { rerender } = render(
      <StatusStrip
        compact
        state={stateWith({
          phase: {
            label: "plan",
            status: "started",
            text: "refining the plan with your answers",
          },
        })}
      />,
    );
    expect(screen.getByTestId("status-chip")).toHaveTextContent("refining plan");
    rerender(
      <StatusStrip
        compact
        state={stateWith({
          phase: { label: "plan", status: "started", text: "waiting for your answers" },
        })}
      />,
    );
    expect(screen.getByTestId("status-chip")).toHaveTextContent("waiting for answers");
  });

  it("keeps the running chip when a phase has completed but the run continues", () => {
    render(
      <StatusStrip
        compact
        state={stateWith({ phase: { label: "plan", status: "completed" } })}
      />,
    );
    expect(screen.getByTestId("status-chip")).toHaveTextContent("running");
  });

  it("hides the elapsed metric until an elapsed time is known", () => {
    render(<StatusStrip state={stateWith({ elapsedMs: null })} />);
    expect(screen.queryByTestId("status-elapsed")).toBeNull();
    expect(screen.queryByText("?")).toBeNull();
  });

  it("marks carried metrics from the previous run until new data arrives", () => {
    render(
      <StatusStrip
        compact
        state={stateWith({
          metricsFromPrevious: true,
          cumulative: { prompt_tokens: 600, completion_tokens: 400, total_tokens: 1000 },
          prefillTokPerSec: 800,
        })}
      />,
    );
    expect(screen.getByTestId("status-strip")).toHaveAttribute("data-carried", "true");
    expect(screen.getByTestId("status-tokens")).toHaveAttribute(
      "title",
      expect.stringContaining("previous run"),
    );
    expect(screen.getByTestId("status-speed")).toHaveAttribute(
      "title",
      expect.stringContaining("previous run"),
    );
  });

  it("a hydrated strip has no offline badge and no placeholder tokens", () => {
    render(
      <StatusStrip
        compact
        state={stateWith({ status: "completed", hydrated: true, connected: false })}
      />,
    );
    expect(screen.queryByTestId("status-offline")).toBeNull();
    expect(screen.queryByTestId("status-tokens")).toBeNull();
  });
});

describe("WorkingIndicator", () => {
  it("shows 'working' without a question mark before the first loop", () => {
    render(<WorkingIndicator state={{ ...initialRunState(), status: "running" }} />);
    expect(screen.getByTestId("working-label")).toHaveTextContent("working");
    expect(screen.queryByTestId("working-elapsed")).toBeNull();
    expect(screen.queryByTestId("working-offline")).toBeNull();
    expect(screen.queryByText("?")).toBeNull();
  });

  it("shows reconnecting only after a connected stream drops", () => {
    const state: RunState = { ...initialRunState(), status: "running" };
    const { rerender } = render(<WorkingIndicator state={state} />);
    expect(screen.queryByTestId("working-offline")).toBeNull();
    rerender(<WorkingIndicator state={{ ...state, connected: true, everConnected: true }} />);
    expect(screen.queryByTestId("working-offline")).toBeNull();
    rerender(<WorkingIndicator state={{ ...state, connected: false, everConnected: true }} />);
    expect(screen.getByTestId("working-offline")).toHaveTextContent("reconnecting…");
  });

  it("shows the active planning phase while the planner runs", () => {
    render(
      <WorkingIndicator
        state={{
          ...initialRunState(),
          status: "running",
          iteration: 2,
          phase: { label: "plan", status: "started" },
        }}
      />,
    );
    expect(screen.getByTestId("working-label")).toHaveTextContent("planning · turn 2");
  });

  it("shows the refinement hint and falls back to working for the goal phase", () => {
    const { rerender } = render(
      <WorkingIndicator
        state={{
          ...initialRunState(),
          status: "running",
          phase: {
            label: "plan",
            status: "started",
            text: "refining the plan with your answers",
          },
        }}
      />,
    );
    expect(screen.getByTestId("working-label")).toHaveTextContent("refining plan");
    rerender(
      <WorkingIndicator
        state={{
          ...initialRunState(),
          status: "running",
          phase: { label: "goal", status: "started" },
        }}
      />,
    );
    expect(screen.getByTestId("working-label")).toHaveTextContent("working");
  });
});

describe("PlanQuestionsCard", () => {
  const card = {
    nonce: "q-1",
    timeoutSeconds: 120,
    expiresAt: 0,
    questions: [
      {
        question: "Which format?",
        options: [
          { text: "Markdown", recommended: true },
          { text: "CSV", recommended: false },
        ],
      },
    ],
  };

  it("submits the chosen option with its source", async () => {
    const onResolve = vi.fn().mockResolvedValue(undefined);
    render(<PlanQuestionsCard card={card} onResolve={onResolve} />);
    await userEvent.click(screen.getByTestId("plan-option-0-CSV"));
    await userEvent.click(screen.getByTestId("plan-questions-submit"));
    expect(onResolve).toHaveBeenCalledWith("q-1", [
      { question: "Which format?", answer: "CSV", source: "option" },
    ]);
  });

  it("accepts a custom answer and the recommendations shortcut", async () => {
    const onResolve = vi.fn().mockResolvedValue(undefined);
    const first = render(<PlanQuestionsCard card={card} onResolve={onResolve} />);
    await userEvent.type(screen.getByTestId("plan-custom-0"), "Parquet");
    await userEvent.click(screen.getByTestId("plan-questions-submit"));
    expect(onResolve).toHaveBeenLastCalledWith("q-1", [
      { question: "Which format?", answer: "Parquet", source: "custom" },
    ]);
    // A submitted card stays busy until the shell dismisses it; no second POST.
    expect(screen.getByTestId("plan-questions-submit")).toBeDisabled();
    await userEvent.click(screen.getByTestId("plan-questions-recommended"));
    expect(onResolve).toHaveBeenCalledTimes(1);
    first.unmount();
    render(<PlanQuestionsCard card={card} onResolve={onResolve} />);
    await userEvent.click(screen.getByTestId("plan-questions-recommended"));
    expect(onResolve).toHaveBeenLastCalledWith("q-1", [
      { question: "Which format?", answer: "Markdown", source: "recommended" },
    ]);
  });

  it("counts the auto-accept time down and hides itself at zero", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-28T10:00:00Z"));
    try {
      const expiresAt = Date.now() / 1000 + 65;
      render(
        <PlanQuestionsCard
          card={{ ...card, timeoutSeconds: 65, expiresAt }}
          onResolve={vi.fn()}
        />,
      );
      expect(screen.getByTestId("plan-questions-timeout")).toHaveTextContent("1:05");
      act(() => {
        vi.advanceTimersByTime(1000);
      });
      expect(screen.getByTestId("plan-questions-timeout")).toHaveTextContent("1:04");
      act(() => {
        vi.advanceTimersByTime(64_000);
      });
      expect(screen.queryByTestId("plan-questions-card")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows one numbered question at a time with working Back and Next", async () => {
    const multiCard = {
      nonce: "q-2",
      timeoutSeconds: 120,
      expiresAt: 0,
      questions: [
        {
          question: "Which format?",
          options: [
            { text: "Markdown", recommended: true },
            { text: "CSV", recommended: false },
          ],
        },
        {
          question: "Which target?",
          options: [
            { text: "README", recommended: true },
            { text: "WELCOME", recommended: false },
          ],
        },
      ],
    };
    const onResolve = vi.fn().mockResolvedValue(undefined);
    render(<PlanQuestionsCard card={multiCard} onResolve={onResolve} />);

    expect(screen.getByTestId("plan-question-counter")).toHaveTextContent("Question 1/2");
    expect(screen.getByTestId("plan-question-0")).toBeInTheDocument();
    expect(screen.getByTestId("plan-question-0")).toHaveTextContent("1.");
    expect(screen.getByTestId("plan-question-0")).toHaveTextContent("2.");
    expect(screen.queryByTestId("plan-question-1")).toBeNull();
    expect(screen.queryByTestId("plan-prev")).toBeNull();
    expect(screen.queryByTestId("plan-questions-submit")).toBeNull();

    await userEvent.click(screen.getByTestId("plan-option-0-CSV"));
    await userEvent.click(screen.getByTestId("plan-next"));
    expect(screen.getByTestId("plan-question-counter")).toHaveTextContent("Question 2/2");
    expect(screen.queryByTestId("plan-question-0")).toBeNull();
    expect(screen.getByTestId("plan-question-1")).toBeInTheDocument();
    expect(screen.queryByTestId("plan-next")).toBeNull();
    await userEvent.click(screen.getByTestId("plan-option-1-WELCOME"));

    await userEvent.click(screen.getByTestId("plan-prev"));
    expect(screen.getByTestId("plan-question-counter")).toHaveTextContent("Question 1/2");
    expect(screen.getByTestId("plan-option-0-CSV")).toBeChecked();
    await userEvent.click(screen.getByTestId("plan-next"));
    expect(screen.getByTestId("plan-option-1-WELCOME")).toBeChecked();
    await userEvent.click(screen.getByTestId("plan-questions-submit"));

    expect(onResolve).toHaveBeenCalledWith("q-2", [
      { question: "Which format?", answer: "CSV", source: "option" },
      { question: "Which target?", answer: "WELCOME", source: "option" },
    ]);
  });
});
describe("SettingsPage", () => {
  beforeEach(() => {
    vi.mocked(getSettingsSurface).mockResolvedValue(settingsSurfaceFixture());
    vi.mocked(patchSettings).mockResolvedValue({ ok: true, fields: [] });
    window.location.hash = "";
  });

  it("switches groups through the category nav", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    // The first group with fields is open.
    await screen.findByTestId("settings-input-model_name");
    await userEvent.click(screen.getByTestId("settings-nav-Agent"));
    expect(await screen.findByTestId("settings-input-llm_agent_exec_mode")).toBeInTheDocument();
    expect(screen.queryByTestId("settings-input-model_name")).toBeNull();
  });

  it("counts hidden advanced settings and reveals them on toggle", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    await screen.findByTestId("settings-nav-Server");
    await userEvent.click(screen.getByTestId("settings-nav-Server"));
    expect(screen.getByTestId("settings-advanced-count")).toHaveTextContent("1 advanced setting hidden");
    expect(screen.queryByTestId("settings-input-web_port")).toBeNull();
    await userEvent.click(screen.getByTestId("settings-advanced-toggle"));
    expect(screen.getByTestId("settings-input-web_port")).toBeInTheDocument();
  });

  it("expands the help tip and shows choice option explanations", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    await screen.findByTestId("settings-nav-Agent");
    await userEvent.click(screen.getByTestId("settings-nav-Agent"));
    expect(await screen.findByTestId("settings-help-llm_agent_exec_mode")).toBeInTheDocument();
    await userEvent.click(screen.getByTestId("settings-help-llm_agent_exec_mode"));
    expect(screen.getByTestId("settings-help-body-llm_agent_exec_mode")).toBeInTheDocument();
    expect(screen.getByTestId("settings-option-help-llm_agent_exec_mode")).toHaveTextContent(
      "asks a reviewer agent",
    );
  });

  it("the help control is an info icon whose tooltip shows on hover", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    await screen.findByTestId("settings-input-model_name");
    const info = screen.getByTestId("settings-help-model_name");
    expect(info).toHaveAccessibleName("About Model name");
    expect(screen.queryByTestId("settings-help-body-model_name")).toBeNull();
    await userEvent.hover(info);
    expect(screen.getByTestId("settings-help-body-model_name")).toHaveTextContent(
      "help for model_name",
    );
    await userEvent.unhover(info);
    expect(screen.queryByTestId("settings-help-body-model_name")).toBeNull();
  });

  it("renders sub-headings for sections within a group", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    await screen.findByTestId("settings-input-model_name");
    expect(screen.getByTestId("settings-section-Connection")).toBeInTheDocument();
    expect(screen.getByTestId("settings-section-Generation")).toBeInTheDocument();
  });

  it("filters the current group by search text", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    await screen.findByTestId("settings-input-model_name");
    await userEvent.type(screen.getByTestId("settings-search"), "thinking");
    expect(screen.getByTestId("settings-input-enable_thinking")).toBeInTheDocument();
    expect(screen.queryByTestId("settings-input-model_name")).toBeNull();
  });

  it("saves a dirty draft through the overlay", async () => {
    render(<SettingsPage onBack={vi.fn()} />);
    const input = await screen.findByTestId("settings-input-model_name");
    expect(screen.getByTestId("settings-save")).toBeDisabled();
    await userEvent.clear(input);
    await userEvent.type(input, "changed-model");
    await userEvent.click(screen.getByTestId("settings-save"));
    await screen.findByTestId("settings-saved");
    expect(patchSettings).toHaveBeenCalledWith({ model_name: "changed-model" });
  });

  it("a deep link opens the field's group, enables advanced and focuses it", async () => {
    window.location.hash = "#/settings?field=web_port";
    render(<SettingsPage onBack={vi.fn()} focusField="web_port" />);
    const input = await screen.findByTestId("settings-input-web_port");
    await vi.waitFor(() => expect(input).toHaveFocus());
    expect(input).toHaveAttribute("min", "1");
    expect(input).toHaveAttribute("max", "65535");
  });
});

describe("ModeChip", () => {
  beforeEach(() => {
    vi.mocked(getSettingsSurface).mockReset();
    vi.mocked(getSettingsSurface).mockResolvedValue(settingsSurfaceFixture());
  });

  it("shows the effective non-off settings defaults before any override", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review"),
    );
    const chip = screen.getByTestId("mode-chip");
    expect(chip).not.toHaveTextContent("plan=off");
    expect(chip).not.toHaveTextContent("review=off");
  });

  it("shows a non-off override beside the settings defaults", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-plan_mode"), "auto");
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("plan=auto"),
    );
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review");
    expect(screen.getByTestId("mode-chip")).not.toHaveTextContent("plan=off");
  });

  it("keeps the chosen overrides across remounts and submits them", async () => {
    const onSubmit = vi.fn();
    const first = render(
      <Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />,
    );
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-plan_mode"), "auto");
    await userEvent.selectOptions(screen.getByTestId("mode-chip-task_reviewer_mode"), "review");
    first.unmount();

    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review"),
    );
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("plan=auto");
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("review=review");
    await userEvent.type(screen.getByLabelText("Message"), "go");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onSubmit).toHaveBeenCalledWith(
      "go",
      {
        plan_mode: "auto",
        task_reviewer_mode: "review",
      },
      [],
    );
  });

  it("closes on the close button, Escape and a click outside", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await userEvent.click(screen.getByTestId("mode-chip"));
    expect(screen.getByTestId("mode-chip-popover")).toBeInTheDocument();
    await userEvent.click(screen.getByTestId("mode-chip-close"));
    expect(screen.queryByTestId("mode-chip-popover")).toBeNull();
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByTestId("mode-chip-popover")).toBeNull();
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.click(screen.getByTestId("composer-input"));
    expect(screen.queryByTestId("mode-chip-popover")).toBeNull();
  });

  it("explains the selected value with the settings option help", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-plan_mode"), "auto");
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip-help-plan_mode")).toHaveTextContent(
        "Write a plan, then execute it.",
      ),
    );
    expect(screen.getByTestId("mode-chip-plan_mode")).toHaveAttribute(
      "title",
      "Write a plan, then execute it.",
    );
  });

  it("labels the settings-default option with its effective value", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await userEvent.click(screen.getByTestId("mode-chip"));
    await vi.waitFor(() => {
      const option = screen.getByTestId("mode-chip-plan_mode").querySelector('option[value=""]');
      expect(option).toHaveTextContent("settings default (off)");
    });
    const option = screen.getByTestId("mode-chip-plan_mode").querySelector('option[value=""]');
    expect(option).toHaveAttribute("title", "settings default (off)");
    expect(screen.getByTestId("mode-chip-help-plan_mode")).toHaveTextContent(
      "Settings default (off): No plan.",
    );
  });

  it("hides off selections from the chip while the popover lists every field", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review"),
    );
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-exec_mode"), "disabled");
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("⚙ mode");
    expect(screen.getByTestId("mode-chip")).toHaveClass("mode-chip-active");
    expect(screen.getByTestId("mode-chip-plan_mode")).toBeInTheDocument();
    expect(screen.getByTestId("mode-chip-task_reviewer_mode")).toBeInTheDocument();
  });

  it("shows ⚙ mode when every effective mode is off", async () => {
    const surface = settingsSurfaceFixture();
    surface.fields = surface.fields.map((field) =>
      field.name === "llm_agent_exec_mode" ? { ...field, value: "disabled" } : field,
    );
    vi.mocked(getSettingsSurface).mockResolvedValue(surface);
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await userEvent.click(screen.getByTestId("mode-chip"));
    await vi.waitFor(() => {
      const option = screen.getByTestId("mode-chip-exec_mode").querySelector('option[value=""]');
      expect(option).toHaveTextContent("settings default (disabled)");
    });
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("⚙ mode");
  });

  it("refreshes settings defaults after remounting", async () => {
    const first = render(
      <Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />,
    );
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review"),
    );
    expect(screen.getByTestId("mode-chip")).not.toHaveTextContent("plan=auto");
    first.unmount();
    const surface = settingsSurfaceFixture();
    surface.fields = surface.fields.map((field) =>
      field.name === "llm_agent_plan_mode" ? { ...field, value: "auto" } : field,
    );
    vi.mocked(getSettingsSurface).mockResolvedValue(surface);
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("plan=auto"),
    );
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review");
  });

  it("falls back to override-only text when settings are unavailable", async () => {
    vi.mocked(getSettingsSurface).mockRejectedValue(new Error("offline"));
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await act(async () => {
      for (let i = 0; i < 4; i += 1) await Promise.resolve();
    });
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("⚙ mode");
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-plan_mode"), "auto");
    await act(async () => {
      for (let i = 0; i < 4; i += 1) await Promise.resolve();
    });
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("plan=auto");
    expect(screen.getByTestId("mode-chip-help-exec_mode")).toHaveTextContent(
      "Uses the value configured in Settings.",
    );
  });

  it("clear overrides resets the persisted choice", async () => {
    render(<Composer mode="create" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    await vi.waitFor(() =>
      expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review"),
    );
    await userEvent.click(screen.getByTestId("mode-chip"));
    await userEvent.selectOptions(screen.getByTestId("mode-chip-exec_mode"), "dangerous");
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=dangerous");
    await userEvent.click(screen.getByTestId("mode-chip-clear"));
    expect(screen.getByTestId("mode-chip")).toHaveTextContent("exec=review");
    expect(screen.getByTestId("mode-chip")).not.toHaveTextContent("exec=dangerous");
  });
});

describe("Message copy and reviewer rendering", () => {
  afterEach(() => {
    // @ts-expect-error - the test installs the clipboard itself
    delete navigator.clipboard;
    // @ts-expect-error - the legacy copy test installs execCommand
    delete document.execCommand;
  });

  it("copies the raw markdown and confirms on the button", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    render(
      <MessageList
        messages={[{ role: "assistant", content: "**bold** text\n\n- item", runId: "r1" }]}
      />,
    );
    const button = screen.getByTestId("copy-message");
    await userEvent.click(button);
    expect(writeText).toHaveBeenCalledWith("**bold** text\n\n- item");
    expect(button).toHaveTextContent("copied");
    expect(button).toHaveAttribute("data-copied", "true");
  });

  it("copies just the fenced code block from its inline copy icon", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "before\n\n```js\nconst x = 1;\n```\n\nafter",
            runId: "r1",
          },
        ]}
      />,
    );
    const button = screen.getByTestId("copy-code");
    expect(button).toHaveAttribute("aria-label", "Copy code");
    expect(button).toHaveTextContent("");
    await userEvent.click(button);
    expect(writeText).toHaveBeenCalledWith("const x = 1;");
    expect(button).toHaveAttribute("data-copied", "true");
  });

  it("does not add a copy button to inline code", () => {
    render(
      <MessageList
        messages={[{ role: "assistant", content: "use `command` here", runId: "r1" }]}
      />,
    );
    expect(screen.queryByTestId("copy-code")).toBeNull();
  });

  it("copies raw markdown via execCommand when the clipboard API is unavailable", async () => {
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    let copied = "";
    const execCommand = vi.fn((command: string) => {
      copied = (document.querySelector("textarea") as HTMLTextAreaElement | null)?.value ?? "";
      return command === "copy";
    });
    Object.defineProperty(document, "execCommand", { value: execCommand, configurable: true });
    render(
      <MessageList
        messages={[{ role: "assistant", content: "**bold** text", runId: "r1" }]}
      />,
    );
    const button = screen.getByTestId("copy-message");
    await userEvent.click(button);
    await vi.waitFor(() => expect(button).toHaveTextContent("copied"));
    expect(execCommand).toHaveBeenCalledWith("copy");
    expect(copied).toBe("**bold** text");
    expect(document.querySelector("textarea")).toBeNull();
    expect(button).toHaveAttribute("data-copied", "true");
  });

  it("hides tool cards when the display toggle is off, shown by default", () => {
    const messages: Omit<ChatMessage, "key">[] = [
      {
        role: "assistant",
        content: "on it",
        tool_calls: [{ id: "c1", function: { name: "exec_command", arguments: '{"command":"ls"}' } }],
        runId: "r1",
      },
      { role: "tool", content: "file1", tool_call_id: "c1", runId: "r1" },
    ];
    render(<MessageList messages={messages} />);
    expect(screen.getByTestId("tool-card-name")).toBeInTheDocument();
    act(() => setToolVisibility({ showCalls: false }));
    expect(screen.queryByTestId("tool-card-name")).toBeNull();
    expect(screen.getByText("on it")).toBeInTheDocument();
  });

  it("renders reviewer turns under a reviewer caption", () => {
    render(
      <MessageList
        messages={[
          {
            role: "assistant",
            content: "checking step 2",
            runId: "r1",
            meta: { scope: "task_reviewer", label: "review" },
          },
        ]}
      />,
    );
    expect(screen.getByTestId("reviewer-head")).toHaveTextContent("task reviewer · review");
    expect(screen.getByTestId("bubble-text")).toHaveTextContent("checking step 2");
  });
});

describe("PlanPanel steps", () => {
  it("numbers the steps and marks done ones with a check", async () => {
    vi.mocked(getPlan).mockResolvedValue({
      task_id: "t-1",
      plan_file: ".task/plans/plan-x.md",
      plan_state: ".task/plans/plan-x.state.md",
      text: {
        path: ".task/plans/plan-x.md",
        content: "## Steps\n- [x] first\n- [ ] second\n",
        start_line: 1,
        end_line: 3,
        total_lines: 3,
        truncated: false,
        size_bytes: 40,
        binary: false,
      },
      steps: [
        { index: 1, checked: true, text: "first step" },
        { index: 2, checked: false, text: "second step" },
      ],
      done: 1,
      total: 2,
    });
    render(<PlanPanel taskId="t-1" refreshKey="1" />);
    const list = await screen.findByTestId("plan-steps");
    const items = list.querySelectorAll("li");
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveClass("plan-step-done");
    expect(items[0].querySelector(".plan-step-number")?.textContent).toBe("1");
    expect(items[0].querySelector(".plan-check")?.textContent).toBe("✓");
    expect(items[1].querySelector(".plan-step-number")?.textContent).toBe("2");
    expect(items[1].querySelector(".plan-check")?.textContent).toBe("○");
  });
});

describe("TaskSidebar status", () => {
  const base = {
    task_id: "t1",
    goal: "do the thing",
    created_at: "2026-12-24T07:00:00",
    updated_at: "2026-12-24T07:00:00",
    latest_run: "r1",
    plan_file: "",
    active_worker_id: "",
  };

  function props(tasks: Array<typeof base & { status?: string; activity?: string }>) {
    return {
      tasks,
      total: tasks.length,
      hasMore: false,
      activeTaskId: "t1",
      onSelect: vi.fn(),
      onNew: vi.fn(),
      onLoadMore: vi.fn(),
      onOpenMenu: vi.fn(),
    };
  }

  it("shows the live phase only while a run is running", () => {
    const { rerender } = render(
      <TaskSidebar
        {...props([])}
        tasks={[
          { ...base, active_worker_id: "w1", status: "running", activity: "task-review" },
        ]}
      />,
    );
    expect(screen.getByTestId("task-status")).toHaveTextContent("reviewing");
    rerender(
      <TaskSidebar
        {...props([])}
        tasks={[{ ...base, active_worker_id: "", status: "", activity: "" }]}
      />,
    );
    expect(screen.queryByTestId("task-status")).toBeNull();
    expect(screen.getByTestId("task-row")).toHaveAttribute("data-live", "false");
  });

  it("shows a paused run as paused", () => {
    render(
      <TaskSidebar
        {...props([])}
        tasks={[{ ...base, active_worker_id: "w1", status: "paused", activity: "goal" }]}
      />,
    );
    expect(screen.getByTestId("task-status")).toHaveTextContent("paused");
  });

  it("shows the See more loading state only for an explicit load-more", () => {
    const shared = {
      ...props([base]),
      total: 20,
      hasMore: true,
    };
    const { rerender } = render(<TaskSidebar {...shared} loading />);
    expect(screen.getByTestId("see-more")).not.toBeDisabled();
    expect(screen.getByTestId("see-more")).toHaveTextContent("See more (19)");
    rerender(<TaskSidebar {...shared} loading loadingMore />);
    expect(screen.getByTestId("see-more")).toBeDisabled();
    expect(screen.getByTestId("see-more")).toHaveTextContent("loading…");
  });
});

describe("TaskDrawer context accuracy", () => {
  it("shows the live model-context counts and the snapshot totals", async () => {
    vi.mocked(getTaskContext).mockResolvedValue({
      task_id: "t-1",
      pointer: {
        run_id: "r1",
        status: "completed",
        summary: "",
        updated_at: "2026-12-24T07:30:00",
        schema_version: 1,
      },
      snapshot: {
        run_id: "r1",
        status: "completed",
        summary: "",
        messages: 114,
        iterations: 20,
        tool_calls_made: 14,
        cumulative_usage: { total_tokens: 12_345 },
        prompt_usage: {},
        plan_file: "",
        plan_state: "",
      },
    });
    render(
      <TaskDrawer
        taskId="t-1"
        state={{
          ...initialRunState(),
          status: "running",
          contextMessages: 42,
          iteration: 3,
          toolCallsMade: 7,
          cumulative: { prompt_tokens: 20_000, completion_tokens: 500, total_tokens: 20_500 },
        }}
        refreshKey="1"
        onClose={vi.fn()}
      />,
    );
    await userEvent.click(screen.getByTestId("drawer-tab-context"));
    expect(screen.getByTestId("context-message-count")).toHaveTextContent("42");
    expect(screen.getByTestId("context-iteration-count")).toHaveTextContent("3");
    expect(screen.getByTestId("context-tool-count")).toHaveTextContent("7");
    expect(screen.getByTestId("context-token-count")).toHaveTextContent("20500");
    await vi.waitFor(() =>
      expect(screen.getByTestId("context-snapshot-tools")).toHaveTextContent("14"),
    );
    expect(screen.getByTestId("context-snapshot-tokens")).toHaveTextContent("12345");
    expect(screen.getByTestId("context-snapshot-messages")).toHaveTextContent("114");
  });
});

describe("StatusStrip total tokens", () => {
  it("labels the compact token count as the run total", () => {
    render(
      <StatusStrip
        compact
        state={{
          ...initialRunState(),
          status: "running",
          cumulative: { prompt_tokens: 900, completion_tokens: 100, total_tokens: 1_000 },
          elapsedMs: 65_000,
        }}
      />,
    );
    expect(screen.getByTestId("status-tokens")).toHaveTextContent("1000 total tok");
    expect(screen.getByTestId("status-elapsed")).toHaveTextContent("1m05s");
  });
});

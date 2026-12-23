import { act } from "react";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApprovalCard } from "./components/ApprovalCard";
import { Composer } from "./components/Composer";
import { ContextPanel } from "./components/ContextPanel";
import { PlanQuestionsCard } from "./components/PlanQuestionsCard";
import { WorkingIndicator } from "./components/WorkingIndicator";
import { DisplayToggles, ToolVisibilityFields } from "./components/DisplayToggles";
import { MessageList, type ChatMessage } from "./components/MessageList";
import { StatusStrip } from "./components/StatusStrip";
import { ToolActivityCard, summarizeArgs } from "./components/ToolActivityCard";
import { initialRunState, type ApprovalCard as Card, type RunState } from "./state";
import { getToolVisibility, setToolVisibility } from "./toolVisibility";
import { SettingsPage } from "./components/SettingsPage";
import {
  getSettingsSurface,
  patchSettings,
  type SettingsField,
  type SettingsSurface,
} from "./api";

vi.mock("./api", () => ({
  getSettingsSurface: vi.fn(),
  patchSettings: vi.fn(),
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
      settingsField("llm_agent_exec_mode", {
        kind: "choice",
        group: "Agent",
        section: "Autonomy",
        options: ["review", "dangerous"],
        option_help: { review: "asks a reviewer agent", dangerous: "skips approval" },
        value: "review",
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
});

afterEach(() => {
  cleanup();
});

describe("Composer", () => {
  it("creates a task from a fresh draft", async () => {
    const onSubmit = vi.fn();
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "  do the thing  ");
    await userEvent.click(screen.getByTestId("composer-submit"));
    expect(onSubmit).toHaveBeenCalledWith("do the thing", {});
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
    expect(onInject).toHaveBeenCalledWith("more context");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("an empty box while running is the Stop gesture", async () => {
    const onStop = vi.fn();
    render(
      <Composer mode="inject" running onSubmit={vi.fn()} onInject={vi.fn()} onStop={onStop} />,
    );
    expect(screen.getByTestId("composer-stop")).toBeInTheDocument();
    await userEvent.click(screen.getByTestId("composer-stop"));
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("Enter sends and Shift+Enter does not", async () => {
    const onSubmit = vi.fn();
    render(<Composer mode="create" onSubmit={onSubmit} onInject={vi.fn()} onStop={vi.fn()} />);
    const box = screen.getByLabelText("Message");
    await userEvent.type(box, "line one{Shift>}{Enter}{/Shift}two");
    expect(onSubmit).not.toHaveBeenCalled();
    await userEvent.type(box, "{Enter}");
    expect(onSubmit).toHaveBeenCalledWith("line one\ntwo", {});
  });

  it("disables the send button without text when not running", () => {
    render(<Composer mode="resume" onSubmit={vi.fn()} onInject={vi.fn()} onStop={vi.fn()} />);
    expect(screen.getByTestId("composer-submit")).toBeDisabled();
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
    expect(getToolVisibility()).toEqual({ showArgs: true, showResults: true });
  });

  it("the details button expands even with the toggles off", async () => {
    render(<ToolActivityCard call={{ id: "c2", name: "read_file", args: "{}" }} />);
    expect(screen.queryByTestId("tool-card-args")).toBeNull();
    await userEvent.click(screen.getByTestId("tool-card-toggle"));
    expect(screen.getByTestId("tool-card-args")).toBeInTheDocument();
    expect(screen.getByTestId("tool-card-result")).toHaveTextContent("running…");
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
    expect(getToolVisibility()).toEqual({ showArgs: true, showResults: true });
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
    expect(screen.queryByText("?")).toBeNull();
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
    render(<PlanQuestionsCard card={card} onResolve={onResolve} />);
    await userEvent.type(screen.getByTestId("plan-custom-0"), "Parquet");
    await userEvent.click(screen.getByTestId("plan-questions-submit"));
    expect(onResolve).toHaveBeenLastCalledWith("q-1", [
      { question: "Which format?", answer: "Parquet", source: "custom" },
    ]);
    await userEvent.click(screen.getByTestId("plan-questions-recommended"));
    expect(onResolve).toHaveBeenLastCalledWith("q-1", [
      { question: "Which format?", answer: "Markdown", source: "recommended" },
    ]);
  });

  it("shows one numbered question at a time with working Back and Next", async () => {
    const multiCard = {
      nonce: "q-2",
      timeoutSeconds: 120,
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

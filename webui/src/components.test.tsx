import { act } from "react";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApprovalCard } from "./components/ApprovalCard";
import { Composer } from "./components/Composer";
import { ContextPanel } from "./components/ContextPanel";
import { DisplayToggles, ToolVisibilityFields } from "./components/DisplayToggles";
import { MessageList, type ChatMessage } from "./components/MessageList";
import { StatusStrip } from "./components/StatusStrip";
import { ToolActivityCard, summarizeArgs } from "./components/ToolActivityCard";
import { initialRunState, type ApprovalCard as Card, type RunState } from "./state";
import { getToolVisibility, setToolVisibility } from "./toolVisibility";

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

  it("folds the resume orientation into a collapsed block", () => {
    render(
      <MessageList
        messages={[{ role: "user", content: "you were working on...", runId: "r1", meta: { kind: "orientation" } }]}
      />,
    );
    // The text stays out of the chat view: the block is a collapsed <details>.
    expect(screen.getByTestId("orientation-block")).not.toHaveAttribute("open");
  });

  it("folds a legacy orientation entry that carries no meta tag", () => {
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
    expect(screen.getByTestId("orientation-block")).not.toHaveAttribute("open");
  });

  it("shows the empty state", () => {
    render(<MessageList messages={[]} />);
    expect(screen.getByTestId("chat-empty")).toBeInTheDocument();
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

  it("shows the phase and the context percentage when known", () => {
    render(
      <StatusStrip
        state={stateWith({
          phase: { label: "goal", status: "started" },
          context: { tokens: 50_000, limit: 200_000, source: "provider" },
        })}
      />,
    );
    expect(screen.getByTestId("status-phase")).toHaveTextContent("goal started");
    expect(screen.getByTestId("status-context")).toHaveTextContent("ctx 25%");
  });

  it("the compact variant drops the phase and context rows but keeps tok/s", () => {
    render(
      <StatusStrip
        compact
        state={stateWith({
          phase: { label: "goal", status: "started" },
          prefillTokPerSec: 800,
        })}
      />,
    );
    expect(screen.queryByTestId("status-phase")).toBeNull();
    expect(screen.getByTestId("status-speed")).toHaveTextContent("prefill 800/s");
  });
});
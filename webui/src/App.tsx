/** The shell: task sidebar, one chat route, hash routing (#/tasks/<id>,
 *  #/settings, #/health) and the `⋯` side menu. One live run attaches via SSE;
 *  the rest of the conversation reloads from the merged task transcript. */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  createRun,
  deleteTask,
  getAuthToken,
  getRunLog,
  getTaskRun,
  getTaskTranscript,
  injectMessage,
  listTasks,
  pauseRun,
  resolveApproval,
  resumeRun,
  setAuthToken,
  stopRun,
  streamRun,
  type TaskInfo,
} from "./api";
import { ApprovalCard } from "./components/ApprovalCard";
import { Composer } from "./components/Composer";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { DisplayToggles } from "./components/DisplayToggles";
import { HealthPage } from "./components/HealthPage";
import { LogsModal } from "./components/LogsModal";
import { Menu } from "./components/Menu";
import { MessageList, type ChatMessage } from "./components/MessageList";
import { SettingsPage } from "./components/SettingsPage";
import { StatusStrip } from "./components/StatusStrip";
import { TaskDrawer } from "./components/TaskDrawer";
import { TaskSidebar } from "./components/TaskSidebar";
import { WorkingIndicator } from "./components/WorkingIndicator";
import { navigate, useRoute } from "./routes";
import { applyEvent, initialRunState, withConnected, type LogLine, type RunState } from "./state";
import { useTheme } from "./theme";

const TERMINAL = new Set(["completed", "failed", "stopped"]);
const PAGE_SIZE = 8;

/** Parse one raw log-file line into a ring entry (best-effort level guess). */
function parseLogLine(line: string): LogLine {
  const match = /^\S+\s+(INFO|WARNING|ERROR|DEBUG|CRITICAL)\s/.exec(line);
  const level = match ? match[1] : "INFO";
  return { level, text: line, logger: "", ts: 0 };
}

export default function App() {
  const [route] = useRoute();
  const [themeMode, setTheme] = useTheme();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [staticLogs, setStaticLogs] = useState<LogLine[]>([]);
  const [sideMenuOpen, setSideMenuOpen] = useState(false);
  const [tokenPrompt, setTokenPrompt] = useState(false);
  const [tokenDraft, setTokenDraft] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [stopPending, setStopPending] = useState(false);
  const [error, setError] = useState("");

  const [tasks, setTasks] = useState<TaskInfo[]>([]);
  const [taskTotal, setTaskTotal] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [tasksLoading, setTasksLoading] = useState(false);
  const [loadedPages, setLoadedPages] = useState(0);

  const taskId = route.name === "task" ? route.taskId : "";
  const lastTaskRef = useRef("");
  useEffect(() => {
    if (taskId) lastTaskRef.current = taskId;
  }, [taskId]);
  const backFromPage = () => {
    const last = lastTaskRef.current;
    navigate(last ? { name: "task", taskId: last } : { name: "new" });
  };
  const [baseMessages, setBaseMessages] = useState<Omit<ChatMessage, "key">[]>([]);
  const [state, setState] = useState<RunState | null>(null);
  const [workerId, setWorkerId] = useState("");
  const [queuedChips, setQueuedChips] = useState<string[]>([]);
  const [nextRunReplan, setNextRunReplan] = useState(false);
  const [nextRunReviewOnly, setNextRunReviewOnly] = useState(false);
  const streamRef = useRef<AbortController | null>(null);
  const lastSeqRef = useRef<number | null>(null);
  const workerIdRef = useRef("");
  /** The worker a "New task" draft started, until we follow it to its route. */
  const draftWorkerRef = useRef("");
  const loadedPagesRef = useRef(1);

  // ---- task list (paged ------------------------------------------------------------

  const loadTasks = useCallback(async (pages = 1) => {
    setTasksLoading(true);
    try {
      let offset = 0;
      const pageTasks: TaskInfo[] = [];
      let total = 0;
      let more = false;
      for (let page = 0; page < pages; page++) {
        const result = await listTasks(PAGE_SIZE, offset);
        pageTasks.push(...result.tasks);
        total = result.total;
        more = result.has_more;
        offset = pageTasks.length;
      }
      setTasks(pageTasks);
      setTaskTotal(total);
      setHasMore(more);
      setLoadedPages(pages);
      loadedPagesRef.current = pages;
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setTokenPrompt(true);
      else setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTasksLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadTasks(1);
  }, [loadTasks]);

  // ---- transcript -------------------------------------------------------------------

  const reloadTranscript = useCallback(
    async (id: string) => {
      if (!id) {
        setBaseMessages([]);
        return;
      }
      try {
        const result = await getTaskTranscript(id);
        setBaseMessages(
          result.messages.map((message) => ({
            role: message.role,
            content:
              typeof message.content === "string"
                ? message.content
                : message.content === null || message.content === undefined
                  ? ""
                  : JSON.stringify(message.content),
            tool_calls: message.tool_calls,
            tool_call_id: message.tool_call_id,
            meta: message.meta,
            runId: message.run_id ?? "",
          })),
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [],
  );

  useEffect(() => {
    lastSeqRef.current = null;
    setStopPending(false);
    void reloadTranscript(taskId);
  }, [taskId, reloadTranscript]);

  // ---- live run attach --------------------------------------------------------------

  const attach = useCallback((id: string) => {
    // Already streaming this worker: re-attaching would wipe the live state and
    // the stream effect would not restart (workerId is unchanged).
    if (workerIdRef.current === id) return;
    workerIdRef.current = id;
    streamRef.current?.abort();
    lastSeqRef.current = null;
    setStopPending(false);
    setWorkerId(id);
    setState(initialRunState());
  }, []);

  const detach = useCallback(() => {
    workerIdRef.current = "";
    streamRef.current?.abort();
    setWorkerId("");
    setState(null);
  }, []);

  // On opening a task, attach to its live run if one exists.
  useEffect(() => {
    if (!taskId) return;
    getTaskRun(taskId)
      .then((run) => {
        if (run) attach(run.worker_id);
        else detach();
      })
      .catch(() => undefined);
    return () => streamRef.current?.abort();
  }, [taskId, attach, detach]);

  useEffect(() => {
    if (!workerId) return;
    const controller = streamRun(
      workerId,
      {
        onEvent: (event) => {
          if (typeof event.seq === "number") lastSeqRef.current = event.seq;
          setState((current) => (current === null ? current : applyEvent(current, event)));
        },
        onId: (seq) => {
          lastSeqRef.current = seq;
        },
        onDrop: () => setState((current) => (current === null ? current : withConnected(current, false))),
        onFinish: () => {
          // The worker has exited: re-list so a finished task's live pulse clears
          // (the terminal refresh can race the server marking the worker done).
          void loadTasks(loadedPagesRef.current || 1);
        },
      },
      { after: lastSeqRef.current },
    );
    streamRef.current = controller;
    setState((current) => (current === null ? initialRunState() : withConnected(current, true)));
    return () => controller.abort();
  }, [workerId, loadTasks]);

  // Queued chips clear as soon as the transcript carries the text.
  useEffect(() => {
    if (!state || queuedChips.length === 0) return;
    const carried = new Set(
      state.messages.filter((message) => message.role === "user").map((message) => message.content),
    );
    setQueuedChips((current) => current.filter((text) => !carried.has(text)));
  }, [state, queuedChips]);

  const terminal = state !== null && TERMINAL.has(state.status);
  const watchedTaskId = state?.taskId || "";

  // A run started from the draft resolves its task id inside the worker: follow
  // its run_started event to that task so the live conversation stays on screen.
  useEffect(() => {
    if (
      route.name === "new" &&
      watchedTaskId &&
      draftWorkerRef.current &&
      draftWorkerRef.current === workerId
    ) {
      draftWorkerRef.current = "";
      navigate({ name: "task", taskId: watchedTaskId });
    }
  }, [route.name, watchedTaskId, workerId]);

  // A finished run: pull the merged transcript back (it supersedes the live
  // messages), refresh the sidebar's pulse/age, and settle the stop state.
  useEffect(() => {
    if (!terminal) return;
    setStopPending(false);
    const id = watchedTaskId || taskId;
    void reloadTranscript(id);
    void loadTasks(1);
  }, [terminal, watchedTaskId, taskId, reloadTranscript, loadTasks]);

  const currentTask = useMemo(
    () => tasks.find((task) => task.task_id === taskId) ?? null,
    [tasks, taskId],
  );

  const running = Boolean(workerId) && state !== null && !terminal && !stopPending;
  const paused = running && state?.status === "paused";

  // ---- actions -----------------------------------------------------------------------

  function fail(err: unknown) {
    if (err instanceof ApiError && err.status === 401) {
      setTokenPrompt(true);
      return;
    }
    setError(err instanceof Error ? err.message : String(err));
  }

  async function handleCreate(goal: string, options: { exec_mode?: string; plan_mode?: string; task_reviewer_mode?: string }) {
    setError("");
    const overrides = {
      ...options,
      replan: nextRunReplan || undefined,
      review_only: nextRunReviewOnly || undefined,
    };
    setNextRunReplan(false);
    setNextRunReviewOnly(false);
    try {
      const run = await createRun(goal, taskId, Boolean(taskId), overrides);
      if (!taskId) draftWorkerRef.current = run.worker_id;
      attach(run.worker_id);
      setQueuedChips([]);
      void loadTasks(1);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        const existing = typeof err.payload?.worker_id === "string" ? err.payload.worker_id : "";
        if (existing) {
          // Another tab (or a just-started run) owns this task: follow it and
          // treat the message the way the composer would on a live run.
          attach(existing);
          injectMessage(existing, goal)
            .then(() => setQueuedChips((current) => [...current, goal]))
            .catch(fail);
          return;
        }
      }
      fail(err);
    }
  }

  function handleInject(text: string) {
    if (!workerId) return;
    injectMessage(workerId, text)
      .then(() => setQueuedChips((current) => [...current, text]))
      .catch(fail);
  }

  function handleStop() {
    if (!workerId || stopPending) return;
    setStopPending(true);
    stopRun(workerId).catch((err) => {
      setStopPending(false);
      fail(err);
    });
  }

  function handlePauseResume() {
    if (!workerId || !state) return;
    const action = state.status === "paused" ? resumeRun : pauseRun;
    action(workerId).catch(fail);
  }

  function handleDeleteTask() {
    if (!taskId) return;
    setDeleting(true);
    deleteTask(taskId)
      .then(() => {
        setConfirmDelete(false);
        // The server stopped any live run with the task: drop the attached
        // worker too, or the draft would still show the running composer.
        detach();
        setQueuedChips([]);
        setTasks((current) => current.filter((task) => task.task_id !== taskId));
        navigate({ name: "new" });
        void loadTasks(1);
      })
      .catch(fail)
      .finally(() => setDeleting(false));
  }

  function openLogs() {
    if ((!running || !state) && taskId && currentTask?.latest_run) {
      getRunLog(taskId, currentTask.latest_run, 400)
        .then((result) => setStaticLogs(result.lines.map(parseLogLine)))
        .catch(() => setStaticLogs([]));
    }
    setLogsOpen(true);
  }

  function exportTranscript() {
    if (!taskId) return;
    const lines = liveMessages.map((message) => {
      if (message.role === "tool") {
        return "**tool result**\n\n```\n" + message.content + "\n```";
      }
      const label = message.role === "user" ? "You" : message.role === "assistant" ? "Assistant" : message.role;
      return "### " + label + "\n\n" + message.content;
    });
    const heading = title || taskId;
    const blob = new Blob(["# " + heading + "\n\n" + lines.join("\n\n") + "\n"], {
      type: "text/markdown",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = taskId + ".md";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  function saveToken() {
    setAuthToken(tokenDraft.trim());
    setTokenPrompt(false);
    setTokenDraft("");
    void loadTasks(loadedPages || 1);
  }

  // ---- render -------------------------------------------------------------------------

  const liveMessages: Omit<ChatMessage, "key">[] =
    terminal || state === null
      ? baseMessages
      : state.messages.length > 0
        ? [
            // The live run replays its transcript from seq 0, so its own journal
            // entries would otherwise show twice beside the fetched transcript.
            ...baseMessages.filter((message) => !state.runId || message.runId !== state.runId),
            ...state.messages.map((message) => ({
              role: message.role,
              content: message.content,
              tool_calls: message.tool_calls,
              tool_call_id: message.tool_call_id,
              meta: message.meta,
              runId: message.run_id,
            })),
          ]
        : baseMessages;

  const showChat = route.name === "task" || route.name === "new";
  const title =
    route.name === "task"
      ? currentTask?.goal?.trim() || taskId
      : "New task";

  return (
    <div className={`app${sidebarOpen ? " sidebar-open" : ""}`}>
      <aside className="sidebar" data-testid="sidebar">
        <div className="sidebar-brand">
          <span className="wordmark">agent</span>
          <button
            type="button"
            className="sidebar-close"
            data-testid="sidebar-close"
            aria-label="Close sidebar"
            onClick={() => setSidebarOpen(false)}
          >
            ✕
          </button>
        </div>
        <TaskSidebar
          tasks={tasks}
          total={taskTotal}
          hasMore={hasMore}
          loading={tasksLoading}
          activeTaskId={taskId}
          onSelect={(id) => {
            navigate({ name: "task", taskId: id });
            setSidebarOpen(false);
          }}
          onNew={() => {
            navigate({ name: "new" });
            setSidebarOpen(false);
          }}
          onLoadMore={() => void loadTasks(loadedPages + 1)}
          onOpenMenu={() => setSideMenuOpen((open) => !open)}
        />
        {sideMenuOpen && (
          <Menu
            testId="side-menu"
            placement="up"
            items={[
              { label: "Settings", onSelect: () => navigate({ name: "settings" }) },
              { label: "Health", onSelect: () => navigate({ name: "health" }) },
              {
                label: `Theme: ${themeMode}`,
                onSelect: () =>
                  setTheme(themeMode === "system" ? "light" : themeMode === "light" ? "dark" : "system"),
              },
              {
                label: "Auth token…",
                onSelect: () => {
                  setTokenDraft(getAuthToken());
                  setTokenPrompt(true);
                },
              },
              { label: "About", onSelect: () => setAboutOpen(true) },
            ]}
            onClose={() => setSideMenuOpen(false)}
          />
        )}
      </aside>

      <main className="main">
        <header className="chat-header" data-testid="chat-header">
          <button
            type="button"
            className="sidebar-toggle"
            data-testid="sidebar-toggle"
            aria-label="Toggle task list"
            onClick={() => setSidebarOpen((open) => !open)}
          >
            ☰
          </button>
          {showChat && (
            <span className="chat-title" data-testid="chat-title">
              {title}
            </span>
          )}
          <span className="chat-header-actions">
            {route.name === "task" && state && (
              <StatusStrip state={state} compact />
            )}
            {route.name === "task" && (
              <>
                <button
                  type="button"
                  className="header-btn"
                  data-testid="logs-button"
                  onClick={openLogs}
                >
                  Logs{running ? <span className="logs-live-dot" aria-hidden /> : null}
                </button>
                <DisplayToggles />
                <button
                  type="button"
                  className="header-btn"
                  data-testid="drawer-toggle"
                  aria-expanded={drawerOpen}
                  onClick={() => setDrawerOpen((open) => !open)}
                >
                  Panel
                </button>
                <TaskMenuButton
                  running={running}
                  paused={Boolean(paused)}
                  replan={nextRunReplan}
                  reviewOnly={nextRunReviewOnly}
                  onPauseResume={handlePauseResume}
                  onToggleReplan={() => setNextRunReplan((value) => !value)}
                  onToggleReviewOnly={() => setNextRunReviewOnly((value) => !value)}
                  onExport={exportTranscript}
                  onCopyId={() => void navigator.clipboard?.writeText(taskId)}
                  onDelete={() => setConfirmDelete(true)}
                />
              </>
            )}
          </span>
        </header>

        {error && (
          <p className="error-banner" data-testid="error-banner">
            {error} <button type="button" className="link" onClick={() => setError("")}>✕</button>
          </p>
        )}

        {route.name === "settings" ? (
          <SettingsPage onBack={backFromPage} />
        ) : route.name === "health" ? (
          <HealthPage onBack={backFromPage} />
        ) : (
          <>
            <div className="chat-body">
              <MessageList messages={route.name === "task" ? liveMessages : []} />
              {route.name === "task" && queuedChips.length > 0 && !terminal && (
                <div className="queued-stack" data-testid="queued-stack">
                  {queuedChips.map((text) => (
                    <div className="queued-chip" data-testid="queued-chip" key={text}>
                      ⏳ queued:{" "}
                      {text.length > 80 ? `${text.slice(0, 80)}…` : text}
                    </div>
                  ))}
                </div>
              )}
              {route.name === "task" && workerId && state && (
                <>
                  <WorkingIndicator state={state} />
                  {state.approval && (
                    <ApprovalCard
                      card={state.approval}
                      onResolve={(nonce, decision) =>
                        resolveApproval(workerId, nonce, decision).then(() => undefined)
                      }
                    />
                  )}
                </>
              )}
            </div>
            <div className="composer-dock">
              <Composer
                mode={
                  route.name === "new"
                    ? "create"
                    : running
                      ? paused
                        ? "inject-resume"
                        : "inject"
                      : "resume"
                }
                running={running}
                stopping={stopPending}
                disabled={route.name === "task" && !taskId}
                onSubmit={(goal, options) => void handleCreate(goal, options)}
                onInject={handleInject}
                onStop={handleStop}
              />
            </div>
          </>
        )}
      </main>

      {route.name === "task" && drawerOpen && (
        <TaskDrawer
          taskId={taskId}
          state={state}
          refreshKey={`${state?.status ?? ""}|${state?.stepsDone ?? 0}|${state?.messages.length ?? 0}`}
          onClose={() => setDrawerOpen(false)}
        />
      )}

      {logsOpen && (
        <LogsModal
          lines={running && state ? state.logs : staticLogs}
          runId={state?.runId || currentTask?.latest_run || ""}
          live={running}
          onClose={() => setLogsOpen(false)}
        />
      )}

      {confirmDelete && (
        <ConfirmDialog
          title="Delete task?"
          body={`This removes ${taskId} — its transcript, plan, evidence and runtime — permanently. Live runs are stopped first.`}
          confirmLabel="Delete task"
          busy={deleting}
          onConfirm={handleDeleteTask}
          onCancel={() => setConfirmDelete(false)}
        />
      )}

      {tokenPrompt && (
        <div className="dialog-backdrop" data-testid="token-backdrop">
          <div
            className="dialog"
            role="dialog"
            aria-modal="true"
            data-testid="token-dialog"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <h3>Auth token</h3>
            <p>The web API is protected by a bearer token. Paste it to continue.</p>
            <input
              type="password"
              autoFocus
              data-testid="token-input"
              value={tokenDraft}
              onChange={(event) => setTokenDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") saveToken();
              }}
            />
            <div className="dialog-actions">
              <button type="button" data-testid="token-cancel" onClick={() => setTokenPrompt(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="primary"
                data-testid="token-save"
                onClick={saveToken}
              >
                Save
              </button>
            </div>
          </div>
        </div>
      )}

      {aboutOpen && (
        <div className="dialog-backdrop" data-testid="about-backdrop" onMouseDown={() => setAboutOpen(false)}>
          <div
            className="dialog"
            role="dialog"
            aria-modal="true"
            data-testid="about-dialog"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <h3>agent</h3>
            <p>
              A local agent over litellm: plans, runs tools, reviews its own work. This UI is a
              FastAPI server with a React SPA.
            </p>
            <div className="dialog-actions">
              <button type="button" data-testid="about-close" onClick={() => setAboutOpen(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function TaskMenuButton({
  running,
  paused,
  replan,
  reviewOnly,
  onPauseResume,
  onToggleReplan,
  onToggleReviewOnly,
  onCopyId,
  onDelete,
  onExport,
}: {
  running: boolean;
  paused: boolean;
  replan: boolean;
  reviewOnly: boolean;
  onPauseResume: () => void;
  onToggleReplan: () => void;
  onToggleReviewOnly: () => void;
  onCopyId: () => void;
  onDelete: () => void;
  onExport: () => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        className="header-btn"
        data-testid="task-menu-trigger"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        ⋯
      </button>
      {open && (
        <Menu
          testId="task-menu"
          placement="down"
          items={[
            ...(running
              ? [{
                  label: paused ? "Resume run" : "Pause run",
                  onSelect: onPauseResume,
                }]
              : []),
            {
              label: `${replan ? "✓ " : ""}Replan next run`,
              onSelect: onToggleReplan,
            },
            {
              label: `${reviewOnly ? "✓ " : ""}Review only`,
              onSelect: onToggleReviewOnly,
            },
            { label: "Export transcript", onSelect: onExport },
            { label: "Copy task id", onSelect: onCopyId },
            { label: "Delete task…", onSelect: onDelete, danger: true },
          ]}
          onClose={() => setOpen(false)}
        />
      )}
    </>
  );
}
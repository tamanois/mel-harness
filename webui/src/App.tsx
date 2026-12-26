/** The shell: task sidebar, one chat route, hash routing (#/tasks/<id>,
 *  #/settings, #/health) and the `⋯` side menu. One live run attaches via SSE;
 *  the rest of the conversation reloads from the merged task transcript. */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  type AttachmentInfo,
  createRun,
  deleteTask,
  getAuthToken,
  getHealth,
  getTaskRun,
  getTaskStatus,
  getTaskTranscript,
  injectMessage,
  listTasks,
  pauseRun,
  resolveApproval,
  resolvePlanAnswers,
  resumeRun,
  setAuthToken,
  stopRun,
  streamRun,
  type TaskInfo,
} from "./api";
import { ApprovalCard } from "./components/ApprovalCard";
import { PlanQuestionsCard } from "./components/PlanQuestionsCard";
import { Composer } from "./components/Composer";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { DisplayToggles } from "./components/DisplayToggles";
import { HealthPage } from "./components/HealthPage";
import { DependenciesPage } from "./components/DependenciesPage";
import { LogsModal } from "./components/LogsModal";
import { Menu } from "./components/Menu";
import { MessageList, userTurnText, type ChatMessage } from "./components/MessageList";
import { SettingsPage } from "./components/SettingsPage";
import { StatusStrip } from "./components/StatusStrip";
import { TaskDrawer } from "./components/TaskDrawer";
import { TaskSidebar } from "./components/TaskSidebar";
import { WorkingIndicator } from "./components/WorkingIndicator";
import { copyText } from "./clipboard";
import { navigate, useRoute } from "./routes";
import { applyEvent, hydrateRunState, initialRunState, withConnected, type RunState } from "./state";
import { useTheme } from "./theme";
import { APP_NAME } from "./brand";
import {
  browserNotifyPermission,
  enableBrowserNotify,
  notifyRunOutcome,
  setBrowserNotify,
  useBrowserNotify,
} from "./browserNotify";

const TERMINAL = new Set(["completed", "failed", "stopped"]);
const PAGE_SIZE = 8;

/** One sent-but-not-yet-echoed user turn, shown optimistically in the chat. */
interface PendingMessage {
  id: number;
  text: string;
  baseline: number;
  attachments: AttachmentInfo[];
}

/** Does a transcript user turn carry this pending message?
 *
 *  Compares the *displayed* text (what the person typed, `meta.user_text`) — the
 *  journaled `content` also names the attached files — and, for a pending item
 *  with files, requires the turn to carry an attachment of the same name. */
function pendingCarried(
  message: { role?: string; content: string; meta?: Record<string, unknown> },
  pending: { text: string; attachments: AttachmentInfo[] },
): boolean {
  if (message.role !== "user") return false;
  if (userTurnText(message) !== pending.text) return false;
  if (pending.attachments.length === 0) return true;
  const raw = message.meta?.attachments;
  if (!Array.isArray(raw)) return false;
  const names = new Set<string>();
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const name = (item as Record<string, unknown>).name;
    if (typeof name === "string" && name) names.add(name);
  }
  return pending.attachments.some((item) => names.has(item.name));
}

export default function App() {
  const [route] = useRoute();
  useEffect(() => {
    document.title = APP_NAME;
  }, []);
  const [themeMode, setTheme] = useTheme();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [sideMenuOpen, setSideMenuOpen] = useState(false);
  const [tokenPrompt, setTokenPrompt] = useState(false);
  const [tokenDraft, setTokenDraft] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [stopPending, setStopPending] = useState(false);
  const [error, setError] = useState("");

  const [tasks, setTasks] = useState<TaskInfo[]>([]);
  const [health, setHealth] = useState<{
    model_configured?: boolean;
    spa_built?: boolean;
  } | null>(null);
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
  // Sent messages shown immediately, before the run's transcript event lands.
  // `baseline` is how many matching user messages the server already had at
  // submit time, so a repeated identical message is not cleared too early.
  const [pendingMessages, setPendingMessages] = useState<PendingMessage[]>([]);
  const pendingSeqRef = useRef(0);
  const [nextRunReplan, setNextRunReplan] = useState(false);
  const [nextRunReviewOnly, setNextRunReviewOnly] = useState(false);
  const streamRef = useRef<AbortController | null>(null);
  const lastSeqRef = useRef<number | null>(null);
  const workerIdRef = useRef("");
  /** The worker a "New task" draft started, until we follow it to its route. */
  const draftWorkerRef = useRef("");
  const loadedPagesRef = useRef(1);
  // Latest state/task for SSE and timer callbacks outside the render closure.
  const stateRef = useRef<RunState | null>(null);
  const taskIdRef = useRef("");
  // True while the attached run was live, so only a live transition notifies.
  const wasLiveRef = useRef(false);
  const browserNotify = useBrowserNotify();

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

  // Refresh the setup state when a chat route opens, so the onboarding banner
  // appears on a fresh install and clears after the user configures a model.
  useEffect(() => {
    if (route.name === "new" || route.name === "task") {
      getHealth()
        .then(setHealth)
        .catch(() => undefined);
    }
  }, [route.name, taskId]);

  // ---- transcript -------------------------------------------------------------------

  const transcriptRequestRef = useRef(0);
  const reloadTranscript = useCallback(
    async (id: string) => {
      // Only the newest request may land: a switch to another task (or the
      // New-task draft) must not be overwritten by an older fetch resolving late.
      const request = ++transcriptRequestRef.current;
      if (!id) {
        setBaseMessages([]);
        return;
      }
      try {
        const result = await getTaskTranscript(id);
        if (request !== transcriptRequestRef.current) return;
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
    // The task list carries live status: refresh it when the selected task changes.
    void loadTasks(loadedPagesRef.current || 1);
  }, [taskId, reloadTranscript, loadTasks]);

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

  // On opening a task, attach to its live run if one exists; otherwise rebuild
  // the strip from the last run's persisted summary so it survives a switch.
  useEffect(() => {
    if (!taskId) {
      // A draft owns no task: drop any previous task's state so its transcript
      // cannot bleed into the new run or its pending-message baseline.
      detach();
      return;
    }
    let active = true;
    getTaskRun(taskId)
      .then((run) => {
        if (!active) return;
        if (run) {
          attach(run.worker_id);
          return;
        }
        detach();
        getTaskStatus(taskId)
          .then((summary) => {
            if (active) setState(hydrateRunState(taskId, summary));
          })
          .catch(() => undefined);
      })
      .catch(() => undefined);
    return () => {
      active = false;
      streamRef.current?.abort();
    };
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
          const current = stateRef.current;
          if (current === null || TERMINAL.has(current.status) || current.hydrated) return;
          // The stream closed without a terminal event (the worker was killed after
          // the stop grace period): settle from the persisted summary instead of
          // leaving the composer stuck in "Stopping…".
          setStopPending(false);
          const id = taskIdRef.current || current.taskId;
          const settle = () =>
            setState((live) =>
              live === null
                ? live
                : { ...live, status: "stopped", approval: null, planQuestions: null },
            );
          if (!id) {
            settle();
            return;
          }
          getTaskStatus(id)
            .then((summary) => {
              const hydrated = hydrateRunState(id, summary);
              if (hydrated) setState(hydrated);
              else settle();
            })
            .catch(settle);
        },
      },
      { after: lastSeqRef.current },
    );
    streamRef.current = controller;
    setState((current) => (current === null ? initialRunState() : withConnected(current, true)));
    return () => controller.abort();
  }, [workerId, loadTasks]);

  const terminal = state !== null && TERMINAL.has(state.status);
  const watchedTaskId = state?.taskId || "";
  stateRef.current = state;
  taskIdRef.current = taskId;

  // One browser notification per live run that finishes while the tab is hidden.
  useEffect(() => {
    if (!state || state.hydrated) {
      wasLiveRef.current = false;
      return;
    }
    if (state.status === "running" || state.status === "starting" || state.status === "paused") {
      wasLiveRef.current = true;
      return;
    }
    if (!wasLiveRef.current) return;
    wasLiveRef.current = false;
    if (state.status === "completed" || state.status === "failed") notifyRunOutcome(state);
  }, [state]);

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
    // Only the route's own task has a merged transcript to reload; while the
    // draft route is still active its worker's task id is not on screen yet.
    if (!taskId) return;
    void reloadTranscript(taskId);
    void loadTasks(1);
  }, [terminal, taskId, reloadTranscript, loadTasks]);

  const currentTask = useMemo(
    () => tasks.find((task) => task.task_id === taskId) ?? null,
    [tasks, taskId],
  );

  const running = Boolean(workerId) && state !== null && !terminal && !stopPending;
  const paused = running && state?.status === "paused";

  // While anything is executing, keep the sidebar's live status fresh.
  const anyLive =
    running || tasks.some((task) => task.status === "running" || task.status === "paused");
  useEffect(() => {
    if (!anyLive) return;
    const timer = window.setInterval(() => {
      void loadTasks(loadedPagesRef.current || 1);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [anyLive, loadTasks]);

  // ---- actions -----------------------------------------------------------------------

  function fail(err: unknown) {
    if (err instanceof ApiError && err.status === 401) {
      setTokenPrompt(true);
      return;
    }
    setError(err instanceof Error ? err.message : String(err));
  }

  function addPending(text: string, attachments: AttachmentInfo[] = []): number {
    const id = ++pendingSeqRef.current;
    setPendingMessages((current) => {
      const existing = current.filter(
        (pending) => pending.text === text && pending.attachments.length === attachments.length,
      ).length;
      let serverMatches = 0;
      for (const message of liveMessages) {
        if (pendingCarried(message, { text, attachments })) serverMatches += 1;
      }
      return [...current, { id, text, baseline: serverMatches + existing, attachments }];
    });
    return id;
  }

  function removePending(id: number) {
    setPendingMessages((current) => current.filter((pending) => pending.id !== id));
  }

  async function handleCreate(goal: string, options: { exec_mode?: string; plan_mode?: string; task_reviewer_mode?: string }, attachments: AttachmentInfo[] = []) {
    setError("");
    const pendingId = addPending(goal, attachments);
    const attachmentIds = attachments.map((item) => item.upload_id);
    const overrides = {
      ...options,
      replan: nextRunReplan || undefined,
      review_only: nextRunReviewOnly || undefined,
    };
    setNextRunReplan(false);
    setNextRunReviewOnly(false);
    try {
      const run = await createRun(goal, taskId, Boolean(taskId), overrides, attachmentIds);
      if (!taskId) draftWorkerRef.current = run.worker_id;
      attach(run.worker_id);
      void loadTasks(1);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        const existing = typeof err.payload?.worker_id === "string" ? err.payload.worker_id : "";
        if (existing) {
          // Another tab (or a just-started run) owns this task: follow it and
          // treat the message the way the composer would on a live run.
          attach(existing);
          injectMessage(existing, goal, attachmentIds).catch((injectError) => {
            removePending(pendingId);
            fail(injectError);
          });
          return;
        }
      }
      removePending(pendingId);
      fail(err);
    }
  }

  function handleInject(text: string, attachments: AttachmentInfo[] = []) {
    if (!workerId) return;
    const pendingId = addPending(text, attachments);
    injectMessage(
      workerId,
      text,
      attachments.map((item) => item.upload_id),
    ).catch((err) => {
      removePending(pendingId);
      fail(err);
    });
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
        setPendingMessages([]);
        setTasks((current) => current.filter((task) => task.task_id !== taskId));
        navigate({ name: "new" });
        void loadTasks(1);
      })
      .catch(fail)
      .finally(() => setDeleting(false));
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

  const pendingChat: Omit<ChatMessage, "key">[] = pendingMessages.map((pending) => ({
    role: "user",
    content: pending.text,
    runId: "",
    // The optimistic bubble already shows chips; its text is the raw typed text
    // (no note), so `userTurnText` falls back to the content here.
    meta: pending.attachments.length
      ? {
          attachments: pending.attachments.map(({ name, size, kind }) => ({
            name,
            size,
            kind,
          })),
        }
      : undefined,
  }));
  const displayMessages: Omit<ChatMessage, "key">[] =
    route.name === "new" ? pendingChat : [...liveMessages, ...pendingChat];

  // A pending user bubble clears as soon as the server transcript carries it.
  useEffect(() => {
    if (pendingMessages.length === 0) return;
    setPendingMessages((current) => {
      const next = current.filter((pending) => {
        let carried = 0;
        for (const message of liveMessages) {
          if (pendingCarried(message, pending)) carried += 1;
        }
        return carried <= pending.baseline;
      });
      return next.length === current.length ? current : next;
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state, baseMessages, pendingMessages.length]);

  const showChat = route.name === "task" || route.name === "new";
  const title =
    route.name === "task"
      ? currentTask?.goal?.trim() || taskId
      : "New task";

  return (
    <div className={`app${sidebarOpen ? " sidebar-open" : ""}`}>
      <aside className="sidebar" data-testid="sidebar">
        <div className="sidebar-brand">
          <span className="wordmark">{APP_NAME}</span>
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
            setPendingMessages([]);
            navigate({ name: "task", taskId: id });
            setSidebarOpen(false);
          }}
          onNew={() => {
            setPendingMessages([]);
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
              { label: "Settings", onSelect: () => navigate({ name: "settings", field: "" }) },
              { label: "Dependencies", onSelect: () => navigate({ name: "dependencies" }) },
              { label: "Health", onSelect: () => navigate({ name: "health" }) },
              {
                label: `Theme: ${themeMode}`,
                onSelect: () =>
                  setTheme(themeMode === "system" ? "light" : themeMode === "light" ? "dark" : "system"),
              },
              {
                label:
                  browserNotifyPermission() === "denied"
                    ? "Browser notifications (blocked)"
                    : `${browserNotify ? "✓ " : ""}Browser notifications`,
                onSelect: () => {
                  if (browserNotify) setBrowserNotify(false);
                  else void enableBrowserNotify();
                },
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
          {route.name === "task" && state && <StatusStrip state={state} compact />}
          <span className="chat-header-actions">
            {route.name === "task" && (
              <>
                <button
                  type="button"
                  className="header-btn"
                  data-testid="logs-button"
                  onClick={() => setLogsOpen(true)}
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
                  onCopyId={() => void copyText(taskId)}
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

        {showChat && health?.model_configured === false && (
          <div className="setup-banner" data-testid="setup-banner" role="status">
            <div className="setup-banner-text">
              <strong>Finish setting up</strong>
              <span>
                No model endpoint looks configured yet. Pick a model and API base in Settings,
                and check Dependencies for anything missing.
              </span>
            </div>
            <div className="setup-banner-actions">
              <button
                type="button"
                className="primary"
                data-testid="setup-open-settings"
                onClick={() => navigate({ name: "settings", field: "model_name" })}
              >
                Set up model
              </button>
              <button
                type="button"
                data-testid="setup-open-dependencies"
                onClick={() => navigate({ name: "dependencies" })}
              >
                Dependencies
              </button>
            </div>
          </div>
        )}

        {route.name === "settings" ? (
          <SettingsPage key={route.field} onBack={backFromPage} focusField={route.field} />
        ) : route.name === "health" ? (
          <HealthPage onBack={backFromPage} />
        ) : route.name === "dependencies" ? (
          <DependenciesPage onBack={backFromPage} />
        ) : (
          <>
            <div className="chat-body">
              <MessageList messages={showChat ? displayMessages : []} />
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
                  {state.planQuestions && (
                    <PlanQuestionsCard
                      key={state.planQuestions.nonce}
                      card={state.planQuestions}
                      onResolve={(nonce, answers) =>
                        resolvePlanAnswers(workerId, nonce, answers).then(() => undefined)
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
                onSubmit={(goal, options, attachments) =>
                  void handleCreate(goal, options, attachments)
                }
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

      {logsOpen && taskId && (
        <LogsModal
          key={taskId}
          taskId={taskId}
          live={running}
          liveRunId={state?.runId || currentTask?.latest_run || ""}
          liveLines={state?.logs ?? []}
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
            <h3>{APP_NAME}</h3>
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
/** The shell: task sidebar, one chat route, hash routing (#/tasks/<id>,
 *  #/settings, #/health) and the `⋯` side menu. One live run attaches via SSE;
 *  the rest of the conversation reloads from the merged task transcript. */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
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
  type TranscriptMessage,
} from "./api";
import { ApprovalCard } from "./components/ApprovalCard";
import { PlanQuestionsCard } from "./components/PlanQuestionsCard";
import { Composer } from "./components/Composer";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { DisplayToggles } from "./components/DisplayToggles";
import { HealthPage } from "./components/HealthPage";
import { DependenciesPage } from "./components/DependenciesPage";
import { JobsPage } from "./components/JobsPage";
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
import type { RunEvent } from "./events";
import {
  applyEvents,
  dismissApproval,
  dismissPlanQuestions,
  hydrateRunState,
  initialRunState,
  seedRunState,
  withConnected,
  type RunState,
} from "./state";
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
/** Messages per transcript page: the newest page on open, then one per scroll-up. */
const TRANSCRIPT_PAGE = 30;
/** The full-transcript export ceiling (the server's own maximum). */
const EXPORT_LIMIT = 10_000;

/** One sent-but-not-yet-echoed user turn, shown optimistically in the chat. */
interface PendingMessage {
  id: number;
  text: string;
  attachments: AttachmentInfo[];
}

/** A message sent before the run's worker existed: injected once it attaches. */
interface QueuedSend {
  text: string;
  attachments: AttachmentInfo[];
  pendingId: number;
}

/** One fetched transcript entry mapped onto the chat list's shape. */
function toChatMessage(message: TranscriptMessage): Omit<ChatMessage, "key"> {
  return {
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
  };
}

/** One live transcript event mapped onto the chat list's shape. */
function liveToChat(message: RunState["messages"][number]): Omit<ChatMessage, "key"> {
  return {
    role: message.role,
    content: message.content,
    tool_calls: message.tool_calls,
    tool_call_id: message.tool_call_id,
    meta: message.meta,
    runId: message.run_id,
  };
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
  const [actionBusy, setActionBusy] = useState(false);
  const [error, setError] = useState("");

  const [tasks, setTasks] = useState<TaskInfo[]>([]);
  const [health, setHealth] = useState<{
    model_configured?: boolean;
    spa_built?: boolean;
  } | null>(null);
  const [taskTotal, setTaskTotal] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [tasksLoading, setTasksLoading] = useState(false);
  const [tasksLoadingMore, setTasksLoadingMore] = useState(false);
  const [loadedPages, setLoadedPages] = useState(0);
  const tasksRequestRef = useRef(0);
  const tasksLoadingMoreRef = useRef(false);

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
  const [transcriptLoading, setTranscriptLoading] = useState(false);
  const [olderCursor, setOlderCursor] = useState("");
  const [hasOlder, setHasOlder] = useState(false);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const olderInFlightRef = useRef(false);
  const olderRequestRef = useRef(0);
  /** Older pages currently prepended in front of the newest one. */
  const olderPagesRef = useRef(0);
  const [state, setState] = useState<RunState | null>(null);
  const [workerId, setWorkerId] = useState("");
  // A create/resume request is in flight: show the working indicator (and keep
  // the composer able to queue the next message) before a worker exists.
  const [pendingStart, setPendingStart] = useState(false);
  const creatingRef = useRef(false);
  const stopRequestedRef = useRef(false);
  const outboxRef = useRef<QueuedSend[]>([]);
  // Sent messages shown immediately, before the run's transcript event lands.
  const [pendingMessages, setPendingMessages] = useState<PendingMessage[]>([]);
  const pendingSeqRef = useRef(0);
  // The request id of the last submission: a failed send that is retried with
  // the same draft reuses it, so the server cannot duplicate the run/message.
  const submissionKeysRef = useRef<{ signature: string; key: string } | null>(null);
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

  const loadTasks = useCallback(
    async (pages = 1, options: { silent?: boolean; more?: boolean } = {}) => {
      const silent = options.silent === true;
      const more = options.more === true;
      const request = ++tasksRequestRef.current;
      if (!silent) setTasksLoading(true);
      if (more) {
        tasksLoadingMoreRef.current = true;
        setTasksLoadingMore(true);
      }
      try {
        let offset = 0;
        const pageTasks: TaskInfo[] = [];
        let total = 0;
        let hasMore = false;
        for (let page = 0; page < pages; page++) {
          const result = await listTasks(PAGE_SIZE, offset);
          if (request !== tasksRequestRef.current) return;
          pageTasks.push(...result.tasks);
          total = result.total;
          hasMore = result.has_more;
          offset = pageTasks.length;
        }
        if (request !== tasksRequestRef.current) return;
        setTasks(pageTasks);
        setTaskTotal(total);
        setHasMore(hasMore);
        setLoadedPages(pages);
        loadedPagesRef.current = pages;
      } catch (err) {
        if (request !== tasksRequestRef.current) return;
        if (err instanceof ApiError && err.status === 401) setTokenPrompt(true);
        else if (!silent) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (more) {
          tasksLoadingMoreRef.current = false;
          setTasksLoadingMore(false);
        }
        if (!silent) setTasksLoading(false);
      }
    },
    [],
  );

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
  const reloadTranscript = useCallback(async (id: string) => {
    // Only the newest request may land: a switch to another task (or the
    // New-task draft) must not be overwritten by an older fetch resolving late.
    const request = ++transcriptRequestRef.current;
    // Any in-flight older page belongs to the list being replaced.
    olderRequestRef.current += 1;
    olderInFlightRef.current = false;
    olderPagesRef.current = 0;
    setLoadingOlder(false);
    if (!id) {
      setBaseMessages([]);
      setHasOlder(false);
      setOlderCursor("");
      setTranscriptLoading(false);
      return;
    }
    setTranscriptLoading(true);
    try {
      const result = await getTaskTranscript(id, { limit: TRANSCRIPT_PAGE });
      if (request !== transcriptRequestRef.current) return;
      setBaseMessages(result.messages.map(toChatMessage));
      setHasOlder(Boolean(result.has_more));
      setOlderCursor(result.next_before || "");
    } catch (err) {
      if (request !== transcriptRequestRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (request === transcriptRequestRef.current) setTranscriptLoading(false);
    }
  }, []);

  const loadOlderMessages = useCallback(async () => {
    if (!taskId || !hasOlder || !olderCursor || olderInFlightRef.current) return;
    olderInFlightRef.current = true;
    const request = ++olderRequestRef.current;
    setLoadingOlder(true);
    try {
      const result = await getTaskTranscript(taskId, {
        limit: TRANSCRIPT_PAGE,
        before: olderCursor,
      });
      if (request !== olderRequestRef.current) return;
      const older = result.messages.map(toChatMessage);
      if (older.length > 0) {
        olderPagesRef.current += 1;
        setBaseMessages((current) => [...older, ...current]);
      }
      setHasOlder(Boolean(result.has_more));
      setOlderCursor(result.next_before || "");
    } catch (err) {
      if (request === olderRequestRef.current) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (request === olderRequestRef.current) {
        olderInFlightRef.current = false;
        setLoadingOlder(false);
      }
    }
  }, [taskId, hasOlder, olderCursor]);

  useEffect(() => {
    lastSeqRef.current = null;
    setStopPending(false);
    // A task switch starts from the newest page; the previous task's bubbles
    // must not sit under the new title while it loads.
    olderPagesRef.current = 0;
    setBaseMessages([]);
    setHasOlder(false);
    setOlderCursor("");
    void reloadTranscript(taskId);
    // The task list carries live status: refresh it when the selected task changes.
    void loadTasks(loadedPagesRef.current || 1, { silent: true });
  }, [taskId, reloadTranscript, loadTasks]);

  // ---- live run attach --------------------------------------------------------------

  const attach = useCallback((id: string) => {
    // Already streaming this worker: re-attaching would wipe the live state and
    // the stream effect would not restart (workerId is unchanged).
    if (workerIdRef.current === id) return;
    const previous = stateRef.current;
    const sameTask = Boolean(taskIdRef.current) && previous?.taskId === taskIdRef.current;
    workerIdRef.current = id;
    streamRef.current?.abort();
    lastSeqRef.current = null;
    setStopPending(false);
    setPendingStart(false);
    setWorkerId(id);
    setState(seedRunState(sameTask ? previous : null));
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
    // Coalesce events into one state update per batch (microtask) so a burst of
    // transcript events — e.g. a plan document and its summary, or the replay on
    // attach — renders once instead of flashing intermediate frames.
    const pending: RunEvent[] = [];
    let scheduled = false;
    const flush = () => {
      scheduled = false;
      if (pending.length === 0) return;
      const batch = pending.splice(0, pending.length);
      setState((current) => (current === null ? current : applyEvents(current, batch)));
    };
    const schedule = () => {
      if (scheduled) return;
      scheduled = true;
      if (typeof queueMicrotask === "function") queueMicrotask(flush);
      else void Promise.resolve().then(flush);
    };
    const controller = streamRun(
      workerId,
      {
        onEvent: (event) => {
          if (typeof event.seq === "number") lastSeqRef.current = event.seq;
          pending.push(event);
          schedule();
        },
        onId: (seq) => {
          lastSeqRef.current = seq;
        },
        onDrop: () => setState((current) => (current === null ? current : withConnected(current, false))),
        onFinish: () => {
          flush();
          // The worker has exited: re-list so a finished task's live pulse clears
          // (the terminal refresh can race the server marking the worker done).
          void loadTasks(loadedPagesRef.current || 1, { silent: true });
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
    return () => {
      // Drop buffered events of the stream being torn down: a new worker resets
      // the state and must not receive the previous run's tail.
      pending.length = 0;
      controller.abort();
    };
  }, [workerId, loadTasks]);

  const terminal = state !== null && TERMINAL.has(state.status);
  const provisionalState: RunState | null = pendingStart
    ? {
        ...seedRunState(state && taskId && state.taskId === taskId ? state : null),
        status: "starting",
      }
    : null;
  const displayState = provisionalState ?? state;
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
  // A layout effect so folding the live tail into a paged-back window lands
  // before paint and the finished turn never flashes away.
  useLayoutEffect(() => {
    if (!terminal) return;
    setStopPending(false);
    // Only the route's own task has a merged transcript to reload; while the
    // draft route is still active its worker's task id is not on screen yet.
    if (!taskId) return;
    // A task opened from its saved status (no live run this page load) already
    // fetched its newest page; fetching it again could land after an older page
    // was loaded and replace the whole window with that single page.
    const current = stateRef.current;
    if (current?.hydrated) return;
    if (current && olderPagesRef.current > 0 && current.messages.length > 0) {
      // Keep the pages the person paged back through: fold the finished run's
      // live messages into the loaded window instead of resetting to one page.
      const runId = current.runId;
      setBaseMessages((existing) => [
        ...existing.filter((message) => !runId || message.runId !== runId),
        ...current.messages.map(liveToChat),
      ]);
    } else {
      void reloadTranscript(taskId);
    }
    void loadTasks(loadedPagesRef.current || 1, { silent: true });
  }, [terminal, taskId, reloadTranscript, loadTasks]);

  const currentTask = useMemo(
    () => tasks.find((task) => task.task_id === taskId) ?? null,
    [tasks, taskId],
  );

  const live = Boolean(workerId) && state !== null && !terminal;
  const running = live && !stopPending;
  const paused = running && state?.status === "paused";
  const composerBusy = live || pendingStart;

  // While anything is executing, keep the sidebar's live status fresh.
  const anyLive =
    running || tasks.some((task) => task.status === "running" || task.status === "paused");
  useEffect(() => {
    if (!anyLive) return;
    const timer = window.setInterval(() => {
      if (tasksLoadingMoreRef.current) return;
      void loadTasks(loadedPagesRef.current || 1, { silent: true });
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
    setPendingMessages((current) => [...current, { id, text, attachments }]);
    return id;
  }

  function keyForSubmission(signature: string): string {
    if (submissionKeysRef.current?.signature === signature) {
      return submissionKeysRef.current.key;
    }
    const key =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
    submissionKeysRef.current = { signature, key };
    return key;
  }

  function removePending(id: number) {
    setPendingMessages((current) => current.filter((pending) => pending.id !== id));
  }

  function dismissCard(kind: "approval" | "plan", nonce: string) {
    setState((current) => {
      if (current === null) return current;
      return kind === "approval"
        ? dismissApproval(current, nonce)
        : dismissPlanQuestions(current, nonce);
    });
  }

  function stopWorker(id: string) {
    setStopPending(true);
    stopRun(id).catch((err) => {
      setStopPending(false);
      fail(err);
    });
  }

  /** Queue a send that arrived while the first create/resume was in flight. */
  function queueForAttach(text: string, attachments: AttachmentInfo[] = []) {
    if (!text.trim() && attachments.length === 0) return;
    const pendingId = addPending(text, attachments);
    outboxRef.current.push({ text, attachments, pendingId });
  }

  async function flushOutbox(id: string) {
    const queued = outboxRef.current.splice(0);
    for (const item of queued) {
      const attachmentIds = item.attachments.map((entry) => entry.upload_id);
      try {
        await injectMessage(
          id,
          item.text,
          attachmentIds,
          keyForSubmission(`inject|${id}|${item.text}|${attachmentIds.join(",")}`),
        );
        submissionKeysRef.current = null;
      } catch (err) {
        removePending(item.pendingId);
        fail(err);
      }
    }
  }

  async function handleCreate(goal: string, options: { exec_mode?: string; plan_mode?: string; task_reviewer_mode?: string }, attachments: AttachmentInfo[] = []) {
    if (creatingRef.current) {
      queueForAttach(goal, attachments);
      return;
    }
    setError("");
    creatingRef.current = true;
    setPendingStart(true);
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
      const requestKey = keyForSubmission(
        `create|${taskId}|${goal}|${attachmentIds.join(",")}`,
      );
      const run = await createRun(
        goal,
        taskId,
        Boolean(taskId),
        overrides,
        attachmentIds,
        requestKey,
      );
      submissionKeysRef.current = null;
      if (!taskId) draftWorkerRef.current = run.worker_id;
      attach(run.worker_id);
      if (stopRequestedRef.current) {
        stopRequestedRef.current = false;
        for (const item of outboxRef.current.splice(0)) removePending(item.pendingId);
        stopWorker(run.worker_id);
      } else {
        void flushOutbox(run.worker_id);
      }
      void loadTasks(loadedPagesRef.current || 1, { silent: true });
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        const existing = typeof err.payload?.worker_id === "string" ? err.payload.worker_id : "";
        if (existing) {
          // Another tab (or a just-started run) owns this task: follow it and
          // treat the message the way the composer would on a live run.
          attach(existing);
          try {
            await injectMessage(
              existing,
              goal,
              attachmentIds,
              keyForSubmission(`inject|${existing}|${goal}|${attachmentIds.join(",")}`),
            );
            submissionKeysRef.current = null;
            if (stopRequestedRef.current) {
              stopRequestedRef.current = false;
              for (const item of outboxRef.current.splice(0)) removePending(item.pendingId);
              stopWorker(existing);
            } else {
              await flushOutbox(existing);
            }
          } catch (injectError) {
            stopRequestedRef.current = false;
            setStopPending(false);
            for (const item of outboxRef.current.splice(0)) removePending(item.pendingId);
            removePending(pendingId);
            fail(injectError);
            throw injectError;
          }
          return;
        }
      }
      stopRequestedRef.current = false;
      setStopPending(false);
      for (const item of outboxRef.current.splice(0)) removePending(item.pendingId);
      removePending(pendingId);
      fail(err);
      // Rethrow so the composer restores the draft text and attachments for a retry.
      throw err;
    } finally {
      creatingRef.current = false;
      setPendingStart(false);
    }
  }

  async function handleInject(text: string, attachments: AttachmentInfo[] = []) {
    if (!workerId) {
      if (creatingRef.current) queueForAttach(text, attachments);
      return;
    }
    const pendingId = addPending(text, attachments);
    const attachmentIds = attachments.map((item) => item.upload_id);
    try {
      await injectMessage(
        workerId,
        text,
        attachmentIds,
        keyForSubmission(`inject|${workerId}|${text}|${attachmentIds.join(",")}`),
      );
      submissionKeysRef.current = null;
    } catch (err) {
      removePending(pendingId);
      fail(err);
      throw err;
    }
  }

  function handleStop() {
    if (stopPending) return;
    if (!workerId) {
      if (creatingRef.current) {
        stopRequestedRef.current = true;
        setStopPending(true);
      }
      return;
    }
    stopWorker(workerId);
  }

  function handlePauseResume() {
    if (!workerId || !state || actionBusy) return;
    const action = state.status === "paused" ? resumeRun : pauseRun;
    setActionBusy(true);
    action(workerId)
      .catch(fail)
      .finally(() => setActionBusy(false));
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
        void loadTasks(loadedPagesRef.current || 1, { silent: true });
      })
      .catch(fail)
      .finally(() => setDeleting(false));
  }

  async function exportTranscript() {
    if (!taskId) return;
    // Export the whole task, not just the pages currently loaded in the view.
    let messages: Omit<ChatMessage, "key">[];
    try {
      const result = await getTaskTranscript(taskId, { limit: EXPORT_LIMIT });
      messages = result.messages.map(toChatMessage);
    } catch (err) {
      fail(err);
      return;
    }
    const lines = messages.map((message) => {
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
    void loadTasks(loadedPagesRef.current || loadedPages || 1);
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
            ...state.messages.map(liveToChat),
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

  // A pending user bubble clears as soon as the run's live transcript (which
  // replays from seq 0) or the reloaded newest page carries it. Match one
  // source message per pending bubble so rapid duplicate texts keep their
  // second optimistic bubble until a second echo arrives. While a new run is
  // live, only its own messages count (older history never clears a new send).
  useEffect(() => {
    if (pendingMessages.length === 0) return;
    const source =
      state && !terminal
        ? state.messages
        : [...baseMessages, ...(state?.messages ?? [])];
    setPendingMessages((current) => {
      if (current.length === 0) return current;
      const used = new Set<number>();
      const matched = new Set<number>();
      current.forEach((pending, pendingIndex) => {
        for (let index = 0; index < source.length; index += 1) {
          if (used.has(index)) continue;
          if (pendingCarried(source[index], pending)) {
            used.add(index);
            matched.add(pendingIndex);
            break;
          }
        }
      });
      if (matched.size === 0) return current;
      return current.filter((_, index) => !matched.has(index));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state, baseMessages, pendingMessages.length, terminal]);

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
          loadingMore={tasksLoadingMore}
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
          onLoadMore={() => void loadTasks(loadedPagesRef.current + 1, { more: true })}
          onOpenMenu={() => setSideMenuOpen((open) => !open)}
        />
        {sideMenuOpen && (
          <Menu
            testId="side-menu"
            placement="up"
            items={[
              { label: "Settings", onSelect: () => navigate({ name: "settings", field: "" }) },
              { label: "Jobs", onSelect: () => navigate({ name: "jobs" }) },
              { label: "Dependencies", onSelect: () => navigate({ name: "dependencies" }) },
              { label: "Health", onSelect: () => navigate({ name: "health" }) },
              ...(["system", "light", "dark"] as const).map((mode) => ({
                label: `Theme: ${mode}`,
                checked: themeMode === mode,
                onSelect: () => setTheme(mode),
              })),
              {
                label:
                  browserNotifyPermission() === "denied"
                    ? "Browser notifications (blocked)"
                    : "Browser notifications",
                checked: browserNotify,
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
          {route.name === "task" && displayState && <StatusStrip state={displayState} compact />}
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
                  busy={actionBusy}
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
        ) : route.name === "jobs" ? (
          <JobsPage
            onBack={backFromPage}
            onOpenTask={(id) => navigate({ name: "task", taskId: id })}
          />
        ) : (
          <>
            <div className="chat-body">
              <MessageList
                messages={showChat ? displayMessages : []}
                loading={route.name === "task" && transcriptLoading && baseMessages.length === 0}
                hasOlder={route.name === "task" && hasOlder}
                loadingOlder={loadingOlder}
                onLoadOlder={() => void loadOlderMessages()}
              />
              {showChat && displayState && <WorkingIndicator state={displayState} />}
              {route.name === "task" && workerId && state && (
                <>
                  {state.approval && (
                    <ApprovalCard
                      card={state.approval}
                      onResolve={(nonce, decision) =>
                        resolveApproval(workerId, nonce, decision)
                          .then(() => dismissCard("approval", nonce))
                          .catch((err) => {
                            // A card that already timed out (or was answered in another
                            // tab) is closed, not an error to show.
                            if (err instanceof ApiError && err.status === 404) {
                              dismissCard("approval", nonce);
                              return;
                            }
                            throw err;
                          })
                      }
                    />
                  )}
                  {state.planQuestions && (
                    <PlanQuestionsCard
                      key={state.planQuestions.nonce}
                      card={state.planQuestions}
                      onResolve={(nonce, answers) =>
                        resolvePlanAnswers(workerId, nonce, answers)
                          .then(() => dismissCard("plan", nonce))
                          .catch((err) => {
                            if (err instanceof ApiError && err.status === 404) {
                              dismissCard("plan", nonce);
                              return;
                            }
                            throw err;
                          })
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
                    : live
                      ? state?.status === "paused"
                        ? "inject-resume"
                        : "inject"
                      : "resume"
                }
                running={composerBusy}
                stopping={stopPending}
                disabled={route.name === "task" && !taskId}
                onSubmit={handleCreate}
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
  busy = false,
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
  busy?: boolean;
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
                  disabled: busy,
                  onSelect: onPauseResume,
                }]
              : []),
            {
              label: "Replan next run",
              checked: replan,
              onSelect: onToggleReplan,
            },
            {
              label: "Review only",
              checked: reviewOnly,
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
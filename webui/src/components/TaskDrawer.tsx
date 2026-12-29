/** The right drawer: Plan, Context ("what the model sees") and Files tabs,
 *  reusing the plan / context / workspace panels. The context tab combines the
 *  live run's measurement with the saved snapshot the next resume starts from. */

import { useEffect, useState } from "react";
import { getTaskContext, type TaskContext } from "../api";
import type { ContextInfo, RunState } from "../state";
import { ContextPanel } from "./ContextPanel";
import { PlanPanel } from "./PlanPanel";
import { SkeletonRows } from "./Skeleton";
import { WorkspacePanel } from "./WorkspacePanel";

const TABS = [
  { id: "plan", label: "plan" },
  { id: "context", label: "context" },
  { id: "files", label: "files" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export function TaskDrawer({
  taskId,
  state,
  refreshKey,
  onClose,
}: {
  taskId: string;
  state: RunState | null;
  /** Any change that should re-pull plan/context. */
  refreshKey: string;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<TabId>("plan");
  const [taskContext, setTaskContext] = useState<TaskContext | null>(null);
  const [contextLoading, setContextLoading] = useState(true);

  useEffect(() => {
    let live = true;
    setContextLoading(true);
    getTaskContext(taskId)
      .then((loaded) => {
        if (live) setTaskContext(loaded);
      })
      .catch(() => {
        if (live) setTaskContext(null);
      })
      .finally(() => {
        if (live) setContextLoading(false);
      });
    return () => {
      live = false;
    };
  }, [taskId, refreshKey]);

  return (
    <aside className="task-drawer" data-testid="task-drawer">
      <header className="drawer-head">
        <div className="drawer-tabs" role="tablist">
          {TABS.map((entry) => (
            <button
              key={entry.id}
              type="button"
              role="tab"
              aria-selected={entry.id === tab}
              data-testid={`drawer-tab-${entry.id}`}
              className={entry.id === tab ? "drawer-tab-active" : undefined}
              onClick={() => setTab(entry.id)}
            >
              {entry.label}
            </button>
          ))}
        </div>
        <button type="button" data-testid="drawer-close" onClick={onClose} aria-label="Close drawer">
          ✕
        </button>
      </header>
      <div className="drawer-body">
        {tab === "plan" && <PlanPanel taskId={taskId} refreshKey={refreshKey} />}
        {tab === "context" && (
          <ContextTab
            state={state}
            contextLabel={formatContext(state?.context ?? null)}
            taskContext={taskContext}
            loading={contextLoading}
          />
        )}
        {tab === "files" && <WorkspacePanel taskId={taskId} />}
      </div>
    </aside>
  );
}

function formatContext(context: ContextInfo | null): string {
  if (!context) return "";
  return context.limit
    ? `${context.tokens} / ${context.limit} (${context.source})`
    : `${context.tokens} (${context.source})`;
}

function ContextTab({
  state,
  contextLabel,
  taskContext,
  loading = false,
}: {
  state: RunState | null;
  contextLabel: string;
  taskContext: TaskContext | null;
  loading?: boolean;
}) {
  const pointer = taskContext?.pointer ?? null;
  const snapshot = taskContext?.snapshot ?? null;
  return (
    <div className="context-tab" data-testid="context-tab">
      <section className="context-section" data-testid="context-live">
        <h4>this run</h4>
        {state ? (
          <>
            <ContextPanel context={state.context} lastCompaction={state.lastCompaction} />
            <dl className="context-facts">
              <div>
                <dt>context messages</dt>
                <dd data-testid="context-message-count">{state.contextMessages ?? "—"}</dd>
              </div>
              <div>
                <dt>iterations</dt>
                <dd data-testid="context-iteration-count">{state.iteration}</dd>
              </div>
              <div>
                <dt>tool calls</dt>
                <dd data-testid="context-tool-count">
                  {state.toolCallsMade === null ? "—" : state.toolCallsMade}
                </dd>
              </div>
              <div>
                <dt>total tokens</dt>
                <dd data-testid="context-token-count">{state.cumulative.total_tokens}</dd>
              </div>
              <div>
                <dt>compactions</dt>
                <dd data-testid="context-compaction-count">{state.compactions}</dd>
              </div>
              {contextLabel && (
                <div>
                  <dt>context</dt>
                  <dd data-testid="context-live-tokens">{contextLabel}</dd>
                </div>
              )}
            </dl>
            {state.lastCompaction && (
              <p className="context-compaction" data-testid="context-last-compaction">
                last compaction {state.lastCompaction.before} → ~{state.lastCompaction.after} tokens (
                {state.lastCompaction.source})
              </p>
            )}
            {state.lastCompaction?.checkpoint && (
              <details data-testid="context-checkpoint">
                <summary>checkpoint</summary>
                <pre>{state.lastCompaction.checkpoint}</pre>
              </details>
            )}
          </>
        ) : (
          <p className="context-empty" data-testid="context-no-live">
            No live run — open a task with a run attached to see this run's measurement.
          </p>
        )}
      </section>
      <section className="context-section" data-testid="context-snapshot">
        <h4>snapshot the model resumes from</h4>
        {loading && pointer === null ? (
          <>
            <SkeletonRows rows={2} />
            <span className="sr-only" role="status">
              loading context…
            </span>
          </>
        ) : pointer ? (
          <dl className="context-facts">
            <div>
              <dt>run</dt>
              <dd data-testid="context-snapshot-run">{pointer.run_id}</dd>
            </div>
            <div>
              <dt>status</dt>
              <dd data-testid="context-snapshot-status">{pointer.status}</dd>
            </div>
            {pointer.updated_at && (
              <div>
                <dt>saved</dt>
                <dd data-testid="context-snapshot-saved">{pointer.updated_at}</dd>
              </div>
            )}
            {snapshot && (
              <>
                <div>
                  <dt>messages</dt>
                  <dd data-testid="context-snapshot-messages">{snapshot.messages}</dd>
                </div>
                <div>
                  <dt>iterations</dt>
                  <dd data-testid="context-snapshot-iterations">{snapshot.iterations}</dd>
                </div>
                <div>
                  <dt>tool calls</dt>
                  <dd data-testid="context-snapshot-tools">{snapshot.tool_calls_made}</dd>
                </div>
                <div>
                  <dt>session tokens</dt>
                  <dd data-testid="context-snapshot-tokens">
                    {snapshot.cumulative_usage.total_tokens ?? 0}
                  </dd>
                </div>
              </>
            )}
          </dl>
        ) : (
          <p className="context-empty" data-testid="context-snapshot-empty">
            No snapshot yet — this task predates checkpoint resume; its next run records one.
          </p>
        )}
        {snapshot?.summary && (
          <details data-testid="context-snapshot-summary">
            <summary>summary</summary>
            <pre>{snapshot.summary}</pre>
          </details>
        )}
      </section>
    </div>
  );
}

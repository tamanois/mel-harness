/** The task-only sidebar: New task, paged task rows (goal, age, live pulse,
 *  selection), "See more", and the bottom `⋯` menu trigger. Mobile: a drawer. */

import type { TaskInfo } from "../api";

function relTime(iso: string): string {
  const then = Date.parse(iso);
  if (!Number.isFinite(then)) return "";
  const seconds = Math.max(0, (Date.now() - then) / 1000);
  if (seconds < 60) return "just now";
  const minutes = seconds / 60;
  if (minutes < 60) return `${Math.floor(minutes)}m ago`;
  const hours = minutes / 60;
  if (hours < 24) return `${Math.floor(hours)}h ago`;
  const days = hours / 24;
  if (days < 7) return `${Math.floor(days)}d ago`;
  return new Date(then).toISOString().slice(0, 10);
}

export function TaskSidebar({
  tasks,
  total,
  hasMore,
  loading = false,
  activeTaskId,
  onSelect,
  onNew,
  onLoadMore,
  onOpenMenu,
}: {
  tasks: TaskInfo[];
  total: number;
  hasMore: boolean;
  loading?: boolean;
  activeTaskId: string;
  onSelect: (taskId: string) => void;
  onNew: () => void;
  onLoadMore: () => void;
  onOpenMenu: () => void;
}) {
  return (
    <div className="task-sidebar" data-testid="task-sidebar">
      <button
        type="button"
        className="new-task"
        data-testid="new-task"
        onClick={onNew}
      >
        ＋ New task
      </button>
      <div className="task-list" data-testid="task-list">
        {tasks.length === 0 && !loading && (
          <p className="task-sidebar-empty" data-testid="task-sidebar-empty">
            No tasks yet.
          </p>
        )}
        {tasks.map((task) => {
          const goal = task.goal?.trim() || task.task_id;
          return (
            <button
              key={task.task_id}
              type="button"
              className={`task-row ${task.task_id === activeTaskId ? "task-row-active" : ""}`}
              data-testid="task-row"
              data-task-id={task.task_id}
              data-live={task.active_worker_id ? "true" : "false"}
              aria-current={task.task_id === activeTaskId}
              onClick={() => onSelect(task.task_id)}
            >
              <span className="task-row-main">
                <span className="task-row-goal" data-testid="task-row-goal">
                  {goal.length > 90 ? `${goal.slice(0, 90)}…` : goal}
                </span>
                <span className="task-row-meta">
                  {task.active_worker_id && (
                    <span className="task-pulse" data-testid="task-pulse" aria-label="running" />
                  )}
                  <span data-testid="task-row-age">{relTime(task.updated_at || task.created_at)}</span>
                </span>
              </span>
            </button>
          );
        })}
        {hasMore && (
          <button
            type="button"
            className="link see-more"
            data-testid="see-more"
            disabled={loading}
            onClick={onLoadMore}
          >
            {loading ? "loading…" : `See more (${total - tasks.length})`}
          </button>
        )}
      </div>
      <div className="sidebar-footer">
        <button
          type="button"
          className="side-menu-trigger"
          data-testid="side-menu-trigger"
          aria-haspopup="menu"
          onClick={onOpenMenu}
        >
          ⋯
        </button>
      </div>
    </div>
  );
}
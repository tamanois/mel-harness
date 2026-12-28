/** The dependencies page (`#/dependencies`): a read-only offline probe of every
 *  runtime/package/endpoint the harness can use, plus the whitelisted one-click
 *  install actions. The probe never touches the network; installs run server-side
 *  as one job at a time with a live output tail. */

import { useEffect, useRef, useState } from "react";
import {
  getDependencies,
  getDependencyJob,
  startDependencyInstall,
  type DependencyAction,
  type DependencyItem,
  type DependencyJob,
  type DependencyProbe,
} from "../api";

const STATUS_LABEL: Record<string, string> = {
  ok: "ready",
  missing: "missing",
  "misconfigured": "check config",
  optional: "optional",
  disabled: "off",
};

const JOB_LABEL: Record<string, string> = {
  running: "running…",
  ok: "finished",
  failed: "failed",
  timeout: "timed out",
};

function Section({
  title,
  items,
  actions,
  busy = false,
  onInstall,
}: {
  title: string;
  items: DependencyItem[];
  actions: DependencyAction[];
  busy?: boolean;
  onInstall: (id: string) => void;
}) {
  return (
    <section className="deps-section" data-testid={`deps-section-${title}`}>
      <h3>{title}</h3>
      <ul className="deps-list">
        {items.map((item) => {
          const itemActions = item.actions
            .map((id) => actions.find((action) => action.id === id))
            .filter((action): action is DependencyAction => Boolean(action));
          return (
            <li
              key={item.id}
              className="deps-item"
              data-testid={`deps-item-${item.id}`}
              data-status={item.status}
            >
              <div className="deps-item-head">
                <strong>{item.label}</strong>
                <span className={`deps-status deps-status-${item.status}`}>
                  {STATUS_LABEL[item.status] ?? item.status}
                </span>
              </div>
              <p className="deps-detail">{item.detail}</p>
              <p className="deps-meta">
                {item.version ? `v${item.version} · ` : ""}
                needed for {item.needed_for}
                {item.path ? ` · ${item.path}` : ""}
              </p>
              <div className="deps-item-actions">
                {itemActions.map((action) => (
                  <button
                    key={action.id}
                    type="button"
                    className="link deps-install"
                    data-testid={`deps-install-${action.id}`}
                    disabled={!action.available || busy}
                    title={action.available ? "" : action.reason}
                    onClick={() => onInstall(action.id)}
                  >
                    {action.available ? action.label : `${action.label} — unavailable`}
                  </button>
                ))}
                {!itemActions.length && item.setting && (
                  <span className="deps-setting-hint">configured via {item.setting}</span>
                )}
                {!itemActions.length && item.install_hint ? (
                  <code className="deps-hint" data-testid={`deps-hint-${item.id}`}>
                    {item.install_hint}
                  </code>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export function DependenciesPage({ onBack }: { onBack: () => void }) {
  const [probe, setProbe] = useState<DependencyProbe | null>(null);
  const [actions, setActions] = useState<DependencyAction[]>([]);
  const [job, setJob] = useState<DependencyJob | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [starting, setStarting] = useState(false);
  const timerRef = useRef<number | null>(null);

  const load = () => {
    if (loading) return;
    setLoading(true);
    getDependencies()
      .then((payload) => {
        setProbe(payload.probe);
        setActions(payload.actions);
        setJob(payload.job);
        setError("");
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, []);

  // One poller while a job runs; it stops the moment the job settles.
  useEffect(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (job?.status === "running") {
      timerRef.current = window.setInterval(() => {
        getDependencyJob(job.job_id)
          .then(setJob)
          .catch(() => setJob(null));
      }, 1000);
    }
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [job?.status, job?.job_id]);

  const install = (actionId: string) => {
    if (starting || job?.status === "running") return;
    setStarting(true);
    startDependencyInstall(actionId)
      .then(setJob)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setStarting(false));
  };

  const categories = probe
    ? [...new Set(probe.items.map((item) => item.category))]
    : [];

  return (
    <div className="health-page deps-page" data-testid="deps-page">
      <header className="health-head">
        <button type="button" className="link" data-testid="deps-back" onClick={onBack}>
          ← back
        </button>
        <h2>Dependencies</h2>
        {probe && (
          <span className="deps-summary" data-testid="deps-summary">
            {probe.summary.ok}/{probe.summary.total} ready
            {probe.summary.attention > 0 ? ` · ${probe.summary.attention} need attention` : ""}
            {probe.summary.optional > 0 ? ` · ${probe.summary.optional} optional` : ""}
          </span>
        )}
        <button type="button" data-testid="deps-recheck" disabled={loading} onClick={load}>
          {loading ? "checking…" : "re-check"}
        </button>
      </header>
      {error && (
        <p className="error-banner" data-testid="deps-error">
          {error}
        </p>
      )}
      {job && (
        <section className="deps-job" data-testid="deps-job" data-status={job.status}>
          <header>
            <strong>
              {actions.find((action) => action.id === job.action_id)?.label ?? job.action_id}
            </strong>
            <span className={`deps-status deps-job-${job.status}`} data-testid="deps-job-status">
              {JOB_LABEL[job.status] ?? job.status}
              {job.exit_code !== null ? ` (${job.exit_code})` : ""}
            </span>
          </header>
          <pre className="deps-job-output" data-testid="deps-job-output">
            {job.output.join("\n")}
          </pre>
        </section>
      )}
      {!probe && !error && <p>probing…</p>}
      {probe &&
        categories.map((category) => (
          <Section
            key={category}
            title={category}
            items={probe.items.filter((item) => item.category === category)}
            actions={actions}
            busy={starting || job?.status === "running"}
            onInstall={install}
          />
        ))}
    </div>
  );
}

/** The health page (`#/health`): server identity, model + dirs, and the
 *  server log tail for debugging setups. */

import { useEffect, useState } from "react";
import { getHealth, tailLogs, type HealthInfo } from "../api";

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="health-row" data-testid={`health-row-${label}`}>
      <dt>{label}</dt>
      <dd data-testid={`health-value-${label}`}>{value}</dd>
    </div>
  );
}

export function HealthPage({ onBack }: { onBack: () => void }) {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [error, setError] = useState("");
  const [logLines, setLogLines] = useState<string[] | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  if (error) {
    return (
      <div className="health-page" data-testid="health-page">
        <button type="button" className="link" data-testid="health-back" onClick={onBack}>
          ← back
        </button>
        <p className="error-banner">{error}</p>
      </div>
    );
  }
  if (!health) {
    return (
      <div className="health-page" data-testid="health-page">
        <p>loading…</p>
      </div>
    );
  }

  return (
    <div className="health-page" data-testid="health-page">
      <header className="health-head">
        <button type="button" className="link" data-testid="health-back" onClick={onBack}>
          ← back
        </button>
        <h2>Health</h2>
        <button
          type="button"
          className="link"
          data-testid="health-deps-link"
          onClick={() => {
            window.location.hash = "#/dependencies";
          }}
        >
          dependencies →
        </button>
        <span className={`health-badge ${health.ok ? "health-ok" : "health-bad"}`} data-testid="health-badge">
          {health.ok ? "ok" : "unhealthy"}
        </span>
      </header>
      <dl className="health-facts" data-testid="health-facts">
        <Row label="name" value={health.name || "—"} />
        <Row label="model" value={health.model || "—"} />
        <Row label="api_base" value={health.api_base || "default"} />
        <Row label="api_key" value={health.api_key_set ? "set" : "not set"} />
        <Row label="auth" value={health.auth_required ? "token required" : "open"} />
        <Row label="workspace" value={health.workspace} />
        <Row label="agent_dir" value={health.agent_dir} />
        <Row label="tasks_dir" value={health.tasks_dir} />
        <Row label="log_path" value={health.log_path || "—"} />
        <Row label="settings_overlay" value={health.overlay_active ? "active" : "inactive"} />
        <Row label="schema_version" value={String(health.schema_version)} />
      </dl>
      <section className="health-log">
        <header>
          <h3>server log tail</h3>
          <button
            type="button"
            data-testid="health-log-refresh"
            onClick={() =>
              tailLogs(120)
                .then((result) => setLogLines(result.lines))
                .catch(() => setLogLines(["(no log file)"]))
            }
          >
            refresh
          </button>
        </header>
        <pre className="health-log-body" data-testid="health-log-body">
          {logLines === null ? "press refresh to load" : logLines.join("\n")}
        </pre>
      </section>
    </div>
  );
}
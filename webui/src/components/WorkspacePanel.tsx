/** A read-only browser over the task's workspace and `.task/` evidence. */

import { useCallback, useEffect, useState } from "react";
import { listFiles, readFile, type FileContent, type FileEntry } from "../api";

const TABS: Array<{ id: string; label: string; root: string }> = [
  { id: "workspace", label: "workspace", root: "." },
  { id: "evidence", label: "evidence", root: ".task/evidence" },
];

const EVIDENCE_ROOT = ".task/evidence";

export function WorkspacePanel({ taskId }: { taskId: string }) {
  const [tab, setTab] = useState(TABS[0].id);
  const [path, setPath] = useState(TABS[0].root);
  const [entries, setEntries] = useState<FileEntry[] | null>(null);
  const [content, setContent] = useState<FileContent | null>(null);
  const [error, setError] = useState("");

  const root = TABS.find((entry) => entry.id === tab)?.root ?? TABS[0].root;

  const refresh = useCallback(
    (at: string) => {
      listFiles(taskId, at)
        .then((listing) => {
          setEntries(listing.entries);
          setError("");
        })
        .catch((err) => {
          const message = err instanceof Error ? err.message : String(err);
          // A fresh task has no evidence directory yet: an empty tab, not an error.
          if (at === EVIDENCE_ROOT && message.startsWith("path not found")) {
            setEntries([]);
            setError("");
            return;
          }
          setEntries(null);
          setError(message);
        });
    },
    [taskId],
  );

  useEffect(() => {
    setPath(root);
    setContent(null);
    refresh(root);
  }, [root, refresh]);

  function open(entry: FileEntry) {
    if (entry.type === "directory") {
      setPath(entry.path);
      setContent(null);
      refresh(entry.path);
      return;
    }
    readFile(taskId, entry.path)
      .then((file) => {
        setContent(file);
        setError("");
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }

  // Segments are relative to the tab's root, so the breadcrumb never repeats
  // the root's own path ("evidence / evidence" reads as nonsense).
  const prefix = root === "." ? "" : `${root}/`;
  const relative =
    path === root ? "" : prefix && path.startsWith(prefix) ? path.slice(prefix.length) : path;
  const segments = relative === "" || relative === "." ? [] : relative.split("/");
  const rootLabel = tab === "evidence" ? "evidence" : "workspace";
  return (
    <section className="workspace-panel" data-testid="workspace-panel">
      <details>
        <summary>files</summary>
        <div className="workspace-tabs" role="tablist">
          {TABS.map((entry) => (
            <button
              key={entry.id}
              type="button"
              role="tab"
              aria-selected={entry.id === tab}
              data-testid={`workspace-tab-${entry.id}`}
              className={entry.id === tab ? "workspace-tab-active" : undefined}
              onClick={() => setTab(entry.id)}
            >
              {entry.label}
            </button>
          ))}
        </div>
        <p className="workspace-path" data-testid="workspace-path">
          {segments.length === 0 ? (
            <span className="workspace-root">{rootLabel}</span>
          ) : (
            <>
              <button
                type="button"
                className="link"
                onClick={() => {
                  setPath(root);
                  setContent(null);
                  refresh(root);
                }}
              >
                {rootLabel}
              </button>
              {segments.map((segment, index) => {
                const at = `${prefix}${segments.slice(0, index + 1).join("/")}`;
                return (
                  <span key={at}>
                    {" / "}
                    <button
                      type="button"
                      className="link"
                      onClick={() => {
                        setPath(at);
                        setContent(null);
                        refresh(at);
                      }}
                    >
                      {segment}
                    </button>
                  </span>
                );
              })}
            </>
          )}
        </p>
        {error && (
          <p className="workspace-error" data-testid="workspace-error">
            {error}
          </p>
        )}
        {entries === null ? (
          !error && <p className="workspace-empty">loading…</p>
        ) : entries.length === 0 ? (
          <p className="workspace-empty" data-testid="workspace-empty">
            {tab === "evidence" ? "no evidence collected yet" : "empty directory"}
          </p>
        ) : (
          <ul className="workspace-entries" data-testid="workspace-entries">
            {entries.map((entry) => (
              <li key={entry.path}>
                <button type="button" className="link" data-testid={`workspace-entry-${entry.path}`} onClick={() => open(entry)}>
                  {entry.type === "directory" ? "📁" : entry.type === "symlink" ? "🔗" : "📄"} {entry.path}
                </button>
              </li>
            ))}
          </ul>
        )}
        {content && (
          <pre className="workspace-content" data-testid="workspace-content">
            {content.binary ? "(binary file)" : content.content}
          </pre>
        )}
      </details>
    </section>
  );
}
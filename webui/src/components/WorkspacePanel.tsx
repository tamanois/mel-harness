/** A read-only browser over the task's workspace and `.task/` evidence. */

import { useCallback, useEffect, useRef, useState } from "react";
import { downloadFile, listFiles, readFile, type FileContent, type FileEntry } from "../api";
import { saveBlob } from "../download";
import { SkeletonRows } from "./Skeleton";

const TABS: Array<{ id: string; label: string; root: string }> = [
  { id: "workspace", label: "workspace", root: "." },
  { id: "evidence", label: "evidence", root: ".task/evidence" },
];

const EVIDENCE_ROOT = ".task/evidence";
const HIDDEN_PREF_KEY = "webui.showHiddenFiles";

/** Dot-entries (`.env`, `.git`, …) are hidden unless the person opts in. */
function isHiddenEntry(entry: FileEntry): boolean {
  const name = entry.path.split("/").pop() ?? entry.path;
  return name.startsWith(".");
}

function DownloadIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d="M8 2.5v7.5M8 10 5 7m3 3 3-3" />
      <path d="M2.5 11.5v1a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1" />
    </svg>
  );
}

export function WorkspacePanel({ taskId }: { taskId: string }) {
  const [tab, setTab] = useState(TABS[0].id);
  const [path, setPath] = useState(TABS[0].root);
  const [entries, setEntries] = useState<FileEntry[] | null>(null);
  const [content, setContent] = useState<FileContent | null>(null);
  const [error, setError] = useState("");
  const [downloading, setDownloading] = useState<Record<string, boolean>>({});
  const [loadingDir, setLoadingDir] = useState(false);
  const [loadingFile, setLoadingFile] = useState(false);
  const dirRequestRef = useRef(0);
  const fileRequestRef = useRef(0);
  const [showHidden, setShowHidden] = useState<boolean>(
    () => localStorage.getItem(HIDDEN_PREF_KEY) === "true",
  );

  function toggleHidden(next: boolean) {
    setShowHidden(next);
    localStorage.setItem(HIDDEN_PREF_KEY, String(next));
  }

  const root = TABS.find((entry) => entry.id === tab)?.root ?? TABS[0].root;

  const refresh = useCallback(
    (at: string) => {
      // Only the newest listing may land: a fast double-navigation must not let
      // the earlier directory's entries overwrite the one the person is looking at.
      const request = ++dirRequestRef.current;
      setLoadingDir(true);
      listFiles(taskId, at)
        .then((listing) => {
          if (request !== dirRequestRef.current) return;
          setEntries(listing.entries);
          setError("");
        })
        .catch((err) => {
          if (request !== dirRequestRef.current) return;
          const message = err instanceof Error ? err.message : String(err);
          // A fresh task has no evidence directory yet: an empty tab, not an error.
          if (at === EVIDENCE_ROOT && message.startsWith("path not found")) {
            setEntries([]);
            setError("");
            return;
          }
          setEntries(null);
          setError(message);
        })
        .finally(() => {
          if (request === dirRequestRef.current) setLoadingDir(false);
        });
    },
    [taskId],
  );

  useEffect(() => {
    setPath(root);
    setContent(null);
    fileRequestRef.current += 1;
    setLoadingFile(false);
    refresh(root);
  }, [root, refresh]);

  function open(entry: FileEntry) {
    if (entry.type === "directory") {
      setPath(entry.path);
      setContent(null);
      fileRequestRef.current += 1;
      setLoadingFile(false);
      refresh(entry.path);
      return;
    }
    // A newer file click wins; the older read is dropped when it lands.
    const request = ++fileRequestRef.current;
    setContent(null);
    setLoadingFile(true);
    readFile(taskId, entry.path)
      .then((file) => {
        if (request !== fileRequestRef.current) return;
        setContent(file);
        setError("");
      })
      .catch((err) => {
        if (request === fileRequestRef.current) {
          setError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (request === fileRequestRef.current) setLoadingFile(false);
      });
  }

  function download(at: string) {
    setDownloading((prev) => ({ ...prev, [at]: true }));
    downloadFile(taskId, at)
      .then(({ blob, filename }) => {
        saveBlob(blob, filename);
        setError("");
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setDownloading((prev) => ({ ...prev, [at]: false })));
  }

  // Segments are relative to the tab's root, so the breadcrumb never repeats
  // the root's own path ("evidence / evidence" reads as nonsense).
  const prefix = root === "." ? "" : `${root}/`;
  const relative =
    path === root ? "" : prefix && path.startsWith(prefix) ? path.slice(prefix.length) : path;
  const segments = relative === "" || relative === "." ? [] : relative.split("/");
  const rootLabel = tab === "evidence" ? "evidence" : "workspace";
  const visible =
    entries === null ? null : showHidden ? entries : entries.filter((entry) => !isHiddenEntry(entry));
  const hiddenCount = entries === null ? 0 : entries.length - (visible?.length ?? 0);
  return (
    <section className="workspace-panel" data-testid="workspace-panel">
      <details>
        <summary>files</summary>
        <div className="workspace-tabs">
          <div className="workspace-tablist" role="tablist">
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
          <label className="workspace-hidden-toggle" title="Show dotfiles such as .env">
            <input
              type="checkbox"
              data-testid="workspace-show-hidden"
              checked={showHidden}
              onChange={(event) => toggleHidden(event.target.checked)}
            />
            show hidden
          </label>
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
        {loadingDir ? (
          <>
            <SkeletonRows rows={4} />
            <span className="sr-only" role="status">
              loading files…
            </span>
          </>
        ) : entries === null ? (
          !error && <p className="workspace-empty">loading…</p>
        ) : entries.length === 0 ? (
          <p className="workspace-empty" data-testid="workspace-empty">
            {tab === "evidence" ? "no evidence collected yet" : "empty directory"}
          </p>
        ) : visible !== null && visible.length === 0 ? (
          <p className="workspace-empty" data-testid="workspace-hidden-hint">
            {hiddenCount} hidden {hiddenCount === 1 ? "file" : "files"} — turn on “show hidden” to
            view
          </p>
        ) : (
          <ul className="workspace-entries" data-testid="workspace-entries">
            {(visible ?? []).map((entry) => (
              <li
                key={entry.path}
                className={`workspace-row${isHiddenEntry(entry) ? " workspace-row-hidden" : ""}`}
                data-hidden={isHiddenEntry(entry) ? "true" : undefined}
              >
                <button type="button" className="link workspace-entry-link" data-testid={`workspace-entry-${entry.path}`} onClick={() => open(entry)}>
                  {entry.type === "directory" ? "📁" : entry.type === "symlink" ? "🔗" : "📄"} {entry.path}
                </button>
                {entry.type !== "directory" && (
                  <button
                    type="button"
                    className="icon-button workspace-download"
                    aria-label={`Download ${entry.path}`}
                    title="Download"
                    data-testid={`workspace-download-${entry.path}`}
                    disabled={downloading[entry.path] === true}
                    onClick={() => download(entry.path)}
                  >
                    <DownloadIcon />
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
        {loadingFile && !content && (
          <p className="workspace-empty" data-testid="workspace-preview-loading" role="status">
            loading file…
          </p>
        )}
        {content && (
          <div className="workspace-preview">
            <div className="workspace-preview-head" data-testid="workspace-preview-head">
              <span className="workspace-preview-path" title={content.path}>
                {content.path}
              </span>
              <button
                type="button"
                className="icon-button"
                aria-label={`Download ${content.path}`}
                title="Download"
                data-testid="workspace-content-download"
                disabled={downloading[content.path] === true}
                onClick={() => download(content.path)}
              >
                <DownloadIcon />
              </button>
            </div>
            <pre className="workspace-content" data-testid="workspace-content">
              {content.binary ? "(binary file)" : content.content}
            </pre>
          </div>
        )}
      </details>
    </section>
  );
}
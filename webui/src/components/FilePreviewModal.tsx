/** Modal preview for one workspace/evidence file: text in a scrollable pre,
 *  raster images via an authenticated blob fetch, everything else a download
 *  notice. Esc and the backdrop close it; object URLs are revoked on close. */

import { useEffect, useState } from "react";
import { downloadFile, fetchInlineFile, readFile, type FileContent } from "../api";
import { saveBlob } from "../download";
import { isImagePath } from "../filePreview";
import { formatBytes } from "../format";
import { CopyButton } from "./CopyButton";
import { SkeletonRows } from "./Skeleton";

export function DownloadIcon() {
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

export function FilePreviewModal({
  taskId,
  path,
  onClose,
}: {
  taskId: string;
  path: string;
  onClose: () => void;
}) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [text, setText] = useState<FileContent | null>(null);
  const [imageUrl, setImageUrl] = useState("");
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState("");

  useEffect(() => {
    let active = true;
    let url = "";
    setLoading(true);
    setError("");
    setText(null);
    setImageUrl("");
    setDownloadError("");
    const load = isImagePath(path)
      ? fetchInlineFile(taskId, path).then((blob) => {
          if (!active) return;
          url = URL.createObjectURL(blob);
          setImageUrl(url);
        })
      : readFile(taskId, path, 1, 2000).then((file) => {
          if (!active) return;
          setText(file);
        });
    load
      .catch((err: unknown) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [taskId, path]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  function download() {
    if (downloading) return;
    setDownloading(true);
    setDownloadError("");
    downloadFile(taskId, path)
      .then(({ blob, filename }) => saveBlob(blob, filename))
      .catch((err: unknown) =>
        setDownloadError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setDownloading(false));
  }

  const size = text?.size_bytes;
  return (
    <div
      className="dialog-backdrop file-preview-backdrop"
      data-testid="file-preview-backdrop"
      onMouseDown={onClose}
    >
      <div
        className="dialog file-preview-modal"
        role="dialog"
        aria-modal="true"
        aria-label={`Preview ${path}`}
        data-testid="file-preview-modal"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="file-preview-head">
          <span className="file-preview-path" data-testid="file-preview-path" title={path}>
            {path}
          </span>
          {typeof size === "number" && (
            <span className="file-preview-size">{formatBytes(size)}</span>
          )}
          {text && !text.binary && (
            <CopyButton
              text={text.content}
              testId="file-preview-copy"
              label="copy"
              ariaLabel="Copy file contents"
            />
          )}
          <button
            type="button"
            className="icon-button"
            aria-label={`Download ${path}`}
            title="Download"
            data-testid="file-preview-download"
            disabled={downloading}
            onClick={download}
          >
            <DownloadIcon />
          </button>
          <button
            type="button"
            className="icon-button"
            aria-label="Close preview"
            title="Close"
            data-testid="file-preview-close"
            onClick={onClose}
          >
            ✕
          </button>
        </header>
        {downloadError && (
          <p className="workspace-error" data-testid="file-preview-download-error">
            {downloadError}
          </p>
        )}
        <div className="file-preview-body">
          {loading && (
            <>
              <SkeletonRows rows={6} />
              <span className="sr-only" role="status">
                loading file…
              </span>
            </>
          )}
          {!loading && error && (
            <p className="workspace-error" data-testid="file-preview-error">
              {error}
            </p>
          )}
          {!loading && !error && imageUrl && (
            <img
              className="file-preview-image"
              data-testid="file-preview-image"
              src={imageUrl}
              alt={path}
            />
          )}
          {!loading && !error && !imageUrl && text && text.binary && (
            <p className="workspace-empty" data-testid="file-preview-binary">
              binary file — download to view
            </p>
          )}
          {!loading && !error && !imageUrl && text && !text.binary && (
            <>
              <pre className="file-preview-text" data-testid="file-preview-content">
                {text.content}
              </pre>
              {text.truncated && (
                <p className="file-preview-note" data-testid="file-preview-truncated">
                  {`showing lines ${text.start_line}–${text.end_line} of ${text.total_lines}`}
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

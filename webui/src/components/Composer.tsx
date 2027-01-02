/** The always-live composer — one box, many states:
 *  - draft (no task yet): send creates the task + first run;
 *  - idle task: send creates a resumed run;
 *  - running run: send injects into the next turn boundary;
 *  - paused run: send injects and auto-resumes;
 *  The message clears and the bubble appears immediately; a separate Stop
 *  button exists only while the agent is working. Enter sends, Shift+Enter
 *  makes a newline; on a touch keyboard (phone/tablet) Enter makes a newline
 *  instead and only Send submits; the textarea auto-grows. Files attach through
 *  the paperclip, drag-and-drop or paste; each one uploads immediately and its
 *  staged id rides the send. */

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type DragEvent,
  type KeyboardEvent,
} from "react";
import { uploadAttachment, type AttachmentInfo } from "../api";
import { formatBytes } from "../format";
import { ModeChip } from "./ModeChip";
import { useRunOptions, type RunOptions } from "../runOptions";

interface PendingAttachment {
  key: number;
  name: string;
  size: number;
  /** The staged upload once it finished; absent while uploading or after an error. */
  info?: AttachmentInfo;
  error?: string;
}

function PaperclipIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d="M12 19V5M6 11l6-6 6 6" />
    </svg>
  );
}

/** Whether the primary input is touch (phone/tablet). A virtual keyboard has no
 *  Shift+Enter, so Enter inserts a newline there and only the Send button
 *  submits; a touchscreen laptop with a trackpad still has a fine pointer and
 *  keeps Enter-to-send. */
function touchKeyboard(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(pointer: coarse)").matches
  );
}

function StopIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden>
      <rect x="3" y="3" width="10" height="10" rx="2" />
    </svg>
  );
}

export function Composer({
  mode,
  running = false,
  stopping = false,
  disabled = false,
  onSubmit,
  onInject,
  onStop,
}: {
  /** What an empty-or-text send targets — derived by the shell. */
  mode: "create" | "resume" | "inject" | "inject-resume";
  /** The agent is working: show the independent Stop button. */
  running?: boolean;
  /** A stop is already in flight. */
  stopping?: boolean;
  disabled?: boolean;
  onSubmit: (goal: string, options: RunOptions, attachments: AttachmentInfo[]) => Promise<void> | void;
  onInject: (text: string, attachments: AttachmentInfo[]) => Promise<void> | void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const [attachments, setAttachments] = useState<PendingAttachment[]>([]);
  // State alone is not a lock: two triggers in one task (a fast double click
  // or Enter + click) both read the pre-update state. The ref guards that same
  // tick only — the composer is immediately ready for the next message.
  const submitLockRef = useRef(false);
  // The mode overrides are a browser-wide persisted preference, not per-component.
  const options = useRunOptions();
  const areaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const nextKey = useRef(1);

  const injecting = mode === "inject" || mode === "inject-resume";
  const placeholder =
    mode === "inject-resume"
      ? "Message the paused agent…"
      : running
        ? "Message the running agent…"
        : mode === "create"
          ? "Describe the task…"
          : "Continue the conversation…";

  // Auto-grow: fit content up to the CSS max-height. Every composer state has
  // its own placeholder, and the Stop button that joins the row while a run is
  // live narrows the field, so a fit is also due when either changes — without
  // it the re-wrapped text is clipped inside the box.
  const fitHeight = useCallback(() => {
    const node = areaRef.current;
    if (!node) return;
    node.style.height = "auto";
    // scrollHeight is the padding box; the inline height is border-box.
    const borders = node.offsetHeight - node.clientHeight;
    node.style.height = `${Math.min(node.scrollHeight + borders, 200)}px`;
  }, []);

  useEffect(() => {
    fitHeight();
  }, [fitHeight, text, placeholder]);

  useEffect(() => {
    const node = areaRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    let width = node.clientWidth;
    const observer = new ResizeObserver(() => {
      if (node.clientWidth === width) return;
      width = node.clientWidth;
      fitHeight();
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [fitHeight]);
  const uploading = attachments.some((item) => !item.info && !item.error);
  const ready = attachments
    .filter((item): item is PendingAttachment & { info: AttachmentInfo } => Boolean(item.info))
    .map((item) => item.info);

  function addFiles(files: File[]) {
    if (disabled || stopping) return;
    for (const file of files) {
      const key = nextKey.current++;
      setAttachments((current) => [
        ...current,
        { key, name: file.name || "file", size: file.size },
      ]);
      void uploadAttachment(file)
        .then((info) => {
          setAttachments((current) =>
            current.map((item) =>
              item.key === key
                ? { ...item, name: info.name, size: info.size, info }
                : item,
            ),
          );
        })
        .catch((error: unknown) => {
          setAttachments((current) =>
            current.map((item) =>
              item.key === key
                ? {
                    ...item,
                    error: error instanceof Error ? error.message : String(error),
                  }
                : item,
            ),
          );
        });
    }
  }

  function onPickFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    // Reset so picking the same file again fires a change event.
    event.target.value = "";
    addFiles(files);
  }

  function onDragOver(event: DragEvent<HTMLDivElement>) {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    const files = Array.from(event.dataTransfer.files ?? []);
    if (!files.length) return;
    event.preventDefault();
    addFiles(files);
  }

  function onPaste(event: ClipboardEvent<HTMLTextAreaElement>) {
    const files = Array.from(event.clipboardData.files ?? []);
    if (!files.length) return;
    event.preventDefault();
    addFiles(files);
  }

  function removeAttachment(key: number) {
    setAttachments((current) => current.filter((item) => item.key !== key));
  }

  function submit() {
    const trimmed = text.trim();
    if (disabled || stopping || uploading || submitLockRef.current) return;
    if (!trimmed && ready.length === 0) return;
    const sent = [...ready];
    const snapshotText = text;
    const snapshotAttachments = attachments;
    // Hide the draft as soon as the person validates it; the shell shows the
    // optimistic bubble and working indicator without waiting for any request.
    setText("");
    setAttachments([]);
    submitLockRef.current = true;
    void Promise.resolve().then(() => {
      submitLockRef.current = false;
    });
    let pending: Promise<void> | void;
    try {
      pending = injecting ? onInject(trimmed, sent) : onSubmit(trimmed, options, sent);
    } catch (err) {
      pending = Promise.reject(err);
    }
    void Promise.resolve(pending).catch(() => {
      // The shell shows the error banner; restore the draft only if the person
      // has not already started typing the next message.
      setText((current) => (current ? current : snapshotText));
      setAttachments((current) => (current.length ? current : snapshotAttachments));
    });
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== "Enter" || event.shiftKey) return;
    // Enter stays a newline on a touch keyboard and while an IME is composing
    // (there Enter confirms the candidate); only a hardware keyboard sends.
    if (touchKeyboard() || event.nativeEvent.isComposing) return;
    event.preventDefault();
    submit();
  }

  return (
    <div
      className="composer"
      data-testid="composer"
      data-mode={mode}
      data-running={running}
      onDragOver={onDragOver}
      onDrop={onDrop}
    >
      <ModeChip />
      {attachments.length > 0 && (
        <div className="composer-attachments" data-testid="composer-attachments">
          {attachments.map((item) => (
            <span
              key={item.key}
              className={`attachment-chip${item.error ? " attachment-chip-error" : ""}`}
              data-testid="composer-attachment"
              data-state={item.info ? "ready" : item.error ? "error" : "uploading"}
              title={item.error ? item.error : item.name}
            >
              <span className="attachment-name">{item.name}</span>
              <span className="attachment-size">
                {item.error ? "upload failed" : formatBytes(item.size)}
              </span>
              <button
                type="button"
                className="attachment-remove"
                data-testid="composer-attachment-remove"
                aria-label={`Remove ${item.name}`}
                onClick={() => removeAttachment(item.key)}
              >
                ✕
              </button>
            </span>
          ))}
        </div>
      )}
      <div className="composer-row">
        <input
          ref={fileRef}
          type="file"
          multiple
          hidden
          data-testid="composer-file-input"
          onChange={onPickFiles}
        />
        <button
          type="button"
          className="composer-attach"
          data-testid="composer-attach"
          aria-label="Attach files"
          title="Attach files"
          disabled={disabled || stopping}
          onClick={() => fileRef.current?.click()}
        >
          <PaperclipIcon />
        </button>
        <textarea
          ref={areaRef}
          aria-label="Message"
          data-testid="composer-input"
          placeholder={placeholder}
          value={text}
          disabled={disabled}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={onKeyDown}
          onPaste={onPaste}
          rows={1}
        />
        {running && (
          <button
            type="button"
            className="composer-icon-btn composer-stop-btn"
            data-testid="composer-stop"
            aria-label={stopping ? "Stopping" : "Stop"}
            title={stopping ? "Stopping…" : "Stop run"}
            disabled={stopping}
            onClick={onStop}
          >
            {stopping ? <span className="button-spinner" aria-hidden /> : <StopIcon />}
          </button>
        )}
        <button
          type="button"
          className="primary composer-icon-btn composer-send-btn"
          data-testid="composer-submit"
          aria-label="Send"
          title="Send"
          disabled={disabled || stopping || uploading || (!text.trim() && ready.length === 0)}
          onClick={submit}
        >
          <SendIcon />
        </button>
      </div>
      {stopping && (
        <span className="composer-note" data-testid="composer-note">
          stopping the current work now — your snapshot is being saved…
        </span>
      )}
    </div>
  );
}
/** The always-live composer — one box, many states:
 *  - draft (no task yet): send creates the task + first run;
 *  - idle task: send creates a resumed run;
 *  - running run: send injects into the next turn boundary;
 *  - paused run: send injects and auto-resumes;
 *  while a run executes, the send button becomes Stop.
 *  Enter sends, Shift+Enter makes a newline; the textarea auto-grows. */

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { ModeChip } from "./ModeChip";
import { useRunOptions, type RunOptions } from "../runOptions";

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
  /** A run is executing: an empty box turns the button into Stop. */
  running?: boolean;
  /** A stop is already in flight. */
  stopping?: boolean;
  disabled?: boolean;
  onSubmit: (goal: string, options: RunOptions) => void;
  onInject: (text: string) => void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  // The mode overrides are a browser-wide persisted preference, not per-component.
  const options = useRunOptions();
  const areaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-grow: fit content up to the CSS max-height.
  useEffect(() => {
    const node = areaRef.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 200)}px`;
  }, [text]);

  const injecting = mode === "inject" || mode === "inject-resume";
  // While a run executes an EMPTY box is the Stop gesture; with text the
  // button sends (injects) instead.
  const showStop = running && !stopping && !text.trim();

  function submit() {
    const trimmed = text.trim();
    if (disabled || stopping) return;
    if (!trimmed) {
      // Empty box while a run executes: that's the Stop gesture.
      if (running) onStop();
      return;
    }
    if (injecting) {
      onInject(trimmed);
      setText("");
      return;
    }
    onSubmit(trimmed, options);
    setText("");
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <div className="composer" data-testid="composer" data-mode={mode} data-running={running}>
      <ModeChip />
      <div className="composer-row">
        <textarea
          ref={areaRef}
          aria-label="Message"
          data-testid="composer-input"
          placeholder={
            mode === "inject-resume"
              ? "Message the paused agent…"
              : running
                ? "Message the running agent…"
                : mode === "create"
                  ? "Describe the task…"
                  : "Continue the conversation…"
          }
          value={text}
          disabled={disabled}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
        />
        {showStop ? (
          <button
            type="button"
            className="danger"
            data-testid="composer-stop"
            onClick={onStop}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            className="primary"
            data-testid="composer-submit"
            disabled={disabled || stopping || !text.trim()}
            onClick={submit}
          >
            {stopping ? "Stopping…" : "Send"}
          </button>
        )}
      </div>
      {stopping && (
        <span className="composer-note" data-testid="composer-note">
          stopping at the next turn boundary — your snapshot is being saved…
        </span>
      )}
      {!stopping && (running || mode === "inject-resume") && (
        <span className="composer-note" data-testid="composer-stop-hint">
          empty box + Enter stops the run
        </span>
      )}
    </div>
  );
}
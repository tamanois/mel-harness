/** One small copy-to-clipboard control with inline feedback (no toast library).
 *  Copies raw text, so a markdown message stays markdown in the clipboard. */

import { useEffect, useRef, useState } from "react";
import { copyText } from "../clipboard";

export function CopyButton({
  text,
  label = "copy",
  testId = "copy-button",
  className = "copy-btn",
}: {
  /** The exact text to put on the clipboard (the message's original content). */
  text: string;
  label?: string;
  testId?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
    },
    [],
  );

  async function copy() {
    if (!(await copyText(text))) {
      setCopied(false);
      return;
    }
    setCopied(true);
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(false), 1400);
  }

  return (
    <button
      type="button"
      className={className}
      data-testid={testId}
      data-copied={copied ? "true" : "false"}
      aria-label={copied ? "Copied" : "Copy message"}
      title="Copy to clipboard"
      onClick={() => void copy()}
    >
      {copied ? "✓ copied" : label}
    </button>
  );
}

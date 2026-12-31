/** One small copy-to-clipboard control with inline feedback (no toast library).
 *  Copies raw text, so a markdown message stays markdown in the clipboard. */

import { useEffect, useRef, useState } from "react";
import { copyText } from "../clipboard";

function CopyIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <rect x="5.5" y="5.5" width="7.5" height="8" rx="1.2" />
      <path d="M10.5 5.5V4.2A1.2 1.2 0 0 0 9.3 3H4.2A1.2 1.2 0 0 0 3 4.2v6.1a1.2 1.2 0 0 0 1.2 1.2h1.3" />
    </svg>
  );
}

function CheckIcon() {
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
      <path d="M3 8.5 6.5 12 13 4.5" />
    </svg>
  );
}

export function CopyButton({
  text,
  label = "copy",
  testId = "copy-button",
  className = "copy-btn",
  iconOnly = false,
  ariaLabel = "Copy message",
}: {
  /** The exact text to put on the clipboard (the message's original content). */
  text: string;
  label?: string;
  testId?: string;
  className?: string;
  /** Render a compact icon control instead of the text pill. */
  iconOnly?: boolean;
  /** Accessible label for the copy action (used verbatim when icon-only). */
  ariaLabel?: string;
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
      aria-label={copied ? "Copied" : ariaLabel}
      title={copied ? "Copied" : ariaLabel}
      onClick={() => void copy()}
    >
      {iconOnly ? copied ? <CheckIcon /> : <CopyIcon /> : copied ? "✓ copied" : label}
    </button>
  );
}

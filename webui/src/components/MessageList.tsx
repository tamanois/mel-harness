/** The chat timeline: user and assistant bubbles, tool activity cards paired
 *  by tool_call_id, run dividers, review/plan-summary blocks and notices.
 *  Resume orientation entries stay in the journal/model but are not rendered.
 *  One source: merged-journal fetch + live transcript events. */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { CopyButton } from "./CopyButton";
import { Markdown } from "./Markdown";
import { PlanCard, type PlanCardPayload } from "./PlanCard";
import { SkeletonBubbles } from "./Skeleton";
import { ToolActivityCard, type ToolCallLike } from "./ToolActivityCard";
import { formatBytes } from "../format";
import { useToolVisibility } from "../toolVisibility";

export interface ChatMessage {
  key: string;
  role: string;
  content: string;
  tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
  tool_call_id?: string;
  meta?: Record<string, unknown>;
  runId: string;
  /** Merged planning card payload: supersedes the plain bubble for plan docs. */
  plan?: PlanCardPayload;
}

const TOOL_NAME_KEY = "__tool_name__";

function metaKind(message: { meta?: Record<string, unknown> }): string {
  return typeof message.meta?.kind === "string" ? message.meta.kind : "";
}

function metaString(message: { meta?: Record<string, unknown> }, key: string): string {
  const value = message.meta?.[key];
  return typeof value === "string" ? value : "";
}

interface DisplayAttachment {
  name: string;
  path: string;
  size?: number;
  kind?: string;
}

/** The ``meta.attachments`` descriptors a user turn carries, normalized for rendering. */
function messageAttachments(message: { meta?: Record<string, unknown> }): DisplayAttachment[] {
  const raw = message.meta?.attachments;
  if (!Array.isArray(raw)) return [];
  const out: DisplayAttachment[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const record = item as Record<string, unknown>;
    const name = typeof record.name === "string" ? record.name : "";
    if (!name) continue;
    out.push({
      name,
      path: typeof record.path === "string" ? record.path : "",
      size: typeof record.size === "number" ? record.size : undefined,
      kind: typeof record.kind === "string" ? record.kind : undefined,
    });
  }
  return out;
}

/** The text a user bubble shows: what the person typed, not the model-facing note.
 *
 *  `content` carries the pointer block naming attached files (that is what the
 *  model reads); `meta.user_text` holds the verbatim typed text, empty for an
 *  attachment-only turn. Entries without it (plain turns, older journals) fall
 *  back to `content`. */
export function userTurnText(message: {
  role?: string;
  content: string;
  meta?: Record<string, unknown>;
}): string {
  if (message.role !== "user") return message.content;
  const typed = message.meta?.user_text;
  return typeof typed === "string" ? typed : message.content;
}

/** Merge the planner's plan documents with their summary entries into plan cards.
 *
 *  - each later plan document in a run supersedes the earlier ones (drafts, chatter
 *    and legacy pre-marker transcripts alike), so every run shows exactly one plan
 *    card — the newest one, its `meta.final` mirror of the planner's answer;
 *  - each `plan_summary` entry is merged onto the nearest preceding visible plan
 *    document of its run (fallback: any preceding document) and drops out of the
 *    list; a summary with no matching document stays for the standalone card.
 */
export function planMerge(messages: Array<Omit<ChatMessage, "key">>): {
  hidden: Set<number>;
  payloads: Map<number, PlanCardPayload>;
} {
  const hidden = new Set<number>();
  const payloads = new Map<number, PlanCardPayload>();
  type Doc = { index: number; runId: string; content: string };
  const docs: Doc[] = [];
  messages.forEach((message, index) => {
    if (
      message.role === "assistant" &&
      metaKind(message) === "plan" &&
      !message.tool_calls?.length &&
      message.content
    ) {
      docs.push({ index, runId: message.runId, content: message.content });
    }
  });
  const visibleDocs: Doc[] = [];
  for (const doc of docs) {
    const superseded = docs.some(
      (other) => other.index > doc.index && other.runId === doc.runId,
    );
    if (superseded) {
      hidden.add(doc.index);
      continue;
    }
    visibleDocs.push(doc);
  }
  const latest = visibleDocs.length ? visibleDocs[visibleDocs.length - 1].index : -1;
  for (const doc of visibleDocs) {
    payloads.set(doc.index, { text: doc.content, latest: doc.index === latest });
  }
  messages.forEach((message, index) => {
    if (metaKind(message) !== "plan_summary") return;
    const preceding = visibleDocs.filter((doc) => doc.index < index);
    const doc =
      [...preceding].reverse().find((doc) => doc.runId === message.runId) ??
      [...preceding].reverse()[0];
    if (!doc) return; // standalone summary: the plan_summary branch renders it
    const payload = payloads.get(doc.index)!;
    payload.summary = message.content;
    const revised = message.meta?.revised;
    if (typeof revised === "boolean") payload.revised = revised;
    const planFile = metaString(message, "plan_file");
    if (planFile) payload.planFile = planFile;
    hidden.add(index);
  });
  return { hidden, payloads };
}

/** Resume orientation is model/journal context, never a visible chat message. */
function isOrientation(message: Omit<ChatMessage, "key">): boolean {
  const kind = typeof message.meta?.kind === "string" ? message.meta.kind : "";
  if (kind === "orientation") return true;
  return (
    !kind && message.role === "user" && message.content.startsWith("You are resuming task `")
  );
}

/** Flatten messages into bubbles, pairing tool results into their calls. */
export function buildChatMessages(messages: Array<Omit<ChatMessage, "key">>): ChatMessage[] {
  const visible = messages.filter((message) => !isOrientation(message));
  const { hidden, payloads } = planMerge(visible);
  const results = new Map<string, string>();
  for (const message of visible) {
    if (message.role === "tool" && message.tool_call_id) {
      results.set(message.tool_call_id, message.content);
    }
  }
  const rendered: ChatMessage[] = [];
  const consumed = new Set<string>();
  let lastRun = "";
  visible.forEach((message, index) => {
    if (hidden.has(index)) return;
    const runChanged = message.runId && message.runId !== lastRun;
    if (runChanged) {
      // No divider before the very first message — only between runs.
      if (lastRun) {
        rendered.push({ ...message, key: `divider-${index}`, role: "__divider__" });
      }
      lastRun = message.runId;
    }
    if (message.role === "tool") {
      // The result rides inside the assistant bubble that requested it.
      if (message.tool_call_id) consumed.add(message.tool_call_id);
      if (message.tool_call_id && results.has(message.tool_call_id)) return;
      rendered.push({
        ...message,
        key: `msg-${index}`,
        tool_calls: [{ id: message.tool_call_id ?? undefined, function: { name: TOOL_NAME_KEY } }],
      });
      return;
    }
    rendered.push({ ...message, key: `msg-${index}`, plan: payloads.get(index) });
  });
  return rendered;
}

function resultsFor(
  message: ChatMessage,
  results: Map<string, string>,
): Map<string, string | undefined> {
  const paired = new Map<string, string | undefined>();
  for (const call of message.tool_calls ?? []) {
    paired.set(call.id ?? "", results.get(call.id ?? ""));
  }
  return paired;
}

function Bubble({
  message,
  results,
  showCalls,
}: {
  message: ChatMessage;
  results: Map<string, string | undefined>;
  /** The display toggle: false hides every tool activity card. */
  showCalls: boolean;
}) {
  const kind = typeof message.meta?.kind === "string" ? message.meta.kind : "";
  const scope = typeof message.meta?.scope === "string" ? message.meta.scope : "";
  const reviewer = scope === "task_reviewer";
  const label = metaString(message, "label");
  if (message.plan) {
    // The merged plan card: summary lead + collapsed full plan (one per plan).
    return <PlanCard plan={message.plan} />;
  }
  if (kind === "plan_summary") {
    return (
      <section
        className="review-block plan-summary-block"
        data-testid="plan-summary-block"
        data-kind="plan_summary"
      >
        <header className="review-head">planning summary</header>
        <Markdown text={message.content} />
        <footer className="message-actions">
          <CopyButton text={message.content} testId="copy-plan-summary" />
        </footer>
      </section>
    );
  }
  if (kind === "task_review" || kind === "reconcile") {
    return (
      <section
        className="review-block"
        data-testid="review-block"
        data-kind={kind}
        data-scope={scope || undefined}
      >
        <header className="review-head">
          {kind === "task_review" ? "task review" : "reconciliation"}
          {kind === "task_review" && label ? ` · ${label}` : ""}
        </header>
        <Markdown text={message.content} />
        <footer className="message-actions">
          <CopyButton text={message.content} testId="copy-review" />
        </footer>
      </section>
    );
  }
  if (kind === "run_error") {
    return (
      <section className="review-block run-error-block" data-testid="run-error-block" role="alert">
        <header className="review-head">run failed</header>
        <div className="run-error-text" data-testid="run-error-text">
          {message.content}
        </div>
      </section>
    );
  }
  // Internal system notices (tool-loop guards, forced final turns, legacy
  // compaction markers) are not the user's words: center them in a warning card.
  const legacyNotice =
    !kind &&
    message.role === "user" &&
    (message.content.startsWith("[tool-loop guard]") ||
      message.content.startsWith("[context compacted:"));
  if (kind === "notice" || legacyNotice) {
    const subtype = typeof message.meta?.subtype === "string" ? message.meta.subtype : "";
    return (
      <section
        className="notice-block"
        data-testid="notice-block"
        data-notice={subtype || (legacyNotice ? "guard" : "")}
        role="note"
      >
        <span className="notice-icon" aria-hidden>
          ⚠
        </span>
        <div className="notice-text">
          <Markdown text={message.content} />
        </div>
      </section>
    );
  }
  const calls = showCalls ? message.tool_calls ?? [] : [];
  const attachments = messageAttachments(message);
  // The user's own words only: the attachment pointer note stays in the content
  // the model reads, never in the bubble.
  const text = userTurnText(message);
  return (
    <div
      className={`bubble bubble-${message.role}${reviewer ? " bubble-reviewer" : ""}`}
      data-role={message.role}
      data-scope={scope || undefined}
    >
      {reviewer && (
        <header className="reviewer-head" data-testid="reviewer-head">
          task reviewer{label ? ` · ${label}` : ""}
        </header>
      )}
      {text && (
        <div className="bubble-text" data-testid="bubble-text">
          {message.role === "user" ? <p>{text}</p> : <Markdown text={text} />}
        </div>
      )}
      {attachments.length > 0 && (
        <div className="bubble-attachments" data-testid="bubble-attachments">
          {attachments.map((item, index) => (
            <span
              key={`${item.name}-${index}`}
              className="attachment-chip attachment-chip-static"
              data-testid="bubble-attachment"
              title={item.path || item.name}
            >
              <span className="attachment-name">{item.name}</span>
              {typeof item.size === "number" && (
                <span className="attachment-size">{formatBytes(item.size)}</span>
              )}
            </span>
          ))}
        </div>
      )}
      {calls.map((call, callIndex) => {
        const rawName = call.function?.name;
        const call_: ToolCallLike = {
          id: call.id,
          name:
            rawName === TOOL_NAME_KEY
              ? "tool result"
              : rawName ?? "tool",
          args: call.function?.arguments,
        };
        return (
          <ToolActivityCard
            key={call.id ?? `${index0(message)}-${callIndex}`}
            call={call_}
            result={results.get(call.id ?? "")}
          />
        );
      })}
      {(message.role === "assistant" || reviewer) && message.content && (
        <footer className="message-actions">
          <CopyButton text={message.content} testId="copy-message" />
        </footer>
      )}
    </div>
  );
}

function index0(message: ChatMessage): number {
  const parsed = Number(message.key.replace("msg-", ""));
  return Number.isFinite(parsed) ? parsed : 0;
}

/** A content-based identity for a rendered entry: array positions shift when an
 *  older page is prepended, so keys alone cannot tell a prepend from an append. */
function messageSignature(message: ChatMessage | undefined): string {
  if (!message) return "";
  return `${message.role}|${metaKind(message)}|${message.content.slice(0, 80)}`;
}

const OLDER_SCROLL_THRESHOLD = 120;

export function MessageList({
  messages,
  loading = false,
  hasOlder = false,
  loadingOlder = false,
  onLoadOlder,
}: {
  messages: Omit<ChatMessage, "key">[];
  /** The newest page is still loading: show bubble skeletons, not an empty state. */
  loading?: boolean;
  /** Older messages exist before the loaded window. */
  hasOlder?: boolean;
  /** An older page is in flight. */
  loadingOlder?: boolean;
  onLoadOlder?: () => void;
}) {
  const [pinned, setPinned] = useState(true);
  const { showCalls } = useToolVisibility();
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const anchorRef = useRef<{
    firstSig: string;
    count: number;
    height: number;
    top: number;
  } | null>(null);
  const lastKeyRef = useRef("");
  const firstSigRef = useRef("");
  const countRef = useRef(0);
  const lastScrollTopRef = useRef(0);

  const chat = buildChatMessages(messages).filter(
    (message) => showCalls || message.role !== "tool",
  );
  const results = new Map<string, string>();
  for (const message of messages) {
    if (!isOrientation(message) && message.role === "tool" && message.tool_call_id) {
      results.set(message.tool_call_id, message.content);
    }
  }
  const firstSig = messageSignature(chat[0]);
  const lastKey = chat[chat.length - 1]?.key ?? "";
  const chatLength = chat.length;

  // Following the bottom is instant: the stylesheet's smooth scrolling is for
  // the explicit "jump to latest" click, and an animated jump from the top on
  // first open used to fire near-top scroll events and pull in older pages.
  const scrollToBottom = useCallback((smooth = false) => {
    const bottom = bottomRef.current;
    if (!bottom) return;
    if (smooth) {
      bottom.scrollIntoView({ block: "end", behavior: "smooth" });
      return;
    }
    const node = scrollRef.current;
    if (!node) {
      bottom.scrollIntoView({ block: "end" });
      return;
    }
    const previous = node.style.scrollBehavior;
    node.style.scrollBehavior = "auto";
    bottom.scrollIntoView({ block: "end" });
    node.style.scrollBehavior = previous;
  }, []);

  // A newly appended message follows the bottom only while the person is pinned
  // there; prepending an older page never yanks the view down. Keys are array
  // positions, which shift on a prepend, so the change is classified by content.
  useEffect(() => {
    if (loading) {
      lastKeyRef.current = lastKey;
      firstSigRef.current = firstSig;
      countRef.current = chatLength;
      lastScrollTopRef.current = 0;
      return;
    }
    const prepended =
      countRef.current > 0 &&
      chatLength > countRef.current &&
      firstSig !== firstSigRef.current;
    const appended = !prepended && chatLength > 0 && lastKey !== lastKeyRef.current;
    lastKeyRef.current = lastKey;
    firstSigRef.current = firstSig;
    countRef.current = chatLength;
    if (appended && pinned) {
      scrollToBottom();
      lastScrollTopRef.current = scrollRef.current?.scrollTop ?? 0;
    }
  }, [lastKey, firstSig, chatLength, pinned, loading, scrollToBottom]);

  // The ref keeps the effect dependencies stable while the callback still sees
  // the current list (chat is rebuilt every render).
  const requestOlderRef = useRef<() => void>(() => undefined);
  requestOlderRef.current = () => {
    const node = scrollRef.current;
    if (!node || loadingOlder || !hasOlder || !onLoadOlder) return;
    anchorRef.current = {
      firstSig,
      count: chatLength,
      height: node.scrollHeight,
      top: node.scrollTop,
    };
    onLoadOlder();
  };

  // Prepending older messages keeps what the person was reading in place: shift
  // scrollTop by exactly the height the page added.
  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    const node = scrollRef.current;
    if (!anchor || !node) return;
    const prepended = chatLength > anchor.count && firstSig !== anchor.firstSig;
    if (!prepended) {
      if (!loadingOlder) anchorRef.current = null;
      return;
    }
    anchorRef.current = null;
    const delta = node.scrollHeight - anchor.height;
    if (delta <= 0) return;
    const previous = node.style.scrollBehavior;
    node.style.scrollBehavior = "auto"; // the stylesheet smooth-scrolls jump-to-latest
    node.scrollTop = anchor.top + delta;
    node.style.scrollBehavior = previous;
  }, [firstSig, chatLength, loadingOlder]);

  // A conversation shorter than the viewport has nothing to scroll: keep pulling
  // pages until it fills the view or history runs out.
  useEffect(() => {
    if (loading || loadingOlder || !hasOlder) return;
    const node = scrollRef.current;
    if (!node) return;
    if (node.scrollHeight <= node.clientHeight + 4) requestOlderRef.current();
  }, [loading, loadingOlder, hasOlder, chatLength]);

  function onScroll() {
    const node = scrollRef.current;
    if (!node) return;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
    setPinned(nearBottom);
    // Only a person moving upward asks for older history: programmatic jumps,
    // appends and scroll-anchoring moves never trigger a backward page.
    const scrollingUp = node.scrollTop < lastScrollTopRef.current;
    lastScrollTopRef.current = node.scrollTop;
    if (scrollingUp && node.scrollTop < OLDER_SCROLL_THRESHOLD) requestOlderRef.current();
  }

  const showSkeleton = loading && chat.length === 0;
  return (
    <div className="chat-scroll" ref={scrollRef} onScroll={onScroll} data-testid="chat-scroll">
      <div className="chat-column">
        <div
          className="message-list"
          data-testid="message-list"
          aria-busy={loading || loadingOlder}
        >
          {showSkeleton ? (
            <>
              <SkeletonBubbles bubbles={3} />
              <span className="sr-only" role="status">
                loading conversation…
              </span>
            </>
          ) : (
            <>
              {loadingOlder && (
                <div className="chat-load-older" data-testid="loading-older" role="status">
                  <span className="working-dots" aria-hidden>
                    <i /> <i /> <i />
                  </span>
                  <span className="chat-load-older-label">loading earlier messages…</span>
                </div>
              )}
              {!loadingOlder && hasOlder && (
                <button
                  type="button"
                  className="link chat-load-older-btn"
                  data-testid="load-earlier"
                  onClick={() => requestOlderRef.current()}
                >
                  load earlier messages
                </button>
              )}
              {chat.length === 0 && !loading && (
                <p className="chat-empty" data-testid="chat-empty">
                  No conversation yet — start one below.
                </p>
              )}
              {chat.map((message) =>
                message.role === "__divider__" ? (
                  <div className="run-divider" data-testid="run-divider" key={message.key}>
                    <span>run {message.runId.slice(0, 8)}</span>
                  </div>
                ) : (
                  <Bubble
                    key={message.key}
                    message={message}
                    results={resultsFor(message, results)}
                    showCalls={showCalls}
                  />
                ),
              )}
            </>
          )}
          <div ref={bottomRef} />
        </div>
      </div>
      {!pinned && (
        <button
          type="button"
          className="jump-latest"
          data-testid="jump-latest"
          onClick={() => {
            setPinned(true);
            scrollToBottom(true);
          }}
        >
          jump to latest ↓
        </button>
      )}
    </div>
  );
}
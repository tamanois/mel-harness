/** The chat timeline: user and assistant bubbles, tool activity cards paired
 *  by tool_call_id, run dividers, review/orientation blocks, compaction
 *  notices. One source: merged-journal fetch + live transcript events. */

import { useCallback, useEffect, useRef, useState } from "react";
import { Markdown } from "./Markdown";
import { ToolActivityCard, type ToolCallLike } from "./ToolActivityCard";

export interface ChatMessage {
  key: string;
  role: string;
  content: string;
  tool_calls?: Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
  tool_call_id?: string;
  meta?: Record<string, unknown>;
  runId: string;
}

const TOOL_NAME_KEY = "__tool_name__";

/** Flatten messages into bubbles, pairing tool results into their calls. */
export function buildChatMessages(messages: Array<Omit<ChatMessage, "key">>): ChatMessage[] {
  const results = new Map<string, string>();
  for (const message of messages) {
    if (message.role === "tool" && message.tool_call_id) {
      results.set(message.tool_call_id, message.content);
    }
  }
  const rendered: ChatMessage[] = [];
  const consumed = new Set<string>();
  let lastRun = "";
  messages.forEach((message, index) => {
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
    rendered.push({ ...message, key: `msg-${index}` });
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

function Bubble({ message, results }: { message: ChatMessage; results: Map<string, string | undefined> }) {
  const kind = typeof message.meta?.kind === "string" ? message.meta.kind : "";
  // Journals written before the orientation metadata existed carry the same
  // text without a meta tag: fold them too rather than show the whole blob.
  const legacyOrientation =
    !kind && message.role === "user" && message.content.startsWith("You are resuming task `");
  if (kind === "orientation" || legacyOrientation) {
    return (
      <details className="orientation-block" data-testid="orientation-block">
        <summary>context restored from the previous session</summary>
        <div className="orientation-text">{message.content}</div>
      </details>
    );
  }
  if (kind === "task_review" || kind === "reconcile") {
    return (
      <section className="review-block" data-testid="review-block" data-kind={kind}>
        <header className="review-head">{kind === "task_review" ? "task review" : "reconciliation"}</header>
        <Markdown text={message.content} />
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
  const calls = message.tool_calls ?? [];
  return (
    <div className={`bubble bubble-${message.role}`} data-role={message.role}>
      {message.content && (
        <div className="bubble-text" data-testid="bubble-text">
          {message.role === "user" ? <p>{message.content}</p> : <Markdown text={message.content} />}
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
    </div>
  );
}

function index0(message: ChatMessage): number {
  const parsed = Number(message.key.replace("msg-", ""));
  return Number.isFinite(parsed) ? parsed : 0;
}

export function MessageList({ messages }: { messages: Omit<ChatMessage, "key">[] }) {
  const [pinned, setPinned] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const chat = buildChatMessages(messages);
  const results = new Map<string, string>();
  for (const message of messages) {
    if (message.role === "tool" && message.tool_call_id) {
      results.set(message.tool_call_id, message.content);
    }
  }

  const scrollToBottom = useCallback(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, []);

  useEffect(() => {
    if (pinned) scrollToBottom();
  }, [messages.length, pinned, scrollToBottom]);

  function onScroll() {
    const node = scrollRef.current;
    if (!node) return;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
    setPinned(nearBottom);
  }

  return (
    <div className="chat-scroll" ref={scrollRef} onScroll={onScroll} data-testid="chat-scroll">
      <div className="chat-column">
        <div className="message-list" data-testid="message-list">
          {chat.length === 0 && (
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
              <Bubble key={message.key} message={message} results={resultsFor(message, results)} />
            ),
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
            scrollToBottom();
          }}
        >
          jump to latest ↓
        </button>
      )}
    </div>
  );
}
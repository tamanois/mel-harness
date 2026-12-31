/** Markdown rendering for assistant/user text: GFM, no raw HTML. */

import { isValidElement, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CopyButton } from "./CopyButton";

/** Plain text content of a rendered code node (react-markdown emits string children). */
function nodeText(node: ReactNode): string {
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(nodeText).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) return nodeText(node.props.children);
  return "";
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const code = nodeText(children).replace(/\n$/, "");
  return (
    <div className="code-block" data-testid="code-block">
      <pre>{children}</pre>
      <CopyButton
        text={code}
        iconOnly
        ariaLabel="Copy code"
        testId="copy-code"
        className="copy-btn code-copy-btn"
      />
    </div>
  );
}

export function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown" data-testid="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        // `reactMarkdown` skips raw HTML by default (no rehype-raw), which is
        // exactly what we want: model output is data, never markup.
        components={{
          a: ({ children, ...props }) => (
            <a {...props} target="_blank" rel="noreferrer noopener">
              {children}
            </a>
          ),
          pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
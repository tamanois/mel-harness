/** Theme-tinted loading placeholders that mirror the shape of what is about to
 *  appear. They are always aria-hidden: callers pair them with one polite
 *  `role="status"` line so assistive tech hears "loading…" once, not the shapes. */

export function SkeletonLine({ width = "100%" }: { width?: number | string }) {
  return <span className="skeleton-line" style={{ width }} aria-hidden />;
}

export function SkeletonRows({ rows = 4 }: { rows?: number }) {
  return (
    <div className="skeleton-rows" data-testid="skeleton-rows" aria-hidden>
      {Array.from({ length: rows }, (_, index) => (
        <span key={index} className="skeleton-line skeleton-row" />
      ))}
    </div>
  );
}

export function SkeletonBubbles({ bubbles = 3 }: { bubbles?: number }) {
  return (
    <div className="skeleton-bubbles" data-testid="message-skeleton" aria-hidden>
      {Array.from({ length: bubbles }, (_, index) => (
        <div
          key={index}
          className={`skeleton-bubble ${
            index % 2 === 0 ? "skeleton-bubble-left" : "skeleton-bubble-right"
          }`}
        >
          <span className="skeleton-line" />
          <span className="skeleton-line skeleton-line-short" />
        </div>
      ))}
    </div>
  );
}

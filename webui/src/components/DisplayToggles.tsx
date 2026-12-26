/** The persisted display toggles. `DisplayToggles` is the header popover;
 *  `ToolVisibilityFields` is the same set for Settings > Appearance.
 *  Both edit the one store in toolVisibility.ts, so they stay in sync. */

import { useEffect, useRef, useState } from "react";
import { setToolVisibility, useToolVisibility } from "../toolVisibility";

function Fields() {
  const { showCalls, showArgs, showResults } = useToolVisibility();
  return (
    <>
      <label className="display-toggle">
        <input
          type="checkbox"
          data-testid="toggle-show-calls"
          checked={showCalls}
          onChange={(event) => setToolVisibility({ showCalls: event.target.checked })}
        />
        <span>Show tool calls</span>
      </label>
      <label className="display-toggle">
        <input
          type="checkbox"
          data-testid="toggle-show-args"
          checked={showArgs}
          onChange={(event) => setToolVisibility({ showArgs: event.target.checked })}
        />
        <span>Show tool arguments</span>
      </label>
      <label className="display-toggle">
        <input
          type="checkbox"
          data-testid="toggle-show-results"
          checked={showResults}
          onChange={(event) => setToolVisibility({ showResults: event.target.checked })}
        />
        <span>Show tool results</span>
      </label>
    </>
  );
}

/** Inline checkbox pair for the settings page's Appearance section. */
export function ToolVisibilityFields() {
  return (
    <div className="display-fields" data-testid="tool-visibility-fields">
      <Fields />
    </div>
  );
}

/** The chat header's Display button and popover. */
export function DisplayToggles() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") setOpen(false);
    }
    function onClick(event: MouseEvent) {
      if (ref.current && !ref.current.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onClick);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onClick);
    };
  }, [open]);

  return (
    <div className="display-toggles-wrap" ref={ref}>
      <button
        type="button"
        className="header-btn"
        data-testid="display-toggles"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        Display
      </button>
      {open && (
        <div className="display-popover" role="menu" data-testid="display-popover">
          <Fields />
        </div>
      )}
    </div>
  );
}

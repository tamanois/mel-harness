/** The compact per-send autonomy chip: a small popover above the composer
 *  holding the run-level options (plan mode, exec mode, reviewer). Defaults
 *  live in Settings; a chip only overrides the next run, and the overrides
 *  persist in this browser (see runOptions.ts) until the user changes them. */

import { useEffect, useRef, useState } from "react";
import {
  RUN_OPTION_FIELDS,
  loadOptionHelp,
  setRunOptions,
  useRunOptions,
  type OptionHelp,
  type RunOptions,
} from "../runOptions";

export function ModeChip() {
  const options = useRunOptions();
  const [open, setOpen] = useState(false);
  const [help, setHelp] = useState<OptionHelp>({});
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    // Explanations come from the one Settings field help (fetched once, cached).
    void loadOptionHelp().then(setHelp);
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

  const active = RUN_OPTION_FIELDS.filter((field) => options[field.key] !== undefined);
  const summary = active
    .map((field) => `${field.label}=${String(options[field.key])}`)
    .join(" ");

  function set(key: keyof RunOptions, value: string) {
    const next: RunOptions = { ...options };
    if (!value) delete next[key];
    else next[key] = value;
    setRunOptions(next);
  }

  function helpFor(key: keyof RunOptions, value: string): string {
    if (!value) return "Uses the value configured in Settings.";
    return help[key]?.[value] ?? "";
  }

  return (
    <div className="mode-chip-wrap" data-testid="mode-chip-wrap" ref={ref}>
      {open && (
        <div
          className="mode-chip-popover"
          data-testid="mode-chip-popover"
          role="dialog"
          aria-label="Run mode"
        >
          <header className="mode-chip-head">
            <span>Run mode (next run)</span>
            <button
              type="button"
              className="mode-chip-close"
              data-testid="mode-chip-close"
              aria-label="Close mode options"
              onClick={() => setOpen(false)}
            >
              ✕
            </button>
          </header>
          {RUN_OPTION_FIELDS.map((field) => {
            const value = String(options[field.key] ?? "");
            const helpText = helpFor(field.key, value);
            return (
              <label key={field.key} className="mode-chip-field" title={helpText}>
                <span>{field.label}</span>
                <select
                  data-testid={`mode-chip-${field.key}`}
                  value={value}
                  title={helpText}
                  onChange={(event) => set(field.key, event.target.value)}
                >
                  <option value="" title="Use the value configured in Settings">
                    settings default
                  </option>
                  {field.options.map((option) => (
                    <option key={option} value={option} title={help[field.key]?.[option] ?? ""}>
                      {option}
                    </option>
                  ))}
                </select>
                {helpText && (
                  <span
                    className="mode-chip-help"
                    data-testid={`mode-chip-help-${field.key}`}
                    title={helpText}
                  >
                    {helpText}
                  </span>
                )}
              </label>
            );
          })}
          {active.length > 0 && (
            <button
              type="button"
              className="link"
              data-testid="mode-chip-clear"
              onClick={() => setRunOptions({})}
            >
              clear overrides
            </button>
          )}
        </div>
      )}
      <button
        type="button"
        className={`mode-chip ${active.length ? "mode-chip-active" : ""}`}
        data-testid="mode-chip"
        aria-expanded={open}
        title={active.length ? `Run mode: ${summary}` : "Run mode overrides (plan, exec, review)"}
        onClick={() => setOpen((value) => !value)}
      >
        {active.length ? `⚙ ${summary}` : "⚙ mode"}
      </button>
    </div>
  );
}
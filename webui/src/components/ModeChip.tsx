/** The compact per-send autonomy chip: a small popover above the composer
 *  holding the run-level options (plan mode, exec mode, reviewer). Defaults
 *  live in Settings; the chip always shows the effective non-off modes (an
 *  override or the Settings default), and only the overrides persist in this
 *  browser (see runOptions.ts) until the user changes them. */

import { useEffect, useRef, useState } from "react";
import {
  RUN_OPTION_FIELDS,
  loadOptionInfo,
  setRunOptions,
  useRunOptions,
  type OptionInfo,
  type RunOptions,
} from "../runOptions";

/** How each field spells "off": plan/review use "off", exec uses "disabled". */
function isOff(key: keyof RunOptions, value: string): boolean {
  return value === (key === "exec_mode" ? "disabled" : "off");
}

const EMPTY_INFO: OptionInfo = { help: {}, values: {} };

export function ModeChip() {
  const options = useRunOptions();
  const [open, setOpen] = useState(false);
  const [info, setInfo] = useState<OptionInfo>(EMPTY_INFO);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let alive = true;
    // Refresh on mount: returning from the Settings page can change the defaults.
    void loadOptionInfo(true).then((next) => {
      if (alive) setInfo(next);
    });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    // Retry a failed fetch; a successful mount fetch is cached.
    void loadOptionInfo().then(setInfo);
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
  const effective = (key: keyof RunOptions): string => options[key] ?? info.values[key] ?? "";
  const visible = RUN_OPTION_FIELDS.filter((field) => {
    const value = effective(field.key);
    return value !== "" && !isOff(field.key, value);
  });
  const summary = visible.map((field) => `${field.label}=${effective(field.key)}`).join(" ");
  const overrideSummary = active
    .map((field) => `${field.label}=${String(options[field.key])}`)
    .join(" ");
  const title = summary
    ? `Run mode: ${summary}${active.length ? ` (overrides: ${overrideSummary})` : " (settings defaults)"}`
    : active.length
      ? `Run mode: all off (overrides: ${overrideSummary})`
      : "Run mode: all off";

  function set(key: keyof RunOptions, value: string) {
    const next: RunOptions = { ...options };
    if (!value) delete next[key];
    else next[key] = value;
    setRunOptions(next);
  }

  function helpFor(key: keyof RunOptions, value: string): string {
    if (!value) {
      const defaultValue = info.values[key];
      if (!defaultValue) return "Uses the value configured in Settings.";
      const detail = info.help[key]?.[defaultValue];
      return detail
        ? `Settings default (${defaultValue}): ${detail}`
        : `Uses the value configured in Settings (${defaultValue}).`;
    }
    return info.help[key]?.[value] ?? "";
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
            const defaultValue = info.values[field.key];
            const defaultLabel = defaultValue
              ? `settings default (${defaultValue})`
              : "settings default";
            return (
              <label key={field.key} className="mode-chip-field" title={helpText}>
                <span>{field.label}</span>
                <select
                  data-testid={`mode-chip-${field.key}`}
                  value={value}
                  title={helpText}
                  onChange={(event) => set(field.key, event.target.value)}
                >
                  <option value="" title={defaultLabel}>
                    {defaultLabel}
                  </option>
                  {field.options.map((option) => (
                    <option
                      key={option}
                      value={option}
                      title={info.help[field.key]?.[option] ?? ""}
                    >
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
        title={title}
        onClick={() => setOpen((value) => !value)}
      >
        {summary ? `⚙ ${summary}` : "⚙ mode"}
      </button>
    </div>
  );
}
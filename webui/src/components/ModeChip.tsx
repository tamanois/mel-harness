/** The compact per-send autonomy chip: a small popover above the composer
 *  holding the run-level options (plan mode, exec mode, reviewer). Defaults
 *  live in Settings; a chip only overrides the next run. */

import { useState } from "react";

export interface RunOptions {
  exec_mode?: string;
  plan_mode?: string;
  task_reviewer_mode?: string;
}

const FIELDS: Array<{
  key: keyof RunOptions;
  label: string;
  options: string[];
}> = [
  { key: "plan_mode", label: "plan", options: ["off", "only", "auto", "existing"] },
  { key: "exec_mode", label: "exec", options: ["disabled", "manual", "review", "permissive", "dangerous"] },
  {
    key: "task_reviewer_mode",
    label: "review",
    options: ["off", "review", "fix"],
  },
];

export function ModeChip({
  options,
  onChange,
}: {
  options: RunOptions;
  onChange: (options: RunOptions) => void;
}) {
  const [open, setOpen] = useState(false);
  const active = FIELDS.filter((field) => options[field.key] !== undefined);
  const summary = active
    .map((field) => `${field.label}=${String(options[field.key])}`)
    .join(" ");

  function set(key: keyof RunOptions, value: string) {
    const next = { ...options };
    if (!value) delete next[key];
    else next[key] = value as never;
    onChange(next);
  }

  return (
    <div className="mode-chip-wrap" data-testid="mode-chip-wrap">
      {open && (
        <div className="mode-chip-popover" data-testid="mode-chip-popover">
          {FIELDS.map((field) => (
            <label key={field.key} className="mode-chip-field">
              <span>{field.label}</span>
              <select
                data-testid={`mode-chip-${field.key}`}
                value={String(options[field.key] ?? "")}
                onChange={(event) => set(field.key, event.target.value)}
              >
                <option value="">settings default</option>
                {field.options.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </label>
          ))}
          {active.length > 0 && (
            <button
              type="button"
              className="link"
              data-testid="mode-chip-clear"
              onClick={() => onChange({})}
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
        onClick={() => setOpen((value) => !value)}
      >
        {active.length ? `⚙ ${summary}` : "⚙ mode"}
      </button>
    </div>
  );
}
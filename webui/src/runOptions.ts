/** The mode chip's persisted overrides: browser-wide, kept until the user changes them.
 *  Same store pattern as toolVisibility.ts, so the chip keeps its values across page
 *  unmounts (Settings), reloads, task switches and new tasks. */

import { useSyncExternalStore } from "react";
import { getSettingsSurface } from "./api";

export interface RunOptions {
  exec_mode?: string;
  plan_mode?: string;
  task_reviewer_mode?: string;
}

/** One chip field: its option list and the Settings field whose help explains it. */
export interface RunOptionField {
  key: keyof RunOptions;
  label: string;
  setting: string;
  options: string[];
}

export const RUN_OPTION_FIELDS: RunOptionField[] = [
  { key: "plan_mode", label: "plan", setting: "llm_agent_plan_mode", options: ["off", "only", "auto"] },
  {
    key: "exec_mode",
    label: "exec",
    setting: "llm_agent_exec_mode",
    options: ["disabled", "manual", "review", "permissive", "dangerous"],
  },
  {
    key: "task_reviewer_mode",
    label: "review",
    setting: "llm_agent_task_reviewer_mode",
    options: ["off", "review", "fix"],
  },
];

const KEY = "webui.runOptions";

type Listener = () => void;
const listeners = new Set<Listener>();

function emitChange() {
  for (const listener of listeners) listener();
}

function sanitize(source: Record<string, unknown>): RunOptions {
  const options: RunOptions = {};
  for (const field of RUN_OPTION_FIELDS) {
    const value = source[field.key];
    if (typeof value === "string" && field.options.includes(value)) {
      options[field.key] = value;
    }
  }
  return options;
}

let cached: RunOptions = {};
let cachedKey = "";

/** The persisted overrides; cached so `useSyncExternalStore` sees one object per value. */
export function getRunOptions(): RunOptions {
  let parsed: unknown = {};
  try {
    parsed = JSON.parse(localStorage.getItem(KEY) ?? "{}");
  } catch {
    parsed = {};
  }
  const options = sanitize(
    parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {},
  );
  const key = JSON.stringify(options);
  if (key !== cachedKey) {
    cached = options;
    cachedKey = key;
  }
  return cached;
}

export function setRunOptions(next: RunOptions): void {
  const options = sanitize(next as Record<string, unknown>);
  try {
    localStorage.setItem(KEY, JSON.stringify(options));
  } catch {
    /* storage unavailable (private mode): the in-memory choice still applies now */
  }
  cached = options;
  cachedKey = JSON.stringify(options);
  emitChange();
}

function subscribe(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The live overrides; re-renders when any chip field changes. */
export function useRunOptions(): RunOptions {
  return useSyncExternalStore(subscribe, getRunOptions, getRunOptions);
}

/** Option help keyed by chip field then value: ``plan_mode → {auto: "Write a plan…"}``. */
export type OptionHelp = Record<string, Record<string, string>>;

let helpPromise: Promise<OptionHelp> | null = null;

/** Fetch the Settings option help once (single source of truth for the explanations).
 *  A failed fetch is not cached, so the next open retries. */
export function loadOptionHelp(): Promise<OptionHelp> {
  if (!helpPromise) {
    helpPromise = Promise.resolve()
      .then(() => getSettingsSurface())
      .then((surface) => {
        const help: OptionHelp = {};
        for (const field of RUN_OPTION_FIELDS) {
          const spec = surface.fields.find((entry) => entry.name === field.setting);
          help[field.key] = spec?.option_help ?? {};
        }
        return help;
      })
      .catch(() => {
        helpPromise = null;
        return {};
      });
  }
  return helpPromise;
}

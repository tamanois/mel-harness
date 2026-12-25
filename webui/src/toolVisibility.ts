/** The persisted display toggles: show tool calls (default on), their arguments and
 *  their results. Global per browser (localStorage); the header popover and Settings
 *  both edit them through this module so they stay in sync. */

import { useSyncExternalStore } from "react";

const ARGS_KEY = "webui.showToolArgs";
const RESULTS_KEY = "webui.showToolResults";
const CALLS_KEY = "webui.showToolCalls";

type Listener = () => void;
const listeners = new Set<Listener>();

function emitChange() {
  for (const listener of listeners) listener();
}

function read(key: string, fallback: boolean): boolean {
  const stored = localStorage.getItem(key);
  return stored === null ? fallback : stored === "true";
}

export interface ToolVisibility {
  /** The tool activity cards themselves (on by default). */
  showCalls: boolean;
  showArgs: boolean;
  showResults: boolean;
}

// useSyncExternalStore compares snapshots by identity, so the returned object
// is cached and only rebuilt when the stored values actually change.
let cached: ToolVisibility = { showCalls: true, showArgs: false, showResults: false };
let cachedKey = "";

export function getToolVisibility(): ToolVisibility {
  const showCalls = read(CALLS_KEY, true);
  const showArgs = read(ARGS_KEY, false);
  const showResults = read(RESULTS_KEY, false);
  const key = `${showCalls}|${showArgs}|${showResults}`;
  if (key !== cachedKey) {
    cached = { showCalls, showArgs, showResults };
    cachedKey = key;
  }
  return cached;
}

export function setToolVisibility(patch: Partial<ToolVisibility>): void {
  const current = getToolVisibility();
  if (patch.showCalls !== undefined) localStorage.setItem(CALLS_KEY, String(patch.showCalls));
  if (patch.showArgs !== undefined) localStorage.setItem(ARGS_KEY, String(patch.showArgs));
  if (patch.showResults !== undefined)
    localStorage.setItem(RESULTS_KEY, String(patch.showResults));
  if (
    patch.showCalls !== current.showCalls ||
    patch.showArgs !== current.showArgs ||
    patch.showResults !== current.showResults
  ) {
    emitChange();
  }
}

function subscribe(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The live toggles; re-renders when either flag changes. */
export function useToolVisibility(): ToolVisibility {
  return useSyncExternalStore(subscribe, getToolVisibility, getToolVisibility);
}
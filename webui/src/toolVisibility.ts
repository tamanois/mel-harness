/** The two persisted display toggles: show tool arguments / results.
 *  Global per browser (localStorage); the header popover and Settings both
 *  edit them through this module so they stay in sync. */

import { useSyncExternalStore } from "react";

const ARGS_KEY = "webui.showToolArgs";
const RESULTS_KEY = "webui.showToolResults";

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
  showArgs: boolean;
  showResults: boolean;
}

// useSyncExternalStore compares snapshots by identity, so the returned object
// is cached and only rebuilt when the stored values actually change.
let cached: ToolVisibility = { showArgs: false, showResults: false };
let cachedKey = "";

export function getToolVisibility(): ToolVisibility {
  const key = `${read(ARGS_KEY, false)}|${read(RESULTS_KEY, false)}`;
  if (key !== cachedKey) {
    cached = { showArgs: key.startsWith("true"), showResults: key.endsWith("true") };
    cachedKey = key;
  }
  return cached;
}

export function setToolVisibility(patch: Partial<ToolVisibility>): void {
  const current = getToolVisibility();
  if (patch.showArgs !== undefined) localStorage.setItem(ARGS_KEY, String(patch.showArgs));
  if (patch.showResults !== undefined)
    localStorage.setItem(RESULTS_KEY, String(patch.showResults));
  if (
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
/** Opt-in in-browser notifications for a run finishing while the tab is in the background.
 *  The preference is per browser (localStorage); the permission is the browser's own.
 *  Server-side Telegram notices are separate (web runner notifier). */

import { useSyncExternalStore } from "react";
import type { RunState } from "./state";

const KEY = "webui.browserNotify";

type Listener = () => void;
const listeners = new Set<Listener>();

function emitChange() {
  for (const listener of listeners) listener();
}

let cached = false;
let cachedRaw: string | null = null;

export function getBrowserNotify(): boolean {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(KEY);
  } catch {
    raw = null;
  }
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    cached = raw === "true";
  }
  return cached;
}

export function setBrowserNotify(enabled: boolean): void {
  try {
    localStorage.setItem(KEY, String(enabled));
  } catch {
    /* storage unavailable: still applies for this page */
  }
  cachedRaw = String(enabled);
  cached = enabled;
  emitChange();
}

function subscribe(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The persisted preference; re-renders when it changes. */
export function useBrowserNotify(): boolean {
  return useSyncExternalStore(subscribe, getBrowserNotify, getBrowserNotify);
}

/** True when this browser exposes the Notification API at all. */
export function browserNotifySupported(): boolean {
  return typeof window !== "undefined" && "Notification" in window;
}

/** Current permission: ``granted`` | ``denied`` | ``default`` | ``unsupported``. */
export function browserNotifyPermission(): string {
  if (!browserNotifySupported()) return "unsupported";
  return Notification.permission;
}

/** Turn the preference on, asking the browser for permission the first time. */
export async function enableBrowserNotify(): Promise<boolean> {
  if (!browserNotifySupported()) return false;
  let permission = Notification.permission;
  if (permission === "default") {
    try {
      permission = await Notification.requestPermission();
    } catch {
      permission = "denied";
    }
  }
  const granted = permission === "granted";
  setBrowserNotify(granted);
  return granted;
}

/**
 * Show one browser notification for a run that just finished. Fires only when the
 * preference is on, permission is granted, the page is hidden (the user is looking at
 * something else) and the outcome is completed or failed.
 */
export function notifyRunOutcome(state: RunState): void {
  if (!getBrowserNotify() || !browserNotifySupported()) return;
  if (Notification.permission !== "granted") return;
  if (typeof document !== "undefined" && !document.hidden) return;
  const status = state.status;
  if (status !== "completed" && status !== "failed") return;
  const title = status === "completed" ? "Task completed" : "Task failed";
  const raw = status === "completed" ? state.finalText || state.goal : state.error || state.goal;
  const body = (raw || state.taskId || "").trim().slice(0, 180);
  try {
    new Notification(title, { body, tag: `run-${state.runId || state.taskId}` });
  } catch {
    /* the browser refused the notice: the in-app state still shows the outcome */
  }
}

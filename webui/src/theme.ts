/** Theme control: system / light / dark, persisted, applied to <html>. */

import { useEffect, useState } from "react";

export type ThemeMode = "system" | "light" | "dark";

const THEME_KEY = "webui.theme";

export function getTheme(): ThemeMode {
  const stored = localStorage.getItem(THEME_KEY);
  return stored === "light" || stored === "dark" ? stored : "system";
}

export function resolveTheme(mode: ThemeMode): "light" | "dark" {
  if (mode !== "system") return mode;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** Apply the theme to the document element; the CSS does the rest. */
export function applyTheme(mode: ThemeMode): void {
  document.documentElement.dataset.theme = resolveTheme(mode);
}

/** The persisted theme, with an applier kept in sync (system changes too). */
export function useTheme(): [ThemeMode, (mode: ThemeMode) => void] {
  const [mode, setMode] = useState<ThemeMode>(() => {
    const initial = getTheme();
    applyTheme(initial);
    return initial;
  });
  useEffect(() => {
    applyTheme(mode);
    if (mode !== "system") return undefined;
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => applyTheme("system");
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, [mode]);
  function update(next: ThemeMode) {
    localStorage.setItem(THEME_KEY, next);
    setMode(next);
  }
  return [mode, update];
}
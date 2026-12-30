/** Duration and token formatting, mirroring `core/metrics.py`. */

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "?";
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const total = Math.round(seconds);
  const minutes = Math.floor(total / 60);
  const rest = total - minutes * 60;
  if (minutes < 60) {
    return rest >= 1 ? `${minutes}m${String(rest).padStart(2, "0")}s` : `${minutes}m`;
  }
  const hours = Math.floor(minutes / 60);
  return `${hours}h${String(minutes % 60).padStart(2, "0")}m`;
}

/** Human-readable byte count for attachment chips. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "?";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(1)} ${units[unit]}`;
}

export function formatElapsed(ms: number | null): string {
  if (ms === null || ms === undefined || ms <= 0) return "";
  return formatDuration(ms / 1000);
}

export interface TokenTotals {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
}

export function formatUsage(totals: TokenTotals): string {
  const value = (n: number | null) => (n === null || n === undefined ? "?" : String(n));
  return `prompt=${value(totals.prompt_tokens)} completion=${value(totals.completion_tokens)} total=${value(totals.total_tokens)}`;
}

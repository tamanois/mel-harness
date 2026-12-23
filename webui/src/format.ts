/** Duration and token formatting, mirroring `core/metrics.py`. */

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "?";
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  if (minutes < 60) {
    return rest >= 1 ? `${minutes}m${String(Math.round(rest)).padStart(2, "0")}s` : `${minutes}m`;
  }
  const hours = Math.floor(minutes / 60);
  return `${hours}h${String(minutes % 60).padStart(2, "0")}m`;
}

export function formatElapsed(ms: number | null): string {
  if (ms === null || ms === undefined || ms <= 0) return "?";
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

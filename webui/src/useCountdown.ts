/** Run-state cards tick against an absolute server deadline (`expires_at` on the
 *  SSE event), so a replayed event after a reconnect still shows the real time
 *  left. Older events without `expires_at` fall back to a local deadline started
 *  on mount. Returns the remaining seconds, clamped to [0, timeoutSeconds], or
 *  null when the card has no deadline (a timeout of 0 waits indefinitely). */

import { useCallback, useEffect, useState } from "react";

export function formatCountdown(seconds: number): string {
  const total = Math.max(0, Math.ceil(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(rest).padStart(2, "0");
  return hours > 0 ? `${hours}:${mm}:${ss}` : `${minutes}:${ss}`;
}

export function useCountdown(expiresAt: number, timeoutSeconds: number): number | null {
  const [fallbackDeadline] = useState<number | null>(() =>
    expiresAt <= 0 && timeoutSeconds > 0 ? Date.now() / 1000 + timeoutSeconds : null,
  );
  const deadline = expiresAt > 0 ? expiresAt : fallbackDeadline;

  const compute = useCallback((): number | null => {
    if (deadline === null) return null;
    const left = Math.max(0, Math.ceil(deadline - Date.now() / 1000));
    // A browser clock behind the server can make the raw difference exceed the
    // configured window; never show more than the server's own timeout.
    return timeoutSeconds > 0 ? Math.min(timeoutSeconds, left) : left;
  }, [deadline, timeoutSeconds]);

  const [remaining, setRemaining] = useState<number | null>(compute);

  useEffect(() => {
    setRemaining(compute());
    if (deadline === null) return undefined;
    const timer = window.setInterval(() => setRemaining(compute()), 1000);
    return () => window.clearInterval(timer);
  }, [deadline, compute]);

  return remaining;
}

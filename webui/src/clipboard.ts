/** Copy raw text to the clipboard, with a legacy fallback for insecure origins
 *  (e.g. the web UI opened over plain HTTP on the local network), where
 *  `navigator.clipboard` is unavailable. Returns whether the copy succeeded. */

export async function copyText(text: string): Promise<boolean> {
  const clipboard = typeof navigator === "undefined" ? undefined : navigator.clipboard;
  if (clipboard?.writeText) {
    try {
      await clipboard.writeText(text);
      return true;
    } catch {
      /* permission or user-gesture failures fall through to the legacy path */
    }
  }
  return legacyCopy(text);
}

/** `document.execCommand("copy")` over a temporary selection; synchronous so it
 *  still runs inside the click gesture when no clipboard API exists. */
function legacyCopy(text: string): boolean {
  if (typeof document === "undefined" || !document.body) return false;
  const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.top = "0";
  area.style.left = "0";
  area.style.opacity = "0";
  area.style.pointerEvents = "none";
  document.body.appendChild(area);
  let copied = false;
  try {
    area.focus();
    area.select();
    area.setSelectionRange(0, text.length);
    copied = typeof document.execCommand === "function" && document.execCommand("copy");
  } catch {
    copied = false;
  } finally {
    area.remove();
    previous?.focus();
  }
  return copied;
}

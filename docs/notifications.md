# Notifications

Back to the [README](../README.md).

The agent can post a desktop notification (`desktop-notifier`, via D-Bus/notification center on
Linux and `NSUserNotification` on macOS) and send the same events to Telegram, at four moments:

- **Command approval needed** — a `manual`/`review`/`permissive` exec prompt that needs you; the
  notice carries only risk and purpose, never the command text.
- **Approved without review** — rear-view for `permissive` mode when a timeout meant "yes".
- **Run completed / failed** — one outcome notice per run with task id, elapsed time, and for a
  completed run a short summary (≤300 words) written by one dedicated, tools-free summariser call
  that never enters the task's conversation. Failures carry the error. Approval,
  rear-view and failure notices are critical so they survive quiet modes.

Settings:

```dotenv
NOTIFY_ENABLED=auto        # auto | on | off (auto skips headless/CI)
NOTIFY_EVENTS=approval,approval_silent,failure,completion   # subset to deliver
NOTIFY_MIN_SECONDS=300     # skip completion notices for shorter runs (default 5 min); failures always notify
```

`auto` is the default: it notifies only when a desktop environment is detected (not under `CI`,
and on Linux one of `DBUS_SESSION_BUS_ADDRESS`, `DISPLAY` or `WAYLAND_DISPLAY` must be set), so
headless runs stay silent. A broken notifier disables the channel with one warning — never a
failed run. On macOS an unsigned checkout may need "Allow notifications" for its Python
interpreter once.

## Telegram channel and file delivery

A bot token plus a chat id fans the same events out over Telegram. The channel ignores
headless-desktop detection — it delivers even with `NOTIFY_ENABLED=auto` on a server — while
`NOTIFY_ENABLED=off`, `NOTIFY_EVENTS` and `NOTIFY_MIN_SECONDS` still apply:

```dotenv
TELEGRAM_BOT_TOKEN=         # from @BotFather; blank disables the channel
TELEGRAM_CHAT_ID=           # chat that receives notifications
TELEGRAM_FILE_CHAT_ID=      # chat for sent files; falls back to TELEGRAM_CHAT_ID
TELEGRAM_MAX_SENDS=5        # per-run cap on send_file_to_user calls
```

With a token and chat configured, the executor also gets `send_file_to_user(path, caption)`: when
you explicitly ask for a file, it uploads that workspace or `.task/` file to Telegram in one call,
subject to the sandbox rules (any host path in `full` mode), a 48 MiB cap and the per-run
`TELEGRAM_MAX_SENDS` budget. Bot tokens are never logged or included in error messages; upload
failures come back to the model as tool errors, never raised.

## Web UI notifications

Runs started from the web UI send the same completion/failure outcome over Telegram (with the same
summary), but never raise desktop pop-ups — the browser tab is the local surface. The SPA also
offers opt-in in-browser notifications (side menu → **Browser notifications**): once enabled and
the browser permission granted, a notification appears when a watched run finishes while the tab
is hidden. `NOTIFY_ENABLED=off` stays the global kill switch for Telegram too.

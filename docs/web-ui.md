# Web interface

Back to the [README](../README.md).

**Mel-harness** pairs a FastAPI + SSE server (`web/`) with a React SPA (`webui/`). Start a run,
watch its live status and transcript, pause/resume/stop it, inject messages, resume or delete past
tasks, and read a task's merged conversation across runs in Markdown with collapsible tool cards.
Stop cancels everything the task has in flight for every live run of that task: foreground
commands, background jobs and MCP browser processes are killed, and background jobs an earlier run
left behind are swept too, so the run ends as stopped within seconds instead of waiting for a slow
command's timeout. A job started with `persist=true` (a server the user connects to) survives the
stop: it stays until an explicit `job stop` or the task is deleted.
The UI also provides light/dark themes, a task sidebar, a run-log modal with a run picker, a
full-page Settings editor (`.web-settings.json` overlay), a Jobs page for scheduled jobs, a
Dependencies page (offline probe plus whitelisted installs) and a health page.

```bash
make web                             # build the SPA if missing, then run the server
.venv/bin/python -m web.app          # serve API + built SPA on http://0.0.0.0:8300
npm --prefix webui install           # first time only
npm --prefix webui run build         # build the SPA into webui/dist
npm --prefix webui run dev           # Vite dev server with /api proxied to :8300
npm --prefix webui test              # Vitest unit tests
npm --prefix webui run test:e2e      # Playwright e2e against a mock server
```

The server binds **all interfaces** by default (`WEB_HOST=0.0.0.0`); set `WEB_AUTH_TOKEN` when
exposing it (the server warns while it is open) or bind `WEB_HOST=127.0.0.1`. Each run is a
subprocess worker streaming versioned SSE events (schema v3) and exits when done. Settings use
`GET`/`PATCH /api/settings`; secrets never reach the browser and show as "(set)". `GET /api/health`
reports the resolved config and whether a model looks configured.
`POST /api/dependencies/actions/{id}` runs one whitelisted install at a time with bounded output.
JSON responses are gzipped on request (SSE stays uncompressed), and `POST /api/runs` /
`…/messages` honour an `Idempotency-Key` so a retried send cannot duplicate a run or message.

UI pieces:

- **Status strip** — hydrated from `GET /api/tasks/{id}/status` when no worker is live (status,
  elapsed, turns, tokens, plan steps). A follow-up run keeps the previous run's metrics visible
  (marked as carried in tooltips) until the new run reports its own.
- **Message composer** — Enter sends, Shift+Enter inserts a newline; on a touch keyboard (phone or
  tablet, `pointer: coarse`) Enter inserts a newline too and only the Send button submits, and an
  IME composition never submits. A sent message clears from the input and appears as an
  optimistic bubble immediately, with the working dots following before any API response; the
  composer stays ready so another message can be queued while the first is being sent. An
  independent icon-only Stop button is shown only while the agent works (Enter on an empty box no
  longer stops the run). Send and Stop use inline SVG icons. The input grows to fit its placeholder
  or a wrapped draft — including when the Stop button narrows the row — and on phone widths it
  shrinks, keeps a 16px font (no iOS zoom on focus) and tightens the row spacing so paperclip,
  Stop and Send all stay on screen at a 44px touch size.

- **Plan mode & cards** — the mode chip offers `off | only | auto` (`only`/`auto` revise an existing
  plan); interactive planning adds a clarifying-questions card with a live countdown (`10 min`
  default, `LLM_AGENT_PLAN_ANSWER_TIMEOUT`) that closes as soon as you submit (or when the
  countdown ends). Each run's planning outcome renders as one card (summary, collapsed full plan,
  drafts hidden; `LLM_AGENT_PLAN_SUMMARY=true` by default). The plan card is only revealed once it
  is final — after interactive refinement and the summary call, which the working indicator shows
  as "summarizing the plan" — so a draft plan or an un-summarized full plan never flashes by.
- **Transcript paging** — a conversation opens on its newest 30 messages and loads 30 more each
  time you scroll to the top (with a visible three-dot loading row and stable scroll position); a
  shorter viewport fills itself automatically.
- **Plan panel** — the plan as Markdown with its step checklist, updated as ticks move.
- **Approval card** — risk, purpose, narration and reviewer justification; **Approve** / **Deny**
  post to the run's approval endpoint.
- **Context panel** — provider-measured usage (`provider` vs `estimate`) and last compaction detail.
- **Jobs page** (`#/jobs`) — scheduled jobs as first-class objects separate from tasks/chat.
  Lists each job with its schedule, enabled toggle, next/last run, live running state and
  run-now/stop/edit/delete actions; agent-created jobs carry an **agent** badge whose tooltip (and
  detail link) points at the origin task. The editor covers name, goal prompt,
  Recurring | Once schedule (cron presets or an expression, timezone, live next-runs preview from
  `POST /api/jobs/preview`), non-interactive exec mode (`disabled | job | dangerous`), notify,
  overlap, catch-up, retention (runs + days), expiry and max runs. Each run detail shows the
  **Result** (Markdown), the **Execution report** (summary + stats) and the **Log** (parsed line
  view). Backed by `GET/POST /api/jobs`, `GET/PATCH/DELETE /api/jobs/{id}`,
  `POST /api/jobs/{id}/run|stop`, `GET /api/jobs/{id}/runs`, `…/runs/{run_id}` and
  `…/runs/{run_id}/log`; the page polls while open. Job runs never create a task or a chat entry.
- **Workspace panel** — read-only workspace and `.task/` evidence browser with byte-for-byte
  download. Clicking a file opens a modal preview: text files in a scrollable monospace view
  (with copy/download), whitelisted raster images (PNG/JPEG/GIF/WebP/BMP/AVIF/ICO) rendered inline
  through `GET /api/tasks/{id}/download?inline=true`, and other binaries (including SVG) as a
  download-only notice. Escape or the backdrop closes the modal. Dotfiles (`.env`, `.git`, …) are
  hidden by default; a *show hidden* toggle (persisted per browser) reveals them, dimmed. The
  filter is a display preference, not access control.
- **Task reviewer** — `LLM_AGENT_TASK_REVIEWER_MODE=review|fix` audits after a run, plan or not.
  Its own turns stream into the chat under a reviewer caption, and its final assessment is one
  labelled block; the evidence prompt stays hidden.
- **Notices & overrides** — internal prompts render as centered warnings; the mode chip shows the
  effective non-off exec/plan/reviewer modes (override or Settings default) and overrides them for
  later runs until you clear it (persisted in this browser), and the task menu adds replan and
  review-only for one worker without touching `.env`.
- **Display toggles** — show tool calls (on by default), tool arguments and tool results, persisted
  per browser; every agent message carries a copy button for its raw markdown, and every fenced
  code block has a hover/focus copy icon in its bottom-right corner that copies just the code.
  The side menu picks the theme (System / Light / Dark) directly, and actions that wait on the
  server show skeleton placeholders or a busy button so they cannot be triggered twice.
- **File attachments** — the composer takes files through the paperclip, drag-and-drop or
  clipboard paste. Each file uploads immediately, the user turn names the saved files under
  `.task/uploads/`, and the agent reads them with the existing file tools (images via
  `describe_image`). Size and count caps come from `WEB_UPLOAD_MAX_BYTES` (default 32 MiB per
  file) and `WEB_UPLOAD_MAX_FILES` (default 10 per message).

The server emits versioned SSE events and relays approval/plan-answer cards to the run's worker;
the full endpoint list lives in `web/app.py`, and the event schema in `web/events.py` (mirrored by
`webui/src/events.ts`).

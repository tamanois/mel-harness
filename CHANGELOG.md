# Changelog

Notable changes to Mel-harness, newest first.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **Native Windows support** (10/11, no WSL) for the CLI, web UI, browser tools and
  `computer_use`; Linux and macOS behavior is unchanged and both run in CI.
- `LLM_AGENT_EXEC_SHELL` (`auto` | `bash` | `pwsh` | `powershell` | path): commands run in
  PowerShell 7, then Windows PowerShell 5.1 on Windows (Git Bash opt-in) and `/bin/bash`
  elsewhere. The tool descriptions and the command reviewer name the shell and its dialect; a
  PowerShell command's exit code is the status of its last statement (`tools/execution/shell.py`).
- `core/processes.py` + `core/winproc.py`: one process API for POSIX sessions and Windows
  kill-on-close Job Objects (ctypes, no new dependency). Commands, jobs, MCP servers and web workers
  stop with their whole tree, including the browser an MCP server starts.
- `core/pipes.py::wait_readable` (`PeekNamedPipe` on Windows), a Windows console timed prompt in
  `core/prompt.py`, `core/fsutil.py` (bounded retry for `os.replace`, read-only-tolerant
  `rmtree`) and `core/stdio.py` (UTF-8 console streams for the CLI entry points).
- `cli/setup.py`: cross-platform setup (venv, dependencies, `.env`, `--browsers`, `--cua`,
  `--webui`, or one `--step`, including the Cua Driver installer and `doctor`). The Makefile now
  only calls it, so every target also works on Windows with GNU make.
  `.gitattributes` keeps line endings identical across platforms.
- CI runs the Python suite on `ubuntu-latest` and `windows-latest`.
- `core/bootstrap.py`: the CLI and web entry points default `LITELLM_LOCAL_MODEL_COST_MAP=True`
  (litellm's bundled price map) before litellm is imported, which removes the slow, noisy remote
  download behind TLS-intercepting proxies. An explicit value in the environment wins; the library
  itself never sets it. **Behavior change on every platform:** model prices are no longer fetched
  live at startup; set `LITELLM_LOCAL_MODEL_COST_MAP=False` to restore that.

### Changed

- MCP launcher commands are parsed per platform (`NAME=value` prefixes become environment
  variables where there is no `env` program; `npx` resolves to `npx.cmd`).
- Confined file paths reject Windows-only aliases (drive-relative, device, stream and trailing-dot
  names); `.task\…` and `.TASK/…` route to task storage; directory junctions are treated like
  symlinks.
- Windows privilege-escalation forms (`runas`, `gsudo`, `psexec`, `-Verb RunAs`) are refused like
  `sudo`.
- A goal file saved with CRLF line endings is normalized to `\n`.
- The dependency page and install hints use the platform's Playwright cache and interpreter paths.
- `webui/package-lock.json` now lists every platform's optional binaries, so `npm ci` works on
  Windows.

### Fixed

- Uploads named after a Windows device (`CON`, `NUL.txt`) or ending in a dot or space are renamed
  on Windows instead of reaching the device or losing characters.
- A PowerShell error that echoed the whole wrapped command (`Write-Error`) no longer leaks the
  internal prelude and epilogue into `exec_command` stderr.
- Durations rounding up to a full minute read `4m00.0s` / `4m` instead of `3m60s` (Python and web UI).

## [0.3.0] - 2026-12-29

Full comparison: [`0.2.0...0.3.0`](https://github.com/tamanois/mel-harness/compare/0.2.0...0.3.0).

### Highlights

- **Hard stop for runs** — one run-scoped cancellation scope shared by the CLI and the web
  runner: stopping a run kills its foreground commands, background jobs and MCP servers,
  skips tool calls that have not started, and ends the loop at the next assistant-turn
  boundary instead of waiting for a slow command's timeout.
- **Web UI polish** — paged transcripts, plan cards held back until the plan is final,
  countdown cards that close on timeout, dotfiles hidden in the workspace browser by
  default, skeleton placeholders and busy buttons, and a direct theme picker.
- **Smoother web transport** — gzipped JSON responses and idempotent run/message
  submissions so a retried request cannot duplicate work.
- **MIT license** — the project is now explicitly licensed under MIT (`LICENSE`).

### Added

- `core/cancel.py::CancelScope`: a thread-safe cancel flag plus kill callbacks registered by
  live resources (foreground command process groups, background jobs, MCP browser/computer
  servers). Sub-agent sessions observe the same scope and stop at their next boundary.
- `web/transcript.py`: merged-transcript keyset pagination for
  `GET /api/tasks/{id}/transcript?limit=&before=`. The cursor is `<run_id>:<index>`;
  pages never split a display group (a leading tool result pulls in its assistant turn, a
  leading plan summary pulls in its plan document).
- `Idempotency-Key` support on `POST /api/runs` and `POST /api/runs/{id}/messages`
  (bounded TTL memo) and `GZipMiddleware` for JSON/static responses (SSE stays
  uncompressed).
- `webui/src/useCountdown.ts`: cards tick against the server's absolute `expires_at` so a
  replayed event after reconnect still shows the real time left.
- `webui/src/components/Skeleton.tsx`: loading placeholders for the transcript, sidebar and
  workspace panels.
- `LICENSE` (MIT).

### Changed

- **Stop and pause semantics** — the tool loop polls the run control before each tool call
  in a turn as well as at turn boundaries. Calls that did not run get a `cancelled` tool
  result, keeping the transcript valid for a later resume. Stopping a run cancels its
  `CancelScope`: foreground command process groups and background jobs are killed, and
  MCP servers are SIGKILLed without waiting.
- **Web stop is task-scoped** — `POST /api/runs/{id}/stop` also stops sibling live workers
  of the same task and sweeps background jobs left behind by earlier runs
  (`JobRegistry.cleanup_stale`, verified against `/proc/<pid>/cmdline`). Task deletion runs
  the same sweep. `STOP_GRACE_SECONDS` dropped from 120 s to 10 s; a worker that receives
  SIGTERM cancels its scope and exits after recording the stop.
- **CLI Ctrl+C** — the first press cancels the run's scope and ends at the next boundary;
  a second press exits immediately.
- **Plan defaults** — `LLM_AGENT_PLAN_SUMMARY` is now `true` by default (one extra planner
  call), and `LLM_AGENT_PLAN_ANSWER_TIMEOUT` defaults to 600 s (was 120 s; `0` still waits
  indefinitely).
- **Cards** — approval and interactive-plan question events carry `expires_at`; a timed-out
  card emits a resolved (`timed_out`) event so it closes immediately. The UI shows a live
  countdown, hides the card at zero, stays busy after a successful submit, and never
  double-submits.
- **Transcript and plan display** — the chat opens on the newest 30 messages and loads 30
  more when scrolling to the top (stable scroll position, automatic fill for short
  viewports); export fetches up to the 10,000-message ceiling. The final plan document is
  held back until interactive refinement and the summary call finish (working indicator:
  “summarizing the plan”), so drafts never flash by.
- **Workspace and chrome** — dotfiles (`.env`, `.git`, …) are hidden by default with a
  persisted *show hidden* toggle; the side menu picks System/Light/Dark directly;
  actions waiting on the server show skeletons or busy buttons.
- **Composer** — send is disabled while a send is in flight, the button shows
  `Sending…` / `Stopping…`, and the draft persists until the send resolves.

### Fixed

- Stopping or pausing mid-turn no longer waits for the remaining tool calls of that turn.
- Timed-out approval and plan-question cards no longer linger on screen.
- Background jobs from previous runs no longer survive a task stop or deletion.
- Plan questions with an explicit `0` timeout now wait indefinitely instead of falling back
  to the default timeout.
- Duplicate submissions over a flaky connection no longer spawn a second run or inject the
  same message twice.

### Upgrade notes

- No configuration keys were removed or renamed. Two defaults changed: plan summaries now
  cost one extra planner call unless `LLM_AGENT_PLAN_SUMMARY=false`, and interactive plan
  questions wait 10 minutes before accepting the recommended answers unless
  `LLM_AGENT_PLAN_ANSWER_TIMEOUT` is lowered.

## [0.2.0] - 2026-12-26

Full comparison: [`0.1.0-alpha...0.2.0`](https://github.com/tamanois/mel-harness/compare/0.1.0-alpha...0.2.0).

### Highlights

- **Web interface** — a FastAPI + SSE server (`web/`) and a React SPA (`webui/`): live task
  transcripts, task sidebar, plan/context/files drawer, approval and planning-question cards,
  settings, dependencies and health pages.
- **Durable global memory** — a ChromaDB-backed cross-run memory with recall tools and a
  maintenance CLI.
- **Skills library** — reusable procedures under `LLM_AGENT_DIR/skills/`, searched with hybrid
  text + embeddings and authored/tested by a skill-author sub-agent.
- **Notifications** — desktop and Telegram channels for approvals and run outcomes, a
  model-written completion summary and Telegram file delivery.
- **Computer use** — opt-in desktop control through the Cua Driver MCP server.
- **New documentation** — rewritten `README.md` plus a `docs/` folder covering configuration,
  CLI, web UI, library, tools, notifications, architecture and troubleshooting, with screenshots.

### Added

#### Web interface

- `web/`: FastAPI app with SSE relay/replay (event schema v3), one subprocess worker per run,
  optional bearer-token auth (`WEB_AUTH_TOKEN`), health endpoint, paginated task list, merged
  per-task transcript, plan, context snapshot, workspace/evidence browser with byte-for-byte
  downloads, run list with log tail, per-run mode overrides, approvals and plan answers.
- File attachments: `POST /api/uploads` stages an upload, the runner binds it to `.task/uploads/`
  and adds a pointer note to the user turn; the composer accepts files via paperclip,
  drag-and-drop or paste. Caps: `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_FILES`.
- `webui/`: React (Vite + TypeScript) SPA — live Markdown transcript with collapsible tool cards
  and copy button, status strip (elapsed, turns, tokens, speed), plan card, plan/context/files
  drawer, run-log modal with run picker, settings page (editing `.web-settings.json`), dependencies
  page (offline probe + whitelisted installs), health page, light/dark theme, persisted display
  toggles, mode-chip per-run overrides (exec, plan, reviewer), task menu actions (replan,
  review-only, pause/resume, export, copy id, delete) and opt-in browser notifications.
- Conversation checkpoints (`agents/checkpoint.py`): pause/resume and cold resume rebuild the
  conversation from a durable checkpoint.
- New settings: `WEB_HOST` (default `0.0.0.0`), `WEB_PORT` (default `8300`), `WEB_AUTH_TOKEN`,
  `WEB_UPLOAD_MAX_BYTES`, `WEB_UPLOAD_MAX_FILES`.

#### Memory and skills

- Global memory (`agents/global_memory.py`, `tools/global_memory.py`): one local ChromaDB
  collection under `LLM_AGENT_DIR/global-memory`, exposed to the model as `global_memory_remember`
  (`save`/`update`/`forget`) and `global_memory_recall` (semantic top-k query), with similarity
  dedupe, content caps and a configurable embedding function (`local` default all-MiniLM-L6-v2
  ONNX, plus `openai`, `ollama`, `huggingface`).
- Auto-recall: relevant records are appended to the executor's instructions as unverified notes
  at run start (`LLM_AGENT_GLOBAL_MEMORY_AUTO_RECALL`); the planner and task reviewer can recall
  read-only.
- `scripts/memory_cli.py`: manual `list` / `get` / `recall` / `add` / `update` / `delete` CLI.
- Skills (`agents/skills.py`, `agents/skill_author.py`, `tools/skill.py`): folder-per-skill
  library with `SKILL.md` frontmatter, a hybrid text + embedding `skills` tool
  (`list`/`search`/`read`), and `save_skill`, which runs a skill-author sub-agent that writes,
  bundles and tests the skill. Settings: `LLM_AGENT_SKILLS`, `LLM_AGENT_SKILLS_DIR`,
  `LLM_AGENT_SKILL_CREATION`, recall/dedupe tuning and `LLM_AGENT_SKILL_AUTHOR_MAX_LOOP`.
- `LLM_AGENT_TOOL_DISABLED`: comma-separated tools disabled on every run (not built, not offered,
  no prompt text), alongside the existing per-run `LLM_AGENT_TOOL_DENY` and `LLM_AGENT_TOOL_ONLY`.

#### Notifications

- `core/notify.py`: `Notifier` with a `Channel` protocol and four events (`approval`,
  `approval_silent`, `completion`, `failure`), desktop delivery through `desktop-notifier`, and
  dedupe/min-seconds/event-filter settings (`NOTIFY_ENABLED`, `NOTIFY_EVENTS`,
  `NOTIFY_MIN_SECONDS`).
- Telegram channel (`core/telegram.py`): bot notifications ignore headless-desktop detection;
  `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_FILE_CHAT_ID`, `TELEGRAM_MAX_SENDS`. Bot
  tokens are never logged or included in error text.
- `send_file_to_user(path, caption)` tool for executor file delivery to Telegram (48 MiB cap,
  per-run send cap).
- Completion summary (`agents/summary.py`): one tools-free, journal-free model call (≤300 words)
  rides the outcome notification; falls back to the final report on failure.

#### Computer use

- `computer_use` (`tools/computer.py`, `agents/computer_subagent.py`) over the Cua Driver MCP
  server. Opt-in: `COMPUTER_MCP_COMMAND=cua-driver mcp` (empty disables it).
- Deny-by-default allow-list policy for the raw driver tools, screenshot auto-describe through
  the vision model, dedicated `LLM_AGENT_COMPUTER_*` model settings and budgets.

#### Tooling and docs

- `Makefile`: `make setup` (one-shot install), `make web`, `make webui`, `make browser`,
  `make cua`, `make doctor`, `make test`, `make test-serial`.
- `scripts/run_tests.py`: parallel test batch runner (`make test`).
- CI: separate path-filtered Python (unit tests incl. web API) and frontend (Vitest, production
  build, Playwright e2e) jobs.
- New `README.md` and `docs/` (`configuration`, `cli`, `web-ui`, `library`, `tools`,
  `notifications`, `architecture`, `troubleshooting`) with UI screenshots in `docs/images/`.

### Changed

- File tools now return plain-text results meant for the model: `read_file` prints a header plus
  numbered lines (`NNN | text`, display-only gutter), `list_files`/`search_names`/`search_content`
  print compact lines, and the structured values stay for the web API. `edit_file` normalizes line
  endings for matching, writes atomically preserving the file mode, and explains not-found and
  ambiguous matches (including copied line-number gutters). `search_names` accepts
  `match="glob"`; `search_content` accepts an `include` path glob. (`tools/files/render.py`)
- Planner: optional plan summary after planning (`LLM_AGENT_PLAN_SUMMARY`), prior conversation
  passed when revising an existing plan (`LLM_AGENT_PLAN_HISTORY_CHARS`), and interactive planning
  questions reach the browser as a card (stdin prompt on a TTY as before).
- Task reviewer and planner turns stream into the web transcript under their own captions; the
  reviewer's evidence prompt stays hidden.
- Web run events carry run-wide accounting (cumulative usage, elapsed, tool calls, context
  messages), and the status strip hydrates from them on reload.

### Fixed

- Notification channel shutdown no longer hangs when a channel's queue is full.
- Worker status polling backs off on an empty poll instead of spinning a CPU core.
- UI fixes: clipboard copy fallback, logs modal and run picker, mode-chip persistence, plan card
  and workspace panel behaviour.
- Planner and task-reviewer edge cases across resume, review-only runs and interruptions.

### Dependencies

- Added Python: `fastapi`, `uvicorn[standard]`, `chromadb`, `desktop-notifier`.
- Added frontend toolchain: React 19, Vite, TypeScript, `react-markdown`, `remark-gfm`, Vitest,
  Playwright.

### Breaking changes and upgrade notes

- `LLM_AGENT_MEMORY_DIR` was renamed to `LLM_AGENT_TASK_MEMORY_DIR`; an old key in `.env` is
  rejected by `Settings`.
- The web server binds all interfaces (`0.0.0.0`) on port `8300` by default; set `WEB_AUTH_TOKEN`
  when exposing it, or bind `WEB_HOST=127.0.0.1`.
- Building the web UI and using the browser tools needs Node 20+.

[0.3.0]: https://github.com/tamanois/mel-harness/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/tamanois/mel-harness/compare/0.1.0-alpha...0.2.0

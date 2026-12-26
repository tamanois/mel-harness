# Changelog

Notable changes to Mel-harness, newest first.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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

[0.2.0]: https://github.com/tamanois/mel-harness/compare/0.1.0-alpha...0.2.0

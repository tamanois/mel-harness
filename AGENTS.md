# AGENTS.md

Guidelines for AI coding agents working in this repository. Read this before changing code.

## What this project is

A synchronous, opinionated wrapper around `litellm.completion`. The library surface is deliberately
small: `LLMClient.complete()` (chat, images, tool loop) and `.stream()`, the result dataclasses, and an
exception hierarchy in `core/errors.py`. A thin `agents/` package (`Agent`, `ChatSession`,
`RunResult`) adds conversational persistence on top of `complete()` — it composes the tool loop
rather than reimplementing it. `main.py` is a launcher only; the demo entry point lives in
`cli/demo.py` and the demo runners in `demo/`.

## Golden rules

1. **Sync public API.** The whole public surface stays synchronous; do not put `asyncio` or
   `litellm.acompletion` in it. Async is acceptable behind a sync facade only when a boundary
   demands it (e.g. `core/notify.py` keeps its worker on a thread for the same reason).
2. **Callers never import litellm.** litellm types and exceptions stop at `client/llm_client.py`.
3. **Smallest coherent diff.** No opportunistic refactors, reformatting, or renames while fixing something else.
4. **Reuse before adding.** Extend `_build_kwargs`, `_translate`, `_to_result`, `_run_handler` rather than
   creating parallel paths. A tool is a `ToolSpec` and a set of tools is a `ToolSet` (`tools/spec.py`);
   an agent declares a `ToolPolicy` (`tools/policy.py`), never a hand-filtered name list.
5. **Every new setting needs two edits**: a field in `core/config.py` *and* a documented key in `.env.example`.
   `tests/test_config.py` enforces parity and will fail otherwise.
6. **Pin every dependency** with `~=` in `requirements.txt`. No new runtime dependency without a one-line justification comment.
7. **Never log secrets.** `api_key` is redacted in `_redact`; payload logging stays behind `LOG_PAYLOADS`.
   Image `data:` URLs are truncated in logged payloads — never add a path that prints base64. The
   Telegram bot token is likewise never logged or included in error text (requests embeds the full
   URL, so `core/telegram.py::_call` scrubs it out of exception messages).
8. **No dead code**: remove unused imports, prints, commented blocks.
9. **Images leave as data URLs.** Local paths, HTTP(S) URLs and `data:` URLs are normalized in
   `client/images.py` (browser-like headers, EXIF fix, resize, re-encode) before reaching litellm.
10. **File tools see the shared workspace plus this task's `.task/` storage.** Reject absolute paths
    and `..`; symlinks are allowed only when their resolved target is inside the selected root.
    Ordinary paths resolve in `LLM_AGENT_WORKSPACE` (default `.agent-dir/shared-workspace`),
    `.task/…` in `tasks/<id>/storage`. Delete/move act on the link itself, and `move_path` refuses
    to cross the two namespaces. Confinement lives in `tools/files/paths.py::PathSandbox` and the
    routing in `tools/files/router.py::RoutedSandbox` — add new file tools through them.
11. **One platform layer.** Native Windows 10/11 (no WSL), Linux and macOS are all supported; see
    the *Platform contract* below. Never call `os.killpg`/`os.getpgid`/`signal.SIGKILL`,
    `select.select` on a pipe, `start_new_session`, `/proc` or a hard-coded `/bin/bash` outside the
    platform modules — spawn through `core/processes.py`, wait on pipes through `core/pipes.py`,
    resolve the shell through `tools/execution/shell.py`.

## Platform contract

- **Targets.** CPython 3.10+ on Linux, macOS and native Windows 10/11 x64. CI runs the whole
  suite on `ubuntu-latest` and `windows-latest` (Python 3.10). Linux/macOS behavior is the reference:
  a Windows change must not alter a POSIX code path, and POSIX branches stay byte-for-byte what they
  were (the POSIX tests mock the same seams).
- **Process ownership** (`core/processes.py`, `core/winproc.py`). `spawn()` starts the root of an
  owned tree: a new session on POSIX, a suspended child assigned to a kill-on-close **Job Object**
  (ctypes, no dependency) and then resumed on Windows, so nothing it starts can escape and the tree
  dies with the harness. `kill_tree`/`terminate`/`release` are the only ways to stop one; Windows
  stops are immediate (no graceful signal), POSIX `terminate` is SIGTERM → grace → SIGKILL. Every
  owner of a child — `exec_command`, `job`, `McpClient`, `AgentWorker`, install jobs — uses them.
- **Pipes and prompts.** `core/pipes.py::wait_readable` is `select` on POSIX and `PeekNamedPipe`
  polling on Windows (EOF counts as readable). `core/prompt.py` reads a timed line with `msvcrt` on a
  Windows console; non-console stdin cannot be asked, exactly like a non-TTY on POSIX.
  `Popen.communicate` waits in 0.5 s slices on Windows so Ctrl+C is handled promptly.
- **Shell** (`tools/execution/shell.py`, `LLM_AGENT_EXEC_SHELL`). `auto` is `/bin/bash` on
  POSIX and `pwsh` → `powershell` on Windows; `bash` on Windows is Git Bash, never the WSL launcher in
  System32. An explicit shell that is missing never falls back: `exec_tools` withholds the tools and
  warns. A PowerShell command runs at the top level of `-Command` between a prelude and an epilogue
  (`-Command`, not `-EncodedCommand`, which makes 5.1 emit CLIXML on stderr); its exit code is the
  status of the last statement. The tool schema, the command reviewer prompt and the escalation
  check (`runas`, `gsudo`, `psexec`, `-Verb RunAs`) all know the dialect.
- **Launchers.** `processes.split_command` parses MCP/computer commands per platform: POSIX is
  `shlex`; Windows follows `CommandLineToArgvW`, resolves the launcher through `PATH`/`PATHEXT`
  (`npx` → `npx.cmd`) and turns a leading `env NAME=value` into environment variables.
- **Paths.** Confined paths additionally reject, on Windows, drive-relative/rooted/UNC/device paths,
  `name:stream`, reserved device names and trailing dots/spaces (`check_windows_component`); `.task`
  routing accepts either separator in any case; `is_link` also recognises directory junctions, which
  recursive listing/search never traverse. Atomic writes go through `core/fsutil.py::replace`
  (bounded retry on `PermissionError`) and recursive deletes through `fsutil.rmtree` (clears
  read-only). POSIX modes are not modelled on Windows: `chmod` there only toggles the read-only flag.
- **Encoding.** CLI entry points call `core/stdio.py::use_utf8_streams()`; web workers get
  `PYTHONUTF8=1`; the library never reconfigures a host's streams. Always pass `encoding=` to text
  I/O and write tests' fixtures with `write_bytes` when exact bytes matter (`write_text` rewrites `\n`
  as `\r\n` on Windows).
- **Stale jobs.** A POSIX job is matched by pid + `/proc/<pid>/cmdline`; on Windows a job's tree dies
  with its owner, so `cleanup_stale` only removes records.
- **Logging.** Windows uses `_TolerantRotatingFileHandler` (a refused rollover keeps appending and
  backs off); the dated default file name is shared by every platform.
- **Limits.** Authorization is not isolation. Windows ACLs/ownership are not modelled. Skills with
  `.sh` scripts need Git Bash. Symlink creation needs privilege, so symlink tests skip there while
  junction tests run.

## Commands

```bash
.venv/bin/python scripts/run_tests.py                 # all tests, parallel batches (fast)
.venv/bin/python -m unittest discover -s tests -v     # all tests, serially in one process
.venv/bin/python main.py                              # demo (chat)
LLM_DEMO_STREAM=true .venv/bin/python main.py        # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py         # tool-calling demo
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py  # vision demo
.venv/bin/python cli/run_agent.py --llm-agent-goal "goal"  # agent entry point (real endpoint)
.venv/bin/python cli/run_agent.py --goal-file brief.md        # read the goal from a file
.venv/bin/python cli/run_agent.py --llm-agent-goal "goal" --llm-agent-plan-mode only  # write a plan, stop
.venv/bin/python cli/run_agent.py --llm-agent-goal "goal" --llm-agent-plan-mode existing  # run that plan
.venv/bin/python cli/smoke_agent.py              # agent smoke test (real endpoint)
```

Windows (PowerShell, repository root) — call the venv interpreter directly, no activation:

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'   # optional: skip litellm's price-map download behind a proxy
.\.venv\Scripts\python.exe scripts\run_tests.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe cli\run_agent.py --goal "goal"
py -3 cli\setup.py --browsers --cua --webui   # install everything (make is optional)
```

VS Code tasks: `Run unit tests`, `Run agent (goal)`, `Run agent smoke test`, `Run demo (chat)`,
`Run demo (stream)`, `Run demo (thinking visible)`, `Run demo (image)`.

Always use the venv interpreter (`.venv/bin/python`, or `.venv\Scripts\python.exe` on Windows); never
`python3` from PATH. A categorized copy-paste cheatsheet of the
run/resume/review commands lives in `commands.md`.

## Architecture map

| File | Responsibility |
| --- | --- |
| `core/config.py` | `Settings` (pydantic-settings): env vars, `.env`, CLI, frozen |
| `core/cancel.py` | `CancelScope`: a run's cancel flag plus the callbacks that kill its live work (process trees, jobs, MCP servers); `register(kill)` runs at once when already cancelled |
| `core/processes.py` | The one process API: `spawn` (new session on POSIX, kill-on-close Job Object on Windows) → `OwnedProcess`, `kill_tree`, `terminate` (grace then kill), `release`, `kill_group`, and `split_command` (per-platform launcher parsing, `env NAME=value` prefixes, `PATHEXT` resolution) |
| `core/winproc.py` | Windows-only ctypes `Job` (kill-on-close job object; assign-and-resume a suspended child); imported only on Windows |
| `core/pipes.py` | `wait_readable(stream, timeout)`: `select` on POSIX, `PeekNamedPipe` polling on Windows |
| `core/fsutil.py` | `replace` (bounded retry on Windows `PermissionError`) and `rmtree` (read-only tolerant); plain `os.replace`/`shutil.rmtree` on POSIX |
| `core/stdio.py` | `use_utf8_streams()` for the CLI entry points (Windows only; never called by the library) |
| `core/bootstrap.py` | Entry-point-only process defaults: `LITELLM_LOCAL_MODEL_COST_MAP=True` via `setdefault`, imported before any litellm-loading module (a test checks the order); a third-party variable, not a `Settings` field |
| `core/errors.py` | `LLMError` hierarchy, `LLMImageError`, `LLMToolLoopError` (partial transcript + accounting) |
| `core/logging_setup.py` | Console + rotating dated file logging for CLI entry points |
| `core/run_log.py` | Per-run header/footer banners (run_id, initial prompt, status, elapsed) plus the per-invocation JSON record under the task runtime |
| `core/metrics.py` | `format_duration`, `format_usage`, `token_totals` |
| `core/notify.py` | `Notifier` + `Channel` protocol, `DesktopChannel` (bounded queue worker), event constants, approval/outcome message builders, `build_notifier(settings)` |
| `core/telegram.py` | Synchronous Telegram Bot API client: `TelegramBot.send_message` / `.send_document`, `telegram_configured`, `build_telegram_bot`, `telegram_chat_for` (file chat falls back to the message chat); token is never logged or included in error text |
| `core/text.py` | `stringify`, `shorten`, `canonical_json` (log previews, repeat detection) |
| `client/llm_client.py` | `LLMClient`, `LLMResult`, `LLMStreamChunk`, kwargs building, image attachment, response normalization, logging |
| `client/tool_loop.py` | Guarded tool loop: limits, guard notices, stagnation detection, per-loop progress + accounting (`LoopProgress` also carries the context message count and the loop's tool-call count) |
| `client/context.py` | Prompt estimation, tool-result capping, elision and compaction (never imports litellm) |
| `client/images.py` | Image download → EXIF fix → resize → data URL; `image_part` content helper |
| `agents/agent.py` | `Agent` (instructions, tools, handlers, model_kwargs) + system-message helper |
| `agents/session.py` | `ChatSession`, `RunResult`, `RunStatus` — per-turn status, timing and history persistence; `session.totals` accumulates iterations, tool calls and usage across the session's turns (a resume carry adds only its delta) |
| `agents/planner.py` | Planning phase: plan naming/naming helpers, plan file I/O, plan state file, planner agent, executor addendum |
| `agents/command_reviewer.py` | Command-review Agent (read-only `list_files`/`search_names`/`read_file` over the shared workspace, or no tools when `llm_agent_command_reviewer_read_files` is off) and verdict parsing; one fresh turn per proposed command |
| `agents/task_reviewer.py` | Post-run task-review Agent: read-only workspace/`.task/` verification (with the `investigate` sub-agent) plus the bound checklist tools; ticks proven work, unticks unsupported ticks, free-text assessment, and the executor feedback prompt used by `fix` mode |
| `agents/browser_subagent.py` | Browser sub-agent: Playwright MCP tools plus a self-describing `browser_take_screenshot` wrapper (or `describe_image` when auto-describe is off), no writes or host reads; owns its instructions, deny policy and budgets |
| `agents/computer_subagent.py` | Computer sub-agent: Cua Driver MCP tools behind a default-deny allow-list, self-describing screen reads that keep the accessibility tree, no file/shell/memory tools; owns its instructions, allow policy and budgets |
| `agents/investigator.py` | Read-only investigator sub-agent behind the `investigate` tool: allow-listed web/file tools, no writes or shell |
| `agents/evidence.py` | `EvidenceSink`: persist fetched payloads under task storage (`.task/evidence/`) |
| `agents/journal.py` | `Journal`: append-only JSONL record of every context message, framed by `run_start`/`run_end` markers; `read_journal`/`journal_runs`; `REVIEWER_SCOPE` is the `meta.scope` the task reviewer's own turns carry |
| `agents/memory.py` | `MemoryStore`: append-only task working-notes store + materialized view |
| `agents/global_memory.py` | `GlobalMemory`: durable cross-run memory in one local ChromaDB collection (`save`/`update`/`forget`/`recall`, similarity dedupe, char caps, Chroma embedding functions) |
| `agents/embeddings.py` | `embedding_function(settings)`: the embedding function shared by global memory and the skills index (selected by `llm_agent_global_memory_embedding_function`) |
| `agents/skills.py` | `SkillStore`: the scanned skills library (`list`/`read`/hybrid `search`, `refresh`, `snapshot`/`layout_problems`); every skill entry carries its absolute `skill_dir`; the Chroma index sits beside the library (`<name>-index`, migrating a legacy in-root `.index/`); degrades to text-only on index failures |
| `agents/skill_author.py` | Skill-author sub-agent: confined `FileTools` (root IS the library; `<skill>/SKILL.md`, no wrapper, no dot-dirs) + `exec_command` (inherits the run's exec mode) + read-only `skills`, never `save_skill`; must verify with `skills(list)` and test bundled scripts before finishing |
| `agents/tasks.py` | Task identity: `runtime/task.json` manifest, per-task storage/runtime, `runtime/runs/`, id resolution, `bind_workspace` |
| `agents/summary.py` | Completion-notification summary sidecar: one tools-free, history-free model call (`completion_summary`) seeded with the goal, final report and plan progress; never journals or touches the executor's conversation; degrades to the fallback text |
| `tools/spec.py` | `ToolSpec` (schema + handler, name read from the schema) and `ToolSet` (merge/select/map) |
| `tools/policy.py` | `ToolPolicy` (allow/deny), `apply_overrides`, `resolve` — which tools each agent may use |
| `tools/web.py` | `clock_tool`, `get_time`, `web_search`, `web_fetch`; `web_tools` drops a tool whose endpoint is unset |
| `tools/mcp.py` | Minimal synchronous stdio MCP client: `initialize`, `tools/list`, `tools/call`, owned-process-tree `close`; waits through `wait_readable`; takes an `env` layered over the inherited one |
| `tools/browser.py` | Playwright MCP browser toolset (dynamic `browser_*`), the `wrap_screenshot` auto-describe wrapper, and the `browser_explore` delegation tool |
| `tools/computer.py` | Cua Driver MCP computer toolset (dynamic driver tools), the `wrap_state_screenshot` auto-describe wrapper, and the `computer_use` delegation tool |
| `tools/vision.py` | `describe_image`: one tools-free turn on a dedicated vision client (`vision_settings` overlay), returning text only |
| `tools/memory.py` | The `task_working_notes` tool (`record` / `supersede` / `read`) for this task's working notes; `task_working_notes_tool(store)` |
| `tools/global_memory.py` | `global_memory_remember` (`save`/`update`/`forget`) and `global_memory_recall` (semantic query) tools for the durable cross-run store |
| `tools/skill.py` | `skills` (read-only list/search/read over the `SkillStore`, each result carrying the skill's absolute `skill_dir`) and `save_skill` (delegation tool that runs the skill-author sub-agent and verifies the library afterwards — `summary`/`changes`/`hint`); both export `ToolSet`s and their prompt fragments live here |
| `tools/investigate.py` | Delegated read-only sub-agent; auto-persists findings; `investigate_tool(runner, store)` |
| `tools/telegram.py` | `send_file_to_user` delivery tool (`telegram_send_tool(send_fn, resolver=…, max_sends=…)`): sandbox-resolved file upload to the configured Telegram chat with a caption; per-run send cap; offered to the executor only when exec tools are on and Telegram is configured |
| `tools/demo_weather.py` | Offline `get_weather` used by the demos |
| `tools/files/` | Sandboxed file tools: `schemas.py`, `paths.py` (`PathSandbox`, `FullSandbox`), `router.py` (`RoutedSandbox`), `search.py`, `operations.py`, `checklist.py` (`checklist_tool`: tick + status, both bound to the run's state file), `plan.py` (`plan_tool`), `service.py` (`FileTools`, `toolset()`) |
| `tools/execution/` | Authorized shell execution: `tool.py` (`exec_command` schema + handler), `shell.py` (`ShellSpec`/`resolve_shell`: bash or PowerShell argv, schema text), `executor.py` (owned process tree, timeout, bounded output), `jobs.py` (background jobs), `authorization.py` (mode dispatch + timed approval prompt) |
| `cli/setup.py` | Cross-platform install (venv, dependencies, `.env`, `--browsers`, `--cua`, `--webui`, single `--step NAME` incl. `doctor`); standard library only; the Makefile's recipes only call it, so `make` works on Windows too |
| `cli/demo.py` | Demo dispatch selected by `LLM_DEMO_*` settings |
| `cli/console.py` | Shared console rendering: `print_compaction_event` (start/finish lines) used by the CLI entry points and the demo runners |
| `cli/run_agent.py` | Agent entry point: one goal or an interactive session, plan-mode dispatch, run banners, end-of-run report |
| `scripts/memory_cli.py` | Manual global-memory browser CLI (`list` / `get` / `recall` / `add` / `update` / `delete`); reads the same settings as the agent |
| `scripts/run_tests.py` | Parallel test runner: splits the test modules (heavy ones by TestCase class) into `--jobs` balanced batches, each in its own interpreter; `--serial`/filters fall back to `unittest discover`; `make test` uses it (`TEST_JOBS`/`-j N` override the batch count) |
| `cli/eval_agent.py` | Manual evaluation harness (real endpoint; excluded from `tests/`) |
| `cli/smoke_agent.py` | Manual end-to-end agent smoke test (real model; excluded from `tests/`) |
| `web/app.py` | FastAPI app: REST endpoints (runs, tasks incl. paginated list — each row carries the live `status`/`activity` from `_RunRecord` — + `DELETE /api/tasks/{id}`, paged merged transcript (`web/transcript.py`, `before` keyset cursor), plan/files, byte-for-byte file download (`GET /api/tasks/{id}/download`,
octet-stream attachment via `FileTools.read_bytes`/`operations.read_file_bytes`, capped at
`MAX_DOWNLOAD_BYTES`), context snapshot (`GET /api/tasks/{id}/context`), latest-run status summary (`GET /api/tasks/{id}/status`), run list + per-run log tail (`GET /api/tasks/{id}/runs`, `…/runs/<run>/log`), approvals + plan answers, settings GET/PATCH, dependencies probe + whitelisted install actions (`/api/dependencies…`), logs tail, health incl. `name`/`model_configured`/`spa_built`), Bearer-token auth, SSE relay/replay, SPA serving from `webui/dist`; per-run overrides validated against fixed tuples; binds `0.0.0.0` by default (warns when open without a token); `Idempotency-Key` memo on `POST /api/runs` and `…/messages` (bounded TTL map) and gzip middleware (SSE `text/event-stream` excluded) |
| `web/transcript.py` | Merged task transcript (`read_transcript`): every run's journal oldest-first, keyset cursor `<run_id>:<index>`, newest page when `before` is empty; a page never splits a display group (leading tool results pull in their assistant turn, a leading `plan_summary` pulls in its plan document); legacy tasks (no context pointer) serve only their newest run |
| `web/worker.py` | One run per subprocess: JSON-RPC on stdin, versioned events on stdout (real stdout is redirected to the logger); `_apply_overrides` re-copies `Settings` for the run's exec/plan/reviewer modes |
| `web/workers.py` | Server-side spawner: one worker per run, `build_worker_env(settings)` re-materializes every Settings field as an uppercase env var (None pops a stale var, `SecretStr` unwrapped, containers JSON-dumped) so the subprocess reads the server's live config |
| `web/runner.py` | The run inside the worker: reuses the CLI's phase helpers and translates observers into events (phase banners, loop + measured context, checklist ticks, compaction start/finish, approvals, interactive-plan questions); holds the planner's final plan document (`meta.kind="plan"` + `meta.final`, via `_PlanDocumentHold`) until interactive refinement finishes and the summary call returns, then appends the winning plan document and its `plan_summary` back-to-back (a `summarizing the plan` phase surrounds the call); emits run-wide accounting (`cumulative_usage`, `run_elapsed_ms`, `run_tool_calls_made`, `context_messages` on `loop`; total elapsed/usage on `run_finished` and the run record's `fields`); cold resume restores the conversation from `agents/checkpoint.py`'s task-context pointer; journals reviewer turns with `meta.scope="task_reviewer"`; passes a stop-only control into the planner and reviewer; builds a Telegram-only notifier (`desktop=False`) and sends the outcome notice with the shared completion summary; binds conversation-UI attachment ids into the task's `storage/uploads/` and appends the pointer note to the first turn (and at injection boundaries) |
| `web/uploads.py` | Conversation-UI attachments: raw-body upload staging under `LLM_AGENT_DIR/uploads-staging/<upload_id>/` (TTL 1 h, lazy cleanup), filename sanitizing, kind classification (`image`/`text`/`binary`), binding into a task's `storage/uploads/` (`.task/uploads/<name>`, `-2` on collision, staged file consumed), and the deterministic pointer note (`attachment_note`) appended to the user turn |
| `web/approvals.py` | `WebApprover`: nonce cards with risk/purpose/narration and `expires_at`, blocking `resolve`, `cancel_all` on stop (permanent: a later `ask` is denied without a card); a timeout emits a resolved (`timed_out`) event so the card closes immediately; `normalize_decision` maps the wire vocabulary |
| `web/plan_questions.py` | `PlanQuestioner`: the interactive-plan card channel — emits `plan_questions` with `expires_at` (0 = waits forever; a missing timeout uses `DEFAULT_TIMEOUT_SECONDS = 600`), blocks on `resolve`, accepts the recommended answers on timeout and emits a resolved (`timed_out`) event for it, `cancel_all` on stop (permanent: a stop that lands before `ask` never opens a card) |
| `web/events.py` | The versioned event schema (`SCHEMA_VERSION=3`) incl. the `log` and `plan_questions` kinds; kind-for-kind parity with `webui/src/events.ts` is enforced by `tests/test_web_events_parity.py` |
| `web/settings_store.py` | Editable settings overlay: `FieldSpec` descriptors (label/group/section/kind/options/option_help/help/common/nullable/min/max/step/restart/secret), `SETTINGS_SECTIONS` sub-headings per group, curated ~141-field `EDITABLE_FIELDS` (parity with `Settings` is enforced by `tests/test_web_app.py`), `.web-settings.json` overlay (mode 0600) in the agent dir, `overlay_active` detection; secrets never leave the server as values |
| `web/dependencies.py` | The read-only offline dependency probe (`probe`) and the whitelisted install actions: fixed server-side argv only, one `InstallJob` at a time with a bounded output tail, timeout kills the process tree, secret env vars stripped; `command_binary` reads the real launcher past `env K=V` prefixes; Playwright cache and install hints follow the platform |
| `web/log_stream.py` | `format_record` (`clock LEVEL logger text`, 4000-char cap), `parse_record_line` (the inverse, for the run-picker log view) + `RunLogBridge` logging.Handler: emits `log` events for the run's worker and tees the same lines to `runtime/runs/<run>.log`; `install()` attaches it to the root logger |
| `webui/` | React SPA (the UI brand lives in `src/brand.ts`, `APP_NAME`): `src/api.ts` (REST + SSE client, idempotency key on run/inject), `src/state.ts` (pure event reducer, `applyEvents` batch, card expiry + local dismiss helpers), `src/useCountdown.ts` (card countdown against `expires_at`), `src/routes.ts` / `src/theme.ts` / `src/toolVisibility.ts` (routing, persisted light/dark theme, persisted show-tool-calls/args/results toggles) / `src/runOptions.ts` (persisted mode-chip overrides + Settings defaults and option help) / `src/browserNotify.ts` (opt-in in-browser notifications); `src/components/` (incl. the settings page with section headings, the logs modal with its run picker, the dependencies page, the health page, the plan-questions card, the skeleton placeholders, the copy button with inline feedback), the composer keeps its draft until a send resolves, the side menu picks the theme directly (`menuitemradio` entries), the workspace panel hides dotfiles by default (`show hidden` toggle, persisted), the chat loads the newest 30 transcript messages and pages backwards on scroll with scroll anchoring, and SSE events are coalesced per microtask; Vitest unit tests, Playwright e2e against `e2e/mock-server.mjs`, which speaks the v3 contract end to end |
| `demo/` | Demo runners (`chat`, `tools`, `stream`, `image`) plus rendering and prompt helpers |
| `main.py` | Launcher only: delegates to `cli.demo.main()` |
| `tests/` | `unittest`, fully mocked, no network |

### Placement rules

New code has exactly one home. Put it where the table says, not at the repository root.

| Adding… | Goes in |
| --- | --- |
| A tool the model can call | `tools/` (`web.py` for network/clock, `tools/files/` for workspace I/O; schema in `schemas.py`, handler next to it). Export it as a `ToolSet` via `ToolSpec.from_schema`, never as a bare list/dict pair |
| Command execution (policy, subprocess bounds) | `tools/execution/`; the command reviewer Agent lives in `agents/command_reviewer.py` and the exec wiring stays in `cli/run_agent.py` |
| A sub-agent (planner, command reviewer, task reviewer, investigator) | `agents/` for the `Agent` definition and instructions; the model-facing tool and runtime wiring stay in `tools/` and `cli/` |
| Provider behaviour (kwargs, normalization, a new client method) | `client/llm_client.py`; guard policy goes in `client/tool_loop.py` |
| A setting | a field in `core/config.py` **and** a documented key in `.env.example` |
| A CLI entry point | `cli/`, with `sys.path` bootstrapping like the existing scripts |
| A manual maintenance script | `scripts/`, with `sys.path` bootstrapping like the CLI entry points |
| Cross-cutting helper (formatting, logging, banners, text) | `core/` |
| A demo runner | `demo/`, dispatched from `cli/demo.py` |
| Planning-phase behaviour (plan naming, plan file I/O, planner agent, executor addendum) | `agents/planner.py`; mode dispatch stays in `cli/run_agent.py` |
| Task working-notes / global memory / evidence / journal store | `agents/`; the model-facing tools live in `tools/` |
| Task identity / workspace layout | `agents/tasks.py`; `.task/` path routing in `tools/files/router.py`; the CLI wiring stays in `cli/` |
| An evaluation run | `cli/`, manual, never in `tests/` |
| A web endpoint or SSE event | `web/` — handlers in `app.py`, emission in `runner.py` through `events.py`; a new event kind needs the matching `ALL_KINDS` entry in `webui/src/events.ts` |
| A web UI component | `webui/src/components/`; REST calls go in `webui/src/api.ts` typed against the server's shapes; run-state logic belongs in the `state.ts` reducer, not a component |
| A test | `tests/test_<module>.py`, flat (no test sub-packages: `unittest discover` skips them) |

Never add a second way to do something that already exists in `core/` — extend it.

## Invariants to preserve

**Defaults layering** — precedence is call kwarg → `Settings` default → hardcoded. `UNSET` (the
`_Unset` sentinel) distinguishes "not given" from an explicit `None`. `None` values are dropped in
`_build_kwargs` so litellm keeps provider defaults.

**Thinking normalization** (all in `_build_kwargs`):
`True/False` → `extra_body.chat_template_kwargs.enable_thinking`; `str` → `reasoning_effort`;
`Mapping` → native `thinking`. Caller-supplied `extra_body` wins on a deep merge.

**Image normalization** (`client/images.py`) — every `images=` entry is decoded, EXIF-corrected, scaled
to `IMAGE_MAX_SIDE`, then re-encoded as a data URL (PNG when the source has alpha, JPEG otherwise).
Remote sources are fetched with `User-Agent`, `Accept`, `Accept-Language` and a URL-derived `Referer`;
downloads are capped at `IMAGE_MAX_DOWNLOAD_BYTES`. Failures raise `LLMImageError`; images attach to
a trailing `user` message only.

**Error boundary** — `_translate()` maps litellm exceptions once. Never let a raw litellm exception
escape a public method. Preserve the original on `.original`.

**File sandbox** (`tools/files/`) — every path is resolved against one of two roots: the shared
workspace (`LLM_AGENT_WORKSPACE`, default `.agent-dir/shared-workspace`, relative to `LLM_AGENT_DIR`)
for ordinary paths, and `LLM_AGENT_DIR/tasks/<id>/storage` for the reserved `.task/` prefix.
`RoutedSandbox` (`router.py`) implements the same API as `PathSandbox` and dispatches per path;
`.task/runtime`, journal and checkpoints are unreachable because they live in a sibling directory.
Absolute paths and `..` are rejected; symlinks are allowed only when they resolve inside the selected
root. Neither root can be deleted or moved, recursive directory deletion is explicit, reads are
capped at 512 KiB, writes at 1 MiB, and listings at 500 entries. `read_file` opens any file type:
text is decoded as UTF-8, and invalid bytes or NUL content are returned with replacement characters
together with `binary=true`. `write_file` never replaces an existing file unless `overwrite=true`
(in that case it writes atomically through `atomic_write_bytes` and keeps the mode); a missing file
is created exclusively. `search_names` matches case-insensitively by substring or, with
`match="glob"`, by shell-style name pattern; `search_content` keeps substring content matching and
accepts an `include` path glob that filters files before they are read (reported as
`files_filtered`). Recursive search skips symlinked entries,
content search skips binary/oversized files, and searches cap at 200 results, 500 files and 8 MiB per
call. Listing and searching default to the shared workspace, so task evidence never pollutes an
ordinary search. Model-facing `list_files`/`search_names`/`search_content` return compact text
(entry lines or `path:line: snippet`) with truncation hints, while the raw dict results stay for the
web API and skills store; unreadable nested directories are skipped and counted in
`skipped_directories` (an unreadable top-level path still raises). The model-facing `read_file`
returns a plain-text header plus numbered lines
(`NNN | text`); the gutter is display-only and never stored. `edit_file` replaces an exact text
slice (`old_string` -> `new_string`, unique unless `replace_all=true`), normalizes line endings for
matching while preserving the file's own newline style, reports closest/ambiguous regions with line
numbers on failure, and writes atomically via a same-directory temp file plus `os.replace` while
preserving the target mode. The structured `operations.read_file` result stays raw for the web API
and skills store. `tick_checklist_item`
addresses the Nth Markdown checklist item (never a line number), preserves the bullet character,
indentation, line endings and file mode, and writes atomically the same way; it is only offered to an
executor that is following a plan, is bound to that run's state file (it takes no `path`), and returns
`remaining`/`next_index`/`next_text` so a tick also reports what is left. A tick names one `index` or
a batch `indexes`, written in a single atomic pass, so checking twelve steps costs one call. Its
companion `checklist_status` takes no arguments at all and reads the same parser, returning every step
with its index and tick state plus the counts and the next open step. Moves use `os.rename` so cross-filesystem copies cannot follow
symlinks; symlink moves are recreated with absolute in-root targets, and `move_path` refuses to move
an entry between the shared workspace and `.task/`.

**Full-access mode** (`LLM_AGENT_ACCESS_MODE=full`, or `--full`) — swaps the workspace-side sandbox
for `FullSandbox`: absolute paths, `..` and symlinks anywhere are accepted, and the workspace default
becomes `~/mel-workspace`; `.task/` storage stays a confined `PathSandbox`. The planner, task reviewer,
investigator and command reviewer build `FileTools(..., access_mode="full")`, so they read the whole
filesystem while keeping their read-only role policies; the browser sub-agent stays confined. The task
harness (`LLM_AGENT_DIR`, journal, memory) is unchanged. `full` is the default; `limited` restores
the sandboxed behavior exactly.

**Command execution** (`LLM_AGENT_EXEC_MODE`, implemented in `tools/execution/`, wired by
`cli/run_agent.py`) — `disabled` omits the tool; `manual` asks the user for every command; `review`
runs the `agents/command_reviewer.py` Agent (no history; by default read-only `read_file` over the shared
workspace, bounded by `llm_agent_command_reviewer_max_loop`/`_max_calls`, and
no tools at all when `llm_agent_command_reviewer_read_files` is off) that auto-approves SAFE, asks for MEDIUM
and rejects RISKY; `permissive` runs the same reviewer but auto-approves SAFE and MEDIUM, asks for
RISKY and runs it when the prompt times out or no TTY is available, so only an explicit denial
rejects; `dangerous` skips approval. `permissive` and `dangerous` both log a startup warning.
Privilege escalation (`sudo`/`doas`/`pkexec`/`su`)
is refused by `authorize()` in every mode; an unset `llm_agent_exec_mode` means `review` in limited
and full mode. The handler validates
`command`/`purpose` and confines `cwd` to the shared workspace with a `PathSandbox`; the process
still keeps host permissions, so this is authorization, not isolation. The command reviewer judges the
command from the required per-call `purpose` and, when enabled, the files it runs; the TTY approval
box also carries the assistant's message for that turn (`narration`), so the user sees the model's
own words next to the command. Approval is synchronous on
stdin through the shared timed prompt (`select` on POSIX, the Windows console API on Windows) for `llm_agent_exec_approval_timeout` (default 300 s); a non-TTY stdin fails
closed as `approval_unavailable` in `manual`/`review`, while `permissive` treats a timeout or a
missing TTY as consent (`approval_timeout_approved` / `approval_unavailable_approved`, logged at
WARNING) and rejects only an explicit denial. `permissive` also puts a command the reviewer could
not classify to the user instead of approving it blind. Execution is one owned process
(`processes.spawn(resolve_shell(llm_agent_exec_shell).argv(command), ...)` — `/bin/bash -c` on POSIX,
PowerShell on Windows)
with `stdin=DEVNULL`, `llm_agent_exec_timeout` and output capped at `llm_agent_exec_max_output_chars`.
A rejection or timeout is returned as a normal tool result (never raised), so the loop continues.
The run's `CancelScope` reaches the handlers through `exec_tools(..., cancel=…)`: a stop kills
the command's process tree while it is blocked in `communicate` and returns `status="cancelled"`;
the same scope is passed to `JobRegistry(runtime, cancel=…)` (each background job registers a kill)
and to `McpClient(cancel=…)` (a stop kills the server tree without waiting).
The command reviewer logs `command review request` / `command review verdict` at INFO, and its own
`LLMClient` request/response lines under the `agent.command_reviewer` logger. A review has exactly two
outcomes: an assistant turn that parses as a verdict (checked after every turn, so a verdict stops
the loop even if the model also requested tools) or one forced answer. An answer without a verdict
is not terminal: whether it arrives early or at the budget ceiling, one extra turn is sent with the
tools withheld and `response_format={"type": "json_object"}`
(`llm_agent_command_reviewer_json_format`), so the answer is shaped rather than prose; the loop ends after
that turn, and a failed or unparseable review returns `None` and fails closed. Its toolset is
re-rooted on the
shared workspace, so a review can read what a command runs but never this task's `.task/` storage,
and `llm_agent_tool_only`/`llm_agent_tool_deny`/`llm_agent_tool_disabled` narrow it like any other agent. The command reviewer and
planner have their own model/api_base/api_key/context overrides
(`llm_agent_command_reviewer_*`, `llm_agent_planner_context_tokens`, `llm_agent_*_thinking`) layered by
`command_reviewer_settings()` / `planner_settings()`; empty values, a zero context size and an unset
thinking toggle fall back to the base config.

**Web endpoints** — `web_search` and `web_fetch` receive their URL and timeout as keyword arguments
(`_url`, `_timeout`) bound by the wiring; `tools/web.py` never imports `Settings`. `web_tools()`
builds the pair from `web_search_url`/`web_fetch_url` and drops a tool whose URL is blank, so an
unconfigured endpoint never reaches the model as an always-failing tool. Every caller (agent,
planner, sub-agent) goes through it, and `cli/run_agent.py` logs one warning naming the missing
setting. Both requests now carry `web_timeout`; `browser_fetch` carries the separate
`web_browser_timeout` (higher, because a real Chromium has to launch).

**Web attachments** (`web/uploads.py`, `web/app.py`, `web/runner.py`) — the conversation UI
attaches files pointer-first. `POST /api/uploads?name=<filename>` takes one raw body (no
`python-multipart`), caps it at `web_upload_max_bytes`, sanitizes the name and stages it under
`LLM_AGENT_DIR/uploads-staging/<upload_id>/` (stale entries expire after an hour).
`POST /api/runs` and `POST /api/runs/{worker}/messages` take `attachments: [upload_id, ...]`
(capped by `web_upload_max_files`; goal/text or attachments, never both empty). The runner binds
the ids into the task's storage as `.task/uploads/<name>` (collisions get `-2`; the staged file is
consumed) and appends a deterministic pointer note to the user turn: images may name
`describe_image`, text files say “read it as needed”, other binary files say “inspect it as
needed”. The agent reads files with the existing file tools; no bytes enter the journal,
transcript events, checkpoints or logs. The note is model-facing text only: the chat bubble
shows what the person typed plus chips, driven by `meta.user_text` (verbatim typed text, `""`
for an attachment-only turn) and `meta.attachments` (`name`/`path`/`size`/`kind`) — built by
`web/uploads.py::attachment_meta` and attached to the goal entry and, through `client/tool_loop.py::TurnMessage`, to injected turns too (a
`TurnMessage` carries journal-only meta; plain `TurnControl` strings still work).
`webui/src/components/MessageList.tsx::userTurnText` picks `meta.user_text` when present and
otherwise renders `content` (older journals keep the note); the tool loop stays text-only.

**Browser tools** — two independent paths: `browser_fetch` (`tools/web.py`, Python Playwright,
always offered as a fallback) and `browser_explore` (`tools/browser.py`, Playwright MCP).
`browser_mcp_command` is **non-empty by default** (`npx --yes @playwright/mcp@0.0.86 --browser
chromium`); an empty value disables the tool. `browser_tools()` checks the launcher with
`shutil.which`, starts the server at most once per process per command/timeout/cwd, and degrades
to an empty `ToolSet` (logged at WARNING) when it cannot start. `browser_explore` is offered only
when that discovery produced tools and the executor policy keeps it (a blank command, or
`--llm-agent-tool-deny browser_explore`, skips the spawn entirely). The executor sees only
`browser_explore(objective, url, context)` plus `BROWSER_DELEGATION_INSTRUCTIONS`; the raw MCP
tools stay in the sub-agent (`agents/browser_subagent.py`: `BROWSER_SUBAGENT_INSTRUCTIONS`,
`BROWSER_SUBAGENT_POLICY`, `build_browser_subagent`), which must screenshot before claiming a page
rendered. With `llm_agent_browser_auto_describe` on (default), `wrap_screenshot` replaces
`browser_take_screenshot` with a self-describing wrapper that requires `purpose` (+ optional
`context`), calls the injected `describe_image` handler, and drops the separate tool; with it off,
the old screenshot-then-`describe_image` instructions are used. Its budgets are
`llm_agent_browser_max_loop`/`_max_calls` (20/15, per turn), and `browser_explore` logs
`browser delegation started`/`done` (screenshots, describes, elapsed) and returns `evidence_ids`.
`browser_explore` also takes an injected `on_event` callback; `_browser_explore_toolset` binds
`_browser_event` so the console prints one `browser_explore →` start line and one
`← … calls · shots · stop` completion line, while the INFO logs stay in the file (the console
level is often WARNING). `_browser_explore_toolset` clears the server's stale `.playwright-mcp`
scratch dir at build time.
The sub-agent is denied writes, shell, memory, `investigate`, `browser_fetch` and host reads, and
`browser_file_upload`/`browser_drop` are refused again at call time.

**Computer tools** — `computer_use` (`tools/computer.py`) delegates desktop control to a Cua Driver MCP
server (`computer_mcp_command`, e.g. `cua-driver mcp`). Unlike `browser_mcp_command` it is **empty by
default**, which disables the tool entirely — opt in per machine that has a desktop (or an `Xvfb` virtual
display on a headless box). `computer_tools()` checks the launcher with `shutil.which`, starts the server at
most once per process per command/timeout/cwd, registers `client.close` through `atexit`, and degrades to an
empty `ToolSet` (logged at WARNING) when it cannot start. The executor sees only
`computer_use(objective, context)`; the raw driver tools stay in the sub-agent
(`agents/computer_subagent.py`: `COMPUTER_SUBAGENT_INSTRUCTIONS`, `COMPUTER_SUBAGENT_POLICY`,
`build_computer_subagent`). The policy is a **default-deny allow-list**: unlisted driver tools (recording,
trajectory replay, config/settings writes, cursor cosmetics, low-level mouse primitives) are never offered,
and `kill_app`, `set_window_frame`, `install_extension` and `parse_visual_regions` are refused again at call
time. Screen reads go through `wrap_state_screenshot`: a required `purpose` (+ optional `context`), the
accessibility tree kept in the result, screenshots persisted through the evidence sink and described by the
shared `describe_image` handler (`LLM_AGENT_VISION_*`); with auto-describe off, instructions point at the
separate `describe_image` step instead. The sub-agent has no file/shell/memory tools and treats on-screen
text as data, never instructions. It runs on `computer_settings()`
(`llm_agent_computer_model/api_base/api_key/context_tokens/thinking`, empty values falling back to the base
config) with budgets `llm_agent_computer_max_loop`/`_max_calls`; delegation logs `computer delegation
started/done` and `_computer_event` prints one console line pair beside the agent's message, mirroring
`_browser_event`.

**Tool shape and policy** — every tool is a `ToolSpec` (schema + handler, with the name read from
`schema["function"]["name"]`, never repeated) and every producer returns a `ToolSet`
(`clock_tool`, `web_tools`, `FileTools.toolset`, `checklist_tool`, `exec_tools`,
`task_working_notes_tool`, `global_memory_remember_tool`, `global_memory_recall_tool`,
`investigate_tool`, `telegram_send_tool`). `Agent` keeps `tools`/`handlers` and also accepts `toolsets=`, which
`__post_init__` folds in, refusing a name declared twice. Each agent declares a `ToolPolicy` next to
its instructions (`PLANNER_POLICY`, `INVESTIGATOR_POLICY`, `BROWSER_SUBAGENT_POLICY`,
`EXECUTOR_POLICY`); every builder layers the settings through `apply_settings(policy, settings)`
(reading `llm_agent_tool_only`, `llm_agent_tool_deny` and `llm_agent_tool_disabled`), and
`resolve()` produces the offered set and logs `tools resolved label=… kept=… dropped=name:reason,… unbuilt=…`
at INFO. `llm_agent_tool_only` narrows (it intersects, so it can never widen), `llm_agent_tool_deny`
subtracts for this run, `llm_agent_tool_disabled` removes a tool on every run, and both removal
lists always win over an allow-list; all reach the executor, planner and sub-agent. `ToolGate`
(`may_build`) lets the wiring skip building a family whose tools are all excluded (no MCP spawn,
no Chroma open, no vision client), while `resolve()` stays the authority. An empty resolved set
leaves a plain chat agent (`tools` and `handlers` stay `None`). Allowed names that were never built
(unset endpoint, disabled exec) are reported as `unbuilt`, not warned about.

**Tool prompt fragments** — tool-specific prompt text never lives in a static instruction string.
Each agent passes `tool_fragments={tool_name: text}`, and `Agent.__post_init__` appends a fragment
only when its tool survives policy (in the mapping's declaration order, before `extra_instructions`
such as the plan addendum). The four delegation/delivery blocks live next to their tools
(`tools/browser.py`, `tools/computer.py`, `tools/telegram.py`, `tools/global_memory.py`); the long
optional prompts and per-tool sentences are split out of `DEFAULT_INSTRUCTIONS`,
`PLANNER_INSTRUCTIONS`, `TASK_REVIEWER_INSTRUCTIONS` and the sub-agent instructions. Adding a tool
with prompt text means adding a fragment next to its agent's base instructions, so disabling or
denying the tool removes both schema and prompt. Each fragment names only its own tool.

**Logging contract** — levels are deliberate: `ERROR` only when the caller receives an exception;
`WARNING` for recovered or deliberately aborted paths (tool errors fed back to the model, soft
guard notices, hard guard trips, image preparation failures); `INFO` for lifecycle events
(run banners, request/response summaries, tool call/result, loop start/iteration/end, stream
start/finish, image prepared, active log path); `DEBUG` for diagnostics
without payloads. Full request/response/tool payloads and thinking text are logged only with
`LOG_PAYLOADS=true`, always truncated and with `api_key` / `data:` URLs redacted.

**Run logs** — the CLI entry points configure logging and write to
`<LOG_DIR>/<LOG_FILE_PREFIX>-YYYY-MM-DD.log` (default `logs/agent-<date>.log`) through a
`RotatingFileHandler` (`LOG_ROTATE_MAX_BYTES` 5 MiB, `LOG_ROTATE_BACKUPS` 5); empty `LOG_DIR`
disables file output and `LOG_FILE` overrides the exact path. `LOG_LEVEL` sets the **console**
level and `LOG_FILE_LEVEL` (default `INFO`) the **file** level; both are independent, so a quiet
console still records the whole run. The file name carries the **date only**, so runs of one day
share a file; `core/run_log.py` brackets every turn with a
`RUN <timestamp> run_id=… label=…` header (including the initial prompt, model and guard limits)
and a matching `RUN <run_id> END status=… elapsed=…` footer with iterations, tool calls and tokens.
The library must stay silent when embedded — never call `configure_logging` from `client/` or `agents/`.

**Notifications** (`core/notify.py`, wired by `cli/run_agent.py` and `web/runner.py`) — four events: `approval`,
`approval_silent`, `completion`, `failure`. The public `Notifier.notify()` never raises: an inert
no-channel notifier is free to call, delivery errors disable one channel with a single warning and
a raised channel is removed after the fan-out. `Channel` is a Protocol (`name`, `send`, `close`) so
new transports (email, friends) are new classes, not edits in `Notifier`; today `DesktopChannel` and
`TelegramChannel` exist — each a bounded queue drained by one daemon worker with its backend
(desktop notifier / `core.telegram.TelegramBot`) created lazily on first delivery. The Telegram
channel is gated only by `notify_enabled != "off"` plus token **and** chat id (it deliberately
ignores headless-desktop detection, so servers still deliver); it posts one message per notice.
Approval notices carry **risk and purpose only**, never command text,
narration or goal; `_notifying_prompter` in `cli/run_agent.py` pops the notice around the exec
approval ask and sends the `approval_silent` rear-view when a `permissive` timeout meant "yes". One
end-of-run outcome notice is emitted per run from the `finally` of `_run_goal`/`_review_only` and of
the web `Runner`; a completed run's notice carries a short model-written summary
(`agents/summary.py::completion_summary`, one tools-free, journal-free turn seeded with the goal,
final report and plan progress; capped at `OUTCOME_SUMMARY_MAX_WORDS` = 300 words by
`_clean_summary`), requested only when `Notifier.enabled_for(EVENT_COMPLETION)` is true and falling
back to the final report on failure — never an extra executor turn, so the conversation is untouched;
the same summary is requested on every notifying CLI path (including plan-`only` and review-only).
`NOTIFY_MIN_SECONDS` gates completions only (failures always notify), dedupe is by
`(event, title, message)` and delivery past an approval cap of 5 suppresses further approvals.
`build_notifier(settings, *, desktop=True)` reads `llm_agent_notify_enabled/events/min_seconds`;
`auto` skips a headless desktop or `CI`, and `desktop=False` (the web runner) builds Telegram only —
web runs never raise desktop pop-ups. The web runner closes its notifier after the notice so the
queued Telegram send drains before the worker exits. In-browser notifications are the SPA's own
opt-in preference (`webui/src/browserNotify.ts`, `Notification` API, fires once per live run that
finishes while the tab is hidden).

**Telegram file delivery** (`tools/telegram.py`, wired by `cli/run_agent.py::build_toolset`) —
`send_file_to_user(path, caption?)` is offered to the executor only when exec tools are on **and**
`llm_agent_telegram_bot_token` and a destination chat are set; it resolves `path` through the
executor's own sandbox (`RoutedSandbox`: workspace + `.task/`, or any host path in full mode),
refuses oversize files (48 MiB) and refuses beyond `llm_agent_telegram_max_sends` sends per run.
The caption rides in the same multipart `sendDocument` call, truncated to 1024 chars; uploads go to
the file chat (`telegram_chat_for`: `file_chat_id` falling back to `chat_id`). Refusals are plain
`ValueError`s — tool errors to the model, never raised past the loop. `build_agent` appends
`TELEGRAM_DELIVERY_INSTRUCTIONS` ("only when explicitly asked") exactly when the tool is offered;
sub-agents never get it (they build with `with_exec=False`).

**Tool loop contract** (`complete(..., tools=..., handlers=...)`, implemented in
`client/tool_loop.py`):
- `_validate_tools` runs first and raises `ValueError` for malformed schemas or declared tools without handlers.
- The assistant message is echoed verbatim (including `tool_calls`), then one `role="tool"` message per
  call with the matching `tool_call_id`.
- Bad JSON, unknown tool names and handler exceptions become tool error messages — they must **not** raise.
- `max_agent_loop` is the hard assistant-turn ceiling; it raises `LLMToolLoopError` with
  `stop_reason="max_agent_loop"` when the ceiling is reached without a final answer, unless a
  `final_turn` is configured, in which case one extra tools-free turn is sent first.
- `max_tool_calls_per_loop` caps the calls executed in one assistant turn and resets every turn;
  there is deliberately **no cap on the total for the run** (`max_agent_loop` bounds that).
  `max_consecutive_tool_errors`, `max_identical_tool_calls` and `max_seconds` are
  soft. They append a `[tool-loop guard]` user message and continue; blocked calls get tool error
  messages. The journal copy of a guard notice (and the forced final-turn prompt) carries
  `meta={"kind": "notice", …}` so the UI renders it as a centered warning card; the provider
  conversation keeps the plain role/content message (meta never enters the payload).
  `tool_calls_made` counts executed calls across the whole run.
- `max_identical_tool_calls` and `max_consecutive_tool_errors` are counted **per assistant turn** and
  restart on every turn, so the same call — or the same failure — in a later turn is a fresh
  decision. Only repeats or failures inside one turn trip them; the error counter also resets on any
  successful call.
- A context failure after a turn is re-raised as `LLMContextLengthError` carrying the loop's real
  `iterations`, `tool_calls_made`, `elapsed_ms` and `usage`, so an aborted run is reported honestly.
- `max_stagnant_rounds` hashes each round's tool calls + results; it warns on a repeated complete
  cycle and hard-stops with `stop_reason="stagnation"` if the cycle persists. The count is
  **successive per cycle period**: a round that does not repeat the cycle resets it, and the warning
  re-arms once the cycle breaks.
- **Loop accounting**: `LLMResult.elapsed_ms` is the whole call's wall clock (request for a single
  turn, every loop for a tool run) and `LLMResult.cumulative_usage` sums `prompt/completion/total`
  tokens across loops. `LLMToolLoopError` carries the same two values so an abort still reports them.
  `LoopProgress` also carries `messages` (the context message count) and `tool_calls_made`
  (cumulative for the loop). The web runner layer adds run-wide totals on top: `cumulative_usage` on
  a `loop` event is the run total across every phase and turn (`_combine_usage` freezes what came
  before when a fresh loop restarts at iteration 1), alongside `run_elapsed_ms`,
  `run_tool_calls_made` and `context_messages`; `run_finished` reports the total wall clock and the
  run-wide usage, and the same totals land in the run record's `fields` so a reload hydrates them.
- **Progress callback**: `on_loop` receives one `LoopProgress` per assistant turn (iteration, limit,
  per-loop and total elapsed, per-loop and cumulative usage, tool names, assistant text) and the
  `Compaction` that preceded it (pre-loop or mid-loop, else `None`), including
  the final turn and the turn that trips a guard. It is a client-side observer: it must never enter
  the litellm payload, and a raising observer is logged at `WARNING` and ignored.
- **Compaction observer**: `on_compaction_event(Compaction)` fires a `phase="start"` snapshot before
  the consolidation call and `phase="finish"` after the rebuild (with `elapsed_ms`, `after`,
  `messages_after`, `checkpoint`). A raising observer is logged at `WARNING` and ignored. It is wired
  wherever `ChatSession` is built — executor, planner, investigator, browser, command reviewer and
  task reviewer — and by both demo runners and the smoke agent, all through
  `cli/console.py::print_compaction_event`, so every compaction-capable entry point prints the start
  and finish while it runs.
- **Message callback**: `on_message(text, tool_names)` fires once per tool-calling turn, after the
  assistant message is appended and **before** any handler runs, with an empty text when the model
  said nothing (so a caller never reuses an older message). It exists because a command review or
  a user approval can take seconds; the console prints the narration from it, and `exec_command`
  attaches the same text to its request for the command reviewer and the approval prompt. It is policy like
  `on_loop` (never in the payload; a raising observer logs `WARNING` and is ignored), and the final
  answer is deliberately not reported through it.
- **Verdict stop and final turn**: `complete(validate_turn=..., final_turn=...)` adds two client-side
  stop conditions. `validate_turn` sees each assistant turn's text and, when true, ends the loop with
  that turn's result even if the model also requested tools (those calls are not executed). With a
  `final_turn`, an answer that does not validate is not terminal: the loop sends exactly one extra
  request with `tools`/`tool_choice` dropped, `final_turn.message` appended as a user turn when set,
  and `final_turn.payload` merged over it, then returns the answer it got; the same forced turn is
  sent when `max_agent_loop` is spent. `LLMToolLoopError` is raised only when no `final_turn` is
  configured or it was already used. Both hooks are policy like `on_loop`: they never enter the
  payload, and a raising validator is logged at `WARNING` and ignored.
- **Run control** (`control=`): polled at every assistant-turn boundary **and before each tool
  call in a turn**. A `stop` or `pause` decision records a `cancelled` tool result for the calls
  that did not run (the assistant message already lists them, so the transcript stays valid for a
  later resume) and raises `LLMToolLoopError` with `stop_reason` `cancelled`/`paused`; a `continue`
  with messages lands after the turn's tool results. `stop_control(is_cancelled)` is the
  side-effect-free control a sub-agent session gets.

**Planning phase** (`LLM_AGENT_PLAN_MODE`, implemented in `agents/planner.py`, dispatched by
`cli/run_agent.py` and `web/runner.py`) — `off | only | auto | existing` (the settings UI and the
mode chip offer only `off | only | auto`; `existing` stays env/CLI). **Resume** loads the task's plan
and reseeds the same state (ticks kept). With plan mode `only`/`auto` (or `--replan`) the same plan
file is revised in place: `_plan_phase` gets the existing plan as `base`, the prior conversation
digest (`planner.conversation_digest`, bounded by `llm_agent_plan_history_chars`, default 24000
chars) and the new goal — so everything discussed earlier shapes the revision; `only` stops after
planning and `auto` continues execution. With `off` the existing plan is reused. The goal is
optional on resume, and without one the executor gets `CONTINUE_PROMPT` while the plan addendum
stays authoritative. Every resumed
run's first turn is prefixed by a resume orientation (`_resume_intro`): it names the task, prints the
goal recorded in the manifest and how the previous run ended, warns
that the workspace may already contain work, tells the executor to check the plan/state,
`.task/evidence/`, working memory and the files before redoing anything, and appends a bounded,
explicitly **unverified** tail of the prior journals (`read_journal` + `_run_evidence`). A new boolean
`llm_agent_replan` (`--replan`) regenerates the plan instead: `_plan_phase` is called with the
existing plan as `base` (its text and progress frame `planner.replan_prompt`) and the same path as
`target`, so `update_plan` rewrites that plan in place and `capture_plan(stale_text=…)` refuses to
accept a file the planner did not rewrite; a failed replan falls back to the existing plan. `--replan`
is ignored on a fresh task and in review-only mode. Interactive planning
(`llm_agent_plan_interactive`, default `True`) asks up to `llm_agent_plan_max_questions` clarifying
questions after a draft or revision and replans once with the answers (`llm_agent_plan_answer_timeout`,
default 600 s, accepts the recommended options on timeout; 0 waits indefinitely): the CLI prompts on
stdin (non-TTY skips at INFO), and the
web runner asks through `web/plan_questions.py::PlanQuestioner` (`plan_questions` event with
`expires_at` +
`POST /api/runs/{worker}/plan-answers`), rendered as the `PlanQuestionsCard` in the chat (a live
countdown hides it when it expires, and the shell dismisses it optimistically as soon as the POST
succeeds — a late 404 means it was already resolved); the
questionnaire and the answers never enter the planner's transcript or executor payload. After the
final plan (including interactive refinement — never for the draft before the questions),
`_generate_plan_summary` makes a fresh, tool-less
call on `planner_settings` using `planner.summary_prompt(goal, plan, plan_path=…, revised=…,
history=…, previous_plan=…)`: the planner model receives the full plan, the user goal/request, the
capped prior conversation and — for a revision/update — the previous plan and a revision hint, and
returns a concise Markdown summary covering all steps, key decisions, constraints/limits and risks
without replicating the full plan (the important elements lead). The CLI prints it and journals a
`plan_summary` entry; the web runner emits the same `plan_summary` transcript entry
(`meta.kind="plan_summary"`). Planner journal entries carry `meta.attempt`
(`draft`/`revise`/`refine`, via `planner.tag_plan_entries(sink, attempt=…)`) and the mirrored final
answer carries `meta.final` (`_plan_phase`). The chat (`webui/src/components/MessageList.tsx`'s
`planMerge` + `PlanCard`) renders each run's planning outcome as **one merged plan card**: the
summary leads when it exists, the full plan sits collapsed inside a *full plan* disclosure, and
the live view never sees a draft plan or an un-summarized full plan because `Runner`'s
`_PlanDocumentHold` keeps the final plan entry back until both are ready;
earlier plan documents in the same run (drafts, chatter, legacy pre-marker entries) are hidden, so
a plan appears exactly once in the timeline; a `plan_summary` entry with no plan document keeps the
standalone planning-summary card as a fallback. The Plan drawer renders the plan document as
Markdown (`PlanPanel` → `Markdown`). The summary is on by default (`llm_agent_plan_summary`,
default `True`; set false to skip the extra planner call): `_record_plan_summary` (CLI) and
`Runner._emit_plan_summary` (web) return without a model call when it is off, and when it is on a
failed or empty model response logs at WARNING and is skipped, never failing the plan or run. The planner
is a plain `Agent` with
purpose-built instructions and a restricted toolset: `get_time`, `web_search`, `web_fetch`,
`browser_fetch`, `describe_image`, `update_plan`, plus `browser_explore` when the caller injects
it — `build_planner(delegation=…)` merges caller-built delegation tools (built by
`cli/run_agent.py::build_planner_session`, which also appends `BROWSER_DELEGATION_INSTRUCTIONS`)
and the allow-list policy still decides what survives, so an unset browser is reported unbuilt. The user message is
`planner_prompt(goal)`: a fixed preamble stating that the request is *input to plan*, so an
instruction inside it ("Produce these files", "Execute your solver") cannot read as an order to the
planner; the plan file name still slugs the raw goal, never the frame. It has **no** generic
`write_file`/`edit_file`: `update_plan` (`tools/files/plan.py`) takes no path — the target is bound by
the wiring — and only creates, replaces or appends that one file (`mode="replace"` creates it when
missing and replaces it whole; `mode="append"` adds a section), so a planner that decides to start
the work has nowhere to write it. It
writes the plan to `llm_agent_plan_dir`/`plan-YYYY-MM-DD-HHMM-<slug>.md` (or `llm_agent_plan_file`),
its transcript is **never** merged into the executor's, and its budgets
(`llm_agent_plan_max_loop`/`llm_agent_plan_max_calls`) are separate from the executor's and apply
per assistant turn (`max_calls` resets each turn). The executor
reads the plan file and reports progress in a sibling `plan-*.state.md`, seeded by the runner with one
`- [ ]` item per `## Steps` entry so the path and format are never left to the model to invent; a
re-seed keeps the ticks of steps still in the plan and keeps the original `Started:` stamp, so a
resumed run starts from the progress it actually made. It ticks items with
`tools/files/checklist.py::tick_checklist_item`, which addresses an item by position
so the model never has to compute line numbers and is bound to that state file (no `path` argument);
`checklist_status` lists every step with its index and tick state. Both files are write-protected:
`build_agent` wraps `write_file`/`edit_file` to refuse them. The executor addendum carries the current
`Progress: n/m done.` and next step and requires each step to be ticked in the turn it is finished,
explicitly forbidding a batch at the end. After a completed goal turn the runner sends one closing
reconciliation turn on the same session (`agents/planner.py::reconcile_prompt`): the model compares
the open steps with its own transcript and ticks what it actually finished in a single
`tick_checklist_item(indexes=[...])` call. It is skipped when the state is empty or already complete,
and a failed reconciliation is logged at `WARNING` and never fails the run. `checklist_status` reads
the state file (never the model's claims) for the `plan status: N/M steps ticked` line. A failed plan
phase logs at `WARNING`, keeps no plan file and lets the goal run anyway.

With `LLM_AGENT_TASK_REVIEWER_MODE` set to `review` or `fix`, that closing reconciliation is
replaced by a fresh, read-only **task reviewer** (`agents/task_reviewer.py`, run by
`cli/run_agent.py::_task_review`). It has its own model overrides (`llm_agent_task_reviewer_*`,
layered by `task_reviewer_settings()`) and a restricted toolset: `list_files`/`search_names`/
`search_content`/`read_file` over the shared workspace plus `.task/` storage, the bound
`tick_checklist_item`/`checklist_status` when a plan state has steps, and the read-only `investigate`
sub-agent. It is a **plain
agent**, not a verdict oracle: no `validate_turn`/`parse_*` and no `response_format`. It does install
a `final_turn` whose `message` tells it, when its turn budget is spent, to answer from what it has
already investigated; the loop then sends that one tools-withheld turn, so a long review still ends
with a prose assessment instead of `max_agent_loop`.
It reads the plan, the state file and a capped summary of the executor's transcript
(`_run_evidence`), treats the ticks as claims, verifies every step (ticked or unticked), and
untick unproven work (`tick_checklist_item(..., checked=false)`). The same prompt names the task's
evidence directory (`llm_agent_evidence_dir`, rendered `.task/evidence/` when task storage is
routed) so the reviewer lists it instead of guessing a path; `_task_review` prints one
`task review (label): N/M steps ticked, verifying` line before each pass and one
`task review (label) done: N/M steps ticked ({delta:+d}), status` line after. Its final answer is free
prose — printed by `_report`, and fed to the executor in `fix` mode. Completion is derived from the
state file after each pass (`checklist_status`), never parsed from the text. `review` audits once and
reports; an incomplete state is left as-is by design. `fix` feeds the reviewer's prose back to the
executor as a user turn on the same session (`feedback_prompt`, framed as audit input, not commands)
and re-verifies, up to `llm_agent_task_reviewer_max_rounds`. A non-completed review or aborted fix
turn falls back to the deterministic reconciliation turn, so a broken audit never loses ticks and
never fails the run. The reviewer session is wired with the same `on_loop`/`on_message` observers as
the executor, so `LLM_AGENT_VERBOSE_LOOP` shows its turns; it also journals its own assistant/tool
turns tagged `meta.scope="task_reviewer"` + `meta.label` (`_review_journal`, called by the CLI and
the web runner) so the chat streams the review like the executor and the planner, while its final
verdict is the `meta.kind="task_review"` block; `_run_evidence` and `planner.conversation_digest`
skip reviewer-scope entries so the reviewer never reads its own past turns as executor evidence.
`_task_review` also accepts a stop-only `control` (the web runner's `_stop_only`), passed to the
reviewer session and checked between fix rounds and before the fallback reconcile, so a stop ends
the review at the next assistant-turn boundary instead of after its whole budget.
`llm_agent_task_reviewer_max_tokens=0`
(default) sends no `max_tokens` at all. `off` (the default) is byte-for-byte the old behavior; the
reviewer runs after every completed goal turn (with a plan it verifies the checklist, including an
already-complete state). Without a plan (or with an empty state) the checklist tools are not
offered, the prompt is `goal_review_prompt` (verify against the task goal/evidence) and the review is
a single audit pass — there is no tick state to re-verify. `agents/task_reviewer.py::build_task_reviewer` accepts
`extra_toolsets` and gates them through `TASK_REVIEWER_POLICY`, so adding a capability (e.g. exec
later) is one policy name plus the caller-supplied toolset.

A **review-only run** (`llm_agent_task_review_only`, `--review-only`) skips the goal turn entirely: it
resumes the `--task-id` (or latest) task, loads its plan and state from disk when there is one, reads
the task's journals through `agents/journal.py::read_journal` (every run it spans, oldest first,
capped) for evidence, and runs the reviewer — without a plan it reviews against the manifest goal.
`review` mode
is a single audit pass with no executor session; `fix` mode builds an executor session (without the
goal turn) and feeds the reviewer's findings back, re-verifying as usual. Its exit code follows the
review turn rather than the task's completeness. Passing `--review-only` forces
`resolve_task(resume=True)`, so a typo can never create an empty task.

**Context handling** — `client/context.py` owns estimation (chars/4), the `Composition` breakdown,
`PromptUsage`, `cap_tool_result`, `elide_old_tool_results` and `compact_history`; it never imports
litellm and never raises from estimation. `LLMClient._invoke` logs one `context …` line (INFO at
≥50% of the budget or ≥20% growth, DEBUG otherwise) and raises `LLMContextLengthError` before
sending when the estimate exceeds `llm_context_tokens` minus the reserve (the reserve is clamped to
half the window). Only
transient provider errors are retried; context, bad-request and auth errors fail on the first
attempt. Tool results are capped at insertion (`llm_tool_result_max_chars`); below
`llm_context_elide_ratio` of the budget the context is append-only, and under pressure old results
are elided while at least `llm_tool_result_keep_last` recent ones are kept and older ones fit
`llm_tool_result_keep_bytes` (`0` disables elision). An identical read-only call is answered from the
earlier result unless that result was elided or a mutating tool ran since. At
`llm_context_compact_ratio` the conversation is consolidated into a checkpoint (progress, findings,
decisions, open questions, next actions) that is persisted through `on_compaction` **before** the
context is rebuilt to system + first user + a notice + the last `llm_context_keep_last` turns; the
tail may start at a `user` or `assistant` message but never a `tool` message, so a single goal
turn with many tool groups can compact without orphaning a tool result; the
checkpoint is free text and falls back to the prose summary, capped at
`llm_context_summary_max_words`. `Agent.context_notes` carries the plan/state/evidence paths
into that notice and, like `on_loop`, never enters the provider payload. Compaction that would not
shrink the estimate is skipped. `LLMResult.compactions` / `RunResult.compactions` report the count.

**Measured prompt size** — the elision and compaction decisions use the provider's own count, not
the chars/4 guess: `usage.prompt_tokens` describes the request that just finished, so the tool loop
keeps a `PromptUsage` anchor on the conversation it is growing and adds the estimate of only the
messages appended since (`real + ~delta`). That is why a compaction fires at the configured
percentage of a real 140k-token JSON transcript that the estimator placed at 63k. The anchor is
invalidated whenever the prefix it counted is rewritten (compaction, elision) and falls back to the
plain estimate when there is no count, when `prompt_tokens` is missing or non-positive, or when the
list is shorter than the anchor. The preflight does **not** use it — `hard_limit_exceeded` stays on
the conservative estimate as a safety rail. Display follows the same rule: `Composition.format`
prints `prompt=<n>` when the count is real and `prompt~<n>` when it is an estimate, the INFO gate
uses the real number, and
`context compaction triggered prompt=<n> source=provider|estimate estimated~<n>`
records why a compaction ran and how far the guess was off, and the `context compacted` line carries
`elapsed_ms=`. Because `LOG_LEVEL` may hide INFO, the event also rides `on_compaction_event`:
`cli/run_agent.py::_print_compaction_event` prints `context compaction started: prompt <n> tokens
(source=…, limit=…, ratio=…, messages=…)` before the consolidation call and `context compacted in
<duration> <before> → ~<after> tokens (…)` after it, so a multi-minute prefill is visible while it
runs; the finished snapshot still rides `LoopProgress.compaction`. The consolidation runs on a
dedicated client built from `compaction_settings(settings)` (`llm_context_summary_*` model, api_base,
api_key, context_tokens and thinking), so it can use a cheaper endpoint while blank values fall back
to the base configuration.

**Task identity** (`agents/tasks.py`) — the workspace belongs to the user and is shared by every run
(`LLM_AGENT_WORKSPACE`, default `.agent-dir/shared-workspace`); each run resolves to
`LLM_AGENT_DIR/tasks/<task-id>/`, split into a `storage/` (the `.task/` root: `plans/` and
`evidence/`, reachable only through the router) and a `runtime/` (journal, memory records,
checkpoints) that file tools cannot reach. `task-id` is `<YYYY-MM-DD-HHMMSS>-<slug>`; a run starts a
new task unless `--resume` is passed, `--task-id` selects one task and implies resume (`--resume`
alone takes the latest), and `--workspace <path>` (or an absolute `LLM_AGENT_WORKSPACE`) points the
shared
workspace elsewhere. `bind_workspace` returns a settings copy with `llm_agent_dir` pointed at the
shared workspace; task storage is reached via the router, not the binding. `RunCheckpoint.save`
snapshots `session.totals` (the conversation's accumulated iterations, tool calls and usage), so a
completed run's checkpoint — and `GET /api/tasks/{id}/context` — reports real numbers; a cold resume
seeds those totals back into the session.

**Task manifest and run records** — `runtime/task.json` (`agents/tasks.py::TaskManifest`) is the
machine-readable identity: `task_id`, `slug`, `created_at`, the verbatim `goal` and `goal_source`,
`workspace`, the bound `plan_file`/`plan_state`, `latest_run` and a `schema_version`. The goal is
immutable: a resumed run with no goal keeps it, and a different goal is appended to
`goal_amendments`; a directory that predates the manifest is backfilled once (`backfilled=true`) from
the id it encodes. `resolve_task` writes it before the planner runs, so a failed plan phase still
leaves identity behind; `bind_plan_to_manifest` records the plan after planning. `_latest_task_id`
orders by manifest `updated_at` (directory-name fallback), so `--resume` continues the task worked on
most recently, not the one created last; a same-second collision gets a `-2` suffix.
`runtime/runs/<run_id>.json` is one record per CLI invocation: `core/run_log.py::start_record`
writes `running` before the first turn, and `finish_record` replaces it with the overall `status`,
`phases`, plan paths and elapsed time. `start_run`/`finish_run` share the active record's `run_id`,
so every plan/goal/reconcile banner in one process carries the same id and appends a phase. A
record left `running` is reported as `aborted` on read. Both writes are atomic and never fail the
run. A web run also stores its run-wide `usage`, `iterations` and `tool_calls_made` in the record's
`fields`, so `GET /api/tasks/{id}/status` hydrates the same numbers the live run showed (the record
wins over the checkpoint), and `GET /api/tasks` tags each row with the live worker's
`status`/`activity` (phase label) from the in-memory `_RunRecord`.

**Web stop semantics** — a run shares one `core/cancel.py::CancelScope`: `Runner.stop()` cancels it
(an idempotent flag plus the kill callbacks registered by running work), wakes a paused run and
cancels pending cards; `WebApprover.cancel_all` and `PlanQuestioner.cancel_all` set a permanent
cancelled flag, so a stop that lands before `ask` registers never opens a card. The scope reaches
every layer of the run: the tool loop polls the control at each assistant-turn boundary **and before
each tool call in a turn** (skipped calls get a `cancelled` tool result so the transcript stays
valid for a resume); sub-agent sessions (`investigate`, `browser_explore`, `computer_use`,
`save_skill`, the command reviewer) get `stop_control(scope)` and end at their next boundary;
`run_command` registers its process tree (a stop kills it and reports `status="cancelled"`),
`JobRegistry` registers each background job, and `McpClient` registers the server it spawned
(`browser_explore`/`computer_use` pass the scope through), so a stop kills work that is blocked
rather than polling. `_stop_only` is the scope's side-effect-free control for the planner and task
reviewer, and `_interactive_refine` re-checks the scope after generating questions and after `ask`
returns (including timeout answers). The app's upper bound is one `STOP_GRACE_SECONDS` (10 s): the
stop command already cancels the scope in the worker; on SIGTERM (a Job Object terminate on
Windows, which kills the worker's whole tree at once) the worker cancels it again and
exits (a worker killed outright emits no `run_finished`, and the SPA settles on SSE close by
re-reading `/api/tasks/{id}/status` instead of staying in "Stopping…"). A stop is task-scoped:
`POST /api/runs/{id}/stop` also sends `stop` to sibling live workers of the same task and runs
`JobRegistry.cleanup_stale()` over the task runtime, which kills background jobs an earlier run
left behind on POSIX (the recorded command must still match `/proc/<pid>/cmdline`, with NULs read as
spaces because `bash -c` may exec the last simple command in place; on Windows a job's tree dies
with the process that owned it, so only the records are removed). The CLI shares the model:
`_run_goal`/`_review_only` own a `CancelScope`, wire it through `build_session`/`build_toolset`
(`cancel=…`) and `stop_control(...)`, and `_interrupt_as_stop` routes the first Ctrl+C to
`scope.cancel()` while a second re-raises `KeyboardInterrupt`.

**Late injections** — a direction queued through the run control lands at the next assistant-turn
boundary (attachments are bound there too). A queued entry is a string or a `TurnMessage`
(`client/tool_loop.py`: `text` plus optional journal-only `meta`, e.g. the attachment display
meta); the loop appends the plain role/content message and mirrors `meta` into the journal
exactly like the guard notices — it never enters the provider payload. When an answer with no
tool calls arrives while a
message is still queued, the tool loop polls the control once more: with turn budget left it
appends the superseded answer plus the queued user turn(s), keeps looping (so the follow-up answer
is the run's final answer), and the superseded answer stays in the journal and context. At the
turn ceiling or on a forced final turn the late message stays queued, as before.

**Task working notes, global memory, evidence and journal** — `web_fetch` persists its full
payload to `tasks/<id>/storage/<evidence_dir>` (readable as `.task/evidence/`) and returns
`{evidence_id, preview, chars, truncated}`; the sink is bound in `cli/run_agent.py` and never enters
the tool schema. `MemoryStore` (`agents/memory.py`) is append-only (`records.jsonl`) and is exposed
to the model as the `task_working_notes` tool (`tools/memory.py`, `record`/`supersede`/`read`);
`supersede` appends a pointer, never overwrites. An overlong record is **truncated** to
`MAX_CONTENT_CHARS` (head + ` … ` + tail) with a `WARNING`, never rejected; a `TODO` records the
better options (split records, persist the full text to evidence and keep a pointer,
per-kind/per-setting limits). `MemoryStore` and `Journal` live under the task `runtime/`,
outside the shared workspace and the router's reach.

**Global memory** (`agents/global_memory.py`, `tools/global_memory.py`) — a durable, shared,
cross-run store in one local ChromaDB collection under `llm_agent_dir/<llm_agent_global_memory_dir>`.
The model sees two tools: `global_memory_remember` (`save` / `update` / `forget`) and
`global_memory_recall` (semantic top-k query, bounded by `llm_agent_global_memory_recall_k` and
`llm_agent_global_memory_recall_max_chars`). Content is capped at
`llm_agent_global_memory_content_max_chars`; a `save` whose nearest match exceeds
`llm_agent_global_memory_dedupe_threshold` updates that record instead of adding a duplicate.
Embeddings come from Chroma's embedding functions selected by
`llm_agent_global_memory_embedding_function`: `local` (default) runs the bundled all-MiniLM-L6-v2
ONNX model on CPU with no API call (first use downloads the model once); `openai`/`ollama`/
`huggingface` use the configured endpoint and `llm_agent_global_memory_embedding_model`. Access:
the executor gets read and write; the planner and task reviewer get read-only `global_memory_recall`
(never `global_memory_remember`); sub-agents get neither. The executor is instructed to save only
durable, cross-run knowledge (stable profile/preferences/environment facts and reusable lessons;
user corrections and the rule not to repeat the mistake; unwritten project/environment conventions;
one-line dated records of completed work; and anything the user explicitly asks to remember),
without asking, and to keep the two memories distinct (`task_working_notes` is this task's
scratchpad); in-flight task progress, current projects and other mutable state stay in the
workspace, which is the source of truth. At executor session build, `build_agent` recalls records for the run's goal
(`tools/global_memory.py::memory_query`: the goal capped at `MEMORY_QUERY_MAX_CHARS`, or
`MEMORY_FALLBACK_QUERY` when there is no goal) through `_memory_context` when
`llm_agent_global_memory_auto_recall` is on and `global_memory_recall` survives tool policy;
`format_memory_context` renders an unverified-notes block that rides `extra_instructions` (system
message, before the plan addendum), so the web transcript stays clean, compaction keeps it and cold
resume refreshes it. A recall failure logs `WARNING` and leaves the run without recalled notes;
the planner, task reviewer and sub-agents never auto-recall. A build failure logs `WARNING` and leaves the run without global memory. The loop mirrors every message it
appends to `Journal` (`agents/journal.py`), wired as an observer like `on_loop`; the file opens with
a `run_start` marker (run id, task id) and closes with a `run_end` marker (status), so a task that
spans several runs stays auditable. `read_journal` filters those markers out of the message list,
and `journal_runs` reads them as per-run metadata. `investigate` runs a
fresh read-only `ChatSession` with the subagent budgets (per assistant turn) and no `investigate`
tool (recursion guard); its findings are persisted by the handler, and a sub-agent that stops early
returns `stop_reason`/`truncated` so the parent is not fooled by an empty answer. Evidence ids are
exact `.task/evidence/` filenames; the instructions tell the model to list that directory rather
than guess. `cli/eval_agent.py` is a manual harness, not a unit test.

**Metrics** — `prefill_tokens_per_second` / `decode_tokens_per_second` come from llama.cpp's
`timings` block (`response.model_extra["timings"]`). `thinking_tokens` prefers
`usage.completion_tokens_details.reasoning_tokens`; otherwise it is estimated via
`litellm.utils.token_counter` and `thinking_tokens_estimated` is set. Estimation failures must return
`None`, never raise. `RunResult.elapsed_ms` / `.usage` expose the same numbers up at the session
layer, and the CLI prints them in its end-of-run line **and** in the log footer at `INFO`.

## Testing conventions

- Framework: stdlib `unittest`. Do not introduce pytest.
- Patch the module-level symbol, which is what `_completion()` resolves at call time:
  `mock.patch.object(llm_client_module, "completion", return_value=...)`.
- Build fake responses with the local `_Response` / `_Message` / `_ToolCall` / `_StreamChunk` helpers;
  provider extras go in `model_extra`.
- Isolate config from the developer's machine, through the shared fast helper
  (`tests/support.py::settings`, same validation as `Settings(...)` but without rebuilding
  pydantic-settings' CLI parser on every call — ~9 ms instead of ~30 ms):

  ```python
  with mock.patch.dict(os.environ, {}, clear=True):
      settings = support.settings(**values)
  ```

  `support.settings()` passes `_cli_parse_args=[]` so `Settings` never consumes unittest's argv;
  clearing the environment is required because VS Code's Python extension exports `.env` into
  terminals. Use `Settings(_cli_parse_args=argv, ...)` directly only where a test exercises CLI
  parsing; `tests/test_config.py` keeps the plain `Settings(...)` path.
- **No real integration calls in unit tests.** No network, no model, no desktop notification, no
  real `web.worker` spawn (the worker command surface is driven in-process through
  `web.worker.main()`); subprocess tests run only trivial portable commands — `sys.executable -c`
  through `tests/support.py::python_command` / `python_script_command` (valid in both bash and
  PowerShell), `exit`, `sleep` — and keep real-time waits ≤ 0.2 s where they can. Tests that mock
  `Popen` on Windows call `support.fake_job_objects(self)` first; skip only for a demonstrated missing
  capability (`support.make_symlink` skips without symlink privilege; POSIX-only seams use
  `skipIf(support.IS_WINDOWS)` with a Windows twin), never a whole process, shell or MCP suite.
  Failure paths set `num_retries: 0` in the settings
  helper (a default of 2 costs 3 s of real retry backoff per failing call).
- Patch the module-level `_WINDOWS` constants (`prompt`, `router`, `shell`, `logging_setup`, `stdio`,
  `fsutil`, `processes.IS_WINDOWS`) to exercise the other platform's branch; never patch `os.name`
  (it breaks `pathlib` on the host). Chroma-backed tests use `support.temp_dir()` (cleanup tolerates
  the handles Windows keeps open).
- Fakes of `AgentWorker` must honour `poll(timeout)` — sleep/block when idle like the real worker —
  and their test must end `alive` on cleanup; an instantly-returning `poll()` spins the server's
  pump thread at 100 % CPU for the rest of the process.
- Tests are process-independent (own `tempfile` dirs, no order coupling) so
  `scripts/run_tests.py` can run modules in parallel batches; `make test` uses it, `make
  test-serial` is the plain `unittest discover` run.
- Tests must be deterministic: no sleeps, no network, no ordering dependencies.
- Image tests generate fixtures with Pillow under `tempfile` and patch `client.images.urlopen` for
  downloads; never fetch a real URL.
- File-tool tests use `tempfile.TemporaryDirectory`; never read or write the repository's
  `.agent-dir/`.
- Any behavior change needs a test; any guard or error path needs a failure-case test.

## Known pitfalls

- Windows: `.venv\Scripts\python.exe` is invoked directly (no activation); PowerShell 5.1 has no `&&`
  (the tool description says which shell is in use); `Path.is_symlink()` misses junctions (use
  `tools/files/paths.py::is_link`); `write_text` turns `\n` into `\r\n` (use bytes for exact content);
  `os.replace` onto an open file raises `PermissionError` (use `fsutil.replace`); `os.name` is
  `nt`, `os.killpg`/`getpgid`/`SIGKILL` do not exist; npm's lockfile must list every platform's
  optional binaries (`npm install`, not `npm ci`, regenerates it).
- `MODEL_NAME` needs a provider prefix (`openai/gemma4-e4b`); otherwise litellm raises
  `BadRequestError: LLM Provider NOT provided`.
- `tenacity` is required whenever `NUM_RETRIES > 0` — litellm's `completion_with_retries()` imports it
  lazily and litellm no longer declares it. Its wrapper exception can mask the real provider error.
- `.env` is resolved relative to the process CWD, not the module. A different working directory means
  no config file. `LLM_AGENT_DIR` follows the same rule.
- `MAX_TOOL_ITERATIONS` was renamed to `MAX_AGENT_LOOP`; update existing `.env` files. The old name
  is not a Settings field.
- `manual`/`review` exec approval needs a TTY (`sys.stdin.isatty()`); VS Code tasks, CI and piped
  runs reject with `approval_unavailable` by design. Use `permissive` or `dangerous` for unattended
  runs: `permissive` runs the command instead and logs the decision at WARNING.
- `exec_command` runs with the host user's permissions; confining `cwd` to the workspace is not a
  sandbox. Treat the command reviewer as advisory and biased to MEDIUM when effects are unclear, even
  with the referenced script in front of it.
- `LLMClient.complete()` accepts `system=` only with a string prompt; with a message list, prepend a
  `{"role": "system", "content": ...}` message instead, or it raises before the request is sent.
- `cli_parse_args=True` uses a strict parser: any unknown CLI flag terminates the process.
- File tools reject absolute paths, `..`, and symlinks that resolve outside the selected root
  (shared workspace or `.task/` storage); they also refuse to delete/move either root, and
  `move_path` refuses to cross the shared-workspace / `.task` boundary. Use `os.rename` rather than
  `shutil.move` for sandboxed moves.
- `edit_file` takes `old_string`/`new_string` (no line numbers): matching is exact apart from
  CRLF/LF normalization, and `old_string` must be unique unless `replace_all=true`. It stays under
  the 1 MiB write cap and never creates a missing file.
- `stream()` returns a generator; no request is made until it is iterated.
- llama.cpp returns exact reasoning tokens only when streaming with `stream_options={"include_usage": True}`.
- Pylance synthesizes `Settings.__init__` from the fields, so optional-looking env values still need a
  field default to avoid `reportCallIssue`.
- Pillow is pinned to 12.x because 13 requires Python 3.11; this venv is 3.10.
- `LLM_AGENT_MEMORY_DIR` was renamed to `LLM_AGENT_TASK_MEMORY_DIR`; an old key in a `.env` is
  rejected by `Settings`. The global memory lives under `LLM_AGENT_GLOBAL_MEMORY_DIR` (default
  `global-memory`) beside `tasks/` in `LLM_AGENT_DIR`.
- `chromadb` (pinned `~=1.5.9`) runs as an embedded `PersistentClient` with telemetry off. The
  default `local` embedding function downloads all-MiniLM-L6-v2 on first use; unit tests inject a
  fake embedding function so they stay offline and deterministic.
- A CDN returning 403 for image downloads usually blocks the User-Agent: set `IMAGE_USER_AGENT`.
- A test fake for `AgentWorker` must honour `poll(timeout)` (block/back off when idle) and its
  test must let `alive` go false on cleanup. The server's `_RunRecord` pump thread polls in a
  loop; an instantly-returning `poll()` left behind by an "alive" fake pegs a core per run, and
  the stack of leaked pumps slowed the whole unit suite ~7×. `web/app.py::_pump_loop` also
  sleeps 50 ms after a fast empty poll as a backstop.
- `BROWSER_MCP_COMMAND` defaults to a real `npx` spawn, so `build_agent` starts the MCP server at
  process startup; unit tests pass `browser_mcp_command=""` (the shared `_settings()` helper does).
  A missing `npx` logs one WARNING and leaves `browser_explore` out instead of failing the run.
- `browser_explore` needs Node.js 20+, `npx` and the browser the MCP server bundles (`npx
  @playwright/mcp@0.0.86 install-browser chrome-for-testing`; the repo's `npx playwright install
  chromium` installs an older revision and the server still fails). `--browser chromium` is
  required because `@playwright/mcp` defaults to the system Chrome channel.
- A tool's name lives only in its schema. Export each tool as a `ToolSpec` inside a `ToolSet`; never
  re-list names as a filter. A policy name that does not exist shows up as `unbuilt=` in the resolve
  line, and the planner/sub-agent snapshot tests fail when a declared name drifts from the schema.
- The planner's only write is `update_plan`, which cannot leave the plan file; `write_file` is
  deliberately absent from `PLANNER_TOOL_NAMES`, so "the planner started the work" is a policy bug,
  not something to guard against at runtime.
- `--llm-agent-tool-only` intersects the agent's own allow-list, so it can never grant a tool the
  agent was not allowed; `--llm-agent-tool-deny` wins over both. Denying every tool leaves a plain
  chat agent, not a broken one.
- `LLM_AGENT_TOOL_DISABLED` is the all-runs switch, `LLM_AGENT_TOOL_DENY` the per-run one; both
  subtract and disabled wins. A disabled/denied tool's prompt text is dropped automatically because
  `Agent` appends a `tool_fragments` entry only when its tool is in the resolved set — never
  append tool text to a static instruction string, or the prompt will outlive the disabled tool.
- Resume never creates a second plan: `--resume`/`--task-id` reuse the existing plan and reseed the
  same state (ticks kept), and `--replan` rewrites that same plan file from the existing base. On
  resume without a goal, `CONTINUE_PROMPT` is the first user turn, prefixed with the resume
  orientation (task id, check-first instructions, unverified prior-transcript tail). `read_journal`
  aggregates every `journal-*.jsonl` in a task, so a resumed run and a review-only audit see all
  runs, not just the last.
- `LOG_PAYLOADS` truncates `data:` image URLs; never log a raw base64 payload.
- The context estimate is chars/4 and deliberately under-counts code and JSON. It is the *preflight*
  rail, not the compaction trigger: the trigger uses the provider's `usage.prompt_tokens` anchored to
  the conversation (`PromptUsage`), so a code-heavy transcript compacts at the real percentage. The
  preflight/provider-error path still compacts once and retries a single time when even that was too
  optimistic.
- `LOG_LEVEL` defaults to `INFO`; only the CLI entry points call the shared `configure_logging`,
  so importing the library does not change the host application's logging. Default file output is
  `logs/agent-<date>.log`; `logs/` and `*.log` are gitignored. A pre-rename `agent.log` at the repo
  root is stale and can be deleted.
- `RotatingFileHandler` renames the active file to `<name>.1`, `.2`, … — the dated name only changes
  at the next process start on a new day, so a process running past midnight keeps its day file.
- Never log the same line twice: the run banners and the console report carry the same numbers, and
  the file handler already mirrors the console. Never `print()` a message that is also logged — the
  console handler already shows the record, so the pair reads as two unrelated warnings. Choose one
  channel per message: log diagnostics and lifecycle events, print the CLI's own report lines.
- litellm logs through the `LiteLLM` logger; `configure_logging` silences it below `DEBUG` to avoid
  duplicate INFO lines, so provider internals are only visible with `LOG_LEVEL=DEBUG`.

## Definition of done

- [ ] Behavior implemented with the smallest coherent diff and no unrelated edits.
- [ ] New/changed behavior covered by tests; existing tests still pass (`Ran N tests … OK`).
- [ ] `get_errors` clean on every touched Python file.
- [ ] `requirements.txt` updated and pinned if a dependency was added.
- [ ] `.env.example` and `README.md` updated when configuration or usage changed.
- [ ] No secrets, debug prints, TODO stubs, or unused imports left behind.
- [ ] Report includes real command output, not claims.

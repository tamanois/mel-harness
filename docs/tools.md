# Tools and capabilities

Back to the [README](../README.md).

Extra capabilities wired into the agent beyond the core file and web tools: durable memory,
reusable skills, scheduled jobs, browser automation and desktop control. The file sandbox and tool
policy are covered in [`AGENTS.md`](../AGENTS.md).

## Scheduled jobs

A scheduled job is a **self-contained prompt** (`goal`) that fires on a 5-field cron schedule or
once at an ISO timestamp. Jobs are not tasks: each run is an isolated, ephemeral agent turn with
no task manifest, journal, checkpoint, planner or reviewer, and nothing about it appears in the
chat or the task list. Each run is stored under `LLM_AGENT_DIR/jobs/<job_id>/`:

- `job.json` — the config (`name`, `goal`, `schedule`, options, limits) and runtime pointers
  (`next_run_at`, `last_run_id`, `runs_count`).
- `runs/<run_id>.json` — the **result** (`result.text`) plus the **execution report** (model-written
  summary, elapsed time, iterations, tool calls, tools used, token usage, model, error).
- `runs/<run_id>.log` — the formatted execution log.

Jobs run in the shared `LLM_AGENT_WORKSPACE`; their `.task/` storage is the job's own `storage/`
directory (evidence etc.). The Jobs page (`#/jobs`) and the REST API (`/api/jobs…`) list jobs, edit
their config, run them now, stop a live run, and show execution history with each run's result,
report and log.

**`schedule_job` tool** (executor only, `LLM_AGENT_SCHEDULE_ENABLED=true`): actions `create`,
`list`, `update`, `pause`, `resume`, `cancel`. `create` takes `name`, `goal` and either `cron`
(+ optional `timezone`) or a one-shot `run_at`, plus optional `expires_at`, `max_runs` and
`notify`. Guardrails: the created job is marked `source: "agent"` with the creating task/run as
its origin; it is deduped against an identical active job; intervals below
`LLM_AGENT_SCHEDULE_MIN_INTERVAL_MINUTES` (default 15) are refused; at most
`LLM_AGENT_SCHEDULE_MAX_JOBS` (default 50) active agent-created jobs may exist; agent-created jobs
expire after 90 days unless `expires_at`/`max_runs` says otherwise. The agent cannot widen
autonomy: it never sets `dangerous`, and a run created with exec `disabled` produces a job with
exec `disabled`. Job runs themselves cannot create or change jobs. The tool tells the model in an
`exec_mode_note` which unattended exec policy applies, and the prompt fragment requires it to
tell the user the job is unattended.

**Job capabilities** — a job run gets the shared workspace, global memory and the read-only
`skills` library (both durable stores live under `LLM_AGENT_DIR`, not the workspace), but **not**
`save_skill` by default: jobs run unattended and would change the shared skills library without
review. Set the advanced `LLM_AGENT_JOB_SKILL_CREATION=true` (Settings → Jobs, default `false`)
to let job runs author skills; `LLM_AGENT_SKILL_CREATION=off` still overrides it.

**Unattended exec mode** — jobs default to `llm_agent_exec_mode=job`: the command reviewer
auto-approves SAFE and MEDIUM commands and rejects RISKY ones (and a failed reviewer or an
unclassified command) without ever asking. `disabled` (no shell) and `dangerous` are the other
modes a job may use; `manual`, `review` and `permissive` are rejected for jobs. See
[docs/configuration.md](configuration.md).

**Scheduling and retention** — the web server starts the scheduler tick loop
(`WEB_JOBS_ENABLED`, `WEB_JOBS_TICK_SECONDS`, `WEB_JOBS_MAX_CONCURRENT`) when it listens. Each job
has `overlap` (`skip` default / `queue` / `allow`) for a still-running previous run, `catch_up`
(`skip` default / `once`) for slots missed while the server was down, `notify`, and two retention
criteria: keep the last `retention_runs` runs (default `WEB_JOBS_DEFAULT_RETENTION_RUNS=20`) and
drop runs older than `retention_days` (default `WEB_JOBS_DEFAULT_RETENTION_DAYS=30`, `0` disables
age); the newest run and any running run are always kept. A one-shot job completes after firing
and stays on the page; editing its `run_at` to the future re-arms it.

## Background jobs

`job` runs a long-running or server-like command in the background: `start` launches it (returns a
`job_id`), `read` waits for output, `stop` kills it and `list` reports the jobs this task knows
about. A job is run-scoped by default — the run end, a stale sweep and a run stop kill it. Start a
server the user must reach with `persist=true`: it carries a `keep` marker in
`runtime/jobs/<job_id>/`, is skipped by the run-end kill-all, the stale sweep and a run stop, and
keeps running until an explicit `stop` (which always kills, also from a later run, after verifying
the recorded pid against the recorded command) or deletion of the task (which kills every job it
recorded).

## Shell commands and task storage

`exec_command` and `job` start in the shared workspace with two environment variables:
`LLM_AGENT_WORKSPACE` (workspace root) and `LLM_AGENT_TASK_STORAGE` (this task's real `.task/`
storage root; a job uses its own storage directory). `.task/...` paths are the file-tool alias:
file tools, `describe_image` and `send_file_to_user` accept them, and the exec `cwd` accepts
`.task/...` plus absolute paths inside the task storage root in both access modes (full mode also
accepts any existing absolute `cwd`). Inside the command itself use `$LLM_AGENT_TASK_STORAGE/...` —
a `.task/...` token is not a shell directory. Evidence results, browser/computer captures and
attachment notes name both forms, and limited-mode file tools also accept absolute paths inside
the task storage root.

## Global memory

The executor keeps a durable, cross-run memory in a local ChromaDB collection
(`LLM_AGENT_DIR/global-memory`). `global_memory_remember` saves, updates or forgets durable facts
(user preferences, environment facts, reusable lessons), and `global_memory_recall` returns only
records semantically relevant to a query. This is separate from `task_working_notes`, which is
scoped to the current task. The planner and task reviewer may recall; only the executor may write.

Relevant records are recalled automatically at the start of each executor run and appended to its
instructions as an unverified-notes block (bounded by the recall K and character cap);
`LLM_AGENT_GLOBAL_MEMORY_AUTO_RECALL=false` turns that off and leaves only the tool. The executor
is told to save durable knowledge without asking — stable user/environment facts, user corrections
(a rule not to repeat a mistake), discovered project conventions, one-line dated records of
completed work, and anything you explicitly ask it to remember — while keeping in-flight project
state out of the store.

Embeddings default to `local` (`LLM_AGENT_GLOBAL_MEMORY_EMBEDDING_FUNCTION=local`): Chroma's
bundled all-MiniLM-L6-v2 ONNX model on CPU, with no API call — the first use downloads the model
once. Set `openai`, `ollama` or `huggingface` (plus `LLM_AGENT_GLOBAL_MEMORY_EMBEDDING_MODEL`) for
another embedding function. Tune retrieval and storage with `LLM_AGENT_GLOBAL_MEMORY_RECALL_K`,
`LLM_AGENT_GLOBAL_MEMORY_RECALL_MAX_CHARS`, `LLM_AGENT_GLOBAL_MEMORY_CONTENT_MAX_CHARS` and
`LLM_AGENT_GLOBAL_MEMORY_DEDUPE_THRESHOLD`.

Browse and edit the store with `scripts/memory_cli.py`:

```bash
.venv/bin/python scripts/memory_cli.py list [--kind KIND] [--limit N] [--json]
.venv/bin/python scripts/memory_cli.py get <id> [--json]
.venv/bin/python scripts/memory_cli.py recall "user preferences" [--k N]
.venv/bin/python scripts/memory_cli.py add "fact to remember" --kind note
.venv/bin/python scripts/memory_cli.py update <id> "corrected fact" [--kind KIND]
.venv/bin/python scripts/memory_cli.py delete <id>
```

It reads the same `.env` / environment settings (`LLM_AGENT_DIR`, embedding settings), so set
`LLM_AGENT_DIR` to inspect another store. `add` and `update` accept `-` to read content from stdin.

## Skills

Skills are reusable procedures: self-contained folders under `LLM_AGENT_DIR/skills/`
(`LLM_AGENT_SKILLS_DIR`), each holding a `SKILL.md` with `name:`/`description:` frontmatter and
optional `scripts/` and `references/`. Hand-written folders are picked up automatically; the
library is on by default (`LLM_AGENT_SKILLS=true`). The embedding index lives beside it at
`LLM_AGENT_DIR/skills-index/`, and a legacy in-root `.index/` is migrated out on first open.

- `skills(list|search|read)` — read-only, for the executor, planner and task reviewer. Search is a
  hybrid text + embedding query; read returns a bounded window of one file. Every entry carries
  `skill_dir`, which the executor substitutes for `<skill_dir>` in `SKILL.md` commands.
- `save_skill` — executor-only delegation to a skill-author sub-agent that writes
  `<name>/SKILL.md` (no `skills/` wrapper, no dot-dirs), bundles scripts and **tests them**
  (`exec_command` inherits `LLM_AGENT_EXEC_MODE` and stays inside the skills directory). It then
  verifies the library and returns `summary`, `changes`, `feedback`, and a `hint` when nothing
  changed or the layout is wrong. Use it only for procedures likely to recur.

`LLM_AGENT_SKILL_CREATION=off` drops `save_skill`. Tune recall and dedupe with
`LLM_AGENT_SKILL_RECALL_K`, `LLM_AGENT_SKILL_RECALL_MAX_CHARS` and
`LLM_AGENT_SKILL_DEDUPE_THRESHOLD`; the author budget is `LLM_AGENT_SKILL_AUTHOR_MAX_LOOP` (30).

## Browser tools

Two paths, for different jobs.

**`browser_fetch`** fetches one page with Python Playwright when plain `web_fetch` is blocked. The
package is in `requirements.txt`; the browser binary is not:

```bash
.venv/bin/python -m playwright install chromium
```

**`browser_explore`** drives the `@playwright/mcp` server and is on by default. It needs Node 20+,
`npx` and its own Chromium:

```bash
npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

The default command is `npx --yes @playwright/mcp@0.0.86 --browser chromium`. Override
`BROWSER_MCP_COMMAND` to pin another server, or set it empty to drop the tool. The `--browser
chromium` flag is required: the server otherwise uses the system Chrome channel. A missing `npx`
logs one warning and omits the tool instead of failing the run.

The executor sees one `browser_explore(objective, url, context)` tool. The MCP tools and screenshot
review stay in a sub-agent, so their output never enters the executor's context. With
`LLM_AGENT_BROWSER_AUTO_DESCRIBE=true` (the default), a screenshot and its description come back
from one call: the sub-agent passes a `purpose` and the vision model does the rest.

Screenshot review needs a multimodal endpoint:

```dotenv
LLM_AGENT_VISION_MODEL=openai/<model>
LLM_AGENT_VISION_API_BASE=http://<host>:<port>/v1
LLM_AGENT_VISION_API_KEY=<key>
```

Without one, `describe_image` falls back to the base model and fails on images. Budgets, log lines
and the deny policy are in [`AGENTS.md`](../AGENTS.md).

## Computer tools

**`computer_use`** drives the desktop through the [Cua Driver](https://cua.ai/docs/cua-driver) MCP
server. It is opt-in: set `COMPUTER_MCP_COMMAND=cua-driver mcp` (empty disables it). It needs a
real desktop session (macOS 14+, Windows 10/11, or a 64-bit Linux desktop with X11/XWayland +
AT-SPI 2). Install and verify:

```bash
make cua            # or: /bin/bash -c "$(curl -fsSL https://cua.ai/driver/install.sh)" && cua-driver permissions grant
make doctor         # confirm the driver sees your apps (cua-driver doctor)
```

The executor sees one `computer_use(objective, context)` tool. The raw Cua tools stay in a
sub-agent behind a deny-by-default allow-list, and its screenshots use the same vision model
(`LLM_AGENT_VISION_*`). Point the sub-agent at its own model with `LLM_AGENT_COMPUTER_*`. A missing
`cua-driver` logs one warning and omits the tool instead of failing the run.

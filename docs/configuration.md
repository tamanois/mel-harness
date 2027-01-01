# Configuration

Back to the [README](../README.md).

`core/config.py` is the single source of truth. Precedence is call keyword → environment variable
→ `.env` → field default. Names are case-insensitive, and every field is also a `--kebab-case` flag
(`--model-name openai/gemma4-e4b`).

The settings you will actually touch:

| Variable | Default | What it does |
| --- | --- | --- |
| `MODEL_NAME` | `gpt-4` | litellm model id; add a provider prefix if litellm cannot map the name |
| `API_BASE` | falls back to `LLM_HOST` | OpenAI-compatible base URL; local servers usually need `/v1` |
| `API_KEY` | `none` | provider key; local servers ignore it |
| `LLM_AGENT_ACCESS_MODE` | `full` | `full` reaches the whole filesystem; `limited` sandboxes file tools |
| `LLM_AGENT_WORKSPACE` | mode default | `~/mel-workspace`, or `.agent-dir/shared-workspace` in `limited` mode |
| `LLM_AGENT_EXEC_MODE` | `review` | `disabled`, `manual`, `review`, `permissive`, `dangerous` |
| `LLM_AGENT_PLAN_MODE` | `off` | `off`, `only`, `auto` (+ `existing` via env/CLI); `only`/`auto` also revise an existing task's plan from the conversation and new goal |
| `LLM_AGENT_PLAN_INTERACTIVE` | `true` | ask clarifying questions after the planner drafts or revises a plan, then replan once |
| `LLM_AGENT_PLAN_HISTORY_CHARS` | `24000` | prior conversation characters shown to the planner when revising a plan |
| `LLM_AGENT_TOOL_DISABLED` | empty | comma-separated tools disabled on every run (not built, not offered, no prompt text) |
| `LLM_AGENT_TOOL_DENY` | empty | comma-separated tools removed for this run only |
| `LLM_AGENT_TOOL_ONLY` | empty | comma-separated allow-list for this run; only narrows, never widens |
| `MAX_AGENT_LOOP` | `500` | assistant turns before a run is stopped |

`.env.example` documents every other key. In the web UI, the Settings page edits the same fields
through a `.web-settings.json` overlay in the agent dir; secrets stay on the server.

## Web tools

`web_search` and `web_fetch` talk to endpoints you run; when one is empty that tool is not offered
to the agent at all:

- `WEB_SEARCH_URL` — a [SearXNG](https://docs.searxng.org/) server with JSON output enabled.
- `WEB_FETCH_URL` — the public, Crawl4AI-based
  [`tamanois/web-fetcher`](https://hub.docker.com/r/tamanois/web-fetcher) image.

## Access mode

`full` is the default (`--full` is the short flag): absolute paths, `..` and symlinks anywhere are
accepted, and the workspace is `~/mel-workspace`. The planner, reviewers and investigator read the
whole filesystem too, though their roles stay read-only. `limited` confines every file tool to the
workspace and the task's `.task/` storage. In both modes `sudo`, `doas`, `pkexec` and `su` are
refused, and the harness itself (`LLM_AGENT_DIR`: `tasks/`, journal, task memory, global memory)
stays in its own container. Switching modes never migrates existing tasks.

## Shell access

`exec_command` and the background `job` tool follow `llm_agent_exec_mode`, from least to most
autonomous:

- `disabled` hides both.
- `manual` asks about every command.
- `review` sends each command to a reviewer agent: SAFE runs, MEDIUM asks, RISKY is rejected.
- `job` runs unattended: the reviewer auto-approves SAFE and MEDIUM commands and rejects RISKY
  (and unclassified or reviewer-failed) ones — it never asks. This is the default for scheduled
  jobs.
- `permissive` runs SAFE and MEDIUM, asks about RISKY, and runs it if you walk away.
- `dangerous` runs everything without asking.

`review` is the default in both access modes. `job`, `permissive` and `dangerous` warn at
startup. The subprocess keeps your permissions either way — this is authorization, not isolation.
Commands start in the shared workspace with `LLM_AGENT_WORKSPACE` and `LLM_AGENT_TASK_STORAGE`
set; the latter is the real `.task/` storage root, because `.task/...` is only a file-tool alias
(the exec `cwd` accepts `.task/...` and the absolute storage path in both modes).

## Scheduled jobs

Scheduled jobs live in `LLM_AGENT_DIR/jobs/<job_id>/` (`job.json`, `runs/<run_id>.json` and
`runs/<run_id>.log`). They run in the shared workspace, never create tasks and never appear in
the chat. The agent offers the `schedule_job` tool when `LLM_AGENT_SCHEDULE_ENABLED=true`
(default); an agent-created job runs in exec mode `job` (or `disabled` if the creating run had
exec disabled) and expires after 90 days by default. Jobs only accept the non-interactive exec
modes `disabled`, `job` and `dangerous`.

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_AGENT_SCHEDULE_ENABLED` | `true` | offer the executor the `schedule_job` tool |
| `LLM_AGENT_SCHEDULE_MIN_INTERVAL_MINUTES` | `15` | shortest gap between two fires accepted from the agent |
| `LLM_AGENT_SCHEDULE_MAX_JOBS` | `50` | most active agent-created jobs allowed at once |
| `LLM_AGENT_JOB_SKILL_CREATION` | `false` | allow job runs to author/update skills via `save_skill` (advanced; off because jobs run unattended) |
| `WEB_JOBS_ENABLED` | `true` | run the scheduler tick loop inside the web server |
| `WEB_JOBS_TICK_SECONDS` | `15` | seconds between scheduler ticks |
| `WEB_JOBS_MAX_CONCURRENT` | `2` | most job runs executing at the same time |
| `WEB_JOBS_DEFAULT_RETENTION_RUNS` | `20` | default number of recent runs kept per job |
| `WEB_JOBS_DEFAULT_RETENTION_DAYS` | `30` | default max age of a job run (`0` disables the age rule) |

Each job also has per-job `overlap` (`skip`, `queue`, `allow`), `catch_up` (`skip`, `once`),
`notify`, `retention_runs`, `retention_days`, `expires_at` and `max_runs`. Retention prunes runs
beyond the count or older than the age limit; the newest run and any running run are kept.

## Logging

CLI entry points configure logging; the library never calls `basicConfig`. Output goes to the
terminal and to `logs/agent-YYYY-MM-DD.log`, rotated at 5 MiB with 5 backups.

`LOG_LEVEL` sets the console and `LOG_FILE_LEVEL` the file, so `--log-level warning` quiets the
terminal without losing the run record. Set `LOG_DIR=` empty to disable the file. Every turn is
bracketed by a run header and footer with the run id, prompt, status, elapsed time and token
totals. `LOG_PAYLOADS=true` with `DEBUG` adds full payloads, with the API key and image data URLs
redacted.

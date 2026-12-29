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
| `LLM_AGENT_EXEC_SHELL` | `auto` | the shell commands run in: `auto` (PowerShell 7, then Windows PowerShell 5.1 on Windows; `/bin/bash` elsewhere), `bash`, `pwsh`, `powershell`, or a path |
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
- `permissive` runs SAFE and MEDIUM, asks about RISKY, and runs it if you walk away.
- `dangerous` runs everything without asking.

`review` is the default in both access modes. `permissive` and `dangerous` warn at startup. The
subprocess keeps your permissions either way — this is authorization, not isolation.

Commands run in the shell chosen by `llm_agent_exec_shell`: `/bin/bash -c` on Linux and macOS, and
on Windows PowerShell 7 (`pwsh`) when it is installed, otherwise Windows PowerShell 5.1. The
model is told which shell it has, and the command reviewer judges each command in that dialect.
`bash` on Windows means Git Bash (never the WSL launcher). A shell you name explicitly is never
replaced by another: if it is missing, the exec tools are withheld and a warning says why. The
exit code of a PowerShell command is the status of its last statement, as with bash.
Privilege escalation (`sudo`, `doas`, `pkexec`, `su`, `runas`, `gsudo`, `psexec`,
`Start-Process -Verb RunAs`) is refused in every mode.

A foreground command, a background job, an MCP server and a web worker each run as the root of an
owned process tree — its own session on POSIX, a kill-on-close Job Object on Windows — so a
timeout, a stop or the harness exiting ends everything they started. On Windows a command that
spawns a detached process is therefore cleaned up when the call returns; use `job` for anything
meant to keep running.

## Logging

CLI entry points configure logging; the library never calls `basicConfig`. Output goes to the
terminal and to `logs/agent-YYYY-MM-DD.log`, rotated at 5 MiB with 5 backups.

`LOG_LEVEL` sets the console and `LOG_FILE_LEVEL` the file, so `--log-level warning` quiets the
terminal without losing the run record. Set `LOG_DIR=` empty to disable the file. Every turn is
bracketed by a run header and footer with the run id, prompt, status, elapsed time and token
totals. `LOG_PAYLOADS=true` with `DEBUG` adds full payloads, with the API key and image data URLs
redacted.

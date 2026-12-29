# Command cheat sheet

Copy-paste commands for the common jobs. Everything runs from the repository root with the
virtualenv interpreter; `.agent-dir` is the default `LLM_AGENT_DIR`, so adjust the paths if your
`.env` points somewhere else.

Two names appear below:

- `<id>` — a task id such as `2026-12-09-064435-find-cheap-stocks`. Every run prints the id it
  created, and `--resume --task-id <id>` selects it later.
- `<goal>` — the request, in quotes.

On **Windows** (PowerShell) replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`, and set
an environment variable for one command with `$env:NAME = 'value'` (undo with
`Remove-Item Env:NAME`) instead of the `NAME=value command` prefix:

```powershell
$env:LLM_AGENT_EXEC_MODE = 'review'
.\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>"
Remove-Item Env:LLM_AGENT_EXEC_MODE
.\.venv\Scripts\python.exe cli/run_agent.py --goal-file brief.md
.\.venv\Scripts\python.exe -m web.app
```

Flags work the same everywhere (`--llm-agent-exec-shell bash` picks Git Bash for one run).
Install everything with `py -3 cli/setup.py --browsers --cua --webui`; `make` is optional (the
Makefile works on Windows with GNU make and only calls that script).

## I want to…

| I want to… | Command |
| --- | --- |
| Run the test suite | `.venv/bin/python -m unittest discover -s tests -v` |
| Chat with the model, no agent | `.venv/bin/python main.py` |
| Run one agent goal | `.venv/bin/python cli/run_agent.py --goal "<goal>"` |
| Plan first, execute later | `.venv/bin/python cli/run_agent.py --goal "<goal>" --plan-mode only` |
| Plan and execute in one go | `.venv/bin/python cli/run_agent.py --goal "<goal>" --plan-mode auto` |
| Continue the latest task | `.venv/bin/python cli/run_agent.py --resume` |
| Continue a specific task | `.venv/bin/python cli/run_agent.py --resume --task-id <id>` |
| Regenerate a task's plan | `.venv/bin/python cli/run_agent.py --resume --task-id <id> --replan` |
| Audit a finished task | `.venv/bin/python cli/run_agent.py --review-only --task-id <id>` |
| Execute an existing plan | `.venv/bin/python cli/run_agent.py --plan-mode existing` |
| Use a goal file | `.venv/bin/python cli/run_agent.py --goal-file brief.md` |
| Ask for shell commands | `LLM_AGENT_EXEC_MODE=review .venv/bin/python cli/run_agent.py --goal "<goal>"` |
| Talk to the agent turn by turn | `.venv/bin/python cli/run_agent.py --llm-agent-interactive true` |
| Check the wiring offline | `.venv/bin/python cli/smoke_agent.py --offline` |

## Setup and tests

```bash
.venv/bin/python -m unittest discover -s tests -v   # all tests, no network
.venv/bin/python main.py --llm-prompt "What time is it?"
```

## Demos (`main.py`)

```bash
.venv/bin/python main.py                                  # chat
LLM_DEMO_STREAM=true .venv/bin/python main.py             # streaming
LLM_DEMO_TOOLS=true .venv/bin/python main.py              # tool calling
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py       # vision
LLM_SHOW_THINKING=1 .venv/bin/python main.py              # show thinking text
```

## Agent: one goal

```bash
.venv/bin/python cli/run_agent.py --goal "<goal>"
.venv/bin/python cli/run_agent.py --goal "<goal>" --llm-agent-tools false     # no tools
.venv/bin/python cli/run_agent.py --goal "<goal>" --llm-agent-verbose-loop true
.venv/bin/python cli/run_agent.py --goal-file brief.md                       # read the goal from a file
.venv/bin/python cli/run_agent.py --goal "<goal>" --workspace /path/to/work  # share a different workspace
.venv/bin/python cli/run_agent.py --goal "<goal>" --full                     # full filesystem access (~/mel-workspace)
```

The run prints the task id and writes `.agent-dir/tasks/<id>/runtime/task.json` (the goal and the
plan it bound to) and `.agent-dir/tasks/<id>/runtime/runs/<run_id>.json` (the outcome of this run).

## Planning

```bash
# Write a plan and stop. The task id is printed; resume it later.
.venv/bin/python cli/run_agent.py --goal "<goal>" --plan-mode only

# Plan, then execute in the same run.
.venv/bin/python cli/run_agent.py --goal "<goal>" --plan-mode auto

# Execute the plan already on disk (no planner call).
.venv/bin/python cli/run_agent.py --plan-mode existing

# Interactive planning is on by default: the planner asks clarifying questions (a
# card in the web UI; stdin prompts on a TTY) and replans once with the answers.
# Disable it per run with --llm-agent-plan-interactive false.
```

## Resume

```bash
# Continue the most recently updated task.
.venv/bin/python cli/run_agent.py --resume

# Continue a specific task (--task-id implies --resume).
.venv/bin/python cli/run_agent.py --resume --task-id <id>

# Continue with a new goal; the original is kept in the manifest.
.venv/bin/python cli/run_agent.py --resume --task-id <id> --goal "<new goal>"

# Revise the existing plan using the prior conversation and the new goal, then continue.
.venv/bin/python cli/run_agent.py --resume --task-id <id> --goal "<new goal>" --plan-mode auto

# Revise the plan and stop (no execution).
.venv/bin/python cli/run_agent.py --resume --task-id <id> --goal "<new goal>" --plan-mode only

# Regenerate the plan and then continue (plan mode off).
.venv/bin/python cli/run_agent.py --resume --task-id <id> --replan
```

A resumed run prints the original goal and how the previous run ended, then points the executor at
the plan, the state file, the evidence directory and the unverified transcript tail. With plan mode
`only`/`auto` the planner revises the same plan file from the existing plan, the prior conversation
(`LLM_AGENT_PLAN_HISTORY_CHARS`) and the new goal.

## Review an executed task

```bash
# Audit only: verify every step, untick what the evidence does not prove.
LLM_AGENT_TASK_REVIEWER_MODE=review .venv/bin/python cli/run_agent.py --review-only --task-id <id>

# Audit, feed the findings back to the executor, and re-verify.
LLM_AGENT_TASK_REVIEWER_MODE=fix .venv/bin/python cli/run_agent.py --review-only --task-id <id>

# Omit --task-id to audit the latest task.
.venv/bin/python cli/run_agent.py --review-only
```

## Shell execution

`LLM_AGENT_EXEC_MODE` controls the `exec_command` and `job` tools:

```bash
LLM_AGENT_EXEC_MODE=disabled .venv/bin/python cli/run_agent.py --goal "<goal>"   # tools hidden
LLM_AGENT_EXEC_MODE=manual   .venv/bin/python cli/run_agent.py --goal "<goal>"   # approve each command
LLM_AGENT_EXEC_MODE=review   .venv/bin/python cli/run_agent.py --goal "<goal>"   # a reviewer auto-approves SAFE
LLM_AGENT_EXEC_MODE=permissive .venv/bin/python cli/run_agent.py --goal "<goal>" # SAFE+MEDIUM auto, RISKY asks then runs
LLM_AGENT_EXEC_MODE=dangerous .venv/bin/python cli/run_agent.py --goal "<goal>"  # no approval (warns)
```

`manual` and `review` approval need a TTY. VS Code tasks, CI and piped runs reject with
`approval_unavailable`; use `permissive` or `dangerous` there. In every access mode the exec
default is `review` unless `LLM_AGENT_EXEC_MODE` is set explicitly. Privilege escalation (`sudo`,
`doas`, `pkexec`, `su`) is refused in every mode. With notifications on (see
[docs/notifications.md](docs/notifications.md)), an approval ask also pops a desktop notice
carrying only risk and purpose.

## Desktop notifications

```bash
NOTIFY_ENABLED=auto .venv/bin/python cli/run_agent.py --goal "<goal>"  # notify when a desktop exists (default)
NOTIFY_ENABLED=on   .venv/bin/python cli/run_agent.py --goal "<goal>"  # force the desktop channel even headless
NOTIFY_ENABLED=off  .venv/bin/python cli/run_agent.py --goal "<goal>"  # all notifications off

NOTIFY_EVENTS=approval,approval_silent,failure,completion  # subset to deliver
NOTIFY_MIN_SECONDS=0                                       # notify every completion (default 60)
```

## Narrow the toolset

```bash
# Keep only these tools (it can only narrow what the agent already has).
.venv/bin/python cli/run_agent.py --goal "<goal>" --llm-agent-tool-only web_search,web_fetch,read_file

# Remove tools (deny always wins).
.venv/bin/python cli/run_agent.py --goal "<goal>" --llm-agent-tool-deny exec_command,job

# Disable every tool: a plain chat turn.
.venv/bin/python cli/run_agent.py --goal "<goal>" --llm-agent-tools false
```

## Inspect a task on disk

```bash
ls .agent-dir/tasks/                                   # every task
cat .agent-dir/tasks/<id>/runtime/task.json            # goal, plan binding, latest run
ls .agent-dir/tasks/<id>/runtime/runs/                 # one record per invocation
cat .agent-dir/tasks/<id>/runtime/runs/<run_id>.json   # status, phases, tokens, stop reason
ls .agent-dir/tasks/<id>/runtime/journal/              # journal-*.jsonl with run markers
ls .agent-dir/tasks/<id>/storage/plans/                # plan-*.md and plan-*.state.md
cat .agent-dir/tasks/<id>/storage/plans/*.state.md     # ticked checklist
```

If `LLM_AGENT_DIR` is set in `.env`, substitute that path for `.agent-dir`.

## Useful environment variables

```bash
LLM_AGENT_DIR=.agent-dir            # where tasks and the shared workspace live
LLM_AGENT_ACCESS_MODE=limited       # limited (sandboxed) or full (whole filesystem)
LLM_AGENT_WORKSPACE=shared-workspace # explicit workspace (default is mode-dependent)
LLM_AGENT_PLAN_MODE=auto            # default plan mode
LLM_AGENT_TASK_REVIEWER_MODE=review # default post-run review
LOG_LEVEL=DEBUG                     # console verbosity
LOG_PAYLOADS=true                   # log request/response payloads (redacted)
```

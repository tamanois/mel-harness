# Command cheat sheet

Copy-paste commands for the common jobs. Everything runs from the repository root with the
virtualenv interpreter; `.agent-dir` is the default `LLM_AGENT_DIR`, so adjust the paths if your
`.env` points somewhere else.

Two names appear below:

- `<id>` — a task id such as `2026-12-09-064435-find-cheap-stocks`. Every run prints the id it
  created, and `--resume --task-id <id>` selects it later.
- `<goal>` — the request, in quotes.

## Windows (PowerShell)

Native Windows 10/11 x64 targets Python 3.10-3.14; Linux commands are retained below.
Use the explicit venv interpreter, without activation or WSL. Setup with your chosen installed
Python (3.14 shown):

```powershell
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # first setup only; do not overwrite your existing config
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'  # bundled metadata before test/library imports
& .\.venv\Scripts\python.exe -m compileall -q main.py agents cli client core demo tools tests
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe cli/smoke_agent.py --offline
```

Set `MODEL_NAME`, `API_BASE` and `API_KEY` as appropriate in `.env`. The CLI defaults to bundled
LiteLLM metadata and honors an explicit process override. `LITELLM_LOCAL_MODEL_COST_MAP` is not a
`Settings` key: keep it out of the harness `.env`. It does not make live model requests offline.

### Demos and goals

```powershell
& .\.venv\Scripts\python.exe main.py --llm-prompt "What time is it?"
& .\.venv\Scripts\python.exe main.py --llm-demo-stream true
& .\.venv\Scripts\python.exe main.py --llm-demo-tools true
& .\.venv\Scripts\python.exe main.py --llm-demo-image ./photo.jpg
& .\.venv\Scripts\python.exe main.py --llm-show-thinking true
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>"
& .\.venv\Scripts\python.exe cli/run_agent.py --goal-file brief.md
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --workspace "C:\Work\mel-workspace"
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-tools false
& .\.venv\Scripts\python.exe cli/run_agent.py --llm-agent-interactive true
```

### Plan, resume and review

```powershell
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --plan-mode only
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --plan-mode auto
& .\.venv\Scripts\python.exe cli/run_agent.py --plan-mode existing
& .\.venv\Scripts\python.exe cli/run_agent.py --resume
& .\.venv\Scripts\python.exe cli/run_agent.py --task-id "<id>"
& .\.venv\Scripts\python.exe cli/run_agent.py --task-id "<id>" --goal "<new goal>"
& .\.venv\Scripts\python.exe cli/run_agent.py --task-id "<id>" --replan
& .\.venv\Scripts\python.exe cli/run_agent.py --review-only --task-id "<id>" --llm-agent-task-reviewer-mode review
& .\.venv\Scripts\python.exe cli/run_agent.py --review-only --task-id "<id>" --llm-agent-task-reviewer-mode fix
```

### Shell and tools

```powershell
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-exec-mode review
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-exec-mode disabled
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-exec-shell powershell
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-exec-shell pwsh
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-tool-only web_search,web_fetch,read_file
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>" --llm-agent-tool-deny exec_command,job
```

`LLM_AGENT_EXEC_SHELL=auto` prefers PowerShell 7, then Windows PowerShell 5.1; Linux uses
`/bin/bash`. Explicit unavailable shells fail. Both command and job tools use that selected dialect.
`manual`/`review` need a TTY; `permissive`/`dangerous` are unattended options with the risks
described in README. Commands retain host permissions, not OS isolation. CLI streams use UTF-8;
legacy native command output may use another encoding.

### Browser installations

Python Playwright (`browser_fetch`):

```powershell
& .\.venv\Scripts\python.exe -m playwright install chromium
```

Node.js 20+ and MCP's separate browser (`browser_explore`):

```powershell
npx.cmd --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

Native npm's `npx.cmd` works with the normal default `BROWSER_MCP_COMMAND`; no override is
required. Installing Python's Chromium does not install MCP's browser. Neither installation nor
live browser/model tests is needed for the offline unit suite.

### Inspect and configure

```powershell
Get-ChildItem .agent-dir/tasks
Get-Content '.agent-dir/tasks/<id>/runtime/task.json'
Get-ChildItem '.agent-dir/tasks/<id>/runtime/runs'
Get-Content '.agent-dir/tasks/<id>/runtime/runs/<run_id>.json'
Get-ChildItem '.agent-dir/tasks/<id>/runtime/journal'
Get-Content '.agent-dir/tasks/<id>/storage/plans/*.state.md'
$env:LLM_AGENT_ACCESS_MODE = 'limited'
$env:LOG_LEVEL = 'DEBUG'
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "<goal>"
Remove-Item Env:LLM_AGENT_ACCESS_MODE
Remove-Item Env:LOG_LEVEL
```

PowerShell environment assignments persist in the current session; remove an override when done.
Windows logs default to `logs/agent-YYYY-MM-DD-PID.log`; Linux keeps `logs/agent-YYYY-MM-DD.log`.
An explicit `LOG_FILE` must have a single writer for safe rotation. Task paths accept slash or
backslash aliases without widening confined storage. Windows atomic edits preserve read-only
attributes, not arbitrary ACLs.

## Linux (Bash)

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
export LITELLM_LOCAL_MODEL_COST_MAP=True  # bundled metadata for offline tests
.venv/bin/python -m unittest discover -s tests -v   # all tests, no network
.venv/bin/python main.py --llm-prompt "What time is it?"
```

Optional browser installations are separate on Linux too:

```bash
.venv/bin/python -m playwright install chromium
npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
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

# Ask the planner clarifying questions before executing (needs a TTY).
.venv/bin/python cli/run_agent.py --goal "<goal>" --plan-mode auto --llm-agent-plan-interactive true
```

## Resume

```bash
# Continue the most recently updated task.
.venv/bin/python cli/run_agent.py --resume

# Continue a specific task (--task-id implies --resume).
.venv/bin/python cli/run_agent.py --resume --task-id <id>

# Continue with a new goal; the original is kept in the manifest.
.venv/bin/python cli/run_agent.py --resume --task-id <id> --goal "<new goal>"

# Regenerate the plan and then continue.
.venv/bin/python cli/run_agent.py --resume --task-id <id> --replan
```

A resumed run prints the original goal and how the previous run ended, then points the executor at
the plan, the state file, the evidence directory and the unverified transcript tail.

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
`doas`, `pkexec`, `su`) is refused in every mode.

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

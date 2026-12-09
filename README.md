# mel-harness

A synchronous agent harness built on [`litellm`](https://docs.litellm.ai/).

The library is small on purpose. `LLMClient.complete()` covers chat, images and tool loops;
`.stream()` yields deltas. It applies provider defaults once, normalizes `thinking`, turns image
sources into data URLs, reports timing and tokens, and maps every litellm exception onto one typed
hierarchy. Nothing outside `client/` imports litellm.

Everything else is there to run a model as an agent: `agents/` adds `Agent`, `ChatSession`, a
planner and two reviewers with per-task storage, and `cli/run_agent.py` drives a goal or an
interactive session from the terminal. The CLI is the worked example, not the product. It runs
against a local `llama.cpp` server here, but any provider litellm supports will work.

## Requirements

Target platforms are native Windows 10/11 x64 and Linux with CPython 3.10 through 3.14.
CI covers `windows-latest` and `ubuntu-latest` at each Python version; this is not a claim that
every Windows release, shell or Python version has been tested locally. Any litellm provider works.
Node.js 20+ is needed only for `browser_explore`.

Windows uses PowerShell 7 (`pwsh`) when available, then Windows PowerShell 5.1 (`powershell`).
Linux keeps `/bin/bash`. No WSL or Unix compatibility shell is needed on Windows. The Windows-only
`pywin32~=311.0` dependency supports Job Objects; the implementation also has a ctypes fallback.

## Getting started

### Windows (PowerShell)

From the repository root, with your chosen Python 3.10-3.14 installed:

```powershell
py -3.14 cli/setup.py
# Full setup, after installing Node.js LTS (20+ with npm/npx on PATH):
py -3.14 cli/setup.py --browsers
```

The setup command creates or reuses `.venv`, installs every Python dependency from
`requirements.txt` (including `pywin32` on Windows), and creates `.env` only if missing.
`--browsers` also installs Python Playwright's Chromium and the pinned MCP server/browser.
It stops with a nonzero exit code on installation failure; an existing `.env` is never replaced.
Rerun it after updating dependencies. Use a full CPython installation with `venv` support for
first setup, not an embeddable Python distribution.

Set `MODEL_NAME` and, for a local server, `API_BASE` / `API_KEY` in `.env`. No virtualenv
activation or execution-policy change is required.

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
& .\.venv\Scripts\python.exe -m unittest discover -s tests -q
& .\.venv\Scripts\python.exe main.py --llm-prompt "What time is it?"
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "Create notes.txt containing hello, then read it back."
```

### Linux (Bash)

```bash
git clone <repository-url> && cd mel-harness
python3 cli/setup.py
# Optional full setup, with Node.js LTS installed:
python3 cli/setup.py --browsers
```

On Linux, install your distribution's Python venv package if `python3 -m venv` is unavailable.
Set `MODEL_NAME`, plus `API_BASE` / `API_KEY` for a local server, in the generated `.env`.

The test suite is mocked end to end, so you can check the wiring before trusting an endpoint:

```bash
export LITELLM_LOCAL_MODEL_COST_MAP=True
.venv/bin/python -m unittest discover -s tests -q
```

Then run something:

```bash
.venv/bin/python main.py --llm-prompt "What time is it?"          # chat demo
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create notes.txt containing hello, then read it back."
```

The agent writes into `LLM_AGENT_WORKSPACE`: `~/mel-workspace` by default, or
`.agent-dir/shared-workspace` in limited mode. It is created on demand. Every setting is also a
CLI flag, so `--help` works on any entry point.

## Configuration

`core/config.py` is the single source of truth. Precedence is call keyword, then environment
variable, then `.env`, then the field default. Names are case-insensitive, and every field is also
a `--kebab-case` flag (`--model-name openai/gemma4-e4b`).

The ones you will actually touch:

| Variable | Default | What it does |
| --- | --- | --- |
| `MODEL_NAME` | `gpt-4` | litellm model id; add a provider prefix if litellm does not map the name |
| `API_BASE` | falls back to `LLM_HOST` | OpenAI-compatible base URL; local servers usually want `/v1` |
| `API_KEY` | `none` | provider key; local servers ignore it |
| `LLM_AGENT_ACCESS_MODE` | `full` | `full` reaches the whole filesystem, `limited` sandboxes the file tools |
| `LLM_AGENT_WORKSPACE` | mode default | `~/mel-workspace`, or `.agent-dir/shared-workspace` in limited mode |
| `LLM_AGENT_EXEC_MODE` | `review` | `disabled`, `manual`, `review`, `permissive`, `dangerous` |
| `LLM_AGENT_EXEC_SHELL` | `auto` | Windows: `pwsh`, then `powershell`; Linux: `/bin/bash`; override with `bash`, `pwsh`, `powershell` or a supported executable path |
| `LLM_AGENT_PLAN_MODE` | `off` | `off`, `only`, `auto`, `existing` |
| `MAX_AGENT_LOOP` | `500` | assistant turns before the run is stopped |

`.env.example` annotates every other key.

### Access mode

`full` is the default and drops the file sandbox (`--full` is the short flag): absolute paths, `..`
and symlinks anywhere are accepted, and the workspace becomes `~/mel-workspace`. The planner, task
reviewer, investigator and command reviewer read the whole filesystem too, though their roles stay
read-only. `limited` puts every file tool back inside the workspace and the task's `.task/`
storage. In both modes `sudo`, `doas`, `pkexec` and `su` are refused, and the harness itself
(`LLM_AGENT_DIR`: `tasks/`, journal, memory) stays in its own container. Switching modes never
migrates existing tasks.

On Windows, `.task\evidence\file.txt` and `.task/evidence/file.txt` route to the same confined
task storage, including supported case/dot aliases. Traversal, drive/UNC/device paths and unsafe
Windows filename aliases are rejected in confined paths. Full workspace access does not widen
`.task/` access. Atomic file edits preserve Windows read-only attributes, not arbitrary ACLs or
POSIX ownership/permission semantics; an open file's sharing rules can still prevent replacement.

### Shell access

`exec_command` and the background `job` tool follow `llm_agent_exec_mode`, from least to most
autonomous:

- `disabled` hides both.
- `manual` asks you about every command.
- `review` sends each command to a reviewer agent. SAFE runs, MEDIUM asks, RISKY is rejected.
- `permissive` runs SAFE and MEDIUM, asks about RISKY, and runs it if you walk away.
- `dangerous` runs everything.

`review` is the default in both access modes. `permissive` and `dangerous` warn at startup. The
subprocess keeps your permissions either way, so this is authorization, not isolation.

`LLM_AGENT_EXEC_SHELL=auto` selects the platform shell described above. An explicit unavailable
shell fails rather than silently changing dialect. Foreground commands and background jobs use
the same shell and managed process ownership: Linux process groups, Windows kill-on-close Job
Objects. Output is drained with bounded capture, and job logs stay bounded even without polling.
MCP uses the same managed process lifecycle behind its synchronous API.

Use PowerShell syntax for Windows commands, not Bash syntax. CLI standard streams are configured
for UTF-8 without changing streams when the library is embedded. PowerShell execution also requests
UTF-8 output; legacy native programs can still emit another encoding. Approval remains synchronous
and needs a TTY in `manual`/`review`; recognized elevation commands are blocked, but neither the
reviewer nor the file sandbox is an OS security boundary.

## Using the library

### Chat

```python
from core.config import Settings
from client.llm_client import LLMClient

client = LLMClient(Settings())

result = client.complete(
    "Explain vector databases in 3 bullets", system="Be concise", temperature=0.2
)
print(result.text, result.elapsed_ms, result.usage)
```

`system=` only works with a prompt string. With a message list, prepend a `{"role": "system", ...}`
message yourself.

`thinking` is per call: `True` sets llama.cpp/vLLM's `enable_thinking`, a dict becomes native
`thinking` (Anthropic, Gemini), and a string maps to OpenAI's `reasoning_effort`. An `extra_body`
you pass yourself wins on a deep merge.

### Images

```python
result = client.complete(
    "What is in these pictures?",
    images=["https://example.com/cat.jpg", "./receipt.png"],
)
```

Paths, URLs and data URLs all work. Each one is downloaded with browser-like headers,
EXIF-corrected, scaled to `IMAGE_MAX_SIDE` and re-encoded: PNG when the source has alpha, JPEG
otherwise. Images ride on a trailing `user` message.

### Streaming

```python
for chunk in client.stream([{"role": "user", "content": "hello"}]):
    if chunk.thinking_delta:
        ...
    if chunk.delta:
        print(chunk.delta, end="", flush=True)
    if chunk.usage:
        print("\n", chunk.usage)
```

`stream()` is a generator, so nothing is sent until you iterate. It takes a prompt string and
`images=` too, but not tools. Use `complete(..., handlers=...)` when you need tools.

### Tool calling

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

def get_weather(city: str) -> dict:
    return {"city": city, "temperature_c": 21}

result = client.complete(
    [{"role": "user", "content": "What's the weather in Lisbon?"}],
    tools=TOOLS,
    handlers={"get_weather": get_weather},   # every declared tool needs a handler
    max_agent_loop=4,
)

print(result.text)
print(result.iterations, result.tool_calls_made)
```

Every declared tool needs a handler, checked before the first request. Bad JSON, an unknown tool
name or a handler that raises comes back to the model as a tool error message; none of them escapes
`complete()`. Leave out `handlers` and you get a single turn: the model may ask for tools, but
nothing runs them.

### Agents

`agents.ChatSession` keeps the conversation between turns.

```python
from agents import Agent, ChatSession

agent = Agent(
    instructions="You are a helpful assistant with tools.",
    tools=TOOLS,
    handlers={"get_weather": get_weather},
    model_kwargs={"max_agent_loop": 4},
)
session = ChatSession(client, agent)

run = session.send("What's the weather in Lisbon?")
print(run.status, run.text)
```

`RunResult.status` is `COMPLETED`, `FAILED` (the provider errored and history is unchanged) or
`ABORTED` (a hard guard tripped; the partial transcript is kept, so the model sees its failed
attempt next turn). `ChatSession.reset()` drops everything back to the system message.

## Running the agent

`cli/run_agent.py` takes a goal or opens an interactive session. Its arguments are `Settings`
fields, so anything you can put in `.env` also works as a flag.

```powershell
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
& .\.venv\Scripts\python.exe cli/run_agent.py --llm-agent-interactive true
& .\.venv\Scripts\python.exe cli/run_agent.py --goal "Create a product CRUD API" --plan-mode auto
& .\.venv\Scripts\python.exe cli/run_agent.py --resume
& .\.venv\Scripts\python.exe cli/run_agent.py --review-only --task-id "<id>" --llm-agent-task-reviewer-mode review
```

```bash
.venv/bin/python cli/run_agent.py --llm-agent-goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
.venv/bin/python cli/run_agent.py --llm-agent-interactive true
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create a product CRUD API" --llm-agent-plan-mode auto
```

- **Plan.** `--llm-agent-plan-mode only` writes a plan and stops. `auto` plans, then executes.
  `existing` runs the plan already on disk. Progress goes into a write-protected state file.
- **Resume.** `--resume` continues the latest task with its plan and progress. `--task-id <id>`
  picks a specific one. `--replan` rewrites the plan instead of reusing it.
- **Review.** `--review-only` audits a finished task without running the goal. With
  `LLM_AGENT_TASK_REVIEWER_MODE=review|fix`, a read-only reviewer checks the ticks and, in `fix`
  mode, hands unfinished work back to the executor.
- **Memory.** `web_fetch` saves every payload as evidence, the `memory` tool records findings, and
  `investigate` delegates a narrow question to a read-only sub-agent.
- **Vision.** `describe_image` sends a workspace path or an http(s) URL to the vision model and
  returns a description. Point `LLM_AGENT_VISION_*` at a multimodal endpoint.

The internals (compaction, guards, the file sandbox, the review loop) are in `AGENTS.md`. Common
commands are collected in [`commands.md`](commands.md).

## Results

`complete()` returns an `LLMResult`. The fields worth knowing:

- `text`, `tool_calls`, `finish_reason` — what the model said, and why it stopped.
- `usage`, `latency_ms`, `elapsed_ms`, `cumulative_usage` — tokens and wall clock. For a tool run,
  `elapsed_ms` covers every loop and `cumulative_usage` adds them up.
- `iterations`, `tool_calls_made`, `compactions` — what the loop actually did.
- `thinking`, `thinking_tokens`, `thinking_tokens_estimated` — reasoning text and its count. The
  count is a tokenizer estimate unless the provider reports one; llama.cpp reports exact reasoning
  tokens only when you stream with `stream_options={"include_usage": True}`.
- `prefill_tokens_per_second`, `decode_tokens_per_second` — llama.cpp's own timing block.
- `messages` — the transcript, when a tool loop ran.
- `raw` — the untouched litellm response.

## Errors

litellm exceptions are translated once, in `client/llm_client.py`. Everything derives from
`LLMError`, and each one keeps the original on `.original`: `LLMAuthError`, `LLMRateLimitError`,
`LLMTimeoutError`, `LLMConnectionError`, `LLMContextLengthError`, `LLMRequestError`,
`LLMImageError`, and `LLMToolLoopError`, which carries the partial transcript when a guard stops a
run. Only transient failures are retried; auth, context and bad-request errors fail on the first
attempt.

## Logging

The CLI entry points configure logging; the library never calls `basicConfig`. Output goes to the
terminal and to `logs/agent-YYYY-MM-DD-PID.log` on Windows, or `logs/agent-YYYY-MM-DD.log` on Linux,
rotated at 5 MiB with 5 backups. The Windows PID suffix separates simultaneous processes.
An explicit `LOG_FILE` uses exactly that path on either platform: keep it single-writer because
rotation is not coordinated across processes.

`LOG_LEVEL` sets the console, `LOG_FILE_LEVEL` the file, so `--log-level warning` quiets the
terminal without losing the run record. Set `LOG_DIR=` empty to disable the file. Every turn is
bracketed by a run header and footer carrying the run id, prompt, status, elapsed time and token
totals. `LOG_PAYLOADS=true` with `DEBUG` adds full payloads, with the API key and image data URLs
redacted.

## Browser tools

Two paths, for different jobs.

**`browser_fetch`** fetches one page with Python Playwright when plain `web_fetch` gets blocked.
The package is in `requirements.txt`; the browser binary is not:

```powershell
& .\.venv\Scripts\python.exe -m playwright install chromium
```

```bash
.venv/bin/python -m playwright install chromium
```

**`browser_explore`** drives the `@playwright/mcp` server and is on by default. It needs Node 20+,
`npx` and its own Chromium:

```powershell
npx.cmd --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

```bash
npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

The default command is `npx --yes @playwright/mcp@0.0.86 --browser chromium`. Override
`BROWSER_MCP_COMMAND` to pin another server, or set it empty to drop the tool. The
`--browser chromium` flag is not optional: the server otherwise uses the system Chrome channel. If
`npx` is missing you get one warning and no tool, not a failed run.

Native Node/npm's `npx.cmd` launcher is supported on Windows with the normal default command;
no WSL wrapper or special `BROWSER_MCP_COMMAND` is needed. These are two separate browser
installations: Python Playwright's Chromium does not replace MCP's `chrome-for-testing`.
Browser installation downloads are automated by `cli/setup.py --browsers`; live model/browser
checks remain separate. Neither is required for the offline unit suite. Node.js itself is an
external prerequisite: install Node.js LTS from https://nodejs.org/ (or your platform's package
manager) and reopen the terminal so `node` and `npx` are on PATH. PowerShell 7 is optional;
Windows PowerShell 5.1 is already supported without an extra installation.

If browser downloads fail with `SELF_SIGNED_CERT_IN_CHAIN` on a network whose CA is already
trusted by the OS, use a current Node.js LTS version and opt into its system certificate store:

```powershell
py -3.14 cli/setup.py --browsers --use-system-ca
```

```bash
python3 cli/setup.py --browsers --use-system-ca
```

This scopes `NODE_USE_SYSTEM_CA=1` to installation subprocesses and never disables TLS
verification. Node's system-CA support requires a compatible version (for example Node 24 LTS).
For other trust errors, configure the correct trusted CA through your network administrator;
connection resets, such as the observed pywin32 wheel download failure, can still require another
network. Do not add these installer options or Node environment variables to the harness `.env`.

The executor sees a single `browser_explore(objective, url, context)`. The ~25 MCP tools and the
screenshot review stay in a sub-agent, so their output never enters the executor's context. With
`LLM_AGENT_BROWSER_AUTO_DESCRIBE=true` (the default) a screenshot and its description come back
from one call: the sub-agent passes a `purpose`, the vision model does the rest.

Screenshot review needs a multimodal endpoint:

```dotenv
LLM_AGENT_VISION_MODEL=openai/<model>
LLM_AGENT_VISION_API_BASE=http://<host>:<port>/v1
LLM_AGENT_VISION_API_KEY=<key>
```

Without one, `describe_image` falls back to the base model and fails on images. Budgets, log lines
and the deny policy are in `AGENTS.md`.

## Project layout

```text
main.py        # launcher: delegates to cli/demo.py
core/          # settings, errors, logging, run banners, metrics, text helpers
client/        # the only package that imports litellm (client, tool loop, images)
agents/        # Agent, ChatSession, planner, reviewers, task stores
tools/         # web, memory, investigate, files/ (sandbox), execution/ (shell)
cli/           # entry points: run_agent, demo, eval_agent, smoke_agent
demo/          # demo runners and rendering
tests/         # unittest suite, fully mocked
commands.md    # copy-paste command cheat sheet
```

`AGENTS.md` has the full architecture map, the placement rules and the invariants.

## Development

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
& .\.venv\Scripts\python.exe -m compileall -q main.py agents cli client core demo tools tests
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe cli/smoke_agent.py --offline
& .\.venv\Scripts\python.exe main.py --llm-demo-stream true
& .\.venv\Scripts\python.exe main.py --llm-demo-tools true
& .\.venv\Scripts\python.exe main.py --llm-demo-image ./photo.jpg
& .\.venv\Scripts\python.exe cli/smoke_agent.py  # optional real endpoint
```

```bash
export LITELLM_LOCAL_MODEL_COST_MAP=True
.venv/bin/python -m unittest discover -s tests -v   # all tests, no network
.venv/bin/python main.py                            # chat demo
LLM_DEMO_STREAM=true .venv/bin/python main.py       # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py        # tool-calling demo
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py # vision demo
.venv/bin/python cli/smoke_agent.py                 # live smoke test (real endpoint)
.venv/bin/python cli/smoke_agent.py --offline       # offline wiring check
```

Only the chat demo reads script arguments:

```bash
.venv/bin/python main.py --llm-prompt "Summarise this in one sentence" \
    --llm-system-prompt "Be concise" \
    --llm-images '["https://example.com/cat.jpg", "./photo.jpg"]'
```

`--llm-images` takes a JSON list because image sources can contain commas.

The smoke test runs two live turns and stays out of `unittest`, so the suite never touches the
network. VS Code tasks mirror these commands.

CI creates a fresh venv for each OS/Python combination and invokes its executable directly, without
activation. It checks dependencies, compiles only source and tests (not `.venv`), and runs the full
offline suite. No live endpoint, Node or browser installation is required for these tests.

### LiteLLM metadata

`cli/bootstrap.py` defaults `LITELLM_LOCAL_MODEL_COST_MAP=True` before importing LiteLLM, using
its bundled metadata instead of a startup download. An explicit process environment value is
honored. Library imports do not apply this CLI default, so set the variable before running tests
or embedding the library when you need offline metadata. It is a third-party environment variable,
not a `Settings` field: do not add it to the harness `.env` or pass it as a CLI flag.

```powershell
$env:LITELLM_LOCAL_MODEL_COST_MAP = 'False'  # explicit opt-in to remote metadata
& .\.venv\Scripts\python.exe main.py
Remove-Item Env:LITELLM_LOCAL_MODEL_COST_MAP  # restore CLI default for future launches
```

```bash
LITELLM_LOCAL_MODEL_COST_MAP=False .venv/bin/python main.py
```

Bundled metadata does not disable TLS verification or make model requests offline. For certificate
errors on a real endpoint or a metadata download, fix the trust/proxy configuration rather than
disabling verification.

## Troubleshooting

- **`LLM Provider NOT provided`** — `MODEL_NAME` needs a provider prefix: `openai/gemma4-e4b`.
- **`Field required` / `Extra inputs are not permitted`** — `.env` is read from the current
  directory, and every key must map to a `Settings` field.
- **An unknown CLI flag exits immediately** — `cli_parse_args=True` is a strict parser; prefer env
  vars.
- **`MAX_TOOL_ITERATIONS` is rejected** — it was renamed to `MAX_AGENT_LOOP`; update your `.env`.
- **A file path is rejected** — in limited mode only workspace and `.task/` paths are allowed.
  Use `LLM_AGENT_ACCESS_MODE=full` (the default) or stay inside the workspace.
- **A command is rejected with `approval_unavailable`** — `manual` and `review` need a TTY. Use
  `permissive` (runs it, logs a warning) or `dangerous` for unattended runs.
- **`write_file` refuses an existing file** — pass `overwrite=true`, or use `edit_file`.
- **`web_search` / `web_fetch` are missing** — a blank endpoint withdraws the tool. Set
  `WEB_SEARCH_URL` and `WEB_FETCH_URL`.
- **Image download returns 403** — the host blocks the default User-Agent; set `IMAGE_USER_AGENT`.
- **`tenacity import failed`** — litellm imports it lazily and no longer declares it; keep it
  pinned while `NUM_RETRIES > 0`.
- **Pillow install fails** — 13.x needs Python 3.11; `pillow~=12.3` preserves the target minimum
  of Python 3.10 across the supported version range.

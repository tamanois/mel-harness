# mel-harness

A synchronous agent harness built on [`litellm`](https://docs.litellm.ai/).

The library is deliberately small. `LLMClient.complete()` handles chat, images and tool loops;
`.stream()` yields deltas. It applies provider defaults once, normalizes `thinking`, turns image
sources into data URLs, reports timing and tokens, and maps every litellm exception onto one typed
hierarchy. Only `client/` imports litellm.

On top of it, `agents/` adds `Agent`, `ChatSession`, a planner and reviewers backed by per-task
storage, and `cli/run_agent.py` drives a goal or an interactive session from the terminal. The CLI
is the worked example, not the product: it runs against a local `llama.cpp` server here, but works
with any provider litellm supports. A FastAPI + React web UI (`web/`, `webui/`) wraps the same runs.

## Requirements

- Python 3.10+
- Any litellm provider (a local llama.cpp/vLLM server or a hosted API)
- Node 20+ for the browser tools and the web UI build

## Getting started

```bash
git clone <repository-url> && cd mel-harness
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # set MODEL_NAME, plus API_BASE / API_KEY for a local server
```

`make setup` runs the whole install in one command: it also copies `.env.example` to `.env` when
missing, builds the web UI, and installs the browser engines and the Cua Driver. Then `make web`
starts the web interface, building the SPA first if it is missing. A fresh install shows a short
"Finish setting up" banner in the UI that links to Settings and the Dependencies page.

The test suite is mocked end to end, so you can check the wiring without a live endpoint:

```bash
.venv/bin/python -m unittest discover -s tests -q
```

Then run something:

```bash
.venv/bin/python main.py --llm-prompt "What time is it?"          # chat demo
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create notes.txt containing hello, then read it back."
```

The agent writes into `LLM_AGENT_WORKSPACE`: `~/mel-workspace` by default, or
`.agent-dir/shared-workspace` in `limited` mode. It is created on demand. Every setting is also a
CLI flag, so `--help` works on any entry point.

## Configuration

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

`.env.example` documents every other key.

### Access mode

`full` is the default (`--full` is the short flag): absolute paths, `..` and symlinks anywhere are
accepted, and the workspace is `~/mel-workspace`. The planner, reviewers and investigator read the
whole filesystem too, though their roles stay read-only. `limited` confines every file tool to the
workspace and the task's `.task/` storage. In both modes `sudo`, `doas`, `pkexec` and `su` are
refused, and the harness itself (`LLM_AGENT_DIR`: `tasks/`, journal, task memory, global memory)
stays in its own container. Switching modes never migrates existing tasks.

### Shell access

`exec_command` and the background `job` tool follow `llm_agent_exec_mode`, from least to most
autonomous:

- `disabled` hides both.
- `manual` asks about every command.
- `review` sends each command to a reviewer agent: SAFE runs, MEDIUM asks, RISKY is rejected.
- `permissive` runs SAFE and MEDIUM, asks about RISKY, and runs it if you walk away.
- `dangerous` runs everything without asking.

`review` is the default in both access modes. `permissive` and `dangerous` warn at startup. The
subprocess keeps your permissions either way — this is authorization, not isolation.

### Global memory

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

### Skills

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

`system=` works only with a prompt string. With a message list, prepend a
`{"role": "system", "content": ...}` message yourself.

`thinking` is per call: `True` sets llama.cpp/vLLM's `enable_thinking`, a dict becomes native
`thinking` (Anthropic, Gemini), and a string maps to OpenAI's `reasoning_effort`. Your own
`extra_body` wins on a deep merge.

### Images

```python
result = client.complete(
    "What is in these pictures?",
    images=["https://example.com/cat.jpg", "./receipt.png"],
)
```

Paths, URLs and data URLs all work. Each image is downloaded with browser-like headers,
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
`images=` too, but not tools; use `complete(..., handlers=...)` when you need tools.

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
`complete()`. Without `handlers` you get a single turn: the model may ask for tools, but nothing
runs them.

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
fields, so anything you can set in `.env` also works as a flag.

```bash
.venv/bin/python cli/run_agent.py --llm-agent-goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
.venv/bin/python cli/run_agent.py --llm-agent-interactive true
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create a product CRUD API" --llm-agent-plan-mode auto
```

- **Plan.** `--llm-agent-plan-mode only` writes a plan and stops; `auto` plans, then executes;
  `existing` runs the plan already on disk. Progress lives in a write-protected state file.
- **Resume.** `--resume` continues the latest task with its plan and progress. `--task-id <id>`
  picks a specific one, and `--replan` rewrites the plan instead of reusing it.
- **Review.** `--review-only` audits a finished task without running the goal. With
  `LLM_AGENT_TASK_REVIEWER_MODE=review|fix`, a read-only reviewer checks the ticks and, in `fix`
  mode, hands unfinished work back to the executor.
- **Memory.** `web_fetch` saves payloads as evidence, `task_working_notes` records findings for
  this task, `global_memory_remember` / `global_memory_recall` keep durable cross-run facts, and
  `investigate` delegates a narrow question to a read-only sub-agent.
- **Vision.** `describe_image` sends a workspace path or an http(s) URL to the vision model and
  returns a description. Point `LLM_AGENT_VISION_*` at a multimodal endpoint.

The internals (compaction, guards, the file sandbox, the review loop) are in `AGENTS.md`. Common
commands are collected in [`commands.md`](commands.md).

## Web interface

**Mel-harness** pairs a FastAPI + SSE server (`web/`) with a React SPA (`webui/`). Start a run,
watch its live status and transcript, pause/resume/stop it, inject messages, resume or delete past
tasks, and read a task's merged conversation across runs in Markdown with collapsible tool cards.
The UI also provides light/dark themes, a task sidebar, a run-log modal with a run picker, a
full-page Settings editor (`.web-settings.json` overlay), a Dependencies page (offline probe plus
whitelisted installs) and a health page.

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

UI pieces:

- **Status strip** — hydrated from `GET /api/tasks/{id}/status` when no worker is live (status,
  elapsed, turns, tokens, plan steps).
- **Plan mode & cards** — the mode chip offers `off | only | auto` (`only`/`auto` revise an existing
  plan); interactive planning adds a clarifying-questions card. Each run's planning outcome renders
  as one card (optional summary, collapsed full plan, drafts hidden; `LLM_AGENT_PLAN_SUMMARY=true`).
- **Plan panel** — the plan as Markdown with its step checklist, updated as ticks move.
- **Approval card** — risk, purpose, narration and reviewer justification; **Approve** / **Deny**
  post to the run's approval endpoint.
- **Context panel** — provider-measured usage (`provider` vs `estimate`) and last compaction detail.
- **Workspace panel** — read-only workspace and `.task/` evidence browser with byte-for-byte
  download.
- **Task reviewer** — `LLM_AGENT_TASK_REVIEWER_MODE=review|fix` audits after a run, plan or not.
  Its own turns stream into the chat under a reviewer caption, and its final assessment is one
  labelled block; the evidence prompt stays hidden.
- **Notices & overrides** — internal prompts render as centered warnings; the mode chip shows the
  effective non-off exec/plan/reviewer modes (override or Settings default) and overrides them for
  later runs until you clear it (persisted in this browser), and the task menu adds replan and
  review-only for one worker without touching `.env`.
- **Display toggles** — show tool calls (on by default), tool arguments and tool results, persisted
  per browser; every agent message carries a copy button for its raw markdown.
- **File attachments** — the composer takes files through the paperclip, drag-and-drop or
  clipboard paste. Each file uploads immediately, the user turn names the saved files under
  `.task/uploads/`, and the agent reads them with the existing file tools (images via
  `describe_image`). Size and count caps come from `WEB_UPLOAD_MAX_BYTES` (default 32 MiB per
  file) and `WEB_UPLOAD_MAX_FILES` (default 10 per message).

## Results

`complete()` returns an `LLMResult`:

- `text`, `tool_calls`, `finish_reason` — what the model said, and why it stopped.
- `usage`, `latency_ms`, `elapsed_ms`, `cumulative_usage` — tokens and wall clock. For a tool run,
  `elapsed_ms` covers every loop and `cumulative_usage` adds them up.
- `iterations`, `tool_calls_made`, `compactions` — what the loop did.
- `thinking`, `thinking_tokens`, `thinking_tokens_estimated` — reasoning text and its count. The
  count is a tokenizer estimate unless the provider reports one; llama.cpp reports exact reasoning
  tokens only when you stream with `stream_options={"include_usage": True}`.
- `prefill_tokens_per_second`, `decode_tokens_per_second` — llama.cpp's timing block.
- `messages` — the transcript, when a tool loop ran.
- `raw` — the untouched litellm response.

## Errors

litellm exceptions are translated once, in `client/llm_client.py`. Everything derives from
`LLMError` and keeps the original on `.original`: `LLMAuthError`, `LLMRateLimitError`,
`LLMTimeoutError`, `LLMConnectionError`, `LLMContextLengthError`, `LLMRequestError`,
`LLMImageError`, and `LLMToolLoopError` (which carries the partial transcript when a guard stops a
run). Only transient failures are retried; auth, context and bad-request errors fail on the first
attempt.

## Logging

CLI entry points configure logging; the library never calls `basicConfig`. Output goes to the
terminal and to `logs/agent-YYYY-MM-DD.log`, rotated at 5 MiB with 5 backups.

`LOG_LEVEL` sets the console and `LOG_FILE_LEVEL` the file, so `--log-level warning` quiets the
terminal without losing the run record. Set `LOG_DIR=` empty to disable the file. Every turn is
bracketed by a run header and footer with the run id, prompt, status, elapsed time and token
totals. `LOG_PAYLOADS=true` with `DEBUG` adds full payloads, with the API key and image data URLs
redacted.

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
and the deny policy are in `AGENTS.md`.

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

## Notifications

The agent can post a desktop notification (`desktop-notifier`, via D-Bus/notification center on
Linux and `NSUserNotification` on macOS) and send the same events to Telegram, at four moments:

- **Command approval needed** — a `manual`/`review`/`permissive` exec prompt that needs you; the
  notice carries only risk and purpose, never the command text.
- **Approved without review** — rear-view for `permissive` mode when a timeout meant "yes".
- **Run completed / failed** — one outcome notice per run with task id, elapsed time, and for a
  completed run a short summary (≤300 words) written by one dedicated, tools-free summariser call
  that never enters the task's conversation. Failures carry the error. Approval,
  rear-view and failure notices are critical so they survive quiet modes.

Settings:

```dotenv
NOTIFY_ENABLED=auto        # auto | on | off (auto skips headless/CI)
NOTIFY_EVENTS=approval,approval_silent,failure,completion   # subset to deliver
NOTIFY_MIN_SECONDS=60      # skip completion notices for shorter runs; failures always notify
```

`auto` is the default: it notifies only when a desktop environment is detected (not under `CI`,
and on Linux one of `DBUS_SESSION_BUS_ADDRESS`, `DISPLAY` or `WAYLAND_DISPLAY` must be set), so
headless runs stay silent. A broken notifier disables the channel with one warning — never a
failed run. On macOS an unsigned checkout may need "Allow notifications" for its Python
interpreter once.

### Telegram channel and file delivery

A bot token plus a chat id fans the same events out over Telegram. The channel ignores
headless-desktop detection — it delivers even with `NOTIFY_ENABLED=auto` on a server — while
`NOTIFY_ENABLED=off`, `NOTIFY_EVENTS` and `NOTIFY_MIN_SECONDS` still apply:

```dotenv
TELEGRAM_BOT_TOKEN=         # from @BotFather; blank disables the channel
TELEGRAM_CHAT_ID=           # chat that receives notifications
TELEGRAM_FILE_CHAT_ID=      # chat for sent files; falls back to TELEGRAM_CHAT_ID
TELEGRAM_MAX_SENDS=5        # per-run cap on send_file_to_user calls
```

With a token and chat configured, the executor also gets `send_file_to_user(path, caption)`: when
you explicitly ask for a file, it uploads that workspace or `.task/` file to Telegram in one call,
subject to the sandbox rules (any host path in `full` mode), a 48 MiB cap and the per-run
`TELEGRAM_MAX_SENDS` budget. Bot tokens are never logged or included in error messages; upload
failures come back to the model as tool errors, never raised.

### Web UI notifications

Runs started from the web UI send the same completion/failure outcome over Telegram (with the same
summary), but never raise desktop pop-ups — the browser tab is the local surface. The SPA also
offers opt-in in-browser notifications (side menu → **Browser notifications**): once enabled and
the browser permission granted, a notification appears when a watched run finishes while the tab
is hidden. `NOTIFY_ENABLED=off` stays the global kill switch for Telegram too.

## Project layout

```text
main.py        # launcher: delegates to cli/demo.py
core/          # settings, errors, logging, run banners, metrics, text helpers
client/        # the only package that imports litellm (client, tool loop, images)
agents/        # Agent, ChatSession, planner, reviewers, task stores
tools/         # web, memory, investigate, files/ (sandbox), execution/ (shell)
cli/           # entry points: run_agent, demo, eval_agent, smoke_agent
scripts/       # manual maintenance tools (memory_cli.py)
demo/          # demo runners and rendering
web/           # FastAPI API + SSE server (one subprocess worker per run)
webui/         # React SPA (Vite, TypeScript)
tests/         # unittest suite, fully mocked
commands.md    # copy-paste command cheat sheet
```

`AGENTS.md` has the full architecture map, placement rules and invariants.

## Development

```bash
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

`--llm-images` takes a JSON list because image sources can contain commas. The smoke test runs two
live turns and stays out of `unittest`, so the suite never touches the network. VS Code tasks
mirror these commands.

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
- **`write_file` refuses an existing file** — pass `overwrite=true`, or use `edit_file`
  (anchored `old_string`/`new_string`).
- **`web_search` / `web_fetch` are missing** — a blank endpoint withdraws the tool. Set
  `WEB_SEARCH_URL` and `WEB_FETCH_URL`.
- **Image download returns 403** — the host blocks the default User-Agent; set `IMAGE_USER_AGENT`.
- **`tenacity import failed`** — litellm imports it lazily and no longer declares it; keep it
  pinned while `NUM_RETRIES > 0`.
- **Pillow install fails** — 13.x needs Python 3.11; the pin is `pillow~=12.3` for this 3.10 venv.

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

Python 3.10+. Any litellm provider. Node 20+ for the browser tools and the web UI build.

## Getting started

```bash
git clone <repository-url> && cd mel-harness
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # set MODEL_NAME, plus API_BASE / API_KEY for a local server
```

`make setup` is the one-command install path for everything above: it also copies `.env.example` to
`.env` when missing, builds the web UI, and installs the browser engines and the Cua Driver. Then
`make web` starts the web interface (building the SPA first if it is missing). A fresh install shows
a short "Finish setting up" banner in the UI that links to Settings and the Dependencies page.

The test suite is mocked end to end, so you can check the wiring before trusting an endpoint:

```bash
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
| `LLM_AGENT_PLAN_MODE` | `off` | `off`, `only`, `auto` (plus `existing` via env/CLI); `only`/`auto` also revise an existing task's plan from the conversation and new goal |
| `LLM_AGENT_PLAN_INTERACTIVE` | `true` | ask clarifying questions after the planner drafts/revises a plan (web card or TTY prompt) and replan once with the answers |
| `LLM_AGENT_PLAN_HISTORY_CHARS` | `24000` | prior conversation characters shown to the planner when revising a plan on an existing task |
| `LLM_AGENT_TOOL_DISABLED` | empty | comma-separated tools disabled on every run (`job`, `browser_explore`, …); not built, not offered, no prompt text |
| `LLM_AGENT_TOOL_DENY` | empty | comma-separated tools removed for this run only |
| `LLM_AGENT_TOOL_ONLY` | empty | comma-separated allow-list for this run; can only narrow, never widen |
| `MAX_AGENT_LOOP` | `500` | assistant turns before the run is stopped |

`.env.example` annotates every other key.

### Access mode

`full` is the default and drops the file sandbox (`--full` is the short flag): absolute paths, `..`
and symlinks anywhere are accepted, and the workspace becomes `~/mel-workspace`. The planner, task
reviewer, investigator and command reviewer read the whole filesystem too, though their roles stay
read-only. `limited` puts every file tool back inside the workspace and the task's `.task/`
storage. In both modes `sudo`, `doas`, `pkexec` and `su` are refused, and the harness itself
(`LLM_AGENT_DIR`: `tasks/`, journal, task memory, global memory) stays in its own container.
Switching modes never migrates existing tasks.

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

### Global memory

The executor also keeps a durable, cross-run memory in a local ChromaDB collection
(`LLM_AGENT_DIR/global-memory`). Two tools manage it: `global_memory_remember` saves, updates or
forgets durable facts (user preferences, environment facts, reusable lessons), and
`global_memory_recall` returns only the records semantically relevant to a query. It is separate
from `task_working_notes`, which is scoped to the current task. The planner and task reviewer may
recall from it; only the executor may write.

Embeddings default to `local` (`LLM_AGENT_GLOBAL_MEMORY_EMBEDDING_FUNCTION=local`): Chroma's
bundled all-MiniLM-L6-v2 ONNX model on CPU, no API call — the first use downloads the model once.
Set `openai`, `ollama` or `huggingface` (plus `LLM_AGENT_GLOBAL_MEMORY_EMBEDDING_MODEL`) to use
another embedding function. `LLM_AGENT_GLOBAL_MEMORY_RECALL_K`,
`LLM_AGENT_GLOBAL_MEMORY_RECALL_MAX_CHARS`, `LLM_AGENT_GLOBAL_MEMORY_CONTENT_MAX_CHARS` and
`LLM_AGENT_GLOBAL_MEMORY_DEDUPE_THRESHOLD` tune retrieval and storage.

Browse and edit the store manually with `scripts/memory_cli.py`:

```bash
.venv/bin/python scripts/memory_cli.py list [--kind KIND] [--limit N] [--json]
.venv/bin/python scripts/memory_cli.py get <id> [--json]
.venv/bin/python scripts/memory_cli.py recall "user preferences" [--k N]
.venv/bin/python scripts/memory_cli.py add "fact to remember" --kind note
.venv/bin/python scripts/memory_cli.py update <id> "corrected fact" [--kind KIND]
.venv/bin/python scripts/memory_cli.py delete <id>
```

It reads the same settings from `.env` / the environment (`LLM_AGENT_DIR`, embedding settings), so
set `LLM_AGENT_DIR` to inspect another store. `add` and `update` accept `-` to read the content from
stdin.

### Skills

The agent can reuse a library of durable skills: self-contained folders under
`LLM_AGENT_DIR/skills/` (`LLM_AGENT_SKILLS_DIR`), each with a `SKILL.md` carrying a small
`name:`/`description:` frontmatter plus any `scripts/` and `references/` files the procedure needs.
Skills are for repeatable procedures — they are not a task journal. Hand-written folders are picked
up automatically; nothing needs registration. The library is on by default
(`LLM_AGENT_SKILLS=true`; set `false` to disable it). The embedding index lives beside the library
at `LLM_AGENT_DIR/skills-index/` — never inside it, so the library holds only skill folders; a
legacy in-root `.index/` directory is migrated out on first open.

Two tools expose it. `skills(list|search|read)` is read-only and offered to the executor, planner
and task reviewer: search runs a hybrid text + embedding query and read returns a bounded window of
one file from a skill's folder. Every skill entry carries its absolute `skill_dir`, which the
executor substitutes for the `<skill_dir>` placeholder in a SKILL.md command to run bundled scripts
without searching the filesystem. `save_skill` is executor-only and delegation-shaped — its handler
runs a dedicated skill-author sub-agent that writes the skill, bundles reusable scripts and **tests
them** (the author's `exec_command` inherits the run's `LLM_AGENT_EXEC_MODE`, confined to the skills
directory) before reporting back. The author's file-tools root is the library itself: a skill is
written as `<name>/SKILL.md`, never under a `skills/` wrapper, and dot-prefixed directories are
off-limits. After the author returns, `save_skill` verifies the library against a before/after scan
and adds a `summary` (what was created/updated), `changes`, the author's `feedback`, and a `hint`
when the library did not change or a layout problem (nested folder, stray entry, name mismatch) is
found. The executor is told to reach for `save_skill` only when it just completed
a procedure likely to occur or be asked again — never for one-off work. `LLM_AGENT_SKILL_CREATION=off`
drops `save_skill` and keeps only the read-only side. Recall and dedupe are tuned with
`LLM_AGENT_SKILL_RECALL_K`, `LLM_AGENT_SKILL_RECALL_MAX_CHARS`, `LLM_AGENT_SKILL_DEDUPE_THRESHOLD`
and the author's turn budget with `LLM_AGENT_SKILL_AUTHOR_MAX_LOOP` (default 30).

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
- **Memory.** `web_fetch` saves every payload as evidence, `task_working_notes` records findings
  for this task, `global_memory_remember` / `global_memory_recall` keep durable cross-run facts,
  and `investigate` delegates a narrow question to a read-only sub-agent.
- **Vision.** `describe_image` sends a workspace path or an http(s) URL to the vision model and
  returns a description. Point `LLM_AGENT_VISION_*` at a multimodal endpoint.

The internals (compaction, guards, the file sandbox, the review loop) are in `AGENTS.md`. Common
commands are collected in [`commands.md`](commands.md).

## Web interface

The web app is called **Mel-harness**. A FastAPI + SSE web app (`web/`) and a React SPA
(`webui/`) wrap the agent run: start a run, watch its live status and transcript, pause /
resume / stop it, inject messages mid-run, resume past tasks, delete them, and read back any
task's full merged conversation across runs with markdown rendering and collapsible tool cards
(args/results hidden by default, toggles persisted). Light and dark themes; a paginated task
sidebar; a logs modal that streams the live run and keeps every past run's persisted log behind a
run picker (`GET /api/tasks/{id}/runs`); an editable full-page Settings (category nav, Essential /
Advanced toggle, search, deep links, per-field help and option explanations) backed by a
`.web-settings.json` overlay; a Dependencies page (`GET /api/dependencies`) reporting an offline
probe of runtimes, packages and endpoints with a few whitelisted one-click installs; and a health
page reporting the resolved server config.

```bash
make web                             # build the SPA if missing, then run the server
.venv/bin/python -m web.app          # serves the API + the built SPA on http://0.0.0.0:8300
npm --prefix webui install           # first time only
npm --prefix webui run build         # build the SPA into webui/dist
npm --prefix webui run dev           # Vite dev server with /api proxied to :8300
npm --prefix webui test              # Vitest unit tests
npm --prefix webui run test:e2e      # Playwright e2e against a mock server (no live model)
```

The server binds **all interfaces** by default (`WEB_HOST=0.0.0.0`), so the UI is reachable from
other machines on the network; set `WEB_AUTH_TOKEN` when doing so (the server logs a warning while
it is open), or `WEB_HOST=127.0.0.1` for localhost only.

Each run executes in its own subprocess worker and streams a versioned event schema (v3, parity
enforced by `tests/test_web_events_parity.py`) over SSE; the worker exits when the run finishes,
so no process outlives its run. Settings are editable in the UI (`GET`/`PATCH /api/settings`) and
persist in a `.web-settings.json` overlay in the agent dir (gitignored); secrets are never sent
back to the browser and appear as "(set)". `GET /api/health` reports the resolved server
configuration plus whether a model endpoint looks configured. The Dependencies page runs nothing
you type: `POST /api/dependencies/actions/{id}` starts one of a fixed server-side whitelist (a pip
install, two browser installs, nothing else), one job at a time with a bounded output tail.
Configure the server with `WEB_HOST`, `WEB_PORT` and `WEB_AUTH_TOKEN`.

What the UI does with the run:

- **Immediate user messages** — a sent message renders at once as an optimistic bubble; it is
  replaced when the server transcript carries it.
- **Status strip** — survives switching tasks: with no live worker it is hydrated from
  `GET /api/tasks/{id}/status` (latest run status, elapsed, turns, tokens, plan steps).
- **Plan mode** — the mode chip offers `off | only | auto`; `only`/`auto` also revise an existing
  task's plan in place from the prior conversation and the new goal. Interactive planning shows a
  **plan-questions card** in the chat (`plan_questions` events + `POST /api/runs/{worker}/plan-answers`)
  so the planner can ask clarifying questions before the plan is final.
- **Planning summary** — opt-in with `LLM_AGENT_PLAN_SUMMARY=true` (off by default). Once the final
  plan exists (after any interactive refinement — never for the draft before the questions), the
  planner model is asked in a fresh tool-less call for a concise summary of the planning (all steps,
  key decisions, limits and risks); the result is journaled and printed by the CLI. A failed or
  empty summary is logged and skipped.
- **One merged plan card** — the chat renders each run's planning outcome as a single card: the
  summary leads when it exists, the full plan stays collapsed behind a *full plan* disclosure, and
  superseded drafts are hidden (journal entries carry `meta.attempt` and `meta.final` so drafts and
  refinements resolve to one card). A summary without a plan document falls back to the standalone
  planning-summary card.
- **Internal notices** — tool-loop guards and other internal system prompts render as a centered
  warning card rather than a right-aligned user bubble.

While a run is watched the console also shows:

- **Plan panel** — the task's plan document rendered as Markdown with its step checklist
  (`GET /api/tasks/{id}/plan`), refreshed whenever a tick or phase moves.
- **Approval card** — when a run pauses for a command approval, the card shows risk, purpose,
  narration and the reviewer's justification; **Approve** / **Deny** post to
  `POST /api/runs/{worker}/approvals` and the card closes on the resolved marker event.
- **Plan questions card** — the planner's clarifying questions with proposed (recommended)
  answers and an optional custom answer; submitting refines the plan and closes the card on the
  resolved marker event. A timeout accepts the recommended answers.
- **Task reviewer** — with `LLM_AGENT_TASK_REVIEWER_MODE=review|fix` the post-run audit works
  whether or not the task has a plan: with a plan it verifies the checklist, without one it reviews
  the work against the goal and the transcript.
- **Context panel** — the provider-measured context usage bar (tokens / limit, `provider` vs
  `estimate`) and the last compaction's before → after detail.
- **Workspace panel** — a read-only browser over the shared workspace and `.task/` evidence
  (`GET /api/tasks/{id}/files`, `GET /api/tasks/{id}/file`), with a download action per file
  (`GET /api/tasks/{id}/download`) that serves any file — binary included — byte-for-byte.

The start panel carries **per-run autonomy overrides** (exec mode, plan mode, task reviewer mode,
replan, review-only) that are validated server-side and applied to that one worker without
touching the server's `.env`. `GET /api/settings` reports the full resolved configuration — the
expanded snapshot covers behaviour limits, tool policy, task dirs and logging; secrets stay
booleans (`api_key_set`, `web_auth_token_set`).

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
terminal and to `logs/agent-YYYY-MM-DD.log`, rotated at 5 MiB with 5 backups.

`LOG_LEVEL` sets the console, `LOG_FILE_LEVEL` the file, so `--log-level warning` quiets the
terminal without losing the run record. Set `LOG_DIR=` empty to disable the file. Every turn is
bracketed by a run header and footer carrying the run id, prompt, status, elapsed time and token
totals. `LOG_PAYLOADS=true` with `DEBUG` adds full payloads, with the API key and image data URLs
redacted.

## Browser tools

Two paths, for different jobs.

**`browser_fetch`** fetches one page with Python Playwright when plain `web_fetch` gets blocked.
The package is in `requirements.txt`; the browser binary is not:

```bash
.venv/bin/python -m playwright install chromium
```

**`browser_explore`** drives the `@playwright/mcp` server and is on by default. It needs Node 20+,
`npx` and its own Chromium:

```bash
npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

The default command is `npx --yes @playwright/mcp@0.0.86 --browser chromium`. Override
`BROWSER_MCP_COMMAND` to pin another server, or set it empty to drop the tool. The
`--browser chromium` flag is not optional: the server otherwise uses the system Chrome channel. If
`npx` is missing you get one warning and no tool, not a failed run.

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

## Computer tools

**`computer_use`** drives the desktop through the [Cua Driver](https://cua.ai/docs/cua-driver)
MCP server and is opt-in: set `COMPUTER_MCP_COMMAND=cua-driver mcp` (empty disables it).
It needs a real desktop session (macOS 14+, Windows 10/11, or a 64-bit Linux desktop with
X11/XWayland + AT-SPI 2). Install with:

```bash
make cua            # or: /bin/bash -c "$(curl -fsSL https://cua.ai/driver/install.sh)" && cua-driver permissions grant
make doctor         # confirm the driver sees your apps (cua-driver doctor)
```

The executor sees a single `computer_use(objective, context)`. The raw Cua tools stay in a
sub-agent behind a deny-by-default allow-list, and its screenshots are described by the same
decoupled vision model as `browser_explore` (`LLM_AGENT_VISION_*`); point the sub-agent at its
own model with `LLM_AGENT_COMPUTER_*`. A missing `cua-driver` logs one warning and no tool, not
a failed run.

## Notifications

The agent can pop a desktop notification (`desktop-notifier`, via D-Bus/notification center on
Linux, `NSUserNotification` on macOS) and send the same events to a Telegram chat; at four moments:

- **Command approval needed** — a `manual`/`review`/`permissive` exec prompt that needs you; the
  notice carries only the risk level and purpose, never the command text.
- **Approved without review** — rear-view for `permissive` mode when a timeout meant "yes".
- **Run completed / failed** — one outcome notice per run: task id, elapsed time, and for a
  completed run a short executor-written summary (≤300 words) of what was done and the key steps;
  failures carry the error instead. Approval, rear-view and failure notices are marked critical so
  they survive quiet modes.

Settings:

```dotenv
NOTIFY_ENABLED=auto        # auto | on | off (auto skips headless/CI)
NOTIFY_EVENTS=approval,approval_silent,failure,completion   # subset to deliver
NOTIFY_MIN_SECONDS=60      # skip the completion notice for runs under this long; failures always notify
```

`auto` is the default: it notices only when a desktop environment is detected (not under `CI`, and
on Linux one of `DBUS_SESSION_BUS_ADDRESS`/`DISPLAY`/`WAYLAND_DISPLAY` must be set), so headless
runs stay silent. A broken desktop notifier disables the channel with one warning — never a failed
run. On macOS an unsigned checkout may need "Allow notifications" for its Python interpreter once.

### Telegram channel and file delivery

Set a bot token plus a chat id to fan the same notification events out over Telegram. The channel
ignores headless-desktop detection — a configured bot delivers even with `NOTIFY_ENABLED=auto` on
a server — while `NOTIFY_ENABLED=off`, `NOTIFY_EVENTS` and the completion `NOTIFY_MIN_SECONDS`
gate still apply:

```dotenv
TELEGRAM_BOT_TOKEN=         # from @BotFather; blank (default) disables the channel
TELEGRAM_CHAT_ID=           # chat that receives notifications
TELEGRAM_FILE_CHAT_ID=      # chat for sent files; falls back to TELEGRAM_CHAT_ID
TELEGRAM_MAX_SENDS=5        # per-run cap on send_file_to_user calls
```

With a token and chat configured, the executor also gets a `send_file_to_user(path, caption)`
tool: when — and only when — you explicitly ask for a file, it uploads that workspace (or `.task/`)
file to Telegram in one call, subject to the shared sandbox rules (in `full` access mode any host
path is allowed), a 48 MiB cap, and the per-run `TELEGRAM_MAX_SENDS` budget. Bot tokens are never
logged or included in error messages; upload failures are returned to the model as tool errors,
never raised.

## Project layout

```text
main.py        # launcher: delegates to cli/demo.py
core/          # settings, errors, logging, run banners, metrics, text helpers
client/        # the only package that imports litellm (client, tool loop, images)
agents/        # Agent, ChatSession, planner, reviewers, task stores
tools/         # web, task + global memory, investigate, files/ (sandbox), execution/ (shell)
cli/           # entry points: run_agent, demo, eval_agent, smoke_agent
scripts/       # manual maintenance tools (memory_cli.py)
demo/          # demo runners and rendering
tests/         # unittest suite, fully mocked
commands.md    # copy-paste command cheat sheet
```

`AGENTS.md` has the full architecture map, the placement rules and the invariants.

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

`--llm-images` takes a JSON list because image sources can contain commas.

The smoke test runs two live turns and stays out of `unittest`, so the suite never touches the
network. VS Code tasks mirror these commands.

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

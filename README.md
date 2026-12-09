# mel-harness

mel-harness is a synchronous agent harness built on top of
[`litellm`](https://docs.litellm.ai/). At its core is a small, predictable client for chat, vision
and tool calling; around it sits everything needed to run a model as an agent — persistent
sessions, planning, task and command review, sandboxed file tools, authorized shell execution,
web search and fetch, working memory, evidence and an execution journal.

The client layer stays deliberately thin. `LLMClient.complete()` and `.stream()` give you one API,
layered defaults, a normalized thinking toggle, images turned into data URLs, results with timing
and token metrics, structured logging and a typed error hierarchy — and callers never import
litellm.

On top of it, `agents/` adds `Agent`, `ChatSession`, the planner and reviewers with per-task
storage, and `cli/run_agent.py` runs a goal or an interactive session from the terminal. The CLI
is the worked example; the library underneath is what you import. It is developed against a local
`llama.cpp` / `llama-server` endpoint but works with any provider litellm supports.

## What you get

- One entry point for chat, images and tool loops; streaming yields deltas. Callers never import litellm.
- Defaults layer predictably: call argument → `Settings` default → hardcoded fallback.
- `thinking=True/False` works across llama.cpp, Anthropic/Gemini and OpenAI.
- Images from a path, URL or data URL are fetched, EXIF-corrected, resized and re-encoded.
- Every result reports latency, tokens, provider speed and thinking-token counts.
- The tool loop is guarded against runaway turns, repeated calls and stagnation, and an abort keeps the partial transcript.
- A full agent harness: persistent sessions, planning, task and command review, sandboxed file and web tools, authorized shell execution, memory, evidence and a journal.

## Requirements

- Python 3.10 or newer.
- A provider litellm supports — local `llama.cpp` / vLLM, OpenAI, Anthropic, and the rest.
- Node.js 20+ (optional; enables the default `browser_explore` tool — see
  [Browser tools](#browser-tools)).

## Quick start

```bash
git clone <repository-url> && cd mel-harness
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # set at least MODEL_NAME (and API_BASE / API_KEY)
```

Check the wiring before pointing it at a model. The unit suite is fully mocked and makes no
network calls:

```bash
.venv/bin/python -m unittest discover -s tests -q
```

Then talk to the configured endpoint:

```bash
.venv/bin/python main.py --llm-prompt "What time is it?"
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create notes.txt containing hello, then read it back."
```

The first command is the chat demo. The second runs one agent goal against the shared workspace
(`LLM_AGENT_WORKSPACE`; default `.agent-dir/shared-workspace` in limited mode and `~/mel-workspace`
in full mode, created on demand). Every `Settings` field is also a CLI flag, so `--help` on any
entry point lists the options.

## Browser tools

Two independent browser paths:

- **`browser_fetch`** — one page fetch through Python Playwright, used when plain `web_fetch` is
  blocked. The package is in `requirements.txt`, but the browser binary is not. Install it once:

  ```bash
  .venv/bin/python -m playwright install chromium
  ```

- **`browser_explore`** — interactive browsing and testing through the `@playwright/mcp` server.
  It is **enabled by default** and needs Node.js 20+, `npx`, and its own Chromium:

  ```bash
  npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
  ```

  The default `BROWSER_MCP_COMMAND` is
  `npx --yes @playwright/mcp@0.0.86 --browser chromium`; set `BROWSER_MCP_COMMAND=` (empty) to
  disable the tool, or override the command to pin another server. `--browser chromium` is
  required: `@playwright/mcp` defaults to the system Chrome channel. If `npx` is not on `PATH`,
  the tool is left out with one warning instead of failing the run.
  The executor gets one `browser_explore(objective, url, context)` tool; the ~25 MCP tools and
  the screenshot review live in a sub-agent, so their output never enters the executor's context.
  By default (`LLM_AGENT_BROWSER_AUTO_DESCRIBE=true`) every `browser_take_screenshot` call also
  runs the vision reviewer: the sub-agent passes a required `purpose` (and optional `context`) and
  gets back the screenshot's evidence path plus its description in one call, so the separate
  `describe_image` tool is not offered to it. Set it to `false` to keep the two steps separate.
  `LLM_AGENT_BROWSER_MAX_LOOP` (20) and `LLM_AGENT_BROWSER_MAX_CALLS` (15) budget the browser
  sub-agent independently of the generic sub-agent. Each delegation logs a
  `browser delegation started` / `browser delegation done` line (screenshots, descriptions,
  elapsed), and the server's stale `.playwright-mcp` scratch directory is cleared at run start.
  The console also shows one concise start line (the objective) and one completion line
  (duration, tool calls, screenshots, stop reason) per delegation.

  Screenshot verification needs a multimodal vision endpoint:

  ```dotenv
  LLM_AGENT_VISION_MODEL=openai/<model>
  LLM_AGENT_VISION_API_BASE=http://<host>:<port>/v1
  LLM_AGENT_VISION_API_KEY=<key>
  ```

  Without it, `describe_image` falls back to the base model and fails when it is given an image.

## Configuration

Settings come from `Settings` (`core/config.py`) in this order: **keyword → environment variable →
`.env` → field default**. Names are case-insensitive, and every value is also a `--kebab-case` CLI
flag (`--model-name openai/gemma4-e4b`). `MODEL_NAME` must include a provider prefix unless litellm
already maps the name.

The most useful settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_NAME` | `gpt-4` | litellm model id, with provider prefix when needed |
| `API_BASE` | unset → `LLM_HOST` | OpenAI-compatible base URL (local servers usually need `/v1`) |
| `API_KEY` | `none` | Provider key; `none` is fine for local servers |
| `MAX_AGENT_LOOP` | `500` | Hard stop after this many assistant turns in a run |
| `LLM_AGENT_ACCESS_MODE` | `full` | `limited` (sandboxed) or `full` (whole filesystem, the default) |
| `LLM_AGENT_DIR` | `.agent-dir` | Container for the shared workspace and per-task state |
| `LLM_AGENT_WORKSPACE` | mode default | `.agent-dir/shared-workspace` in limited mode, `~/mel-workspace` in full mode |
| `LLM_AGENT_EXEC_MODE` | `review` | `disabled`, `manual`, `review`, `permissive` or `dangerous`; `review` in both limited and full mode |
| `LLM_AGENT_PLAN_MODE` | `off` | `off`, `only`, `auto` or `existing` planning |
| `LOG_LEVEL` | `INFO` | Console log level |
| `LOG_FILE_LEVEL` | `INFO` | File log level (independent of the console) |

That is a fraction of the surface. `.env.example` is the annotated list of every setting, and each
one is also available as a CLI flag.

### Full-access mode

`LLM_AGENT_ACCESS_MODE=full` (or `--full`) removes the file-tool sandbox: paths may be absolute,
`..` and symlinks anywhere are accepted, and the default workspace becomes `~/mel-workspace`. The
planner, task reviewer, investigator and command reviewer also read the whole filesystem (their
roles stay read-only). `sudo`/`doas`/`pkexec`/`su` are refused in every mode, and the task harness
(`LLM_AGENT_DIR`: `tasks/`, journal, memory) still lives under its own container. `exec_command`
defaults to `review` (in both access modes): the command reviewer auto-approves SAFE commands,
asks for MEDIUM ones and rejects RISKY ones. `permissive` goes further — it also auto-approves
MEDIUM and runs a RISKY command nobody answered for. Switching modes does not migrate existing
tasks. `full` is the default; `limited` restores the original sandboxed behavior exactly.

## Usage

### Chat

`complete()` takes either a prompt string or a message list:

```python
from core.config import Settings
from client.llm_client import LLMClient

client = LLMClient(Settings())

result = client.complete("Explain vector databases in 3 bullets", system="Be concise", temperature=0.2)
print(result.text, result.latency_ms, result.usage)
```

`system=` only works with a prompt string. With a message list, add a `{"role": "system", ...}`
message instead.

Thinking is a per-call toggle: `thinking=True` sets llama.cpp/vLLM's `enable_thinking`, a dict
becomes native `thinking` (Anthropic/Gemini), and `thinking="high"` maps to OpenAI's
`reasoning_effort`. A caller `extra_body` still wins on a deep merge.

### Images

```python
result = client.complete(
    "What is in these pictures?",
    images=["https://example.com/cat.jpg", "./receipt.png"],
)
```

Each source is downloaded with browser-like headers, EXIF-corrected, scaled to at most
`IMAGE_MAX_SIDE`, and re-encoded as a data URL — PNG when the source has transparency, JPEG
otherwise. Images attach to a trailing `user` message.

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

`stream()` is a generator — nothing is sent until you iterate. It also accepts a prompt string and
`images=`, but not tool schemas; use `complete(..., handlers=...)` for tools.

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

print(result.text)                       # final answer
print(result.iterations, result.tool_calls_made)
```

Every declared tool needs a handler, checked up front. Tool failures — bad JSON, unknown names,
handler exceptions — come back to the model as tool error messages instead of raising. Omitting
`handlers` keeps a single turn: the model may return `tool_calls`, but nothing runs them.

### Agents

`agents.ChatSession` adds conversational persistence on top of `complete()`: one agent turn per
user message, with history kept across turns.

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

`RunResult.status` is `COMPLETED`, `FAILED` (provider error, history unchanged) or `ABORTED` (a
hard guard tripped; the partial transcript is kept so the model sees its failed attempt next turn).
`ChatSession.reset()` drops the conversation back to the system message.

## Running the agent

`cli/run_agent.py` gives the agent a goal, or starts an interactive session. Its arguments are
`Settings` fields, so anything accepted there also works as an environment variable or `.env` entry.

```bash
.venv/bin/python cli/run_agent.py --llm-agent-goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
.venv/bin/python cli/run_agent.py --llm-agent-interactive true
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create a product CRUD API" --llm-agent-plan-mode auto
```

Useful behaviours:

- **Planning.** `--llm-agent-plan-mode only` writes a Markdown plan and stops; `auto` plans then
  executes; `existing` runs the plan already on disk. The executor ticks a write-protected state
  file as it goes.
- **Resume.** `--resume` continues the latest task and reuses its plan and state; `--task-id <id>`
  targets a specific task (it implies resume). `--replan` regenerates the plan instead of reusing it.
- **Review.** `--review-only` audits an existing task without running the goal; with
  `LLM_AGENT_TASK_REVIEWER_MODE=review|fix` a read-only reviewer verifies the ticks and, in `fix`
  mode, feeds unfinished work back to the executor. The console prints a `task review … verifying`
  line when it starts and a `task review … done: N/M steps ticked` line when it finishes.
- **Shell.** `LLM_AGENT_EXEC_MODE` enables `exec_command` and the background `job` tool, by
  increasing autonomy: `manual` asks for each command, `review` auto-approves SAFE commands and
  rejects RISKY ones, `permissive` also auto-approves MEDIUM and runs a RISKY command nobody
  answered for, `dangerous` skips approval and `disabled` hides the tool.
- **Working memory.** `web_fetch` persists payloads as evidence, the `memory` tool records findings,
  and `investigate` delegates a narrow question to a read-only sub-agent.
- **Vision.** `describe_image` sends workspace/.task paths or http(s) URLs to a dedicated vision
  model and returns a description; set `LLM_AGENT_VISION_MODEL`, `_API_BASE`, `_CONTEXT_TOKENS`
  and `_THINKING` to point it at a different endpoint.

These are summarized here. `AGENTS.md` documents the internals — planning, review, context
compaction, the file sandbox and command execution — in detail. For a copy-paste list of the
common run/resume/review commands, see [`commands.md`](commands.md).

## `LLMResult`

| Field | Type | Notes |
| --- | --- | --- |
| `text` | `str \| None` | Assistant content |
| `tool_calls` | `list[dict]` | OpenAI-shaped `tool_calls` |
| `finish_reason` | `str \| None` | `stop`, `length`, `tool_calls`, … |
| `usage` | `dict` | `prompt/completion/total_tokens`, provider details |
| `model` | `str` | Model echoed by the provider |
| `latency_ms` | `float` | Wall clock for the request |
| `thinking` | `str \| None` | Reasoning text when the provider returns it |
| `thinking_tokens` | `int \| None` | Provider value, or a tokenizer estimate |
| `thinking_tokens_estimated` | `bool` | `True` when the count was estimated |
| `prefill_tokens_per_second` | `float \| None` | llama.cpp `timings.prompt_per_second` |
| `decode_tokens_per_second` | `float \| None` | llama.cpp `timings.predicted_per_second` |
| `tokens_per_second` | property | Provider decode speed, else `completion_tokens / latency` |
| `messages` | `list[dict] \| None` | Transcript when a tool loop ran |
| `iterations` | `int` | Assistant turns executed (default `1`) |
| `tool_calls_made` | `int` | Tool executions performed (default `0`) |
| `compactions` | `int` | Times the conversation was compacted during the call |
| `elapsed_ms` | `float \| None` | Whole call: the request for one turn, every loop for a tool run |
| `cumulative_usage` | `dict[str, int]` | Token counters summed over every loop |
| `raw` | `Any` | Original litellm response |

Thinking tokens: providers that report `usage.completion_tokens_details.reasoning_tokens` are used
as-is. Otherwise the client tokenizes the reasoning text (the same approach litellm uses for streamed
reasoning) and flags the result as estimated. llama.cpp reports exact reasoning tokens **only when
streaming** with `stream_options={"include_usage": True}`.

## Errors

Everything litellm can raise is translated once, in `client/llm_client.py`:

| Exception | Raised for |
| --- | --- |
| `LLMAuthError` | invalid/missing credentials (never retried) |
| `LLMRateLimitError` | provider throttling |
| `LLMTimeoutError` | request timeout |
| `LLMConnectionError` | endpoint unreachable |
| `LLMContextLengthError` | prompt exceeds the context window |
| `LLMRequestError` | provider rejected the payload |
| `LLMImageError` | image source could not be read, downloaded, decoded or re-encoded |
| `LLMError` | base class / anything unmapped |
| `LLMToolLoopError` | a hard `max_agent_loop`/stagnation guard tripped (has the partial transcript) |

All of them expose `.original`, the underlying exception.

## Logging

The CLI entry points configure `logging`; the library never calls `basicConfig`. Output goes to the
terminal and to a rotating file named `logs/<prefix>-YYYY-MM-DD.log` (5 MiB, 5 backups by default).

The two sinks have independent levels: `LOG_LEVEL` drives the console and `LOG_FILE_LEVEL` the file,
so `--log-level warning` quiets the terminal without losing the run record. Set `LOG_DIR` empty to
disable file logging. Each turn is bracketed by a run header and footer carrying the run id, the
initial prompt, status, elapsed time and token totals. Previews stay at 200 characters; set
`LOG_PAYLOADS=true` with `DEBUG` for full payloads, with `api_key` and `data:` URLs redacted.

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

`AGENTS.md` carries the full architecture map, the rules for where new code belongs and the
invariants to preserve.

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v   # all tests, no network
.venv/bin/python main.py                            # chat demo
LLM_DEMO_STREAM=true .venv/bin/python main.py       # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py        # tool-calling demo
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py # vision demo
.venv/bin/python cli/run_agent.py --llm-agent-goal "goal"  # agent entry point
.venv/bin/python cli/smoke_agent.py                 # live smoke test (real endpoint)
.venv/bin/python cli/smoke_agent.py --offline       # offline wiring check
```

The chat demo accepts script arguments (the other demos ignore them):

```bash
.venv/bin/python main.py --llm-prompt "Summarise this in one sentence" \
    --llm-system-prompt "Be concise" \
    --llm-images '["https://example.com/cat.jpg", "./photo.jpg"]'
```

`--llm-images` takes a JSON list because image sources may contain commas (data URLs).

The smoke test drives `get_weather` and `get_time` through two live turns and checks that history
persists; it stays out of `unittest` so the suite remains network-free. VS Code tasks mirror the
commands above. Code agents should read `AGENTS.md` first.

## Troubleshooting

- **`LLM Provider NOT provided`** — `MODEL_NAME` needs a provider prefix: `openai/gemma4-e4b`.
- **`tenacity import failed`** — litellm imports it lazily and no longer declares it; keep it in `requirements.txt` while `NUM_RETRIES > 0`.
- **`Field required` / `Extra inputs are not permitted`** — `.env` is read relative to the current directory, and every key must map to a `Settings` field.
- **`MAX_TOOL_ITERATIONS` is rejected** — it was renamed to `MAX_AGENT_LOOP`; update existing `.env` files.
- **Unknown CLI flag terminates the app** — `cli_parse_args=True` uses a strict parser; prefer env vars.
- **File tool path rejected** — in limited mode only paths inside the workspace or `.task/` are allowed; absolute paths, `..` and escaping symlinks are refused. Set `LLM_AGENT_ACCESS_MODE=full` (the default) to lift the sandbox.
- **A command is rejected with `approval_unavailable`** — `manual`/`review` need a TTY; use `permissive` (runs it and logs a warning) or `dangerous` for unattended runs.
- **`web_search` / `web_fetch` missing** — a blank endpoint withdraws the tool; set `WEB_SEARCH_URL` and/or `WEB_FETCH_URL`.
- **`write_file` refuses an existing file** — pass `overwrite=true`, use `edit_file`, or pick a new path.
- **Image download returns 403** — the host blocks the default User-Agent; set `IMAGE_USER_AGENT`.
- **Pillow install fails** — 13.x needs Python 3.11; the pin is `pillow~=12.3` for this 3.10 venv.

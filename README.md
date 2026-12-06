# litellm-llm-client

A thin, synchronous wrapper around [`litellm`](https://docs.litellm.ai/) that gives you one small,
predictable API for chat completions and vision inputs: layered defaults, provider-agnostic
"thinking" toggles, image download/resize to data URLs, normalized results with speed/token
metrics, structured logging, a typed error hierarchy, and a guarded multi-turn tool loop.

Built against a local `llama.cpp` / `llama-server` endpoint, but nothing is provider-specific —
it speaks whatever litellm speaks.

On top of that layer sits a small agent: `agents/` adds conversation history, planning, task
storage, memory and evidence, `tools/` adds sandboxed file and web tools, and `cli/run_agent.py`
runs a goal or an interactive session from the terminal. The CLI is the worked example; the
library underneath is what you import.

## Features

- **One entry point** — `LLMClient.complete()` handles chat, images and the tool loop; `stream()`
  yields deltas. Callers never import litellm.
- **Layered defaults** — call argument → `Settings` default → hardcoded fallback, via an `UNSET`
  sentinel so `None` stays meaningful.
- **Thinking, normalized** — `thinking=True/False` becomes llama.cpp/vLLM
  `extra_body.chat_template_kwargs.enable_thinking`; a dict becomes native `thinking`;
  `"low" | "medium" | "high"` becomes `reasoning_effort`.
- **Vision inputs** — pass local paths, HTTP(S) URLs or data URLs via `images=`; each is fetched
  with browser-like headers, EXIF-corrected, downscaled and sent as a data URL.
- **Metrics** — latency, prompt/completion/total tokens, provider-reported prefill and decode
  tokens/sec, thinking tokens (reported or `(est.)`), plus total execution time and cumulative
tokens for a whole agent turn.
- **Guarded tool loop** — `complete(..., tools=..., handlers=...)` drives multi-turn tool calling
  with a hard agent-loop ceiling, soft tool-budget/duplicate/error/timeout notices, and a
  stagnation hard stop; aborts carry the partial transcript and the run accounting. An optional
  `on_loop` callback reports each loop as it happens.
- **Conversational agents** — `agents.ChatSession` persists history across turns and returns a
  per-turn `RunResult`, composing the guarded tool loop.
- **Web tools** — `web_search` (SearXNG JSON) and `web_fetch` (a crawler endpoint) read their URLs
  from `WEB_SEARCH_URL`/`WEB_FETCH_URL` and share `WEB_TIMEOUT`. An unset URL removes that tool from
  the agent, planner and sub-agent toolsets instead of offering one that always fails.
- **Sandboxed file tools** — `list_files`, `search_names`, `search_content`, `read_file`,
  `write_file`, `edit_file`, `create_directory`, `delete_path` and `move_path` browse a persistent
  shared workspace (`LLM_AGENT_WORKSPACE`, default `agent_dir/shared_workspace`); the reserved
  `.task/` prefix reaches only this task's plans and evidence.
- **Authorized command execution** — `exec_command` runs one quick foreground shell command under
  a pluggable policy: `manual` asks the user, `review` lets a command reviewer auto-approve
  SAFE commands and ask for MEDIUM ones (RISKY is rejected), `dangerous` runs everything, and
  `disabled` hides the tool. A companion `job` tool starts a long-running or server-like command,
  reads new output at a byte offset with `wait_seconds`, and stops it; jobs live under the task
  runtime and are killed when the CLI process exits. Rejections and timeouts come back to the
  model as normal tool results.
- **Shared workspace, per-task state** — every run reuses the same workspace for user input and
  output, while plans, evidence, working memory, journal and checkpoints stay per-task. New runs
  start a fresh task; `--resume` continues the latest one and `--task-id <id>` continues a specific
  one (it implies resume), and both reuse that task's plan and state. `--workspace <path>` (or
  `LLM_AGENT_WORKSPACE`) points the workspace at another directory,
  including one outside `agent_dir`. Every directory is created on demand, so a fresh checkout
  (where `agent_dir/` is gitignored and absent) needs no setup step.
- **Typed errors** — litellm exceptions (and image preparation failures) are translated once, at
  the boundary.
- **Logging** — one line per request/response/tool call, secrets and base64 image payloads redacted,
  written to the terminal and to `logs/agent-YYYY-MM-DD.log` (rotated at 5 MiB, 5 backups) with a
  header/footer banner per run.

## Contents

- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [`LLMResult`](#llmresult)
- [Errors](#errors)
- [Logging](#logging)
- [Project layout](#project-layout)
- [Development](#development)
- [Troubleshooting](#troubleshooting)

## Requirements

- Python 3.10 or newer (developed and tested on 3.10).
- An OpenAI-compatible endpoint (llama.cpp, vLLM, OpenAI, Anthropic, …).

## Quick start

```bash
git clone <repository-url> && cd <repository-folder>
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then set at least MODEL_NAME (and API_BASE / API_KEY)
```

Check the wiring before pointing it at a model — the unit suite is fully mocked:

```bash
.venv/bin/python -m unittest discover -s tests -q   # 461 tests, no network
.venv/bin/python cli/smoke_agent.py --offline       # offline wiring check
```

Then talk to the configured endpoint:

```bash
.venv/bin/python main.py --llm-prompt "What time is it?"
.venv/bin/python cli/run_agent.py --goal "Create notes.txt containing hello, then read it back."
```

The first command is the chat demo. The second runs one agent goal against the shared workspace
(`LLM_AGENT_WORKSPACE`, default `agent_dir/shared_workspace`, created on demand). Every
`Settings` field is also a CLI flag, so `--help` on any entry point lists the options.

## Configuration

All settings are read by `Settings` (`core/config.py`) from, in priority order:
**`Settings(...)` keyword → environment variable → `.env` → field default**.
Names are case-insensitive; every value can also be passed as a CLI flag (`--model-name ...`).
`.env.example` is the canonical documented list; the tables below mirror it, grouped by purpose.

### Connection, model and sampling

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_HOST` | `http://localhost:8080` | Base URL of the service |
| `API_BASE` | unset → `LLM_HOST` | Explicit OpenAI-compatible base URL (usually needs `/v1`) |
| `MODEL_NAME` | `gpt-4` | litellm model id, **including provider prefix** when needed |
| `API_KEY` | `none` | Provider key; `none` is fine for local servers |
| `TIMEOUT` | `90` | Per-request timeout (seconds) |
| `NUM_RETRIES` | `2` | Retries litellm performs on transient failures |
| `DEFAULT_TEMPERATURE` | unset | Default sampling temperature |
| `DEFAULT_MAX_TOKENS` | unset | Default completion cap |
| `ENABLE_THINKING` | unset | `true`/`false` sends llama.cpp `enable_thinking`; unset sends nothing |

### Image settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `IMAGE_MAX_SIDE` | `1568` | Longest side (px) an input image is scaled down to |
| `IMAGE_JPEG_QUALITY` | `85` | JPEG quality for opaque images (alpha images stay PNG) |
| `IMAGE_MAX_DOWNLOAD_BYTES` | `20971520` | Abort larger remote image downloads |
| `IMAGE_DOWNLOAD_TIMEOUT` | `20` | Image download timeout (seconds) |
| `IMAGE_USER_AGENT` | Chrome UA | User-Agent for image downloads (override if a CDN blocks it) |

### Web tools

A blank endpoint removes its tool from the agent, planner and sub-agent toolsets.

| Variable | Default | Meaning |
| --- | --- | --- |
| `WEB_SEARCH_URL` | empty | SearXNG-compatible JSON search endpoint; empty removes the `web_search` tool |
| `WEB_FETCH_URL` | empty | Crawler endpoint for `web_fetch`; empty removes that tool |
| `WEB_TIMEOUT` | `30` | Request timeout (seconds) for both web tools |

### Tool loop guards

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAX_AGENT_LOOP` | `500` | Hard stop after this many assistant/model turns in one agent run |
| `MAX_TOOL_CALLS_PER_LOOP` | `25` | Soft cap per assistant turn: extra calls in that turn are rejected. No run-wide cap |
| `MAX_CONSECUTIVE_TOOL_ERRORS` | `3` | Soft: inject a reminder after N failures within one assistant turn (resets each turn) |
| `MAX_IDENTICAL_TOOL_CALLS` | `4` | Soft: block identical calls repeated within one assistant turn (resets each turn) |
| `MAX_STAGNANT_ROUNDS` | `3` | Hard stop after the same tool-call/result cycle repeats this many times in a row |

### Run logging

| Variable | Default | Meaning |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Console logging level (`DEBUG` shows diagnostics) |
| `LOG_FILE_LEVEL` | `INFO` | File logging level; independent, so a quiet console keeps the run record |
| `LOG_DIR` | `logs` | Directory for run logs, created on demand; empty disables file logging |
| `LOG_FILE_PREFIX` | `agent` | Active file is `<prefix>-YYYY-MM-DD.log` (date, never time) |
| `LOG_ROTATE_MAX_BYTES` | `5242880` | Rotate the active file at this size |
| `LOG_ROTATE_BACKUPS` | `5` | Rotated files kept next to the active one |
| `LOG_FILE` | empty | Exact log file path overriding `LOG_DIR`/`LOG_FILE_PREFIX` |
| `LOG_PAYLOADS` | `false` | Add full request/response/tool payloads at DEBUG (key redacted) |

### Demo flags

`main.py` selects one demo per run; these keys are ignored by the agent entry point.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_SHOW_THINKING` | `false` | Demo only: print the reasoning block |
| `LLM_DEMO_TOOLS` | `false` | Demo only: run the tool-calling demo |
| `LLM_DEMO_STREAM` | `false` | Demo only: run the streaming demo |
| `LLM_DEMO_IMAGE` | empty | Demo only: image source to describe (path, URL or data URL) |
| `LLM_PROMPT` | unset | Chat demo only: prompt override (also `--llm-prompt`) |
| `LLM_SYSTEM_PROMPT` | unset | Chat demo only: system prompt override (also `--llm-system-prompt`) |
| `LLM_IMAGES` | `[]` | Chat demo only: JSON list of image sources (also `--llm-images`) |

### Agent entry point

See [Run the agent](#run-the-agent) for the flags you will actually type.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_AGENT_GOAL` | unset | Agent entry point: inline goal to run (also `--goal`); mutually exclusive with `LLM_AGENT_GOAL_FILE` |
| `LLM_AGENT_GOAL_FILE` | empty | Agent entry point: read the goal from a UTF-8 file instead (also `--goal-file`); mutually exclusive with `LLM_AGENT_GOAL` |
| `LLM_AGENT_GOAL_FILE_MAX_BYTES` | `1048576` | Largest goal file accepted; the goal text becomes the first user message |
| `LLM_AGENT_INSTRUCTIONS` | unset | Agent entry point: system instructions (empty = built-in task prompt) |
| `LLM_AGENT_DIR` | `agent_dir` | Container for the shared workspace and per-task `tasks/<id>/` storage/runtime; relative to the process CWD |
| `LLM_AGENT_WORKSPACE` | `shared_workspace` | Shared, persistent workspace the agent browses and writes; relative to `LLM_AGENT_DIR`, or absolute (also `--workspace`) |
| `LLM_AGENT_TOOLS` | `true` | Agent entry point: enable the web/time/file tools |
| `LLM_AGENT_INTERACTIVE` | `false` | Agent entry point: multi-turn session instead of one goal |
| `LLM_AGENT_RESUME` | `false` | Agent entry point: continue the most recent task (`--resume`); it reuses that task's plan and state |
| `LLM_AGENT_TASK_ID` | empty | Agent entry point: continue that specific task (`--task-id`); implies resume |
| `LLM_AGENT_MAX_SECONDS` | unset | Agent entry point: wall-clock budget for the loop |
| `LLM_AGENT_MAX_TOKENS` | `0` | Executor completion token cap; `0` sends no `max_tokens` (unlimited) and overrides `DEFAULT_MAX_TOKENS` |
| `LLM_AGENT_VERBOSE_LOOP` | `false` | Agent entry point: print the assistant message before each tool turn and its metrics line after |

### Planning settings

Planner budgets are separate from the executor's, so a runaway planner cannot starve the run.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_AGENT_PLAN_MODE` | `off` | Planning phase: `off`, `only`, `auto` or `existing` (ignored on resume) |
| `LLM_AGENT_REPLAN` | `false` | On resume: regenerate the plan from the existing plan, state, workspace and goal instead of reusing it |
| `LLM_AGENT_PLAN_INTERACTIVE` | `false` | After drafting, ask up to N clarifying questions (recommended option or free text) and replan once with the answers |
| `LLM_AGENT_PLAN_MAX_QUESTIONS` | `5` | Maximum questions one interactive plan refinement may ask |
| `LLM_AGENT_PLAN_ANSWER_TIMEOUT` | `120` | Seconds to wait for each answer before taking the recommended option; `0` waits forever |
| `LLM_AGENT_PLAN_DIR` | `plans` | Directory under this task's `.task/` storage holding plan files |
| `LLM_AGENT_PLAN_FILE` | empty | Exact plan path (`.task/`-relative); pins which plan `existing` loads |
| `LLM_AGENT_PLAN_MAX_LOOP` | `20` | Assistant turns the planner may take (separate budget) |
| `LLM_AGENT_PLAN_MAX_CALLS` | `20` | Tool executions the planner may make per assistant turn (resets each turn; separate budget) |
| `LLM_AGENT_PLANNER_MODEL` | empty → `MODEL_NAME` | Model used by the planner |
| `LLM_AGENT_PLANNER_API_BASE` | empty → `API_BASE` | Base URL used by the planner |
| `LLM_AGENT_PLANNER_API_KEY` | empty → `API_KEY` | Key used by the planner |
| `LLM_AGENT_PLANNER_CONTEXT_TOKENS` | `0` → `LLM_CONTEXT_TOKENS` | Context window used by the planner |
| `LLM_AGENT_PLANNER_THINKING` | unset → `ENABLE_THINKING` | Thinking toggle for the planner |
| `LLM_AGENT_PLANNER_MAX_TOKENS` | `0` | Planner completion token cap; `0` sends no `max_tokens` (unlimited) |

### Task reviewer settings

With `LLM_AGENT_TASK_REVIEWER_MODE` set to `review` or `fix`, a fresh, read-only **task reviewer
agent** verifies the plan, its state file and the workspace after the executor finishes, replacing the
built-in closing reconciliation turn. It treats the tick marks as claims: it checks every step
(ticked or not), ticks the ones the evidence proves, unticks the ones it does not, and answers in
plain prose. `review` audits once and leaves an incomplete state as-is; `fix` feeds that prose back to
the executor and re-verifies, up to `LLM_AGENT_TASK_REVIEWER_MAX_ROUNDS`. Its model, base URL, key and
context window fall back to the base config, like the planner and command reviewer. A review-only
run (`--review-only`, `LLM_AGENT_TASK_REVIEW_ONLY`) audits an already-executed task without running the
goal, using `--task-id` (or the latest task) and the task's journals — every run it spans, not just
the last — as evidence; in `fix` mode it
can still remediate, by driving a fresh executor session built without the goal turn. When the
reviewer spends its turn budget, it is told so and asked for a final assessment from what it already
investigated instead of failing.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_AGENT_TASK_REVIEW_ONLY` | `false` | Run only the task reviewer against an existing task and skip the goal turn |
| `LLM_AGENT_TASK_REVIEWER_MODE` | `off` | `off` (built-in reconciliation), `review` (audit only) or `fix` (audit, then feed unfinished work back to the executor) |
| `LLM_AGENT_TASK_REVIEWER_MODEL` | empty → `MODEL_NAME` | Model used by the task reviewer |
| `LLM_AGENT_TASK_REVIEWER_API_BASE` | empty → `API_BASE` | Base URL used by the task reviewer |
| `LLM_AGENT_TASK_REVIEWER_API_KEY` | empty → `API_KEY` | Key used by the task reviewer |
| `LLM_AGENT_TASK_REVIEWER_CONTEXT_TOKENS` | `0` → `LLM_CONTEXT_TOKENS` | Context window used by the task reviewer |
| `LLM_AGENT_TASK_REVIEWER_THINKING` | unset → `ENABLE_THINKING` | Thinking toggle for the task reviewer |
| `LLM_AGENT_TASK_REVIEWER_MAX_TOKENS` | `0` | Completion token cap for one review turn; `0` leaves the provider default (unlimited) and sends no `max_tokens` |
| `LLM_AGENT_TASK_REVIEWER_MAX_LOOP` | `20` | Assistant turns one review may take; one extra no-tools turn then asks for the final assessment |
| `LLM_AGENT_TASK_REVIEWER_MAX_CALLS` | `20` | Tool executions per assistant turn (resets each turn) |
| `LLM_AGENT_TASK_REVIEWER_MAX_ROUNDS` | `1` | Fix rounds `fix` mode may run |

### Command execution

`exec_command` runs with this process's permissions: this is an authorization policy, not an OS
sandbox. `disabled` hides the tool entirely.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_AGENT_EXEC_MODE` | `manual` | `disabled`, `manual` (ask every time), `review` (command reviewer auto-approves SAFE, asks for MEDIUM, rejects RISKY) or `dangerous` (no approval) |
| `LLM_AGENT_EXEC_TIMEOUT` | `60` | Maximum seconds one command may run |
| `LLM_AGENT_EXEC_APPROVAL_TIMEOUT` | `300` | Seconds to wait for user approval before rejecting |
| `LLM_AGENT_EXEC_MAX_OUTPUT_CHARS` | `8000` | Cap on captured stdout/stderr (`0` disables) |
| `LLM_AGENT_EXEC_JOB_MAX_BYTES` | `1048576` | Maximum bytes each background job keeps in its log (`0` disables); older bytes are reported as `dropped` |
| `LLM_AGENT_COMMAND_REVIEWER_MODEL` | empty → `MODEL_NAME` | Model used by the command reviewer |
| `LLM_AGENT_COMMAND_REVIEWER_API_BASE` | empty → `API_BASE` | Base URL used by the command reviewer |
| `LLM_AGENT_COMMAND_REVIEWER_API_KEY` | empty → `API_KEY` | Key used by the command reviewer |
| `LLM_AGENT_COMMAND_REVIEWER_CONTEXT_TOKENS` | `0` → `LLM_CONTEXT_TOKENS` | Context window used by the command reviewer |
| `LLM_AGENT_COMMAND_REVIEWER_THINKING` | unset → `ENABLE_THINKING` | Thinking toggle for the command reviewer |
| `LLM_AGENT_COMMAND_REVIEWER_READ_FILES` | `true` | Let the command reviewer read files a command references (`read_file` inside the shared workspace); `false` keeps a single tool-less review turn |
| `LLM_AGENT_COMMAND_REVIEWER_JSON_FORMAT` | `true` | Send `response_format={"type": "json_object"}` on the command reviewer's verdict turn; disable only for a provider that rejects `response_format` |
| `LLM_AGENT_COMMAND_REVIEWER_MAX_TOKENS` | `10000` | Completion token cap for one command-review turn; the answer is a short JSON verdict |
| `LLM_AGENT_COMMAND_REVIEWER_MAX_LOOP` | `6` | Tool-using assistant turns one command review may take; one extra no-tools turn then forces the JSON verdict |
| `LLM_AGENT_COMMAND_REVIEWER_MAX_CALLS` | `3` | Tool calls one command review may make per assistant turn |

### Context and tool-result settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_CONTEXT_TOKENS` | `131072` | Model context window used by preflight and compaction |
| `LLM_CONTEXT_RESERVE_TOKENS` | `4096` | Room kept for the answer (clamped to half the window) |
| `LLM_CONTEXT_COMPACT_RATIO` | `0.75` | Compact once the estimated prompt reaches this fraction |
| `LLM_CONTEXT_ELIDE_RATIO` | `0.6` | Elide only near the budget; below it the context is append-only |
| `LLM_CONTEXT_KEEP_LAST` | `10` | Assistant turns kept verbatim when compacting |
| `LLM_CONTEXT_SUMMARY` | `true` | Consolidate the elided turns into a checkpoint before replacing context |
| `LLM_CONTEXT_SUMMARY_MAX_WORDS` | `1000` | Word budget for that checkpoint |
| `LLM_CONTEXT_SUMMARY_MODEL` | empty → `MODEL_NAME` | Model used for the checkpoint |
| `LLM_TOOL_RESULT_MAX_CHARS` | `20000` | Cap for one tool result (`0` disables) |
| `LLM_TOOL_RESULT_KEEP_LAST` | `20` | Recent tool results always kept (recency floor) |
| `LLM_TOOL_RESULT_KEEP_BYTES` | `24000` | Byte budget for kept tool results (`0` disables elision) |
| `LLM_TOOL_RESULT_DEDUPE` | `true` | Reuse the earlier result for a repeated read |

### Working memory and evidence

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_AGENT_EVIDENCE_DIR` | `evidence` | Persisted `web_fetch` payloads (readable as `.task/evidence/`) |
| `LLM_AGENT_MEMORY_DIR` | `memory` | Findings store and its `working_memory.md` view (under the task runtime) |
| `LLM_AGENT_JOURNAL_DIR` | `journal` | Append-only JSONL execution journal (under the task runtime; empty disables) |
| `LLM_AGENT_SUBAGENT_MAX_LOOP` | `20` | Assistant turns a delegated investigation may take |
| `LLM_AGENT_SUBAGENT_MAX_CALLS` | `20` | Tool calls a delegated investigation may make per assistant turn (resets each turn) |
| `LLM_AGENT_SUBAGENT_MAX_TOKENS` | `0` | Sub-agent completion token cap; `0` sends no `max_tokens` (unlimited) |

> `MODEL_NAME` must carry a provider prefix (`openai/…`, `anthropic/…`) unless it is a name litellm
> already maps. Without it litellm raises `LLM Provider NOT provided`.

## Usage

### Chat

`complete()` accepts either a prompt string or a full message list:

```python
from core.config import Settings
from client.llm_client import LLMClient

client = LLMClient(Settings())

result = client.complete("Explain vector databases in 3 bullets", system="Be concise", temperature=0.2)
print(result.text)
print(result.latency_ms, result.usage)
```

```python
result = client.complete(
    [{"role": "user", "content": "hello"}],
    max_tokens=256,
    thinking=True,          # llama.cpp / vLLM chat-template switch
    extra_body={"top_k": 40},
)
```

`system=` is only valid with a prompt string; put it in the message list otherwise.

### Images

```python
result = client.complete(
    "What is in these pictures?",
    images=["https://example.com/cat.jpg", "./receipt.png"],
)
```

Each source is downloaded (with `User-Agent`, `Accept`, `Accept-Language` and a URL-derived
`Referer`), EXIF-corrected, scaled so its longest side is at most `IMAGE_MAX_SIDE`, and re-encoded
as a data URL — PNG when the source has transparency, JPEG otherwise. Images attach to a trailing
`user` message; build content parts yourself if you need full control over the payload.

### Thinking variants

```python
client.complete(msgs, thinking=True)                                # chat_template_kwargs.enable_thinking
client.complete(msgs, thinking={"type": "enabled", "budget_tokens": 4096})  # Anthropic / Gemini
client.complete(msgs, thinking="high")                              # OpenAI reasoning_effort
client.complete(msgs, thinking=False)                               # explicitly disable
```

Caller `extra_body` wins over the thinking-derived defaults on a deep merge.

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

`stream()` is a generator — nothing is sent until you iterate. It also accepts a prompt string
(`client.stream("hello", system="…")`) and `images=`. Tool schemas are rejected here; use
`complete(..., handlers=...)`.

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
    handlers={"get_weather": get_weather},   # every declared tool needs a handler (checked up front)
    max_agent_loop=4,
)

print(result.text)             # final answer
print(result.iterations, result.tool_calls_made)
print(result.messages)         # transcript, assistant + tool turns included
```

Omitting `handlers` keeps a single turn: the model may still return `tool_calls`, but nothing runs
them.

Tool failures never kill the request: bad JSON arguments, unknown tool names and handler
exceptions are returned to the model as `{"role": "tool", "content": "{\"error\": ...}"}`.

### Guards

| Guard | Default | Per-call override | Behavior |
| --- | --- | --- | --- |
| `max_agent_loop` | `500` | ✅ | Hard stop after this many assistant/model turns. |
| `max_tool_calls_per_loop` | `25` | ✅ | Soft: calls past this limit **in the same turn** are rejected; the run itself is uncapped. |
| `max_consecutive_tool_errors` | `3` | ✅ | Soft: inject a reminder with the last error, **within one turn**; resets each turn and on any success. |
| `max_identical_tool_calls` | `4` | ✅ | Soft: block identical calls repeated **within one turn**; the count resets every turn. |
| `max_seconds` | unset | ✅ | Soft: warn once and continue. |
| `max_stagnant_rounds` | `3` | ✅ | Hard stop after a warning if the same tool/result cycle repeats **successively**; a different round resets the count. |

Soft guards append a `[tool-loop guard]` user message and keep the loop running. The two hard
stops raise `LLMToolLoopError` with `stop_reason`, `messages`, `iterations` and `tool_calls_made`:
`stop_reason="max_agent_loop"` or `stop_reason="stagnation"`. The partial transcript is never lost.

### Agents (multi-turn sessions)

`agents.ChatSession` adds conversational persistence on top of `complete()`: one agent turn per
user message, with history committed across turns. It reuses the guarded tool loop — a turn with
`handlers` drives tools to completion; a turn without `handlers` is plain chat.

```python
from core.config import Settings
from client.llm_client import LLMClient
from agents import Agent, ChatSession

client = LLMClient(Settings())
agent = Agent(
    instructions="You are a helpful assistant with tools.",
    tools=TOOLS,
    handlers={"get_weather": get_weather},
    model_kwargs={"max_agent_loop": 4},
)
session = ChatSession(client, agent)

run = session.send("What's the weather in Lisbon?")
print(run.status, run.text)          # RunStatus.COMPLETED + final answer
print(run.messages)                  # full transcript, system message first
```

`RunResult.status` is `COMPLETED`, `FAILED` (provider error, history left unchanged) or `ABORTED`
(a hard safety guard tripped: `max_agent_loop` or `stagnation`; the partial transcript is kept so
the model sees its failed attempt next turn). `ChatSession.reset()` drops the conversation back to
the system message.

#### Run the agent

`cli/run_agent.py` is a ready-made entry point: give it a goal and it runs the guarded tool
loop to completion, or start an interactive multi-turn session. All arguments are `Settings`
fields, so the same values work as CLI flags or as `.env` / environment variables.

```bash
.venv/bin/python cli/run_agent.py --llm-agent-goal "What's the weather in Lisbon, and the time?"
.venv/bin/python cli/run_agent.py --llm-agent-goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
.venv/bin/python cli/run_agent.py --llm-agent-interactive true
.venv/bin/python cli/run_agent.py --llm-agent-goal "..." --llm-agent-verbose-loop true
```

| Flag | Env | Default | Meaning |
| --- | --- | --- | --- |
| `--llm-agent-goal` | `LLM_AGENT_GOAL` | unset | Goal to accomplish (needed unless interactive or resuming) |
| `--goal` | `LLM_AGENT_GOAL` | unset | Shortcut for `--llm-agent-goal` |
| `--goal-file` | `LLM_AGENT_GOAL_FILE` | empty | Read the goal from a UTF-8 file (shortcut for `--llm-agent-goal-file`); do not combine with `--goal` |
| `--plan-mode` | `LLM_AGENT_PLAN_MODE` | `off` | Shortcut for `--llm-agent-plan-mode` (`off`/`only`/`auto`/`existing`; ignored on resume) |
| `--llm-agent-instructions` | `LLM_AGENT_INSTRUCTIONS` | built-in task prompt | System instructions |
| `--llm-agent-dir` | `LLM_AGENT_DIR` | `agent_dir` | Container for the shared workspace and per-task state |
| `--workspace` | `LLM_AGENT_WORKSPACE` | `shared_workspace` | Shared workspace root (relative to `LLM_AGENT_DIR`, or absolute) |
| `--llm-agent-tools` | `LLM_AGENT_TOOLS` | `true` | Enable the web/time/file tools |
| `--llm-agent-tool-only` | `LLM_AGENT_TOOL_ONLY` | empty | Comma-separated tools kept for this run; narrows each agent's own policy, never widens it |
| `--llm-agent-tool-deny` | `LLM_AGENT_TOOL_DENY` | empty | Comma-separated tools removed for this run (executor, planner and sub-agent); deny wins |
| `--llm-agent-interactive` | `LLM_AGENT_INTERACTIVE` | `false` | Multi-turn chat session |
| `--resume` | `LLM_AGENT_RESUME` | `false` | Continue the most recent task, reusing its plan and state |
| `--task-id` | `LLM_AGENT_TASK_ID` | empty | Continue that specific task (implies `--resume`) |
| `--replan` | `LLM_AGENT_REPLAN` | `false` | On resume, regenerate the plan from the existing one |
| `--max-agent-loop` | `MAX_AGENT_LOOP` | `500` | Hard maximum assistant/model turns |
| `--max-tool-calls-per-loop` | `MAX_TOOL_CALLS_PER_LOOP` | `25` | Soft per-turn cap on tool calls |
| `--max-stagnant-rounds` | `MAX_STAGNANT_ROUNDS` | `3` | Hard stop after a repeated tool/result cycle |
| `--llm-agent-max-seconds` | `LLM_AGENT_MAX_SECONDS` | unset | Wall-clock budget for the loop |
| `--llm-agent-max-tokens` | `LLM_AGENT_MAX_TOKENS` | `0` | Executor completion token cap; `0` = unlimited |
| `--llm-agent-verbose-loop` | `LLM_AGENT_VERBOSE_LOOP` | `false` | Print the assistant message before each tool turn and its metrics line after |
| `--default-temperature` | `DEFAULT_TEMPERATURE` | unset | Sampling temperature |
| `--model-name` | `MODEL_NAME` | `gpt-4` | Model for this run |
| `--log-level` | `LOG_LEVEL` | `INFO` | Logging level |

> The table lists the flags you are most likely to type. Every `Settings` field is also a
> `--kebab-case` flag (`--web-timeout 10`, `--llm-agent-goal-file-max-bytes 2097152`); see
> [Configuration](#configuration).

Booleans take an explicit value (`--llm-agent-tools false`): `Settings` does not enable implicit
`--no-*` flags. The one exception is `--resume`, which the entry point expands to a `true` value so
it can be written bare; add `--task-id <id>` to resume a specific task. `--workspace <path>` sets
the shared workspace. `--goal`, `--goal-file` and `--plan-mode` are shortcuts for the long flags.
Exit code is `0` when the goal completes, `1` when a turn fails or a hard guard aborts.

Tool overrides apply to every agent in the run: the executor, the planner and the delegated
sub-agent. `--llm-agent-tool-deny exec_command,web_fetch` removes those tools; `--llm-agent-tool-only
read_file,write_file` keeps only those. `only` tightens each agent's own policy rather than replacing
it, so it cannot hand the planner a tool it was never allowed, and `deny` always wins. The run log
records the outcome at `INFO`:

```text
tools resolved label=executor kept=8 dropped=exec_command:denied,web_fetch:denied unbuilt=web_search
```

Every turn ends with a metrics line, and the same numbers go to the log at `INFO`:

```text
[completed] iterations=6 tool_calls=12 elapsed=42.7s tokens(prompt=8120 completion=1204 total=9324)
```

`elapsed` is the total wall-clock time of the turn (all loops and tool executions included), not
just the last request. With `LLM_AGENT_VERBOSE_LOOP=true` the assistant's own message is printed
before its tools run — so it is on screen while a security review or an approval prompt is
deciding — and a metrics line follows each finished loop:

```text
   I'll write the comparison table into stock_report.md.
── loop 3/200 ── 1.8s (total 5.4s) ── 908 tokens (812 in / 96 out) ── tools: write_file

── loop 4/200 ── 2.1s (total 7.5s) ── 421 tokens (390 in / 31 out) ── tools: read_file
```

The block shows the loop position, that loop's duration and running total, its token counts and
the tools it called. A loop whose assistant message is empty (tool call only) says so instead of
silently showing nothing, and the final answer is printed once, by the end-of-run report, never
twice.

Pair it with a quieter console for a clean transcript — the file keeps the full run record at
`LOG_FILE_LEVEL` regardless:

```bash
.venv/bin/python cli/run_agent.py --llm-agent-goal "..." \
    --llm-agent-verbose-loop true --log-level warning
```

#### File tools

When agent tools are enabled, the agent also receives `list_files`, `search_names`,
`search_content`, `read_file`, `write_file`, `edit_file`, `create_directory`, `delete_path` and
`move_path`. Ordinary paths are relative to the shared workspace
(`LLM_AGENT_WORKSPACE`, default `LLM_AGENT_DIR/shared_workspace`, created automatically); the
reserved `.task/` prefix reaches this task's plans and evidence (`.task/plans/`, `.task/evidence/`),
which live outside the shared workspace so they never pollute it:

```bash
LLM_AGENT_DIR=./agent_dir .venv/bin/python cli/run_agent.py \
    --llm-agent-goal "Create notes.txt containing hello, then list and read it back."
```

After a `read_file` call reports line numbers, `edit_file` can replace line 2 with
`start_line=2, end_line=2, content="new second line"`, insert before line 3 with
`start_line=3, end_line=2`, or delete lines 2–4 with `start_line=2, end_line=4, content=""`.

`read_file` opens any file type. Text is decoded as UTF-8; binary content is returned with
replacement characters and flagged with `binary=true`, so a mis-typed path shows the content
instead of failing. `write_file` never replaces an existing file unless `overwrite=true`: the tool
error names the three ways forward (read it and use `edit_file`, pass `overwrite=true`, or pick a
new path), and an accepted replacement is written atomically with the original file mode kept. The
agent instructions also tell the model not to delete a file it did not create without reading it.

Security rules enforced by every handler:

- Absolute paths and `..` components are rejected, on both the shared workspace and `.task/` sides.
- Listing and searching default to the shared workspace; task evidence is searched only through an
  explicit `.task/…` path, so it never appears in an ordinary search.
- `move_path` refuses to move an entry between the shared workspace and `.task/`, keeping the two
  namespaces separate.
- Symlinks are allowed only when their resolved target stays inside the root. `delete_path` and
  `move_path` operate on the link itself, and `move_path` recreates it with an absolute in-root target.
- The root cannot be deleted or moved. Recursive directory deletion requires `recursive=true`.
- Reads are capped at 512 KiB; writes at 1 MiB and listing at 500 entries. Use
  `start_line`/`max_lines` to page through text files.
- `edit_file` uses inclusive 1-based line numbers. Use `end_line = start_line - 1` to insert before
  a line, and an empty `content` to delete a range. Edits are written atomically and the original
  file mode is preserved.
- `search_names` and `search_content` match case-insensitively. `search_names` takes
  `match="glob"` to match the entry name by shell pattern (`*.md`), and `search_content` takes an
  `include` path glob (`*.md`, `docs/*.md`) that filters files *before* they are read and reports the
  skipped count as `files_filtered`. Regex is deliberately not supported. Recursive search skips
  symlinked entries; content search also skips binary, NUL, invalid UTF-8, and oversized files.
  Searches are capped at 200 results, 500 files, and 8 MiB of content per call.

This is application-level confinement, not an OS sandbox. Keep `LLM_AGENT_DIR` dedicated (the
repository's `agent_dir/` is gitignored). File content still follows the normal logging contract: a
short INFO preview, with full tool payloads only when `LOG_PAYLOADS=true`; use `LOG_LEVEL=WARNING`
for sensitive workspaces.

#### Planning phase

A long goal is easier to follow when it is written down first. With
`LLM_AGENT_PLAN_MODE` enabled, a **planner agent** studies the goal and writes a Markdown plan into
the workspace; a **state file** beside it records progress, and the executor ticks that state file
off as it works. The state file is the append-only record and is write-protected; the plan itself may
be revised by the executor when the approach must change.

| Mode | What happens |
| --- | --- |
| `off` (default) | The goal runs directly; nothing changes |
| `only` | The planner writes the plan and stops, so you can read it before any work happens |
| `auto` | Plan, then execute with the plan |
| `existing` | Skip the planner: execute the plan already on disk |

```bash
# 1. write a plan only
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create a product CRUD API" --llm-agent-plan-mode only
# 2. later, resume that task: it reuses its plan and state (the goal is optional)
.venv/bin/python cli/run_agent.py --resume
# (or target a specific task; --task-id implies --resume)
.venv/bin/python cli/run_agent.py --task-id 2026-12-01-0715-create-a-product
# 3. or do both in one shot
.venv/bin/python cli/run_agent.py --llm-agent-goal "Create a product CRUD API" --llm-agent-plan-mode auto
```

Resume continues the task it points at instead of starting over: it reuses the task's existing
plan and state file, keeps the progress already ticked, and runs the executor from the first open
step (`--plan-mode` is ignored while resuming; a plain `--resume` never invents a second plan). The
goal is optional on resume — without one the executor is told to continue the plan; when one is
given it is the instruction for this run and the plan stays authoritative. Set `--replan` to
regenerate the plan explicitly: the planner is handed the existing plan, the current progress, the
workspace and the goal as its base, rewrites the same plan file, and the state file is reseeded
(ticks of steps still in the plan are kept). `--replan` is ignored on a fresh task and in
review-only mode.

Set `LLM_AGENT_PLAN_INTERACTIVE=true` to let the planner ask up to
`LLM_AGENT_PLAN_MAX_QUESTIONS` clarifying questions after it drafts a plan. Each question carries
concrete proposed answers with one marked recommended; pressing Enter accepts it, a number picks
another option, and `=text` is a free-form answer. A question left unanswered for
`LLM_AGENT_PLAN_ANSWER_TIMEOUT` seconds takes the recommended option and the questionnaire moves
on, so a walk-away cannot hang the run before the goal turn (set it to `0` to wait forever).
Once the user answers, the same plan file is
revised once with `update_plan(mode="replace")` and the state file is seeded from the final
version. Accepting the recommendations still triggers the refinement, because a recommendation can
differ from what the draft already chose. The step runs
only when a planning phase authors or revises a plan (fresh `only`/`auto` or `--replan`), is skipped
when stdin is not a TTY, and any questionnaire or refinement failure keeps the draft instead of
failing the run.

Plans are named `plan-YYYY-MM-DD-HHMM-<goal-slug>.md` inside `LLM_AGENT_PLAN_DIR` (`plans/` by
default) in this task's `.task/` storage, so the date, the time and a few words of the goal identify
them at a glance (the model reads them as `.task/plans/…`). Before the
executor starts, the runner seeds `<plan>.state.md` next to the plan with one `- [ ]` item per plan
step, so progress has a known path and format instead of being left to the model to invent. The
executor ticks items with `tick_checklist_item`, a deterministic tool bound to that state file (it
takes no path) that addresses an item by position rather than by line number and reports how many
steps remain; a companion `checklist_status` tool lists every step with its index and tick state, and
a tick may name several positions (`indexes`) so a batch is one call. The
executor's instructions carry the current `Progress: n/m done.` and require each step to be ticked in
the turn it is finished, so ticks are not batched at the end. After the goal turn finishes, one
closing reconciliation turn on the same conversation compares the open steps with the transcript and
ticks what was actually done — skipped when the state is empty or already complete, and a failed
reconciliation never fails the run. Setting `LLM_AGENT_TASK_REVIEWER_MODE` to `review` or `fix`
replaces that closing turn with a fresh, read-only task reviewer (see *Task reviewer settings*); it
verifies every step (ticked or unticked), unticking claims the evidence does not support, and `fix`
can push its findings back to the executor and re-review the result. Re-running
a plan keeps the ticks of
steps that are still in it, and the run ends with a `plan status: 4/4 steps ticked` line
read from that file — not from the model's claims. Both files are write-protected for the run:
`write_file`/`edit_file` refuse them, so the plan cannot be clobbered by the executor's own output.

The planner is deliberately limited: it may read files, search and use the web tools, and its only
write is `update_plan`, which creates or replaces the plan file and cannot touch anything else (it
takes no path, so there is nothing else to point it at). It cannot edit, delete or move anything,
and it has no shell. Its model, base URL and key are separately
configurable, and its budgets (`LLM_AGENT_PLAN_MAX_LOOP`, `LLM_AGENT_PLAN_MAX_CALLS`) are independent
of the executor's, so a runaway planner cannot starve the run it was meant to help. If planning
fails, the log records it, no plan file is kept, and the goal runs anyway.

Each phase is bracketed by the usual run banners, so one daily log file shows a `label=plan` block
followed by a `label=goal` block with the same numbers in the console report:

```text
plan saved to .task/plans/plan-2026-12-01-0715-create-notes-md-containing.md
using existing plan .task/plans/plan-2026-12-01-0715-create-notes-md-containing.md
plan state .task/plans/plan-2026-12-01-0715-create-notes-md-containing.state.md
[completed] iterations=7 tool_calls=9 elapsed=12.8s tokens(prompt=19770 completion=1247 total=21017)
plan status: 4/4 steps ticked (.task/plans/plan-2026-12-01-0715-create-notes-md-containing.state.md)
```

### Command execution

The executor gets one more tool, `exec_command`, when `LLM_AGENT_EXEC_MODE` is not `disabled`. It
takes a shell command (interpreted by `bash -c`), a short `purpose`, an optional `cwd` relative to
the shared workspace, and an optional `timeout`; stdout, stderr and the exit code come back as a
normal tool result. The process keeps the host user's permissions — command authorization is not an
OS sandbox.

| Mode | Behavior |
| --- | --- |
| `disabled` | The tool is not offered to the model |
| `manual` (default) | Every command asks the user; `y`/`yes` runs it, anything else, EOF or the approval timeout rejects it |
| `review` | A command reviewer classifies each command SAFE/MEDIUM/RISKY with a short justification; SAFE runs, MEDIUM asks the user, RISKY is rejected. A command reviewer failure falls back to asking the user |
| `dangerous` | Every command runs immediately; startup prints a warning |

Approval waits on the terminal for `LLM_AGENT_EXEC_APPROVAL_TIMEOUT` seconds (default 300). The
approval box carries the assistant's message for that turn, so the user sees the model's own words
next to the command; with `LLM_AGENT_VERBOSE_LOOP=true` the same message is printed
before the tools run. The command reviewer judges the command from the required `purpose` and, when
`LLM_AGENT_COMMAND_REVIEWER_READ_FILES` is on, the files it runs. When
stdin is not a terminal (a VS Code task, CI, a piped run) there is nobody to ask, so `manual`
rejects with `approval_unavailable` instead of hanging; use `review` or `dangerous` for unattended
runs. Commands time out after `LLM_AGENT_EXEC_TIMEOUT` seconds (default 60), captured output is
capped by `LLM_AGENT_EXEC_MAX_OUTPUT_CHARS`, and standard input is closed so a command cannot block
on a prompt. The timeout kills the whole process group, and output captured before the kill is
returned as `stdout`/`stderr` with `status="timeout"`, so a half-finished run can still be
diagnosed.

Long-running and server-like work goes through the companion `job` tool instead. The choice is
deliberately small: `exec_command` is for commands that finish in seconds; `job(action=start)` is
for anything uncertain, long or never-ending. `job(action=read, job_id=..., offset=...,
wait_seconds=...)` blocks up to the wait (clamped to `LLM_AGENT_EXEC_TIMEOUT`) and returns early
when the job writes or exits; `job(action=stop)` kills its process group. Only `start` goes through
the command reviewer/approval path. Output is written to
`tasks/<id>/runtime/jobs/<job_id>/stdout.log` rather than a pipe, and
`LLM_AGENT_EXEC_JOB_MAX_BYTES` caps the retained log. `read` always returns `next_offset` and
`elapsed_s`, so polling does not trip the stagnation guard.

A rejection is a normal tool result, not an exception, so the model can adapt:

```json
{"status": "rejected", "reason": "security_review", "risk": "RISKY",
 "justification": "deletes files outside the workspace", "executed": false}
```

The command reviewer logs `command review request` and `command review verdict` (risk, justification,
latency, turns, tokens) at INFO; its model request/response lines use the `agent.command_reviewer` logger. It
is a fresh `Agent` with no history: by default it gets one read-only tool (`read_file`) confined to
the shared workspace, so it can read a script a command runs before deciding. A review has exactly
two outcomes: a turn that parses as a verdict, checked after every turn, or one forced answer. An
answer without a verdict is not terminal: whether it arrives early or at the ceiling, a review stops
after `LLM_AGENT_COMMAND_REVIEWER_MAX_LOOP` tool turns (at most `LLM_AGENT_COMMAND_REVIEWER_MAX_CALLS` calls per
turn) and one extra turn is sent with the tools withheld and `response_format={"type": "json_object"}`,
so the answer stays shaped. Set
`LLM_AGENT_COMMAND_REVIEWER_READ_FILES=false` to keep a single tool-less turn; `LLM_AGENT_COMMAND_REVIEWER_JSON_FORMAT=false`
turns the grammar constraint off for a provider that rejects `response_format`. It can be pointed at
its own model, endpoint, key and context window (`LLM_AGENT_COMMAND_REVIEWER_*`), falling back to the
executor's configuration, and its completion cap is `LLM_AGENT_COMMAND_REVIEWER_MAX_TOKENS` (default 10000).
Because the command reviewer is advisory, it is biased to MEDIUM when it cannot
establish the effect of a command (for example a file it was unable or not allowed to read).

### Working memory, evidence and investigation

Context is only a working set; the workspace is the record. Three mechanisms keep knowledge that
would otherwise be lost to elision or compaction:

- **Evidence.** `web_fetch` writes the full payload to `LLM_AGENT_EVIDENCE_DIR` inside this task's
  `.task/` storage and returns a bounded preview plus an `evidence_id`. A page can be re-read with
  `read_file` even after its tool result has been elided, so a small result can no longer evict a
  large one it was never competing with. Evidence ids are exact filenames: if one is unclear, call
  `list_files('.task/evidence')` and copy the name rather than guessing.
- **Working memory.** The `memory` tool records findings, decisions and open questions in an
  append-only `records.jsonl`; `supersede` keeps the old record and points at it, and `read` returns
  the materialized `working_memory.md`. Compaction recovers unrecorded knowledge into a checkpoint and
  persists it (through the same store) *before* the context is replaced.
- **Delegated investigation.** `investigate` runs a read-only sub-agent with its own context and
  auto-persists the findings it returns, so a narrow question over a large source never enters the
  parent transcript. If the sub-agent hits its turn limit, the result now carries `stop_reason` and
  `truncated: true` (with an empty `answer`), instead of looking like an empty success.

Every message the loop appends is also mirrored to `LLM_AGENT_JOURNAL_DIR` (`journal-*.jsonl`) under
the task runtime — outside the agent's file view — so a run stays auditable after its working set
shrinks. Set the directory to empty to disable it.

```bash
# Compare reactive / filesystem-only / memory-aware configurations on the same goal.
.venv/bin/python cli/eval_agent.py --goal "..." --runs 5
```

### Context handling

A long tool loop grows the prompt until the provider refuses it — the request is then a
*deterministic* 400, and retrying it only burns time. The client now bounds that from four sides:

1. **Preflight.** Every request is estimated (chars/4, composition split into system, tool schemas,
   messages and tool results). If the estimate exceeds `LLM_CONTEXT_TOKENS` minus
   `LLM_CONTEXT_RESERVE_TOKENS`, `LLMContextLengthError` is raised before anything is sent.
2. **Selective retries.** Only transient failures are retried; context, bad-request and auth errors
   fail immediately.
3. **Tool-result hygiene.** Each result is capped at `LLM_TOOL_RESULT_MAX_CHARS` when it enters the
   transcript, and identical read-only calls (`read_file`, `list_files`, `search_*`, `web_fetch`) are
   answered from the earlier result instead of running again. Any mutating tool clears that cache.
4. **Append-only, then elision and compaction.** Below `LLM_CONTEXT_ELIDE_RATIO` of the budget the
   conversation is append-only, which keeps the provider prefix cache valid. Under pressure old tool
   results become a one-line `[elided: …]` marker: at least `LLM_TOOL_RESULT_KEEP_LAST` recent
   results are always kept, and older ones survive while they fit `LLM_TOOL_RESULT_KEEP_BYTES`
   (`0` disables elision entirely). Once the estimate reaches `LLM_CONTEXT_COMPACT_RATIO` the middle
   of the conversation is dropped: the system message, the first user turn, a notice, and the last
   `LLM_CONTEXT_KEEP_LAST` turns are kept. With `LLM_CONTEXT_SUMMARY=true` (the default) the model
   first writes a checkpoint (progress, findings, decisions, open questions, next actions) at most
   `LLM_CONTEXT_SUMMARY_MAX_WORDS` words, which is persisted through the memory store and added to
   the notice before the context is replaced.

When a run has a plan, the compaction notice also names the plan and state files, so the executor
can re-read them after losing its history. Compaction is skipped when it would not actually shrink
the prompt (for example when the tool schemas dominate), and the CLI reports `compactions=N` when it
did happen.

```text
context prompt~1657 limit=127976 sys=197 tools=1429 msgs=13 tool_results=18
context compacted messages=42->13 est=61240->9110 summary=yes
```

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

The CLI entry points configure `logging`; the library itself never calls `basicConfig`. Output goes
to the terminal and to a rotating file named after the current date. The two have **independent
levels**: `LOG_LEVEL` drives the console, `LOG_FILE_LEVEL` (default `INFO`) drives the file, so
`--log-level warning` quiets the terminal without erasing the run record.

```text
logs/agent-2026-11-30.log        # active file: <LOG_FILE_PREFIX>-YYYY-MM-DD.log
logs/agent-2026-11-30.log.1      # rotated backup, then .2 ... up to LOG_ROTATE_BACKUPS
```

The file is rotated at `LOG_ROTATE_MAX_BYTES` (default 5 MiB) and keeps `LOG_ROTATE_BACKUPS`
(default 5) backups. Set `LOG_DIR` to an empty string to disable file logging, or `LOG_FILE` to an
exact path to bypass the dated name. The date, never the time, names the file, so a day's runs
share one file — each run is still separable because every turn is bracketed:

```text
=================== RUN 2026-11-30T18:23:45 run_id=6e271c label=goal ===================
prompt: Find the 5 most promising stocks and save the report in a file
model=openai/lfm3-1.7b api_base=http://10.0.0.65:11435/v1 tools=True max_agent_loop=200 max_tool_calls_per_loop=25
...
----------------- RUN 6e271c END status=completed elapsed=42.7s -----------------
iterations=6 tool_calls=12 elapsed=42.7s tokens=prompt=8120 completion=1204 total=9324
```

The header carries the run id, the label, the **initial prompt**, the model and the guard limits;
the footer repeats the run id with the status, iteration count, tool calls, total execution time
and cumulative tokens. A failed or aborted run gets the same footer, so `elapsed` is always known.

| Level | Used for |
| --- | --- |
| `ERROR` | request failed after retries (caller gets a typed exception) |
| `WARNING` | tool failure fed back to the model, invalid/unknown tool call, soft guard notice or hard guard trip, stream interruption, image preparation failure |
| `INFO` | run headers/footers, request start/summary (model, `api_base`, message count, tools, sampling, thinking), response summary (latency, finish, tokens, tok/s, thinking chars), tool call + result previews, loop start/iteration/end, stream start/finish, image prepared, active log path |
| `DEBUG` | config summary, message roles, derived kwargs, timings, token-estimate fallback, stream first-delta timing, image source/transform steps |

Previews are capped at 200 chars. `LOG_PAYLOADS=true` (with `DEBUG`) adds full request/response
bodies, tool arguments/results and thinking text, truncated and with `api_key` plus `data:` URLs
redacted.

```bash
LOG_LEVEL=INFO  .venv/bin/python main.py --llm-prompt "What time is it"   # normal
LOG_LEVEL=DEBUG .venv/bin/python main.py --llm-prompt "What time is it"   # diagnostics
LOG_LEVEL=DEBUG LOG_PAYLOADS=true .venv/bin/python main.py                # full payloads
LOG_DIR= .venv/bin/python cli/run_agent.py --llm-agent-goal "..."         # terminal only
```

## Project layout

```text
main.py                     # thin launcher: delegates to cli/demo.py
core/                       # cross-cutting: settings, errors, logging, metrics, run banners
  config.py                 # pydantic-settings Settings (env/.env/CLI)
  errors.py                 # exception hierarchy (incl. LLMImageError, LLMToolLoopError)
  logging_setup.py          # console + rotating dated file logging for CLI entry points
  run_log.py                # per-run header/footer banners with a run id
  metrics.py                # duration / token formatting shared by the CLI and demos
  text.py                   # stringify / shorten / canonical tool-argument JSON
client/                     # the only package that imports litellm
  llm_client.py             # LLMClient, LLMResult, LLMStreamChunk, unified complete()
  tool_loop.py              # guarded tool loop, per-loop progress and accounting
  images.py                 # download / EXIF / resize / data-URL pipeline
agents/                     # Agent + ChatSession: conversational persistence over complete()
  agent.py                  # Agent: instructions, tools, handlers, model_kwargs
  session.py                # ChatSession, RunResult, RunStatus: per-turn status and history
  tasks.py                  # task identity: shared workspace + per-task storage/runtime layout
  planner.py                # planning phase: plan naming, plan file I/O, executor addendum
  command_reviewer.py       # command-review Agent: instructions + verdict parsing
  task_reviewer.py          # post-run task-review Agent: verify + tick/untick, prose assessment
  evidence.py               # persist web_fetch payloads into task storage (survives elision)
  journal.py                # append-only JSONL execution journal
  memory.py                 # append-only findings store + materialized working-memory view
tools/
  web.py                    # get_time / web_search / web_fetch schema + handlers
  memory.py                 # one memory tool: record / supersede / read
  investigate.py            # delegated read-only sub-agent; auto-persists findings
  demo_weather.py           # get_weather (offline demo tool)
  execution/                # authorized shell-command tool
    tool.py                 # exec_command schema + handler (validation + wiring)
    jobs.py                 # job tool: start/read/stop a background command
    executor.py             # run_command: process group, timeout, bounded output
    authorization.py        # mode dispatch and the timed user-approval prompt
  files/                    # sandboxed file tools
    schemas.py              # the nine tool schemas
    paths.py                # PathSandbox: confinement and resource limits
    router.py               # RoutedSandbox: .task/ → task storage, everything else → workspace
    search.py               # search_names / search_content
    operations.py           # list/read/write/edit/mkdir/delete/move
    checklist.py            # tick_checklist_item + checklist_status: bound plan-checklist tools
    service.py              # FileTools façade wiring schemas to handlers
cli/
  demo.py                   # demo dispatch
  run_agent.py              # agent entry point: run a goal or an interactive session
  eval_agent.py             # manual evaluation harness (real endpoint, not a unit test)
  smoke_agent.py            # end-to-end agent smoke test (real model)
demo/                       # demo runners (chat, tools, stream, image) + rendering/prompts
tests/                      # unittest suite, fully mocked; one file per module above
```

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v   # 501 tests, no network
.venv/bin/python main.py                            # chat demo
LLM_DEMO_STREAM=true .venv/bin/python main.py       # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py        # tool-calling demo
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py # vision demo
.venv/bin/python cli/run_agent.py --llm-agent-goal "goal"  # agent entry point
.venv/bin/python cli/smoke_agent.py                 # agent smoke test (real endpoint)
```

The chat demo accepts script arguments (the other demos ignore them):

```bash
.venv/bin/python main.py --llm-prompt "Summarise this in one sentence" \
    --llm-system-prompt "Be concise" \
    --llm-images '["https://example.com/cat.jpg", "./photo.jpg"]'
```

`--llm-images` takes a JSON list because image sources may contain commas (data URLs).

VS Code tasks are provided: **Run unit tests**, **Run agent (goal)**, **Run agent smoke test**,
**Run demo (chat)**, **Run demo (stream)**, **Run demo (thinking visible)**.

### Smoke test

The unit suite mocks the provider, so it cannot tell you whether a real model drives tools through a
session. Run the end-to-end smoke test against the endpoint configured in `.env`:

```bash
.venv/bin/python cli/smoke_agent.py             # offline abort check + two live turns
.venv/bin/python cli/smoke_agent.py --offline   # offline only, no network
```

It sends two turns that force `get_weather` and `get_time`, then verifies the tool counts, that
history persists across turns, and that the system message stays first. Exit code `0` means the
wiring and the live behaviour both look sane. It is deliberately **not** part of `unittest` — the
suite stays network-free.

Code agents working in this repository should read `AGENTS.md` first: it carries the golden rules,
the placement table for new code, the invariants to preserve and the testing conventions.

## Troubleshooting

- **`LLM Provider NOT provided`** — `MODEL_NAME` needs a prefix: `openai/gemma4-e4b`.
- **`tenacity import failed`** — litellm's retry path imports `tenacity` lazily and no longer
  declares it; it is listed in `requirements.txt`. Keep it there while `NUM_RETRIES > 0`.
- **`Field required` / `Extra inputs are not permitted`** — `.env` is resolved relative to the
  current working directory, and every key in it must map to a `Settings` field.
- **`MAX_TOOL_ITERATIONS` is rejected** — it was renamed to `MAX_AGENT_LOOP`; update existing
  `.env` files. The old key is not a `Settings` field.
- **Unknown CLI flag terminates the app** — `cli_parse_args=True` uses a strict argparse parser.
  Prefer env vars over ad-hoc flags.
- **File tool path rejected** — file tools accept only paths relative to the task workspace; absolute
  paths, `..`, and symlinks that resolve outside the root are refused.
- **`exec_command` missing** — `LLM_AGENT_EXEC_MODE=disabled` withdraws it; set `manual`, `review`
  or `dangerous` to offer it.
- **A command is rejected with `approval_unavailable`** — `manual`/`review` need a terminal to ask
  on; a VS Code task, CI or piped run has no TTY, so the command fails closed. Use `review` or
  `dangerous` for unattended runs, or run in an interactive terminal.
- **`web_search` / `web_fetch` missing** — a blank endpoint withdraws the tool; set `WEB_SEARCH_URL`
  and/or `WEB_FETCH_URL`. The log warns once at startup naming the missing key.
- **`write_file` refuses an existing file** — intended: pass `overwrite=true` to replace it, use
  `edit_file` for a targeted change, or choose another path.
- **`goal file is too large`** — raise `LLM_AGENT_GOAL_FILE_MAX_BYTES` (default 1 MiB).
- **`UnidentifiedImageError` / `LLMImageError`** — the source is not a decodable image (SVG is not
  supported by Pillow); convert it first.
- **Image download returns 403** — the host blocks the default User-Agent; set `IMAGE_USER_AGENT`.
- **Pillow install fails** — 13.x requires Python 3.11; the pin is `pillow~=12.3` for this 3.10 venv.
- **Slow first token with thinking on** — reasoning tokens stream first; measure
  time-to-first-answer-token, not time-to-first-token.

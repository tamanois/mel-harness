# litellm-llm-client

A thin, synchronous wrapper around [`litellm`](https://docs.litellm.ai/) that gives you one small,
predictable API for chat completions: layered defaults, provider-agnostic "thinking" toggles,
normalized results with speed/token metrics, structured logging, a typed error hierarchy, and a
guarded multi-turn tool loop.

Built against a local `llama.cpp` / `llama-server` endpoint, but nothing is provider-specific —
it speaks whatever litellm speaks.

## Features

- **One entry point** — `LLMClient` owns every litellm call; callers never import litellm.
- **Layered defaults** — call argument → `Settings` default → hardcoded fallback, via an `UNSET`
  sentinel so `None` stays meaningful.
- **Thinking, normalized** — `thinking=True/False` becomes llama.cpp/vLLM
  `extra_body.chat_template_kwargs.enable_thinking`; a dict becomes native `thinking`;
  `"low" | "medium" | "high"` becomes `reasoning_effort`.
- **Metrics** — latency, prompt/completion/total tokens, provider-reported prefill and decode
  tokens/sec, thinking tokens (reported or `(est.)`).
- **Guarded tool loop** — `run_tools()` drives multi-turn tool calling with iteration, call-budget,
  duplicate-call and consecutive-error guards; every guard abort carries the partial transcript.
- **Typed errors** — litellm exceptions are translated once, at the boundary.
- **Logging** — one line per request/response/tool call, secrets always redacted.

## Requirements

- Python 3.10+
- An OpenAI-compatible endpoint (llama.cpp, vLLM, OpenAI, Anthropic, …)

## Install

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then edit
```

## Configuration

All settings are read by `Settings` (`config.py`) from, in priority order:
**`Settings(...)` keyword → environment variable → `.env` → field default**.
Names are case-insensitive; every value can also be passed as a CLI flag (`--model_name ...`).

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
| `MAX_TOOL_ITERATIONS` | `8` | Assistant turns per `run_tools()` loop |
| `MAX_TOOL_CALLS` | `200` | Total tool executions per loop |
| `MAX_CONSECUTIVE_TOOL_ERRORS` | `3` | Abort after N failing tools in a row |
| `MAX_IDENTICAL_TOOL_CALLS` | `4` | Abort when the same tool + arguments recur |
| `LOG_PAYLOADS` | `false` | Log full request/response bodies at DEBUG (key redacted) |
| `LLM_SHOW_THINKING` | `false` | Demo only: print the reasoning block |
| `LLM_DEMO_TOOLS` | `false` | Demo only: run the tool-calling demo |
| `LLM_DEMO_STREAM` | `false` | Demo only: run the streaming demo |

> `MODEL_NAME` must carry a provider prefix (`openai/…`, `anthropic/…`) unless it is a name litellm
> already maps. Without it litellm raises `LLM Provider NOT provided`.

## Usage

### Chat and complete

```python
from config import Settings
from models.llm_client import LLMClient

client = LLMClient(Settings())

result = client.chat("Explain vector databases in 3 bullets", system="Be concise", temperature=0.2)
print(result.text)
print(result.latency_ms, result.usage)
```

`complete()` is the same call with a full message list:

```python
result = client.complete(
    [{"role": "user", "content": "hello"}],
    max_tokens=256,
    thinking=True,          # llama.cpp / vLLM chat-template switch
    extra_body={"top_k": 40},
)
```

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

`stream()` is a generator — nothing is sent until you iterate. Tool schemas are rejected here;
use `run_tools()`.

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

run = client.run_tools(
    [{"role": "user", "content": "What's the weather in Lisbon?"}],
    tools=TOOLS,
    handlers={"get_weather": get_weather},   # every declared tool needs a handler (checked up front)
    max_iterations=4,
)

print(run.result.text)         # final answer
print(run.iterations, run.tool_calls_made)
print(run.messages)            # full transcript, assistant + tool turns included
```

Tool failures never kill the request: bad JSON arguments, unknown tool names and handler
exceptions are returned to the model as `{"role": "tool", "content": "{\"error\": ...}"}`.

### Guards

| Guard | Default | Per-call override | Stops when |
| --- | --- | --- | --- |
| `max_iterations` | `8` | ✅ | assistant turns exceed the limit |
| `max_tool_calls` | `200` | ✅ | total tool executions exceed the limit |
| `max_consecutive_tool_errors` | `3` | ✅ | N consecutive tool errors |
| `max_identical_tool_calls` | `4` | ✅ | same tool + arguments recur N times |
| `max_seconds` | unset | ✅ | wall-clock budget expired |

Tripping a guard raises `LLMToolLoopError` with `stop_reason`, `messages`, `iterations` and
`tool_calls_made` — the partial transcript is never lost.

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
| `raw` | `Any` | Original litellm response |

Thinking tokens: providers that report `usage.completion_tokens_details.reasoning_tokens` are used
as-is. Otherwise the client tokenizes the reasoning text (the same approach litellm uses for streamed
reasoning) and flags the result as estimated. llama.cpp reports exact reasoning tokens **only when
streaming** with `stream_options={"include_usage": True}`.

## Errors

Everything litellm can raise is translated once, in `models/llm_client.py`:

| Exception | Raised for |
| --- | --- |
| `LLMAuthError` | invalid/missing credentials (never retried) |
| `LLMRateLimitError` | provider throttling |
| `LLMTimeoutError` | request timeout |
| `LLMConnectionError` | endpoint unreachable |
| `LLMContextLengthError` | prompt exceeds the context window |
| `LLMRequestError` | provider rejected the payload |
| `LLMError` | base class / anything unmapped |
| `LLMToolLoopError` | a tool-loop guard tripped (has the partial transcript) |

All of them expose `.original`, the underlying exception.

## Logging

```python
import logging
logging.basicConfig(level=logging.INFO)
```

Each request logs model, `api_base`, message count, tool names, temperature, `max_tokens`, stream
flag and the thinking mode; each response logs latency, finish reason, tool-call count and token
usage; each tool logs its name, arguments (truncated) and duration. `LOG_PAYLOADS=true` adds full
bodies at DEBUG — `api_key` is always redacted.

## Project layout

```text
config.py                 # pydantic-settings Settings (env/.env/CLI)
main.py                   # scratch demo (chat / tools / stream)
models/llm_client.py      # LLMClient, LLMResult, LLMStreamChunk, LLMToolRunResult
models/errors.py          # exception hierarchy
tests/test_config.py      # Settings ↔ .env.example parity, demo flags
tests/test_llm_client.py  # defaults, thinking, metrics, streaming, tool loop guards
```

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v   # 29 tests, no network
.venv/bin/python main.py                            # chat demo
LLM_DEMO_STREAM=true .venv/bin/python main.py       # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py        # tool-calling demo
```

VS Code tasks are provided: **Run unit tests**, **Run demo (chat)**, **Run demo (stream)**,
**Run demo (thinking visible)**.

## Troubleshooting

- **`LLM Provider NOT provided`** — `MODEL_NAME` needs a prefix: `openai/gemma4-e4b`.
- **`tenacity import failed`** — litellm's retry path imports `tenacity` lazily and no longer
  declares it; it is listed in `requirements.txt`. Keep it there while `NUM_RETRIES > 0`.
- **`Field required` / `Extra inputs are not permitted`** — `.env` is resolved relative to the
  current working directory, and every key in it must map to a `Settings` field.
- **Unknown CLI flag terminates the app** — `cli_parse_args=True` uses a strict argparse parser.
  Prefer env vars over ad-hoc flags.
- **Slow first token with thinking on** — reasoning tokens stream first; measure
  time-to-first-answer-token, not time-to-first-token.

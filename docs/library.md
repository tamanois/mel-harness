# Using the library

Back to the [README](../README.md).

The library surface is deliberately small: `LLMClient.complete()` and `.stream()`, the result
dataclasses, and the exception hierarchy. It applies provider defaults once, normalizes
`thinking`, turns image sources into data URLs, reports timing and tokens, and maps every litellm
exception onto one typed hierarchy. Only `client/` imports litellm.

## Chat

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

## Images

```python
result = client.complete(
    "What is in these pictures?",
    images=["https://example.com/cat.jpg", "./receipt.png"],
)
```

Paths, URLs and data URLs all work. Each image is downloaded with browser-like headers,
EXIF-corrected, scaled to `IMAGE_MAX_SIDE` and re-encoded: PNG when the source has alpha, JPEG
otherwise. Images ride on a trailing `user` message.

## Streaming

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

## Tool calling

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

## Agents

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

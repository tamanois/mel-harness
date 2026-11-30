# AGENTS.md

Guidelines for AI coding agents working in this repository. Read this before changing code.

## What this project is

A synchronous, opinionated wrapper around `litellm.completion`. The library surface is deliberately
small: `LLMClient.complete()` (chat, images, tool loop) and `.stream()`, the result dataclasses, and an
exception hierarchy in `models/errors.py`. `main.py` is a scratch demo entry point; the demo code
lives in `demo/`.

## Golden rules

1. **Sync only.** Do not introduce `asyncio` or `litellm.acompletion`. The whole API is synchronous by design.
2. **Callers never import litellm.** litellm types and exceptions stop at `models/llm_client.py`.
3. **Smallest coherent diff.** No opportunistic refactors, reformatting, or renames while fixing something else.
4. **Reuse before adding.** Extend `_build_kwargs`, `_translate`, `_to_result`, `_run_handler` rather than
   creating parallel paths.
5. **Every new setting needs two edits**: a field in `config.py` *and* a documented key in `.env.example`.
   `tests/test_config.py` enforces parity and will fail otherwise.
6. **Pin every dependency** with `~=` in `requirements.txt`. No new runtime dependency without a one-line justification comment.
7. **Never log secrets.** `api_key` is redacted in `_redact`; payload logging stays behind `LOG_PAYLOADS`.
   Image `data:` URLs are truncated in logged payloads — never add a path that prints base64.
8. **No dead code**: remove unused imports, prints, commented blocks.
9. **Images leave as data URLs.** Local paths, HTTP(S) URLs and `data:` URLs are normalized in
   `models/images.py` (browser-like headers, EXIF fix, resize, re-encode) before reaching litellm.

## Commands

```bash
.venv/bin/python -m unittest discover -s tests -v    # all tests, no network
.venv/bin/python main.py                             # demo (chat)
LLM_DEMO_STREAM=true .venv/bin/python main.py        # streaming demo
LLM_DEMO_TOOLS=true .venv/bin/python main.py         # tool-calling demo
LLM_DEMO_IMAGE=./photo.jpg .venv/bin/python main.py  # vision demo
```

VS Code tasks: `Run unit tests`, `Run demo (chat)`, `Run demo (stream)`, `Run demo (thinking visible)`,
`Run demo (image)`.

Always use the venv interpreter; never `python3` from PATH.

## Architecture map

| File | Responsibility |
| --- | --- |
| `config.py` | `Settings` (pydantic-settings): env vars, `.env`, CLI, frozen |
| `models/llm_client.py` | `LLMClient`, `LLMResult`, `LLMStreamChunk`, kwargs building, image attachment, response normalization, logging |
| `models/images.py` | Image download → EXIF fix → resize → data URL; `image_part` content helper |
| `models/errors.py` | `LLMError` hierarchy, `LLMImageError`, `LLMToolLoopError` (carries partial transcript) |
| `demo/` | Demo runners (`chat`, `tools`, `stream`, `image`) plus rendering and prompt helpers |
| `main.py` | Demo dispatch only, selected by `LLM_DEMO_*` settings |
| `tools.py` | Demo tool schema and handler (`get_weather`) |
| `tests/` | `unittest`, fully mocked, no network |

## Invariants to preserve

**Defaults layering** — precedence is call kwarg → `Settings` default → hardcoded. `UNSET` (the
`_Unset` sentinel) distinguishes "not given" from an explicit `None`. `None` values are dropped in
`_build_kwargs` so litellm keeps provider defaults.

**Thinking normalization** (all in `_build_kwargs`):
`True/False` → `extra_body.chat_template_kwargs.enable_thinking`; `str` → `reasoning_effort`;
`Mapping` → native `thinking`. Caller-supplied `extra_body` wins on a deep merge.

**Image normalization** (`models/images.py`) — every `images=` entry is decoded, EXIF-corrected, scaled
to `IMAGE_MAX_SIDE`, then re-encoded as a data URL (PNG when the source has alpha, JPEG otherwise).
Remote sources are fetched with `User-Agent`, `Accept`, `Accept-Language` and a URL-derived `Referer`;
downloads are capped at `IMAGE_MAX_DOWNLOAD_BYTES`. Failures raise `LLMImageError`; images attach to
a trailing `user` message only.

**Error boundary** — `_translate()` maps litellm exceptions once. Never let a raw litellm exception
escape a public method. Preserve the original on `.original`.

**Tool loop contract** (`complete(..., tools=..., handlers=...)`):
- `_validate_tools` runs first and raises `ValueError` for malformed schemas or declared tools without handlers.
- The assistant message is echoed verbatim (including `tool_calls`), then one `role="tool"` message per
  call with the matching `tool_call_id`.
- Bad JSON, unknown tool names and handler exceptions become tool error messages — they must **not** raise.
- Guards (iterations, call budget, consecutive errors, identical calls, wall clock) raise
  `LLMToolLoopError` carrying `stop_reason`, `messages`, `iterations`, `tool_calls_made`.

**Metrics** — `prefill_tokens_per_second` / `decode_tokens_per_second` come from llama.cpp's
`timings` block (`response.model_extra["timings"]`). `thinking_tokens` prefers
`usage.completion_tokens_details.reasoning_tokens`; otherwise it is estimated via
`litellm.utils.token_counter` and `thinking_tokens_estimated` is set. Estimation failures must return
`None`, never raise.

## Testing conventions

- Framework: stdlib `unittest`. Do not introduce pytest.
- Patch the module-level symbol, which is what `_completion()` resolves at call time:
  `mock.patch.object(llm_client_module, "completion", return_value=...)`.
- Build fake responses with the local `_Response` / `_Message` / `_ToolCall` / `_StreamChunk` helpers;
  provider extras go in `model_extra`.
- Isolate config from the developer's machine:

  ```python
  with mock.patch.dict(os.environ, {}, clear=True):
      settings = Settings(_cli_parse_args=[], _env_file=None, **values)
  ```

  `_cli_parse_args=[]` stops `Settings` from consuming unittest's argv; clearing the environment is
  required because VS Code's Python extension exports `.env` into terminals.
- Tests must be deterministic: no sleeps, no network, no ordering dependencies.
- Image tests generate fixtures with Pillow under `tempfile` and patch `models.images.urlopen` for
  downloads; never fetch a real URL.
- Any behavior change needs a test; any guard or error path needs a failure-case test.

## Known pitfalls

- `MODEL_NAME` needs a provider prefix (`openai/gemma4-e4b`); otherwise litellm raises
  `BadRequestError: LLM Provider NOT provided`.
- `tenacity` is required whenever `NUM_RETRIES > 0` — litellm's `completion_with_retries()` imports it
  lazily and litellm no longer declares it. Its wrapper exception can mask the real provider error.
- `.env` is resolved relative to the process CWD, not the module. A different working directory means
  no config file.
- `cli_parse_args=True` uses a strict parser: any unknown CLI flag terminates the process.
- `stream()` returns a generator; no request is made until it is iterated.
- llama.cpp returns exact reasoning tokens only when streaming with `stream_options={"include_usage": True}`.
- Pylance synthesizes `Settings.__init__` from the fields, so optional-looking env values still need a
  field default to avoid `reportCallIssue`.
- Pillow is pinned to 12.x because 13 requires Python 3.11; this venv is 3.10.
- A CDN returning 403 for image downloads usually blocks the User-Agent: set `IMAGE_USER_AGENT`.
- `LOG_PAYLOADS` truncates `data:` image URLs; never log a raw base64 payload.

## Definition of done

- [ ] Behavior implemented with the smallest coherent diff and no unrelated edits.
- [ ] New/changed behavior covered by tests; existing tests still pass (`Ran N tests … OK`).
- [ ] `get_errors` clean on every touched Python file.
- [ ] `requirements.txt` updated and pinned if a dependency was added.
- [ ] `.env.example` and `README.md` updated when configuration or usage changed.
- [ ] No secrets, debug prints, TODO stubs, or unused imports left behind.
- [ ] Report includes real command output, not claims.

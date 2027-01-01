# Troubleshooting

Back to the [README](../README.md).

- **`LLM Provider NOT provided`** — `MODEL_NAME` needs a provider prefix: `openai/gemma4-e4b`.
- **`Field required` / `Extra inputs are not permitted`** — `.env` is read from the current
  directory, and every key must map to a `Settings` field.
- **An unknown CLI flag exits immediately** — `cli_parse_args=True` is a strict parser; prefer env
  vars.
- **`MAX_TOOL_ITERATIONS` is rejected** — it was renamed to `MAX_AGENT_LOOP`; update your `.env`.
- **A file path is rejected** — in limited mode only workspace and `.task/` paths are allowed
  (plus absolute paths inside this task's storage root). Use `LLM_AGENT_ACCESS_MODE=full`
  (the default) or stay inside the workspace.
- **A command cannot find a `.task/...` path** — `.task/...` is a file-tool alias and is not a
  directory in the shared workspace. In `exec_command` / `job` use `$LLM_AGENT_TASK_STORAGE/...`
  (e.g. `$LLM_AGENT_TASK_STORAGE/evidence/...`, `$LLM_AGENT_TASK_STORAGE/uploads/...`), or set
  `cwd` to `.task/...` or the absolute storage path.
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

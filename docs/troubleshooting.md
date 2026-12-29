# Troubleshooting

Back to the [README](../README.md).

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

## Windows

- **A command fails with `execution shell unavailable`, or the exec tools are missing** — the shell
  named by `LLM_AGENT_EXEC_SHELL` is not installed. `auto` needs PowerShell 7 (`pwsh`) or Windows
  PowerShell 5.1 on `PATH`; `bash` needs Git for Windows. Check the startup warning.
- **The model keeps writing bash (`&&`, `rm -rf`, `export`)** — Windows PowerShell 5.1 has no `&&`.
  The tool description says which shell is in use; installing PowerShell 7 (`winget install
  Microsoft.PowerShell`) accepts `&&`, or set `LLM_AGENT_EXEC_SHELL=bash` to use Git Bash.
- **`UnicodeEncodeError` in the console** — the entry points switch stdout/stderr to UTF-8; when
  embedding the library, start Python with `PYTHONUTF8=1`. Native programs may still print the OEM
  code page.
- **`A required privilege is not held by the client` (symlinks)** — creating a symlink needs
  Developer Mode (Settings → For developers) or an elevated shell. The file tools never need to
  create one; only tests and your own links do, and the symlink tests skip without it.
  Directory junctions are treated like symlinks: not followed by recursive listing or search.
- **A file name is rejected** — confined paths refuse names Windows would reinterpret: drive,
  UNC and device paths, `name:stream`, reserved names (`NUL`, `COM1`, …) and trailing dots/spaces.
  `.task\evidence\x` and `.task/evidence/x` are the same path.
- **`PermissionError` / `WinError 32` while replacing a file** — an editor, indexer or antivirus
  holds it open. The harness retries briefly; close the program if it persists. The log file may
  skip a rotation for the same reason and keeps appending.
- **`pip install` fails with a path-too-long error** — enable long paths
  (`LongPathsEnabled=1`, Windows 10 1607+) or create the virtualenv in a shorter path.
- **`SSL: CERTIFICATE_VERIFY_FAILED` / `self-signed certificate in certificate chain`** — a
  corporate proxy re-signs HTTPS. The entry points already use litellm's bundled model-price map
  instead of downloading it (`core/bootstrap.py`; set `LITELLM_LOCAL_MODEL_COST_MAP=False` in the
  environment, not `.env`, to opt back in). When embedding the library or running tests, set
  `LITELLM_LOCAL_MODEL_COST_MAP=True` yourself. For other HTTPS calls point Python and Node at the
  proxy's CA (`REQUESTS_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`).
- **`npm ci` fails with `Missing: lightningcss-win32-x64-msvc from lock file`** — use
  `npm --prefix webui install` (what `cli/setup.py --webui` and `make webui` run); the committed
  lockfile lists every platform's optional binaries.
- **The firewall asks about Python** — the web UI binds `0.0.0.0` by default so other machines can
  reach it. Set `WEB_HOST=127.0.0.1` for a local-only server, or `WEB_AUTH_TOKEN` to require a
  token.

# Tools and capabilities

Back to the [README](../README.md).

Extra capabilities wired into the agent beyond the core file and web tools: durable memory,
reusable skills, browser automation and desktop control. The file sandbox and tool policy are
covered in [`AGENTS.md`](../AGENTS.md).

## Global memory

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

## Skills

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

## Browser tools

Two paths, for different jobs.

**`browser_fetch`** fetches one page with Python Playwright when plain `web_fetch` is blocked. The
package is in `requirements.txt`; the browser binary is not:

```bash
.venv/bin/python -m playwright install chromium
```

On Windows use `.\.venv\Scripts\python.exe -m playwright install chromium`, or let
`py -3 cli/setup.py --browsers` install both browsers below.

**`browser_explore`** drives the `@playwright/mcp` server and is on by default. It needs Node 20+,
`npx` and its own Chromium:

```bash
npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing
```

The default command is `npx --yes @playwright/mcp@0.0.86 --browser chromium`. Override
`BROWSER_MCP_COMMAND` to pin another server, or set it empty to drop the tool. The `--browser
chromium` flag is required: the server otherwise uses the system Chrome channel. A missing `npx`
logs one warning and omits the tool instead of failing the run. On Windows the launcher is
resolved through `PATH`/`PATHEXT` (so `npx` finds `npx.cmd`) and the default command needs no
change; the server, Node and every browser process it starts are stopped together when the tool
closes or the run stops.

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
and the deny policy are in [`AGENTS.md`](../AGENTS.md).

## Computer tools

**`computer_use`** drives the desktop through the [Cua Driver](https://cua.ai/docs/cua-driver) MCP
server. It is opt-in: set `COMPUTER_MCP_COMMAND=cua-driver mcp` (empty disables it). It needs a
real desktop session (macOS 14+, Windows 10/11, or a 64-bit Linux desktop with X11/XWayland +
AT-SPI 2). Install and verify:

```bash
make cua            # or: /bin/bash -c "$(curl -fsSL https://cua.ai/driver/install.sh)" && cua-driver permissions grant
make doctor         # confirm the driver sees your apps (cua-driver doctor)
```

On Windows install it from PowerShell (the same step `make cua` runs there, or without make):

```powershell
py -3 cli/setup.py --step cua      # or: irm https://cua.ai/driver/install.ps1 | iex
py -3 cli/setup.py --step doctor   # or: cua-driver doctor
```

Open a new terminal after installing so `cua-driver` is on `PATH`. `make cua` and `make doctor` work
on Windows too (GNU make, e.g. `winget install ezwinports.make`); the Makefile only calls
`cli/setup.py`.

`COMPUTER_MCP_COMMAND` may keep its default `env CUA_DRIVER_RS_ENABLE_WAYLAND=1 cua-driver mcp`
on every platform: where there is no `env` program (Windows) the leading `NAME=value` words are
passed to the server as environment variables.

The executor sees one `computer_use(objective, context)` tool. The raw Cua tools stay in a
sub-agent behind a deny-by-default allow-list, and its screenshots use the same vision model
(`LLM_AGENT_VISION_*`). Point the sub-agent at its own model with `LLM_AGENT_COMPUTER_*`. A missing
`cua-driver` logs one warning and omits the tool instead of failing the run.

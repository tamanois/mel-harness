# Mel-harness

A local-first agent harness built on [`litellm`](https://docs.litellm.ai/): give it a goal and it
plans, uses tools, asks before running shell commands and reviews its own work — from a web UI or
the terminal.

![Mel-harness running a task: task sidebar, tool activity, the agent's answer and the status strip](docs/images/hero.png)

## What it is

Mel-harness puts an agent loop around any provider litellm supports — a local `llama.cpp`/vLLM
server or a hosted API. The core is a small Python library (`LLMClient`, `Agent`, `ChatSession`);
on top of it sit a terminal CLI and a FastAPI + React web UI. Everything the agent does is kept
per task: transcript, plan, evidence, working notes and run records.

- **Plans before it works.** A planner writes a checklist, optionally asks clarifying questions
  and the executor ticks each step as it completes it.
- **Uses real tools.** Workspace file tools, web search/fetch, a Playwright browser, desktop
  control (Cua Driver), shell commands and background jobs.
- **Asks before acting.** Shell commands go through a command reviewer (SAFE runs, MEDIUM asks,
  RISKY is rejected) or an approval card; `sudo`/`doas`/`su` are always refused.
- **Reviews its own work.** A read-only task reviewer verifies each ticked step against the
  workspace and evidence, unticks what it cannot prove, and in `fix` mode hands work back.
- **Remembers.** Per-task working notes, durable cross-run memory and a reusable skills library.
- **Tells you when it is done.** Desktop and Telegram notifications with a short model-written
  summary of every completed run.

## Quick start

Requirements: Python 3.10+, a litellm provider (a local `llama.cpp`/vLLM server or a hosted API),
Node 20+ for the browser tools and the web UI build. Linux, macOS and native Windows 10/11 are
supported; Windows needs no WSL (see [Windows](#windows)).

```bash
git clone https://github.com/tamanois/mel-harness.git && cd mel-harness
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # set MODEL_NAME, plus API_BASE / API_KEY for a local server
make web                    # build the SPA if missing, then serve http://localhost:8300
```

`make setup` runs the whole install in one command: Python dependencies, browser engines, Cua
Driver, the web UI build and `.env`. Open <http://localhost:8300>, type a goal and watch it run —
or use the CLI:

```bash
.venv/bin/python cli/run_agent.py --goal "Create notes.txt containing hello, then read it back."
```

Files the agent works on live in `LLM_AGENT_WORKSPACE` (`~/mel-workspace` by default). The test
suite is fully mocked, so you can check the wiring without a live endpoint:

```bash
.venv/bin/python -m unittest discover -s tests -q
```

### Windows

Native Windows has no `make` or bash by default, so `cli/setup.py` does the same install with
Python alone (the Makefile also works on Windows with GNU make and just calls that script).
Run everything from PowerShell in the repository root, calling the virtualenv's interpreter
directly (no activation, no execution-policy change):

```powershell
py -3 cli/setup.py --browsers --cua --webui   # venv, dependencies, .env, Chromium, Cua Driver, web UI
py -3 cli/setup.py --step doctor              # verify the Cua Driver (open a new terminal first)
.\.venv\Scripts\python.exe -m web.app     # serve http://localhost:8300
.\.venv\Scripts\python.exe cli/run_agent.py --goal "Create notes.txt containing hello, then read it back."
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

- **Shell.** `exec_command` and `job` run PowerShell: `pwsh` (7+) when installed, otherwise
  Windows PowerShell 5.1. The model is told which one, so it writes PowerShell rather than bash.
  Set `LLM_AGENT_EXEC_SHELL=bash` to use Git Bash instead; an explicitly chosen shell that is not
  installed disables the exec tools rather than silently switching dialect.
- **Process cleanup.** Every command, background job, MCP server (and the browser it starts) and
  web worker runs in a kill-on-close Windows Job Object, so a stop, a timeout or the harness
  exiting ends the whole process tree.
- **Approvals.** `manual` and `review` prompts work in a normal console window, with the same
  timeout behavior as on Linux.
- **Browser tools** work with Node.js's `npx`; `cli/setup.py --browsers` installs both browsers.
  `computer_use` needs the Cua Driver: `py -3 cli/setup.py --step cua` (runs
  `irm https://cua.ai/driver/install.ps1 | iex`).
- **Limits.** Authorization is not isolation (as everywhere). File permissions follow Windows ACLs,
  not POSIX modes: the harness never changes them. Skills that ship `.sh` scripts need Git Bash.
  See [docs/troubleshooting.md](docs/troubleshooting.md) for symlink, long-path and certificate
  problems.

### Web search and fetch

`web_search` and `web_fetch` talk to endpoints you run; unless one is configured, that tool is not
offered to the agent.

- **Search** needs a [SearXNG](https://docs.searxng.org/) server (with JSON output enabled); point
  `WEB_SEARCH_URL` at its search endpoint.
- **Fetch** uses the public, Crawl4AI-based [`tamanois/web-fetcher`](https://hub.docker.com/r/tamanois/web-fetcher)
  image; point `WEB_FETCH_URL` at it.

```dotenv
WEB_SEARCH_URL=http://localhost:8080/search
WEB_FETCH_URL=http://localhost:8000/fetch
```

## What it looks like

![The plan drawer: the plan as Markdown with its step checklist ticked as work completes](docs/images/plan.png)

With a plan, the executor ticks each step as it finishes it; the Panel drawer keeps the plan, the
agent's context usage and the workspace files one click away.

![The Settings page: every configuration field, stored in .web-settings.json](docs/images/settings.png)

Everything configurable in `.env` is also editable in Settings (stored in a `.web-settings.json`
overlay; secrets never leave the server). A Dependencies page probes and installs optional
extras, and a health page reports the resolved configuration.

## Configuration

`core/config.py` is the single source of truth. Precedence is call keyword → environment variable
→ `.env` → field default, and every field is also a `--kebab-case` CLI flag. The settings you will
actually touch:

| Variable | Default | What it does |
| --- | --- | --- |
| `MODEL_NAME` | `gpt-4` | litellm model id; add a provider prefix if litellm cannot map the name |
| `API_BASE` | falls back to `LLM_HOST` | OpenAI-compatible base URL; local servers usually need `/v1` |
| `API_KEY` | `none` | provider key; local servers ignore it |
| `LLM_AGENT_EXEC_MODE` | `review` | `disabled`, `manual`, `review`, `permissive`, `dangerous` |
| `LLM_AGENT_ACCESS_MODE` | `full` | `full` reaches the whole filesystem; `limited` sandboxes file tools |
| `LLM_AGENT_PLAN_MODE` | `off` | `off`, `only`, `auto` (+ `existing` via env/CLI) |

Filesystem access defaults to `full` (the agent can use absolute paths anywhere) and shell
execution defaults to `review`. See [docs/configuration.md](docs/configuration.md) for every mode
and what it allows; `.env.example` documents every key.

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/cli.md](docs/cli.md) | The CLI: goals, plan modes, resume, review-only, demos and tests |
| [docs/web-ui.md](docs/web-ui.md) | The web interface, its API and frontend development |
| [docs/configuration.md](docs/configuration.md) | Settings, access modes, shell execution, logging |
| [docs/tools.md](docs/tools.md) | Global memory, skills, browser and computer tools |
| [docs/notifications.md](docs/notifications.md) | Desktop, Telegram and in-browser notifications |
| [docs/library.md](docs/library.md) | Using `LLMClient` and `ChatSession` from Python |
| [docs/architecture.md](docs/architecture.md) | Project layout |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Common errors and fixes |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |
| [commands.md](commands.md) | Copy-paste command cheat sheet |
| [AGENTS.md](AGENTS.md) | Architecture map, placement rules and invariants |

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v   # all tests, no network
.venv/bin/python main.py                            # chat demo
.venv/bin/python cli/smoke_agent.py --offline       # offline wiring check
npm --prefix webui test                             # frontend unit tests
npm --prefix webui run test:e2e                     # Playwright e2e (mock server)
```

More demo runners and VS Code tasks: [docs/cli.md](docs/cli.md) and [commands.md](commands.md).

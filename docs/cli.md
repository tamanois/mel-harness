# Running the agent (CLI)

Back to the [README](../README.md).

`cli/run_agent.py` takes a goal or opens an interactive session. Its arguments are `Settings`
fields, so anything you can set in `.env` also works as a flag (`--goal`, `--plan-mode`,
`--resume`, `--task-id`, `--review-only`, `--full` and `--workspace` are the short forms).

```bash
.venv/bin/python cli/run_agent.py --goal "Summarise Hamlet in 3 bullets" --llm-agent-tools false
.venv/bin/python cli/run_agent.py --llm-agent-interactive true
.venv/bin/python cli/run_agent.py --goal "Create a product CRUD API" --plan-mode auto
```

On Windows run the same commands with `.\.venv\Scripts\python.exe` in PowerShell (see
[commands.md](../commands.md)). Press Ctrl+C once to stop the run gracefully (running commands,
jobs and MCP servers are killed); press it again to exit at once.

- **Plan.** `--plan-mode only` writes a plan and stops; `auto` plans, then executes;
  `existing` runs the plan already on disk. Progress lives in a write-protected state file.
- **Resume.** `--resume` continues the latest task with its plan and progress. `--task-id <id>`
  picks a specific one, and `--replan` rewrites the plan instead of reusing it.
- **Review.** `--review-only` audits a finished task without running the goal. With
  `LLM_AGENT_TASK_REVIEWER_MODE=review|fix`, a read-only reviewer checks the ticks and, in `fix`
  mode, hands unfinished work back to the executor.
- **Stop.** Ctrl+C cancels the run's whole scope: foreground commands, background jobs and MCP
  servers it started are killed and the loop ends at its next assistant-turn boundary; a second
  Ctrl+C exits immediately.
- **Memory.** `web_fetch` saves payloads as evidence, `task_working_notes` records findings for
  this task, `global_memory_remember` / `global_memory_recall` keep durable cross-run facts, and
  `investigate` delegates a narrow question to a read-only sub-agent.
- **Vision.** `describe_image` sends a workspace path or an http(s) URL to the vision model and
  returns a description. Point `LLM_AGENT_VISION_*` at a multimodal endpoint.

The internals (compaction, guards, the file sandbox, the review loop) are in
[`AGENTS.md`](../AGENTS.md). Common commands are collected in
[`commands.md`](../commands.md).

## Demos and tests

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

`--llm-images` takes a JSON list because image sources can contain commas. The smoke test runs two
live turns and stays out of `unittest`, so the suite never touches the network. VS Code tasks
mirror these commands.

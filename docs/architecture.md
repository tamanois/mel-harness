# Project layout

Back to the [README](../README.md).

```text
main.py        # launcher: delegates to cli/demo.py
core/          # settings, errors, logging, run banners, metrics, text helpers, and the
               # cross-platform process/pipe/filesystem layer (processes, pipes, fsutil, stdio)
client/        # the only package that imports litellm (client, tool loop, images)
agents/        # Agent, ChatSession, planner, reviewers, task stores
tools/         # web, memory, investigate, files/ (sandbox), execution/ (shell: bash or PowerShell)
cli/           # entry points: run_agent, demo, eval_agent, smoke_agent, setup (cross-platform install)
scripts/       # manual maintenance tools (memory_cli.py)
demo/          # demo runners and rendering
web/           # FastAPI API + SSE server (one subprocess worker per run)
webui/         # React SPA (Vite, TypeScript)
tests/         # unittest suite, fully mocked
docs/          # feature and configuration docs (start at README.md)
commands.md    # copy-paste command cheat sheet
```

[`AGENTS.md`](../AGENTS.md) has the full architecture map, placement rules and invariants.

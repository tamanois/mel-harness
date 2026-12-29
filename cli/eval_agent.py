"""Manual evaluation harness for the agent's memory/context configurations.

This is **not** a unit test: it talks to a real endpoint and is non-deterministic,
so a single successful run proves nothing. Run several trials and compare.

Usage:
    .venv/bin/python cli/eval_agent.py --goal "..." --runs 5
    .venv/bin/python cli/eval_agent.py --goal "..." --runs 3 --variant memory
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import bootstrap  # noqa: E402,F401  (must precede every litellm import)

from agents import RunStatus  # noqa: E402
from agents.memory import MemoryStore  # noqa: E402
from agents.tasks import bind_workspace, resolve_task, runtime_relative  # noqa: E402
from cli.run_agent import build_session  # noqa: E402
from core.config import Settings  # noqa: E402
from core.logging_setup import configure_logging  # noqa: E402
from core.stdio import use_utf8_streams  # noqa: E402
from tools.files.paths import PathSandbox  # noqa: E402


@dataclass(frozen=True)
class Variant:
    """One configuration to compare."""

    name: str
    overrides: dict[str, Any]


VARIANTS: tuple[Variant, ...] = (
    # Reactive: elide almost every turn, no consolidation — the pre-memory baseline.
    Variant("reactive", {"llm_context_elide_ratio": 0.05, "llm_context_summary": False}),
    # Filesystem-only: append-only below the threshold, evidence persisted, no checkpoint.
    Variant("filesystem", {"llm_context_summary": False}),
    # Memory-aware: checkpoint consolidation; forced compaction via a small window.
    Variant("memory", {"llm_context_tokens": 8_000}),
)


@dataclass(slots=True)
class Sample:
    status: str
    elapsed_s: float
    tokens: int
    tool_calls: int
    compactions: int
    prefill_tps: float | None
    na_rows: int


def _run_once(settings: Settings, goal: str) -> Sample:
    layout = resolve_task(settings, goal)
    workspace_settings = bind_workspace(settings, layout)
    container_sandbox = PathSandbox(settings.llm_agent_dir)
    store = (
        MemoryStore(
            container_sandbox, runtime_relative(layout, settings.llm_agent_task_memory_dir)
        )
        if settings.llm_agent_tools
        else None
    )
    session = build_session(
        workspace_settings,
        memory_store=store,
        on_compaction=store.record_checkpoint if store is not None else None,
        task_root=layout.storage,
    )
    run = session.send(goal)
    answer = (run.text or "").lower()
    return Sample(
        status=run.status.value,
        elapsed_s=(run.elapsed_ms or 0.0) / 1000,
        tokens=int(run.usage.get("total_tokens") or 0),
        tool_calls=run.tool_calls_made,
        compactions=run.compactions,
        prefill_tps=run.prefill_tokens_per_second,
        na_rows=answer.count("n/a"),
    )


def _mean(values: list[float]) -> str:
    return f"{statistics.fmean(values):.1f}" if values else "-"


def _summarize(name: str, samples: list[Sample]) -> str:
    completed = sum(1 for sample in samples if sample.status == RunStatus.COMPLETED.value)
    prefills = [sample.prefill_tps for sample in samples if sample.prefill_tps is not None]
    return (
        f"{name:<12} {len(samples):>4} {completed:>4} "
        f"{_mean([s.elapsed_s for s in samples]):>8} "
        f"{_mean([float(s.tokens) for s in samples]):>11} "
        f"{_mean([float(s.tool_calls) for s in samples]):>9} "
        f"{_mean([float(s.compactions) for s in samples]):>8} "
        f"{_mean(prefills):>9} "
        f"{sum(s.na_rows for s in samples):>5}"
    )


def main() -> int:
    use_utf8_streams()
    parser = argparse.ArgumentParser(description="Compare agent memory/context configurations.")
    parser.add_argument("--goal", required=True, help="Task to run repeatedly.")
    parser.add_argument("--runs", type=int, default=3, help="Trials per variant.")
    parser.add_argument(
        "--variant",
        action="append",
        choices=[variant.name for variant in VARIANTS],
        help="Restrict to one or more variants (default: all).",
    )
    args = parser.parse_args()

    base = Settings(_cli_parse_args=[])
    configure_logging(base)
    selected = [variant for variant in VARIANTS if not args.variant or variant.name in args.variant]

    print(
        f"{'variant':<12} {'runs':>4} {'ok':>4} {'avg_s':>8} {'avg_tokens':>11} "
        f"{'avg_calls':>9} {'compact':>8} {'prefill':>9} {'n/a':>5}"
    )
    for variant in selected:
        settings = base.model_copy(update=variant.overrides)
        samples = [_run_once(settings, args.goal) for _ in range(max(1, args.runs))]
        print(_summarize(variant.name, samples))

    print(
        "\nNote: prefill is the final turn's tokens/second (a cache proxy), and n/a counts "
        "literal 'N/A' rows. These are signals, not proof: re-run before concluding."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

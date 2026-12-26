#!/usr/bin/env python3
"""Run the unit suite in parallel batches: the fastest way to run every test.

``unittest discover`` runs every test serially in one interpreter, so the wall
time is the sum of all tests plus one process's state bleeding into later modules.
This runner splits the test modules into ``--jobs`` balanced batches and runs
each batch in its own interpreter: the suite finishes in roughly the time of its
slowest batch, modules cannot leak state into each other, and a batch failure
still prints the failing batch's full output.

Usage:
    scripts/run_tests.py                 # all tests, one batch per core
    scripts/run_tests.py -j 4            # four batches
    scripts/run_tests.py --serial        # plain `unittest discover`
    scripts/run_tests.py test_web test_ # only modules whose name contains a filter
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"

#: Modules heavier than this are split into their TestCase classes so one heavy
#: module does not become the critical path of the parallel run.
SPLIT_THRESHOLD = 5.0
#: ``class Name(Base, ...):`` lines, to find a module's test classes without importing it.
_CLASS_RE = re.compile(r"^class\s+(\w+)\s*\(([^)]*)\)\s*:", re.MULTILINE)

#: Approximate seconds per module (from the timing harness), used only to balance
#: the batches longest-first. Unlisted modules count as ``DEFAULT_WEIGHT``; a new
#: slow module still runs, it just may make its batch the slowest one.
WEIGHTS = {
    "test_run_agent": 10.0,
    "test_skills": 4.0,
    "test_web_app": 4.0,
    "test_global_memory": 4.0,
    "test_web_runner": 3.0,
    "test_llm_client": 3.0,
    "test_config": 3.0,
    "test_web_runner_phases": 2.0,
    "test_web_dependencies": 2.0,
    "test_memory_cli": 2.0,
    "test_web_workers": 2.0,
    "test_planner": 1.5,
    "test_notify": 1.0,
    "test_tasks": 1.0,
}
DEFAULT_WEIGHT = 0.5


def discover(filters: list[str]) -> list[str]:
    """Test module stems (``test_x``), narrowed by substring filters when given."""
    modules = sorted(path.stem for path in TESTS.glob("test_*.py"))
    if filters:
        modules = [name for name in modules if any(part in name for part in filters)]
    return modules


def class_jobs(module: str, weight: float) -> list[tuple[str, float]] | None:
    """Split a heavy module into ``module.ClassName`` jobs (``None`` when not heavy)."""
    if weight < SPLIT_THRESHOLD:
        return None
    source = (TESTS / f"{module}.py").read_text(encoding="utf-8")
    bases = {
        name: [base.strip().split(".")[-1] for base in raw.split(",") if base.strip()]
        for name, raw in _CLASS_RE.findall(source)
    }
    cases = {name for name, parents in bases.items() if "TestCase" in parents}
    grew = True
    while grew:
        grew = False
        for name, parents in bases.items():
            if name not in cases and any(parent in cases for parent in parents):
                cases.add(name)
                grew = True
    if len(cases) < 2:
        return None
    return [(f"{module}.{name}", weight / len(cases)) for name in sorted(cases)]


def units(modules: list[str]) -> list[tuple[str, float]]:
    """Run units: the whole module, or one job per TestCase class for heavy modules."""
    out: list[tuple[str, float]] = []
    for name in modules:
        weight = WEIGHTS.get(name, DEFAULT_WEIGHT)
        out.extend(class_jobs(name, weight) or [(name, weight)])
    return out


def split_batches(jobs: list[tuple[str, float]], count: int) -> list[list[str]]:
    """Longest-processing-time packing: heaviest units first, into the lightest bin."""
    bins: list[list[str]] = [[] for _ in range(max(1, count))]
    loads = [0.0] * len(bins)
    for name, weight in sorted(jobs, key=lambda item: -item[1]):
        target = min(range(len(bins)), key=lambda index: loads[index])
        bins[target].append(name)
        loads[target] += weight
    return [batch for batch in bins if batch]


def summary_line(output: str) -> str:
    """The batch's ``Ran N tests`` / verdict line, for the aggregate report."""
    for line in reversed(output.splitlines()):
        text = line.strip()
        if text == "OK" or text.startswith("OK (") or text.startswith("FAILED"):
            return text
    return "no verdict"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("filters", nargs="*", help="module name substrings to run")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=int(os.environ.get("TEST_JOBS") or 0),
        help="parallel batch count (default: one per CPU, capped by module count)",
    )
    parser.add_argument("--serial", action="store_true", help="plain `unittest discover`")
    parser.add_argument("-v", "--verbose", action="store_true", help="per-test lines")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    if args.serial or args.filters:
        # A filtered run is tiny; discovery keeps it simple.
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
        if args.verbose:
            command.append("-v")
        if len(args.filters) == 1:
            command.extend(["-p", f"{args.filters[0]}*.py"])
        code = subprocess.run(command, cwd=str(ROOT), check=False).returncode
        print(f"total {time.perf_counter() - started:.1f}s")
        return code

    modules = discover([])
    # One batch per core is not always fastest: every batch pays ~5 s of interpreter
    # and litellm imports, so past ~6 batches the duplicated imports outweigh the
    # parallelism on a 4-core/8-thread box. TEST_JOBS or -j overrides it.
    jobs = args.jobs or min(os.cpu_count() or 1, 6)
    batches = split_batches(units(modules), jobs)
    print(f"running {len(modules)} test modules in {len(batches)} batches", flush=True)

    # Batches are independent processes: start them all, report each as it ends.
    started_processes = []
    for batch in batches:
        process = subprocess.Popen(
            [sys.executable, "-m", "unittest"]
            + (["-v"] if args.verbose else [])
            + [f"tests.{name}" for name in batch],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        started_processes.append((time.perf_counter(), batch, process))
    failed = 0
    total_tests = 0
    for batch_started, batch, process in started_processes:
        output = process.communicate()[0] or ""
        elapsed = time.perf_counter() - batch_started
        match = re.search(r"Ran (\d+) tests?", output)
        total_tests += int(match.group(1)) if match else 0
        label = ", ".join(batch) if len(batch) <= 3 else f"{batch[0]} +{len(batch) - 1}"
        print(f"  {elapsed:5.1f}s  {summary_line(output):18s} {label}", flush=True)
        if process.returncode != 0:
            failed += 1
            print(f"--- output of batch: {', '.join(batch)} ---")
            print(output)
    print(f"ran {total_tests} tests in {time.perf_counter() - started:.1f}s ({len(batches)} batches)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

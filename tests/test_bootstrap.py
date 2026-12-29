"""The entry points default litellm to its bundled price map; embedding the library does not."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VARIABLE = "LITELLM_LOCAL_MODEL_COST_MAP"
ENTRY_POINTS = (
    "cli/run_agent.py",
    "cli/demo.py",
    "cli/smoke_agent.py",
    "cli/eval_agent.py",
    "web/app.py",
    "web/worker.py",
)
#: The first import of any of these can pull in litellm.
_LITELLM_PATHS = re.compile(r"^(?:from|import) (?:agents|client|tools|web|cli|litellm)\b")
_BOOTSTRAP = re.compile(r"^from core import bootstrap\b")


def _value(preset: str | None) -> str:
    environment = {key: value for key, value in os.environ.items() if key != VARIABLE}
    if preset is not None:
        environment[VARIABLE] = preset
    result = subprocess.run(
        [sys.executable, "-c", f"import core.bootstrap, os; print(os.environ.get('{VARIABLE}', '<unset>'))"],
        cwd=str(ROOT), env=environment, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


class BootstrapTests(unittest.TestCase):
    def test_importing_the_bootstrap_defaults_the_bundled_map(self) -> None:
        self.assertEqual(_value(None), "True")

    def test_an_explicit_value_wins(self) -> None:
        self.assertEqual(_value("False"), "False")

    def test_the_library_never_imports_it(self) -> None:
        for folder in ("client", "agents", "tools", "core"):
            for path in (ROOT / folder).rglob("*.py"):
                if path.name != "bootstrap.py":
                    self.assertNotIn("import bootstrap", path.read_text(encoding="utf-8"), str(path))

    def test_every_entry_point_imports_it_before_anything_that_loads_litellm(self) -> None:
        for relative in ENTRY_POINTS:
            with self.subTest(entry=relative):
                lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
                position = next(
                    (index for index, line in enumerate(lines) if _BOOTSTRAP.match(line)), None
                )
                self.assertIsNotNone(position, "does not import core.bootstrap")
                earlier = [line for line in lines[:position] if _LITELLM_PATHS.match(line)]
                self.assertEqual(earlier, [], "imports litellm-loading modules first")


if __name__ == "__main__":
    unittest.main()

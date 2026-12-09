"""Install the harness and optional browser prerequisites using only the stdlib."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
MCP_PACKAGE = "@playwright/mcp@0.0.86"


def install(root: Path, *, browsers: bool = False, use_system_ca: bool = False) -> None:
    environment = os.environ.copy()
    if use_system_ca:
        environment["NODE_USE_SYSTEM_CA"] = "1"
    npx = None
    if browsers:
        node = shutil.which("node")
        npx = shutil.which("npx.cmd" if os.name == "nt" else "npx")
        if not node or not npx:
            raise RuntimeError("Browser setup requires Node.js 20+ with npm/npx on PATH. Install Node.js LTS, then retry.")
        version = subprocess.run(
            [node, "--version"], check=True, capture_output=True, text=True, env=environment,
        ).stdout.strip()
        if int(version.lstrip("v").split(".")[0]) < 20:
            raise RuntimeError("Browser setup requires Node.js 20+. Install Node.js LTS, then retry.")

    directory = root / ".venv"
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True, env=environment)

    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(root / "requirements.txt")],
        cwd=root, env=environment, check=True,
    )
    if browsers:
        subprocess.run(
            [str(python), "-m", "playwright", "install", "chromium"],
            cwd=root, env=environment, check=True,
        )
        command = [str(npx), "--yes", MCP_PACKAGE, "install-browser", "chrome-for-testing"]
        if os.name == "nt":
            command = [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", *command]
        subprocess.run(command, cwd=root, env=environment, check=True)

    try:
        with (root / ".env").open("xb") as target:
            target.write((root / ".env.example").read_bytes())
    except FileExistsError:
        print("Existing .env preserved.")
    print("Setup complete. Configure MODEL_NAME, API_BASE and API_KEY in .env before live runs.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browsers", action="store_true", help="also install Python Chromium and the pinned MCP server/browser (requires Node.js 20+)")
    parser.add_argument("--use-system-ca", action="store_true", help="use Node's trusted system certificate store for browser downloads (requires a Node version supporting NODE_USE_SYSTEM_CA)")
    args = parser.parse_args(argv)
    try:
        install(ROOT, browsers=args.browsers, use_system_ca=args.use_system_ca)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
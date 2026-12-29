"""Cross-platform project setup: virtualenv, dependencies, ``.env``, optional browsers and web UI.

Runs on any Python 3.10+ before the project's own dependencies exist, so it uses only
the standard library. It replaces ``make setup`` where ``make`` and bash are not
available (native Windows) and behaves the same on Linux and macOS.

Usage:
    py -3 cli/setup.py               # Windows
    python3 cli/setup.py             # Linux / macOS
    ... cli/setup.py --browsers      # also Playwright Chromium and the MCP browser (Node.js 20+)
    ... cli/setup.py --webui         # also build the React SPA (Node.js + npm)
    ... cli/setup.py --cua           # also install the Cua Driver (computer_use)
    ... cli/setup.py --step doctor   # run one step: venv, install, env, browsers, webui,
                                     # webui-if-missing, cua, doctor

Re-running is safe: an existing ``.venv`` is reused and an existing ``.env`` is never replaced.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_WINDOWS = os.name == "nt"

#: Must match the default ``browser_mcp_command`` in ``core/config.py`` (a test enforces it).
MCP_PACKAGE = "@playwright/mcp@0.0.86"

CUA_INSTALL_URL_POSIX = "https://cua.ai/driver/install.sh"
CUA_INSTALL_URL_WINDOWS = "https://cua.ai/driver/install.ps1"


def venv_python() -> Path:
    """The virtualenv's interpreter, which is invoked directly instead of activating it."""
    return ROOT / ".venv" / ("Scripts/python.exe" if _WINDOWS else "bin/python")


def _run(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(ROOT), check=True)


def _find(tool: str, purpose: str) -> str:
    found = shutil.which(tool)
    if found is None:
        raise SystemExit(f"{tool} not found on PATH: install Node.js 20+ for {purpose}")
    return found


def ensure_venv() -> None:
    if not venv_python().exists():
        _run([sys.executable, "-m", "venv", str(ROOT / ".venv")])


def install_requirements() -> None:
    python = str(venv_python())
    _run([python, "-m", "pip", "install", "--upgrade", "pip"])
    _run([python, "-m", "pip", "install", "-r", "requirements.txt"])


def ensure_env_file() -> None:
    target, example = ROOT / ".env", ROOT / ".env.example"
    if target.exists():
        print(".env already exists; left unchanged")
    else:
        shutil.copyfile(example, target)
        print("created .env from .env.example: set MODEL_NAME (and API_BASE / API_KEY)")


def install_browsers() -> None:
    _run([str(venv_python()), "-m", "playwright", "install", "chromium"])
    npx = _find("npx", "the browser_explore tool")
    _run([npx, "--yes", MCP_PACKAGE, "install-browser", "chrome-for-testing"])


def build_webui() -> None:
    npm = _find("npm", "the web UI")
    _run([npm, "--prefix", "webui", "install"])
    _run([npm, "--prefix", "webui", "run", "build"])


def build_webui_if_missing() -> None:
    if not (ROOT / "webui" / "dist").is_dir():
        build_webui()


def cua_install_command() -> list[str]:
    """The official Cua Driver installer for this platform (it is downloaded and run by the shell)."""
    if _WINDOWS:
        shell = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        return [shell, "-NoProfile", "-Command", f"irm {CUA_INSTALL_URL_WINDOWS} | iex"]
    return ["/bin/bash", "-c", f"set -o pipefail; curl -fsSL {CUA_INSTALL_URL_POSIX} | /bin/bash"]


def install_cua() -> None:
    """Install the Cua Driver that ``computer_use`` drives, then grant its permissions on macOS/Linux."""
    _run(cua_install_command())
    driver = shutil.which("cua-driver")
    if _WINDOWS or driver is None:
        # Windows has no permission step, and a fresh install may not be on this process's
        # PATH yet: a new terminal picks it up, and `--step doctor` verifies it.
        print("Cua Driver installed: open a new terminal, then run `cua-driver doctor`.")
        return
    _run([driver, "permissions", "grant"])


def run_doctor() -> None:
    """Verify the desktop the computer agent will drive."""
    driver = shutil.which("cua-driver")
    if driver is None:
        hint = f"irm {CUA_INSTALL_URL_WINDOWS} | iex" if _WINDOWS else "make cua"
        raise SystemExit(f"cua-driver not found on PATH (open a new terminal after installing): {hint}")
    _run([driver, "doctor"])
    _run([driver, "call", "list_apps"])


#: Individually runnable steps (``--step NAME``); the Makefile targets call these.
STEPS = {
    "venv": ensure_venv,
    "install": install_requirements,
    "env": ensure_env_file,
    "browsers": install_browsers,
    "webui": build_webui,
    "webui-if-missing": build_webui_if_missing,
    "cua": install_cua,
    "doctor": run_doctor,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--browsers", action="store_true", help="install Playwright Chromium and the MCP browser")
    parser.add_argument("--webui", action="store_true", help="install npm packages and build the web UI")
    parser.add_argument("--cua", action="store_true", help="install the Cua Driver for computer_use")
    parser.add_argument(
        "--step",
        action="append",
        choices=sorted(STEPS),
        help="run only this step (repeatable); used by the Makefile",
    )
    args = parser.parse_args(argv)

    if sys.version_info < (3, 10):
        print("Python 3.10 or newer is required", file=sys.stderr)
        return 1
    if args.step:
        selected = [STEPS[name] for name in args.step]
    else:
        selected = [ensure_venv, install_requirements, ensure_env_file]
        if args.browsers:
            selected.append(install_browsers)
        if args.cua:
            selected.append(install_cua)
        if args.webui:
            selected.append(build_webui)
    try:
        for step in selected:
            step()
    except subprocess.CalledProcessError as exc:
        print(f"setup failed: {' '.join(map(str, exc.cmd))} exited with {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    print(f"setup complete; run the project with {venv_python()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

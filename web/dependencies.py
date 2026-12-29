"""The dependency probe and the whitelisted one-click install actions.

:func:`probe` is read-only and fully offline: it reports which runtimes, Python
packages and optional integration endpoints this server can see, without ever
contacting the network. The install :data:`ACTIONS` are a fixed server-side
whitelist (no user-supplied input ever reaches a shell); one job runs at a time,
its output is bounded, and a timeout kills the whole process tree.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from core import processes
from core.config import Settings

LOGGER = logging.getLogger(__name__)

#: Python distributions the harness imports; detail is the installed version.
REQUIRED_PACKAGES = (
    "fastapi",
    "uvicorn",
    "litellm",
    "pydantic",
    "pydantic-settings",
    "pillow",
    "playwright",
    "chromadb",
    "tenacity",
    "requests",
    "desktop-notifier",
)

#: Output caps for one install job: a bounded tail is plenty for a progress view.
JOB_MAX_LINES = 500
JOB_MAX_BYTES = 64 * 1024
JOB_TIMEOUT_SECONDS = 900
JOB_DEFAULT_TIMEOUT_SECONDS = 600

#: Environment variables never handed to an install child process.
_SECRET_ENV_HINTS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def command_binary(command: str) -> str:
    """The launcher binary of a command string, skipping ``env K=V`` prefixes.

    ``computer_mcp_command`` ships as ``env CUA_DRIVER_RS_ENABLE_WAYLAND=1
    cua-driver mcp``; the real dependency is ``cua-driver``, not ``env``.
    An empty command has no binary.
    """
    try:
        argv = processes.split_command(command)[0]
    except ValueError:
        argv = command.split()
    for word in argv:
        if "=" in word and " " not in word and word.split("=", 1)[0].isupper():
            continue  # an env assignment prefix
        if Path(word).name == "env":
            continue
        return word
    return ""


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _playwright_cache() -> Path:
    override = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ms-playwright"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "ms-playwright"
    return Path.home() / ".cache" / "ms-playwright"


def _venv_python() -> str:
    """How this checkout's virtualenv interpreter is spelled in an install hint."""
    return ".venv\\Scripts\\python.exe" if sys.platform == "win32" else ".venv/bin/python"


def _cua_install_hint() -> str:
    """The Cua Driver install command for this platform."""
    if sys.platform == "win32":
        return "irm https://cua.ai/driver/install.ps1 | iex"
    return "make cua"


def _cache_has(pattern: str) -> bool:
    """Whether the Playwright browser cache holds an entry matching ``pattern``."""
    cache = _playwright_cache()
    if not cache.is_dir():
        return False
    try:
        return any(entry.name.startswith(pattern) for entry in cache.iterdir())
    except OSError:
        return False


# ------------------------------------------------------------------ probe items


def _item(
    id: str,
    label: str,
    category: str,
    needed_for: str,
    status: str,
    detail: str,
    *,
    version: str = "",
    path: str = "",
    setting: str = "",
    actions: tuple[str, ...] = (),
    install_hint: str = "",
) -> dict[str, Any]:
    return {
        "id": id,
        "label": label,
        "category": category,
        "needed_for": needed_for,
        "status": status,
        "detail": detail,
        "version": version,
        "path": path,
        "setting": setting,
        "actions": list(actions),
        "install_hint": install_hint,
    }


def probe(
    settings: Settings,
    _which: Callable[[str], str | None] = shutil.which,
    _version: Callable[[str], str | None] = _package_version,
    _cache: Callable[[str], bool] = _cache_has,
) -> dict[str, Any]:
    """Everything the page shows, as one payload; no network, no raising.

    The three callables are injectable so tests stay offline and deterministic;
    production keeps ``shutil.which``, ``importlib.metadata`` and the real cache.
    """
    npx_bin = _which("npx") or ""
    items: list[dict[str, Any]] = []

    # --- Runtime ----------------------------------------------------------
    items.append(
        _item(
            "python", "Python", "Runtime", "the whole harness", "ok",
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            version=f"{sys.version_info.major}.{sys.version_info.minor}",
            path=sys.executable,
        )
    )
    for package in REQUIRED_PACKAGES:
        installed = _version(package)
        items.append(
            _item(
                f"pip-{package}", package, "Runtime", "the whole harness",
                "ok" if installed else "missing",
                f"version {installed}" if installed else "not installed in this environment",
                version=installed or "",
                actions=() if installed else ("install-python-deps",),
                install_hint=f"{_venv_python()} -m pip install -r requirements.txt"
                if not installed else "",
            )
        )
    items.append(
        _item(
            "node", "Node.js (npx)", "Runtime", "the Browser MCP server",
            "ok" if npx_bin else "missing",
            npx_bin or "npx not found on PATH",
            path=npx_bin,
            install_hint="" if npx_bin else "install Node.js 20+ (https://nodejs.org)",
        )
    )

    # --- Browsing -----------------------------------------------------------
    # Playwright registers "chrome-for-testing" as an alias of its ``chromium``
    # browser, so both entries below are satisfied by a chromium-* cache entry.
    browser_cmd = str(settings.browser_mcp_command or "")
    if not browser_cmd.strip():
        browser_status, browser_detail = "disabled", "browser_mcp_command is empty — the tool is off by design"
    elif not npx_bin:
        browser_status, browser_detail = "missing", "browser_mcp_command is set but npx is not on PATH"
    elif _cache("chromium"):
        browser_status, browser_detail = "ok", "Chrome for Testing (chromium) found in the Playwright cache"
    else:
        browser_status, browser_detail = "missing", (
            "no chromium in "
            f"{_playwright_cache()} — run: npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing"
        )
    items.append(
        _item(
            "browser-mcp", "Browser MCP + Chromium", "Browsing", "browser_explore",
            browser_status, browser_detail,
            setting="browser_mcp_command",
            actions=() if browser_status in ("ok", "disabled") else ("install-mcp-browser",),
            install_hint="npx --yes @playwright/mcp@0.0.86 install-browser chrome-for-testing"
            if browser_status == "missing" else "",
        )
    )
    if _version("playwright") is None:
        fetch_status, fetch_detail = "missing", "the playwright Python package is not installed"
        fetch_actions = ("install-python-deps",)
    elif _cache("chromium"):
        fetch_status, fetch_detail = "ok", "chromium found in the Playwright cache"
        fetch_actions = ()
    else:
        fetch_status, fetch_detail = "missing", (
            f"no chromium in {_playwright_cache()} — run: {_venv_python()} -m playwright install chromium"
        )
        fetch_actions = ("install-playwright-chromium",)
    items.append(
        _item(
            "browser-fetch", "Playwright Chromium", "Browsing", "browser_fetch",
            fetch_status, fetch_detail,
            version=_version("playwright") or "",
            actions=fetch_actions,
            install_hint=f"{_venv_python()} -m playwright install chromium"
            if fetch_status == "missing" else "",
        )
    )

    # --- Computer use ---------------------------------------------------------
    computer_cmd = str(settings.computer_mcp_command or "")
    binary = command_binary(computer_cmd)
    if not computer_cmd.strip():
        cua_status, cua_detail, cua_actions = "disabled", (
            "computer_mcp_command is empty — desktop control is opt-in"
        ), ()
    elif binary and _which(binary) is None:
        cua_status, cua_detail, cua_actions = "missing", (
            f"{binary} not on PATH — install with: {_cua_install_hint()}"
        ), ()
    else:
        cua_status, cua_detail, cua_actions = "ok", f"{binary} found on PATH", ()
    items.append(
        _item(
            "cua-driver", "Cua Driver", "Computer use", "computer_use",
            cua_status, cua_detail,
            path=binary, setting="computer_mcp_command",
            actions=cua_actions,
            install_hint=_cua_install_hint() if cua_status == "missing" else "",
        )
    )

    # --- Memory & search -----------------------------------------------------
    embedding = str(settings.llm_agent_global_memory_embedding_function)
    if embedding == "local":
        mem_status, mem_detail = "ok", "bundled all-MiniLM-L6-v2 (ONNX) — downloads once on first use"
    elif embedding in ("openai", "ollama", "huggingface"):
        mem_status, mem_detail = "ok", f"{embedding} embeddings — needs that endpoint configured"
    else:
        mem_status, mem_detail = "misconfigured", f"unknown embedding function {embedding!r}"
    items.append(
        _item(
            "embeddings", "Memory embeddings", "Memory & search", "global memory",
            mem_status, mem_detail,
            setting="llm_agent_global_memory_embedding_function",
        )
    )
    skill_dir = Path(str(settings.llm_agent_dir)) / str(settings.llm_agent_skills_dir or "")
    skills_on = bool(settings.llm_agent_skills)
    items.append(
        _item(
            "skills-library", "Skills library", "Memory & search", "skills / save_skill",
            ("ok" if skills_on else "disabled"),
            (f"{skill_dir}" + ("" if skill_dir.is_dir() else " (not created yet)"))
            if skills_on else "llm_agent_skills is off",
            path=str(skill_dir), setting="llm_agent_skills_dir",
        )
    )

    # --- Model ---------------------------------------------------------------------
    model = str(settings.model_name or "")
    base = str(settings.api_base or "") or str(settings.llm_host or "")
    key = settings.api_key.get_secret_value() if settings.api_key else ""
    if not model or model == "gpt-4":
        model_status = "misconfigured"
        model_detail = "model_name is unset (or still the default)"
    elif not base:
        model_status = "misconfigured"
        model_detail = "no API base URL configured"
    elif key in ("", "none"):
        model_status = "optional"
        model_detail = "no API key — fine for open local endpoints"
    else:
        model_status, model_detail = "ok", f"{model} via {base}"
    items.append(
        _item(
            "model-endpoint", "Model endpoint", "Model", "every run",
            model_status, model_detail,
            setting="model_name",
        )
    )

    # --- Integrations ------------------------------------------------------------
    search_url = str(settings.web_search_url or "")
    items.append(
        _item(
            "web-search", "Web search endpoint", "Integrations", "web_search",
            "ok" if search_url else "optional",
            search_url or "web_search_url is empty — the tool is not offered",
            setting="web_search_url",
        )
    )
    fetch_url = str(settings.web_fetch_url or "")
    items.append(
        _item(
            "web-fetch-endpoint", "Web fetch endpoint", "Integrations", "web_fetch",
            "ok" if fetch_url else "optional",
            fetch_url or "web_fetch_url is empty — the tool is not offered",
            setting="web_fetch_url",
        )
    )
    telegram_token = str(settings.telegram_bot_token or "")
    telegram_chat = str(settings.telegram_chat_id or "")
    if telegram_token and telegram_chat:
        telegram_status, telegram_detail = "ok", "bot token and chat id are set"
    elif telegram_token or telegram_chat:
        telegram_status, telegram_detail = "misconfigured", (
            "needs both telegram_bot_token and telegram_chat_id"
        )
    else:
        telegram_status, telegram_detail = "optional", "Telegram delivery is off"
    items.append(
        _item(
            "telegram", "Telegram", "Integrations", "send_file_to_user, notifications",
            telegram_status, telegram_detail,
            setting="telegram_bot_token",
        )
    )

    summary = {
        "ok": sum(1 for item in items if item["status"] == "ok"),
        "attention": sum(1 for item in items if item["status"] in ("missing", "misconfigured")),
        "optional": sum(1 for item in items if item["status"] in ("optional", "disabled")),
        "total": len(items),
    }
    return {"checked_at": time.time(), "summary": summary, "items": items}


# ------------------------------------------------------------------- job runner


@dataclass
class ActionSpec:
    """One whitelisted install: a fixed argv, never user-supplied input."""

    id: str
    label: str
    description: str
    argv: tuple[str, ...]
    #: Seconds before the job is killed; a float is accepted so tests can use a short one.
    timeout: float = JOB_DEFAULT_TIMEOUT_SECONDS

    def unavailable_reason(self, settings: Settings) -> str:
        return ""

    def available(self, settings: Settings) -> tuple[bool, str]:
        reason = self.unavailable_reason(settings)
        return (not reason, reason)


@dataclass
class _NpxAction(ActionSpec):
    def unavailable_reason(self, settings: Settings) -> str:
        return "" if shutil.which("npx") else "npx is not installed"


ACTIONS: dict[str, ActionSpec] = {
    "install-python-deps": ActionSpec(
        "install-python-deps",
        "Install Python dependencies",
        "Runs: pip install -r requirements.txt into this server's environment.",
        (sys.executable, "-m", "pip", "install", "-r", "requirements.txt"),
        timeout=JOB_TIMEOUT_SECONDS,
    ),
    "install-playwright-chromium": ActionSpec(
        "install-playwright-chromium",
        "Install Playwright Chromium",
        "Runs: python -m playwright install chromium (browser_fetch support).",
        (sys.executable, "-m", "playwright", "install", "chromium"),
        timeout=JOB_TIMEOUT_SECONDS,
    ),
    "install-mcp-browser": _NpxAction(
        "install-mcp-browser",
        "Install MCP browser",
        "Runs: npx @playwright/mcp install-browser chrome-for-testing (browser_explore support).",
        ("npx", "--yes", "@playwright/mcp@0.0.86", "install-browser", "chrome-for-testing"),
    ),
}


@dataclass
class InstallJob:
    """One running (or finished) whitelisted install; at most one exists at a time."""

    id: str
    action_id: str
    started_at: float
    status: str = "running"  # running | ok | failed | timeout
    exit_code: int | None = None
    finished_at: float | None = None
    output: list[str] = field(default_factory=list)
    _process: processes.OwnedProcess | None = field(default=None, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _timer: threading.Timer | None = field(default=None, repr=False)

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "action_id": self.action_id,
            "status": self.status,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "output": list(self.output),
        }


class DependencyManager:
    """Owns the single install job and the action whitelist."""

    def __init__(self, cwd: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._job: InstallJob | None = None
        self._cwd = cwd or Path.cwd()

    def job(self) -> dict[str, Any] | None:
        with self._lock:
            return self._job.snapshot() if self._job else None

    def actions(self, settings: Settings) -> list[dict[str, Any]]:
        out = []
        for action in ACTIONS.values():
            available, reason = action.available(settings)
            out.append(
                {
                    "id": action.id,
                    "label": action.label,
                    "description": action.description,
                    "available": available,
                    "reason": reason,
                }
            )
        return out

    def start(self, settings: Settings, action_id: str) -> tuple[InstallJob | None, str]:
        """Start one job; returns ``(job, error)``. Raises nothing."""
        action = ACTIONS.get(action_id)
        if action is None:
            return None, "unknown action"
        with self._lock:
            current = self._job
            if current is not None and current.status == "running":
                return None, "already-running"
            available, reason = action.available(settings)
            if not available:
                return None, reason or "unavailable"
            job = InstallJob(
                id=uuid.uuid4().hex[:12],
                action_id=action_id,
                started_at=time.time(),
            )
            job._process = self._spawn(action)
            if job._process is None:
                return None, "spawn-failed"
            job._thread = threading.Thread(
                target=self._pump, args=(job, action.timeout), daemon=True
            )
            job._thread.start()
            self._job = job
            return job, ""

    def _spawn(self, action: ActionSpec) -> processes.OwnedProcess | None:
        env = {
            key: value
            for key, value in os.environ.items()
            if not any(hint in key.upper() for hint in _SECRET_ENV_HINTS)
        }
        argv = list(action.argv)
        if processes.IS_WINDOWS:
            # npx is npx.cmd, which CreateProcess only finds by its full name.
            argv[0] = shutil.which(argv[0]) or argv[0]
            env["PYTHONUTF8"] = "1"
        try:
            return processes.spawn(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self._cwd),
                env=env,
            )
        except OSError as exc:
            LOGGER.warning("dependency install spawn failed: %s", exc)
            return None

    def _pump(self, job: InstallJob, timeout: float) -> None:
        assert job._process is not None
        process = job._process

        def kill_after() -> None:
            with self._lock:
                if job.status == "running":
                    job.status = "timeout"
                    job.finished_at = time.time()
            processes.kill_tree(process)

        timer = threading.Timer(timeout, kill_after)
        timer.daemon = True
        timer.start()
        assert process.stdout is not None
        for line in process.stdout:
            job.output.append(line.rstrip("\n"))
            del job.output[:-JOB_MAX_LINES]
            # A byte cap keeps a pathological chatty dependency bounded too.
            while sum(len(entry) for entry in job.output) > JOB_MAX_BYTES and len(job.output) > 1:
                job.output.pop(0)
        process.stdout.close()
        timer.cancel()
        job.exit_code = process.wait()
        processes.release(process)
        with self._lock:
            if job.status == "running":
                job.status = "ok" if job.exit_code == 0 else "failed"
                job.finished_at = time.time()


def build_manager(cwd: Path | None = None) -> DependencyManager:
    return DependencyManager(cwd=cwd)

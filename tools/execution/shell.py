"""Resolve the shell that interprets an ``exec_command``/``job`` command string.

Linux and macOS use ``/bin/bash -c``. Windows defaults to PowerShell 7 (``pwsh``)
and then Windows PowerShell 5.1, which ship with the OS and need no WSL; Git Bash
is opt-in. An explicitly requested shell never falls back to another dialect.

A PowerShell command runs at the top level of ``-Command`` between a short prelude
(UTF-8 output, no progress noise) and an epilogue that turns ``$?`` and
``$LASTEXITCODE`` into the process exit code, so the exit code is the status of the
command's last statement, as in bash. ``-Command`` is used rather than
``-EncodedCommand`` because the latter makes Windows PowerShell 5.1 serialize stderr
as CLIXML, and no execution policy or script file is involved. The command and the
wrapper are separated by newlines, so a trailing comment cannot swallow the epilogue.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePath

#: Longest command accepted for PowerShell: the whole command line is capped at
#: 32,767 characters by ``CreateProcess``, and the wrapper uses some of it.
MAX_WINDOWS_COMMAND_CHARS = 30_000

_POWERSHELL_NAMES = {"pwsh", "powershell"}
_WINDOWS = os.name == "nt"

_PRELUDE = (
    "$ProgressPreference='SilentlyContinue';"
    "$enc=New-Object System.Text.UTF8Encoding($false);"
    "try{[Console]::OutputEncoding=$enc}catch{};$OutputEncoding=$enc;"
    "try{$ErrorView='ConciseView'}catch{};"
    "$global:LASTEXITCODE=0"
)
_EPILOGUE = "$__ok=$?;if($__ok){exit 0};if($LASTEXITCODE){exit $LASTEXITCODE};exit 1"
def _wrapped(text: str) -> str:
    """Regex for ``text`` that tolerates the console-width line breaks PowerShell adds."""
    return r"(?:\r?\n)?".join(re.escape(char) for char in text)


_WRAPPER_RE = re.compile(rf"{_wrapped(_PRELUDE)}\r?\n|\r?\n{_wrapped(_EPILOGUE)}")


@dataclass(frozen=True)
class ShellSpec:
    """A resolved shell executable and its command-line dialect."""

    executable: str
    dialect: str  # "bash" or "powershell"
    name: str = field(default="", compare=False)

    def command_description(self, verb: str) -> str:
        """Schema text for the ``command`` argument, naming the real dialect."""
        if self.dialect == "bash":
            return f"Shell command to {verb} (interpreted by bash -c)."
        chaining = (
            "chain with ';' (and '&&' only on pwsh 7)"
            if self.name == "powershell"
            else "chain with ';' or '&&'"
        )
        return (
            f"PowerShell command to {verb} ({self.name}). Use PowerShell syntax, not bash: "
            f"{chaining}, Remove-Item -Recurse -Force instead of rm -rf, $env:NAME for "
            "variables, Get-Content instead of cat."
        )

    def argv(self, command: str) -> list[str]:
        """The argument vector that runs ``command`` in this shell."""
        if self.dialect == "bash":
            return [self.executable, "-c", command]
        if len(command) > MAX_WINDOWS_COMMAND_CHARS:
            raise ValueError(
                f"command is too long for PowerShell ({len(command)} > "
                f"{MAX_WINDOWS_COMMAND_CHARS} characters); put it in a script file"
            )
        script = f"{_PRELUDE}\n{command}\n{_EPILOGUE}"
        return [self.executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script]

    def scrub_stderr(self, text: str) -> str:
        """Drop the wrapper PowerShell echoes into an error that names the whole script."""
        if self.dialect == "bash":
            return text
        return _WRAPPER_RE.sub("", text)


def command_environment() -> dict[str, str] | None:
    """The environment a command runs with (``None`` means inherit unchanged).

    Windows defaults to a legacy code page for redirected output, so a Python script the
    agent runs would crash printing a character outside cp1252 where it works on Linux.
    Defaulting ``PYTHONUTF8``/``PYTHONIOENCODING`` makes redirected Python I/O UTF-8; an
    explicit value from the user's environment is kept.
    """
    if not _WINDOWS:
        return None
    environment = dict(os.environ)
    environment.setdefault("PYTHONUTF8", "1")
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    return environment


def _git_bash() -> str | None:
    """Git for Windows' bash, never the WSL launcher in System32."""
    git = shutil.which("git")
    roots: list[Path] = []
    if git:
        roots.append(Path(git).resolve().parent.parent)
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
        base = os.environ.get(variable)
        if base:
            roots.append(Path(base) / "Git")
            roots.append(Path(base) / "Programs" / "Git")
    for root in roots:
        for relative in ("bin/bash.exe", "usr/bin/bash.exe"):
            candidate = root / relative
            if candidate.is_file():
                return str(candidate)
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    return None


def _windows_powershell_fallback() -> str | None:
    root = os.environ.get("SystemRoot")
    if not root:
        return None
    candidate = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(candidate) if candidate.is_file() else None


def _locate(candidate: str) -> str | None:
    if _WINDOWS and candidate == "bash":
        return _git_bash()
    found = shutil.which(candidate)
    if found is None and _WINDOWS and candidate == "powershell":
        return _windows_powershell_fallback()
    return found


@functools.lru_cache(maxsize=16)
def _resolve(shell: str) -> ShellSpec:
    shell = shell.strip()
    if not shell:
        raise ValueError("execution shell must not be blank")
    if shell == "auto":
        candidates = ["pwsh", "powershell"] if _WINDOWS else ["/bin/bash"]
    else:
        candidates = [shell]
    for candidate in candidates:
        executable = _locate(candidate)
        if not executable:
            continue
        name = PurePath(executable).stem.lower()
        if name in _POWERSHELL_NAMES:
            return ShellSpec(executable, "powershell", name)
        if name == "bash":
            return ShellSpec(executable, "bash", name)
        raise ValueError(f"unsupported execution shell: {executable}")
    raise FileNotFoundError(f"execution shell unavailable: {shell}")


def resolve_shell(shell: "str | ShellSpec" = "auto") -> ShellSpec:
    """Resolve ``auto``, a shell name or an executable path into a :class:`ShellSpec`."""
    if isinstance(shell, ShellSpec):
        return shell
    return _resolve(shell)

"""Resolve a command dialect once and preserve its command text."""

from __future__ import annotations

import base64
import os
import shutil
from dataclasses import dataclass
from pathlib import PurePath


@dataclass(frozen=True)
class ShellSpec:
    executable: str
    dialect: str

    def argv(self, command: str) -> list[str]:
        if self.dialect == "bash":
            return [self.executable, "-c", command]
        encoded = base64.b64encode(command.encode("utf-8")).decode("ascii")
        script = (
            "$ErrorActionPreference='Stop';"
            "$ProgressPreference='SilentlyContinue';"
            "$utf8=New-Object System.Text.UTF8Encoding($false);"
            "[Console]::OutputEncoding=$utf8;$OutputEncoding=$utf8;"
            "$global:LASTEXITCODE=0;try {"
            "& ([ScriptBlock]::Create([Text.Encoding]::UTF8.GetString("
            f"[Convert]::FromBase64String('{encoded}'))));"
            "if (-not $?) {exit 1};exit $LASTEXITCODE"
            "} catch {[Console]::Error.WriteLine($_.ToString());exit 1}"
        )
        payload = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return [self.executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", payload]


def resolve_shell(shell: str | ShellSpec = "auto") -> ShellSpec:
    if isinstance(shell, ShellSpec):
        return shell
    if not shell.strip():
        raise ValueError("Execution shell must not be blank")
    candidates = (
        ["pwsh", "powershell"] if os.name == "nt" else ["/bin/bash"]
    ) if shell == "auto" else [shell]
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable:
            name = PurePath(executable).stem.lower()
            if name not in {"pwsh", "powershell", "bash"}:
                raise ValueError(f"Unsupported execution shell: {executable}")
            return ShellSpec(executable, "bash" if name == "bash" else "powershell")
    raise FileNotFoundError(f"Execution shell unavailable: {shell}")
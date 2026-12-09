"""Background jobs for long-running or server-like commands.

The model sees one ``job`` tool with three actions: ``start`` launches a command
detached from the tool turn, ``read`` waits for new output at a byte offset, and
``stop`` kills the job's owned tree. A managed writer drains the output pipe
into a bounded log even when the caller stops reading. Jobs live under the
task runtime directory, outside the file tools' reach.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools.execution.authorization import CommandReviewer, Prompter, authorize
from tools.execution.processes import (
    OwnedProcess,
    close_process,
    process_identity,
    spawn_process,
    terminate_process_tree,
)
from tools.execution.shell import ShellSpec, resolve_shell
from tools.execution.tool import rejected, validate_request
from tools.files.paths import PathSandbox

#: One tool, one action enum: the model picks start/read/stop instead of choosing
#: among three similarly named tools. The description carries the whole rule so a
#: small local model does not have to infer when to use it.
JOB_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "job",
        "description": (
            "Run and manage a long-running or server-like command in the background. "
            "Use this when a command may take a long time or must keep running while "
            "you do other work (servers, long builds, solvers, pipelines). Do NOT use "
            "it for quick commands that finish in seconds; use exec_command for those. "
            "action=start launches the command and returns a job_id; action=read waits "
            "for new output; action=stop kills it. Always stop jobs you started before "
            "your final answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "read", "stop"],
                    "description": (
                        "start: launch a background command. read: wait for new output. "
                        "stop: kill a running job."
                    ),
                },
                "command": {
                    "type": "string",
                    "description": "Shell command to launch. Required only for action=start.",
                },
                "purpose": {
                    "type": "string",
                    "description": (
                        "Short reason the command is needed. Required only for action=start."
                    ),
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "Working directory relative to the shared workspace root. "
                        "Only for action=start."
                    ),
                    "default": ".",
                },
                "job_id": {
                    "type": "string",
                    "description": (
                        "The id returned by action=start. Required for action=read and "
                        "action=stop."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": (
                        "Byte offset to read from. Use next_offset from the previous "
                        "read; default 0. Only for action=read."
                    ),
                    "default": 0,
                },
                "wait_seconds": {
                    "type": "integer",
                    "description": (
                        "Seconds to wait for new output before returning; returns early "
                        "when the job writes or exits. Only for action=read."
                    ),
                    "default": 10,
                },
                "force": {
                    "type": "boolean",
                    "description": (
                        "Only for action=stop: true sends SIGKILL immediately instead of "
                        "terminating gracefully."
                    ),
                    "default": False,
                },
            },
            "required": ["action"],
        },
    },
}

#: Directory under the task runtime that holds one folder per job.
JOBS_DIR = "jobs"
#: How often a ``read`` checks for new bytes or process exit.
_POLL_SECONDS = 0.1


@dataclass(slots=True)
class _Job:
    """One live job tracked by the registry."""

    job_id: str
    command: str
    purpose: str
    cwd: str
    directory: Path
    log_path: Path
    process: OwnedProcess
    started_at: float
    #: Total bytes the child has written, including bytes dropped by the log cap.
    written: int = 0
    #: Logical offset of the first byte still present in ``log_path``.
    window_start: int = 0
    #: Bytes currently stored in ``log_path``.
    stored: int = 0
    condition: threading.Condition = field(default_factory=threading.Condition)
    writer: threading.Thread | None = None
    drained: bool = False
    error: OSError | None = None


class JobRegistry:
    """The run's background jobs, cleaned up when the CLI process exits.

    ``max_log_bytes`` caps the retained output per job: older bytes are dropped and
    reported in ``read`` results as ``dropped``, while offsets stay logical and
    monotonic so a model holding the previous ``next_offset`` can still continue.
    """

    def __init__(
        self, runtime_root: str | Path, *, max_log_bytes: int = 0,
        shell: str | ShellSpec = "auto",
    ) -> None:
        self._root = Path(runtime_root) / JOBS_DIR
        self.shell = resolve_shell(shell)
        self._max_log_bytes = max(0, max_log_bytes)
        self._jobs: dict[str, _Job] = {}
        self._root.mkdir(parents=True, exist_ok=True)

    # --- start ---------------------------------------------------------

    def start(self, command: str, purpose: str, cwd: str, cwd_path: Path) -> dict[str, Any]:
        """Launch ``command`` in its own session and return its job id."""
        job_id = self._new_id()
        directory = self._root / job_id
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / "stdout.log"
        process = None
        job = None
        metadata = {"owner_pid": os.getpid(), "owner_birth": process_identity(os.getpid())}
        try:
            (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            log_path.touch()
            process = spawn_process(
                self.shell.argv(command), cwd=str(cwd_path),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0,
            )
            job = _Job(
                job_id=job_id, command=command, purpose=purpose, cwd=cwd,
                directory=directory, log_path=log_path, process=process,
                started_at=time.monotonic(),
            )
            job.writer = threading.Thread(target=self._write_output, args=(job,), daemon=True)
            job.writer.start()
            metadata.update(child_pid=process.pid, child_birth=process_identity(process.pid))
            (directory / "pid").write_text(str(process.pid), encoding="utf-8")
            (directory / "command").write_text(command, encoding="utf-8")
            (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        except BaseException as exc:
            try:
                if job is not None:
                    self._close(job, force=True)
                elif process is not None:
                    close_process(process)
            finally:
                _remove_tree(directory)
            if isinstance(exc, (OSError, ValueError)):
                raise ValueError(f"could not start command: {exc}") from exc
            raise
        self._jobs[job_id] = job
        return {"action": "start", "job_id": job_id, "running": True, "elapsed_s": 0.0}

    # --- read ----------------------------------------------------------

    def read(
        self,
        job_id: str,
        offset: int,
        wait_seconds: int,
        *,
        default_timeout: int,
        max_output_chars: int,
    ) -> dict[str, Any]:
        """Wait up to ``wait_seconds`` and return output after ``offset``."""
        job = self._job(job_id)
        if offset < 0:
            raise ValueError("offset must be zero or greater")
        if wait_seconds < 0:
            raise ValueError("wait_seconds must be zero or greater")

        wait = min(wait_seconds, default_timeout)
        deadline = time.monotonic() + wait
        with job.condition:
            while job.written <= offset and not job.drained:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                job.condition.wait(min(_POLL_SECONDS, remaining))
            if job.error is not None:
                raise ValueError(f"could not capture job output: {job.error}") from job.error
            start = max(offset, job.window_start)
            dropped = start - offset
            available = max(0, job.written - start)
            limit = max_output_chars if max_output_chars > 0 else available
            take = min(available, limit)
            output = b""
            if take:
                with open(job.log_path, "rb") as handle:
                    handle.seek(start - job.window_start)
                    output = handle.read(take)
            written = job.written
            running = job.process.poll() is None or not job.drained

        next_offset = start + len(output)
        return {
            "action": "read",
            "job_id": job_id,
            "running": running,
            "exit_code": job.process.returncode,
            "output": output.decode("utf-8", errors="replace"),
            "next_offset": next_offset,
            "has_more": next_offset < written,
            "dropped": dropped,
            "truncated": take < available,
            "elapsed_s": round(time.monotonic() - job.started_at, 1),
        }

    # --- stop ----------------------------------------------------------

    def stop(self, job_id: str, *, force: bool = False) -> dict[str, Any]:
        """Terminate the job's process group; ``force`` skips the grace period."""
        job = self._job(job_id)
        self._close(job, force=force)
        return {
            "action": "stop",
            "job_id": job_id,
            "stopped": True,
            "running": job.process.poll() is None,
            "exit_code": job.process.returncode,
            "elapsed_s": round(time.monotonic() - job.started_at, 1),
        }

    # --- lifecycle -----------------------------------------------------

    def stop_all(self) -> None:
        """Kill every job this run started; safe to call more than once."""
        error = None
        for job in list(self._jobs.values()):
            try:
                self._close(job, force=True)
            except (OSError, ValueError) as exc:
                error = exc
            else:
                del self._jobs[job.job_id]
        if error is not None:
            raise error

    def cleanup_stale(self) -> None:
        """Kill jobs left behind by a crashed previous run.

        Live owners and unverifiable legacy records are left untouched. Windows
        Job Objects kill children on owner death; Linux recovery also verifies
        the child's birth identity and session leadership before signaling.
        """
        if not self._root.is_dir():
            return
        for directory in list(self._root.iterdir()):
            if not directory.is_dir():
                continue
            try:
                metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
                owner_pid = int(metadata["owner_pid"])
                owner_birth = metadata["owner_birth"]
                if owner_pid <= 0:
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            current_birth = process_identity(owner_pid)
            if current_birth is not None:
                if owner_birth is None or current_birth == owner_birth:
                    continue
            elif _pid_alive(owner_pid):
                continue
            try:
                pid = int(metadata["child_pid"])
                birth = metadata["child_birth"]
            except (OSError, ValueError, KeyError, TypeError):
                pid, birth = 0, None
            if (
                os.name != "nt" and pid > 0 and birth is not None
                and process_identity(pid) == birth
            ):
                try:
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            _remove_tree(directory)

    # --- helpers -------------------------------------------------------

    def _job(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise ValueError(
                f"unknown job_id {job_id!r}; use a job_id returned by action=start"
            )
        return job

    def _new_id(self) -> str:
        while True:
            job_id = secrets.token_hex(4)
            if job_id not in self._jobs and not (self._root / job_id).exists():
                return job_id

    def _write_output(self, job: _Job) -> None:
        """Sole log writer; reads and window updates share one lock."""
        try:
            with open(job.log_path, "r+b", buffering=0) as handle:
                while True:
                    chunk = job.process.stdout.read(64 * 1024)
                    if not chunk:
                        break
                    with job.condition:
                        size = job.stored + len(chunk)
                        if self._max_log_bytes and size > self._max_log_bytes:
                            keep_old = max(0, self._max_log_bytes - len(chunk))
                            handle.seek(job.stored - keep_old)
                            tail = handle.read(keep_old) + chunk[-self._max_log_bytes:]
                            handle.seek(0)
                            handle.truncate(0)
                            handle.write(tail)
                            job.stored = len(tail)
                        else:
                            handle.seek(job.stored)
                            handle.write(chunk)
                            job.stored = size
                        job.written += len(chunk)
                        job.window_start = job.written - job.stored
                        job.condition.notify_all()
        except OSError as exc:
            with job.condition:
                job.error = exc
        finally:
            with job.condition:
                job.drained = True
                job.condition.notify_all()

    def _close(self, job: _Job, *, force: bool) -> None:
        try:
            terminate_process_tree(job.process, force=force)
            if job.writer is not None and job.writer.ident is not None:
                job.writer.join(timeout=5)
        finally:
            close_process(job.process)
        if job.writer is not None and job.writer.is_alive():
            raise ValueError("job output writer did not stop")


def job_tool(
    action: str,
    command: str = "",
    purpose: str = "",
    cwd: str = ".",
    job_id: str = "",
    offset: int = 0,
    wait_seconds: int = 10,
    force: bool = False,
    *,
    _registry: JobRegistry,
    _mode: str,
    _sandbox: PathSandbox,
    _default_timeout: int,
    _approval_timeout: int,
    _max_output_chars: int,
    _command_reviewer: CommandReviewer | None = None,
    _prompt: Prompter | None = None,
    _narration: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Dispatch one ``job`` action: start, read or stop.

    Only ``start`` is authorized: it launches a process that outlives the turn.
    ``read`` and ``stop`` operate on a job this run already started, so they never
    ask the command reviewer or the user again.
    """
    if action == "start":
        request = validate_request(command, purpose, cwd, None, _sandbox, _default_timeout)
        narration = (_narration() if _narration is not None else "").strip()
        if narration:
            request["narration"] = narration
        decision = authorize(
            request,
            _mode,
            command_reviewer=_command_reviewer,
            prompt=_prompt,
            approval_timeout=_approval_timeout,
        )
        if not decision.approved:
            return rejected(request, decision)
        return _registry.start(
            request["command"], request["purpose"], request["cwd"], request["cwd_path"]
        )
    if action == "read":
        return _registry.read(
            job_id,
            offset,
            wait_seconds,
            default_timeout=_default_timeout,
            max_output_chars=_max_output_chars,
        )
    if action == "stop":
        return _registry.stop(job_id, force=force)
    raise ValueError("action must be one of: start, read, stop")


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _remove_tree(directory: Path) -> None:
    """Best-effort removal of one job directory (used for stale and failed starts)."""
    try:
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()
    except OSError:
        pass

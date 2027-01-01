"""Background jobs for long-running or server-like commands.

The model sees one ``job`` tool with three actions: ``start`` launches a command
detached from the tool turn, ``read`` waits for new output at a byte offset, and
``stop`` kills the job's process group. Output is written to a file rather than a
pipe, so the child never blocks when the parent stops reading. Jobs live under the
task runtime directory, outside the file tools' reach.
"""

from __future__ import annotations

import os
import secrets
import signal
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.cancel import CancelScope
from tools.execution.authorization import CommandReviewer, Prompter, authorize
from tools.execution.executor import SHELL
from tools.execution.tool import rejected, validate_request
from tools.files.paths import PathSandbox
from tools.files.router import RoutedSandbox

#: One tool, one action enum: the model picks start/read/stop instead of choosing
#: among three similarly named tools. The description carries the whole rule so a
#: small local model does not have to infer when to use it.
JOB_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "job",
        "description": (
            "Run and manage a long-running or server-like command in the background. Use for "
            "commands that may take a long time or must keep running (servers, long builds, "
            "solvers, pipelines); use exec_command for quick commands. action=start launches "
            "and returns a job_id; action=read waits for new output; action=stop kills it. "
            "Stop jobs you started before your final answer."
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
                    "description": "Shell command to launch (start only).",
                },
                "purpose": {
                    "type": "string",
                    "description": "Short reason the command is needed (start only).",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory relative to the shared workspace root, "
                    "or `.task/...` for this task's storage (start only).",
                    "default": ".",
                },
                "job_id": {
                    "type": "string",
                    "description": "The id returned by action=start (read/stop only).",
                },
                "offset": {
                    "type": "integer",
                    "description": "Byte offset from next_offset of the previous read (read only; default 0).",
                    "default": 0,
                },
                "wait_seconds": {
                    "type": "integer",
                    "description": "Seconds to wait for new output; returns early on output or exit (read only).",
                    "default": 10,
                },
                "force": {
                    "type": "boolean",
                    "description": "Only for stop: true SIGKILLs immediately instead of a graceful stop.",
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
#: Grace period between SIGTERM and SIGKILL for a graceful stop.
_STOP_GRACE_SECONDS = 2.0


@dataclass(slots=True)
class _Job:
    """One live job tracked by the registry."""

    job_id: str
    command: str
    purpose: str
    cwd: str
    directory: Path
    log_path: Path
    process: subprocess.Popen[bytes]
    started_at: float
    #: Total bytes the child has written, including bytes dropped by the log cap.
    written: int = 0
    #: Logical offset of the first byte still present in ``log_path``.
    window_start: int = 0
    #: Bytes currently stored in ``log_path``.
    stored: int = 0
    #: Removes this job's cancel registration once it stops running.
    unregister: Callable[[], None] | None = None


class JobRegistry:
    """The run's background jobs, cleaned up when the CLI process exits.

    ``max_log_bytes`` caps the retained output per job: older bytes are dropped and
    reported in ``read`` results as ``dropped``, while offsets stay logical and
    monotonic so a model holding the previous ``next_offset`` can still continue.
    ``cancel`` is the run's cancel scope: every started job registers a kill with it,
    so a run stop kills the background work too instead of leaving it running.
    """

    def __init__(
        self,
        runtime_root: str | Path,
        *,
        max_log_bytes: int = 0,
        cancel: CancelScope | None = None,
    ) -> None:
        self._root = Path(runtime_root) / JOBS_DIR
        self._max_log_bytes = max(0, max_log_bytes)
        self._cancel = cancel
        self._jobs: dict[str, _Job] = {}
        self._root.mkdir(parents=True, exist_ok=True)

    # --- start ---------------------------------------------------------

    def start(
        self,
        command: str,
        purpose: str,
        cwd: str,
        cwd_path: Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Launch ``command`` in its own session and return its job id."""
        job_id = self._new_id()
        directory = self._root / job_id
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / "stdout.log"
        popen_env = {**os.environ, **env} if env else None
        try:
            with open(log_path, "wb") as output:
                process = subprocess.Popen(
                    [SHELL, "-c", command],
                    cwd=str(cwd_path),
                    env=popen_env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            _remove_tree(directory)
            raise ValueError(f"could not start command: {exc}") from exc

        (directory / "pid").write_text(str(process.pid), encoding="utf-8")
        (directory / "command").write_text(command, encoding="utf-8")
        job = _Job(
            job_id=job_id,
            command=command,
            purpose=purpose,
            cwd=cwd,
            directory=directory,
            log_path=log_path,
            process=process,
            started_at=time.monotonic(),
        )
        if self._cancel is not None:
            job.unregister = self._cancel.register(lambda process=process: _kill_if_alive(process))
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
        while True:
            self._refresh(job)
            if job.written > offset or job.process.poll() is not None:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(_POLL_SECONDS, remaining))

        # A process can exit between the check above and the loop exit; take one
        # final size reading so output written at exit is never lost.
        self._refresh(job)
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

        next_offset = start + len(output)
        return {
            "action": "read",
            "job_id": job_id,
            "running": job.process.poll() is None,
            "exit_code": job.process.returncode,
            "output": output.decode("utf-8", errors="replace"),
            "next_offset": next_offset,
            "has_more": next_offset < job.written,
            "dropped": dropped,
            "truncated": take < available,
            "elapsed_s": round(time.monotonic() - job.started_at, 1),
        }

    # --- stop ----------------------------------------------------------

    def stop(self, job_id: str, *, force: bool = False) -> dict[str, Any]:
        """Terminate the job's process group; ``force`` skips the grace period."""
        job = self._job(job_id)
        if job.process.poll() is None:
            _terminate(job.process, force=force)
        self._release(job)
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
        for job in list(self._jobs.values()):
            if job.process.poll() is None:
                _terminate(job.process, force=True)
            self._release(job)
        self._jobs.clear()

    def cleanup_stale(self) -> None:
        """Kill jobs left behind by a crashed previous run.

        A pid file alone is not enough (pids are reused), so the recorded command
        must still appear in ``/proc/<pid>/cmdline`` before anything is killed.
        """
        if not self._root.is_dir():
            return
        for directory in list(self._root.iterdir()):
            if not directory.is_dir():
                continue
            try:
                pid = int((directory / "pid").read_text(encoding="utf-8").strip())
                command = (directory / "command").read_text(encoding="utf-8").strip()
            except (OSError, ValueError):
                _remove_tree(directory)
                continue
            if _pid_matches(pid, command):
                try:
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
            if job_id not in self._jobs:
                return job_id

    def _release(self, job: _Job) -> None:
        """Drop a job's cancel registration once it is stopped or has exited."""
        if job.unregister is not None:
            unregister, job.unregister = job.unregister, None
            unregister()

    def _refresh(self, job: _Job) -> None:
        """Track bytes the child wrote and keep the retained log under the cap."""
        if job.unregister is not None and job.process.poll() is not None:
            # The job exited on its own: nothing left for a later stop to kill.
            self._release(job)
        try:
            size = job.log_path.stat().st_size
        except OSError:
            return
        if size > job.stored:
            job.written += size - job.stored
            job.stored = size
        if self._max_log_bytes and job.stored > self._max_log_bytes:
            keep = self._max_log_bytes
            with open(job.log_path, "rb") as handle:
                handle.seek(job.stored - keep)
                tail = handle.read(keep)
            with open(job.log_path, "wb") as handle:
                handle.write(tail)
            job.window_start = job.written - keep
            job.stored = keep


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
    _sandbox: PathSandbox | RoutedSandbox,
    _default_timeout: int,
    _approval_timeout: int,
    _max_output_chars: int,
    _command_reviewer: CommandReviewer | None = None,
    _prompt: Prompter | None = None,
    _narration: Callable[[], str] | None = None,
    _env: Mapping[str, str] | None = None,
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
            request["command"],
            request["purpose"],
            request["cwd"],
            request["cwd_path"],
            env=_env,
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


def _kill_if_alive(process: subprocess.Popen[bytes]) -> None:
    """SIGKILL the job's process group if it is still running; never waits."""
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except OSError:
            pass


def _terminate(process: subprocess.Popen[bytes], *, force: bool) -> None:
    """Signal the process group, escalating to SIGKILL after a short grace period."""
    try:
        pgid = os.getpgid(process.pid)
    except (ProcessLookupError, OSError):
        return
    try:
        os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return

    if not force:
        deadline = time.monotonic() + _STOP_GRACE_SECONDS
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(_POLL_SECONDS)
        if process.poll() is None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                return
    try:
        process.wait(timeout=_STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _pid_matches(pid: int, command: str) -> bool:
    """Whether ``pid`` is the shell this run started, guarding against pid reuse.

    ``/proc/<pid>/cmdline`` separates argv with NULs, and ``bash -c`` may exec the
    last simple command in place, so the recorded command string only matches once
    the NULs are read as spaces (argv ``sleep`` + ``30`` -> ``sleep 30``).
    """
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    wanted = command.encode("utf-8")
    if wanted in raw:
        return True
    return wanted in raw.replace(b"\x00", b" ").strip()


def _remove_tree(directory: Path) -> None:
    """Best-effort removal of one job directory (used for stale and failed starts)."""
    try:
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()
    except OSError:
        pass

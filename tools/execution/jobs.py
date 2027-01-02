"""Background jobs for long-running or server-like commands.

The model sees one ``job`` tool with four actions: ``start`` launches a command
detached from the tool turn, ``read`` waits for new output at a byte offset,
``stop`` kills the job's process group and ``list`` reports the jobs this task
still knows about. A job started with ``persist=True`` carries a ``keep`` marker in
its folder, so the implicit cleanups (run end, stale sweep, a run stop) leave it
running until an explicit ``stop`` or task deletion kills it. Output is written to
a file rather than a pipe, so the child never blocks when the parent stops reading.
Jobs live under the task runtime directory, outside the file tools' reach.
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
            "and returns a job_id; action=read waits for new output; action=stop kills it; "
            "action=list shows the jobs this task still knows about. Start a server the user "
            "must reach with persist=true: it keeps running after this run ends until "
            "action=stop or the task is deleted. A job started without persist is killed when "
            "the run ends, so stop those before your final answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "read", "stop", "list"],
                    "description": (
                        "start: launch a background command. read: wait for new output. "
                        "stop: kill a running job (also one from an earlier run). "
                        "list: show the jobs known for this task."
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
                    "description": "The id returned by action=start or action=list (read/stop only).",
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
                "persist": {
                    "type": "boolean",
                    "description": (
                        "Only for start: true keeps the job running after this run/session ends, designed for "
                        "servers the user connects to or service he will use even after the run ends; it stays until action=stop or the task "
                        "is deleted. Default false: the job dies with the run."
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
#: Marker file in a job's folder: the job was started with ``persist=True``, so the
#: implicit cleanups (run end, stale sweep, a run stop) leave it running.
KEEP_MARKER = "keep"
#: How often a ``read`` checks for new bytes or process exit.
_POLL_SECONDS = 0.1
#: Grace period between SIGTERM and SIGKILL for a graceful stop.
_STOP_GRACE_SECONDS = 2.0
#: Handles of persisted jobs whose run has ended. Holding them keeps ``subprocess``
#: from warning about (and later trying to reap) a child that is meant to live on.
_SURVIVORS: list[subprocess.Popen[bytes]] = []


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
    #: Started with ``persist=True``: the implicit cleanups leave it running.
    persist: bool = False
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
    so a run stop kills the background work too instead of leaving it running. A job
    started with ``persist=True`` is the exception: it carries the ``keep`` marker in
    its folder and is skipped by :meth:`stop_all`, :meth:`cleanup_stale` and the
    cancel scope, so it outlives the run until an explicit :meth:`stop` (which always
    kills, also a job an earlier run started) or task deletion.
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
        persist: bool = False,
    ) -> dict[str, Any]:
        """Launch ``command`` in its own session and return its job id.

        ``persist`` writes the ``keep`` marker and skips the cancel registration, so
        the job survives the run end, the stale sweep and a run stop; an explicit
        :meth:`stop` still kills it.
        """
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
        if persist:
            (directory / KEEP_MARKER).touch()
        job = _Job(
            job_id=job_id,
            command=command,
            purpose=purpose,
            cwd=cwd,
            directory=directory,
            log_path=log_path,
            process=process,
            started_at=time.monotonic(),
            persist=persist,
        )
        if self._cancel is not None and not persist:
            job.unregister = self._cancel.register(lambda process=process: _kill_if_alive(process))
        self._jobs[job_id] = job
        return {
            "action": "start",
            "job_id": job_id,
            "running": True,
            "persist": persist,
            "elapsed_s": 0.0,
        }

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
        """Terminate the job's process group; ``force`` skips the grace period.

        An explicit stop always kills, persisted or not, and reaches a job an earlier
        run started: the recorded pid is verified against the recorded command before
        anything is signalled.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return self._stop_recorded(job_id, force=force)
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

    def _stop_recorded(self, job_id: str, *, force: bool) -> dict[str, Any]:
        """Stop a job an earlier run recorded on disk (no live ``Popen`` here)."""
        pid, command = self._record(job_id)
        running = _pid_matches(pid, command)
        if running:
            _terminate_pid(pid, force=force)
            running = _pid_alive(pid)
        return {
            "action": "stop",
            "job_id": job_id,
            "stopped": True,
            "running": running,
            "exit_code": None,
            "elapsed_s": None,
        }

    # --- list ----------------------------------------------------------

    def list_jobs(self) -> dict[str, Any]:
        """Report this run's jobs plus the records earlier runs left on disk."""
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for job in self._jobs.values():
            seen.add(job.job_id)
            rows.append(
                {
                    "job_id": job.job_id,
                    "command": job.command,
                    "running": job.process.poll() is None,
                    "persist": job.persist,
                    "elapsed_s": round(time.monotonic() - job.started_at, 1),
                }
            )
        if self._root.is_dir():
            for directory in sorted(self._root.iterdir(), key=lambda item: item.name):
                if not directory.is_dir() or directory.name in seen:
                    continue
                try:
                    pid = int((directory / "pid").read_text(encoding="utf-8").strip())
                    command = (directory / "command").read_text(encoding="utf-8").strip()
                except (OSError, ValueError):
                    continue
                rows.append(
                    {
                        "job_id": directory.name,
                        "command": command,
                        "running": _pid_matches(pid, command),
                        "persist": (directory / KEEP_MARKER).exists(),
                        "elapsed_s": None,
                    }
                )
        return {"action": "list", "jobs": rows}

    # --- lifecycle -----------------------------------------------------

    def stop_all(self) -> None:
        """Kill every run-scoped job this run started; safe to call more than once.

        A job started with ``persist=True`` is deliberately left running: it outlives
        the run until an explicit :meth:`stop` or task deletion kills it.
        """
        for job in list(self._jobs.values()):
            if job.persist:
                _SURVIVORS.append(job.process)
                continue
            if job.process.poll() is None:
                _terminate(job.process, force=True)
            self._release(job)
        self._jobs.clear()

    def cleanup_stale(self, *, include_persisted: bool = False) -> None:
        """Kill jobs left behind by a crashed previous run.

        A pid file alone is not enough (pids are reused), so the recorded command
        must still appear in ``/proc/<pid>/cmdline`` before anything is killed. A job
        marked ``keep`` whose process is still alive is left alone unless
        ``include_persisted`` is set (task deletion kills everything); a marked record
        whose process is gone is removed like any other, so the sweep stays the
        cleaner of dead records.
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
            alive = _pid_matches(pid, command)
            persisted = (directory / KEEP_MARKER).exists()
            if alive and persisted and not include_persisted:
                continue
            if alive:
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
                f"unknown job_id {job_id!r}; use a job_id returned by action=start or action=list"
            )
        return job

    def _record(self, job_id: str) -> tuple[int, str]:
        """Read ``(pid, command)`` for a job folder; refuse ids that leave the root."""
        if not job_id or Path(job_id).name != job_id or job_id in {".", ".."}:
            raise ValueError(f"invalid job_id {job_id!r}")
        directory = self._root / job_id
        try:
            pid = int((directory / "pid").read_text(encoding="utf-8").strip())
            command = (directory / "command").read_text(encoding="utf-8").strip()
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"unknown job_id {job_id!r}; use a job_id returned by action=start or action=list"
            ) from exc
        return pid, command

    def _new_id(self) -> str:
        while True:
            job_id = secrets.token_hex(4)
            if job_id not in self._jobs and not (self._root / job_id).exists():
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
    persist: bool = False,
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
    """Dispatch one ``job`` action: start, read, stop or list.

    Only ``start`` is authorized: it launches a process that outlives the turn.
    ``read``, ``stop`` and ``list`` operate on a job this task recorded, so they
    never ask the command reviewer or the user again. ``persist`` (start only) keeps
    the job running past the run end until an explicit stop.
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
            persist=persist,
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
    if action == "list":
        return _registry.list_jobs()
    raise ValueError("action must be one of: start, read, stop, list")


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


def _terminate_pid(pid: int, *, force: bool) -> None:
    """Signal a job's process group when only its pid is known.

    The job ran with ``start_new_session=True``, so its pid is its group id; the
    caller has already verified the recorded command by ``_pid_matches``.
    """
    try:
        os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    deadline = time.monotonic() + _STOP_GRACE_SECONDS
    if not force:
        while time.monotonic() < deadline and _pid_alive(pid):
            time.sleep(_POLL_SECONDS)
        if not _pid_alive(pid):
            return
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            return
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(_POLL_SECONDS)


def _pid_alive(pid: int) -> bool:
    """Whether ``pid`` is running; a zombie counts as dead (it is only un-reaped)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    close = stat.rfind(")")
    state = stat[close + 2 : close + 3] if close >= 0 else ""
    return state not in {"Z", "X", ""}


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

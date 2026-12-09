"""Synchronous processes whose descendants share an owned lifetime."""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any


class OwnedProcess:
    """Popen-compatible delegation plus an explicitly closeable tree owner."""

    def __init__(self, process: subprocess.Popen, job: Any = None) -> None:
        self._process = process
        self._job = job
        self._closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._process, name)

    def __enter__(self) -> OwnedProcess:
        return self

    def __exit__(self, *args: Any) -> None:
        close_process(self)

    def kill(self) -> None:
        terminate_process_tree(self)

    def terminate(self) -> None:
        terminate_process_tree(self, force=False)

    def close(self) -> None:
        close_process(self)


def spawn_process(argv: list[str], **kwargs: Any) -> OwnedProcess:
    """Spawn argv, assigning Windows children before any user code executes.

    Accepts Popen keyword arguments except shell=True. POSIX always uses a new
    session; Windows owns a non-inherited kill-on-close Job Object. Failure to
    assign the suspended child is a failed launch, never an uncontained fallback.
    """
    if kwargs.get("shell"):
        raise ValueError("spawn_process requires executable argv, not shell=True")
    if os.name != "nt":
        kwargs["start_new_session"] = True
        return OwnedProcess(subprocess.Popen(argv, **kwargs))
    from tools.execution.windows import JobHandle, assign_process

    job = JobHandle()
    process = None
    try:
        kwargs.pop("start_new_session", None)
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | 0x00000004
        process = subprocess.Popen(argv, **kwargs)
        assign_process(job, process.pid)
        return OwnedProcess(process, job)
    except BaseException:
        try:
            if process is not None:
                try:
                    process.kill()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                finally:
                    for stream in (process.stdin, process.stdout, process.stderr):
                        if stream is not None:
                            stream.close()
        finally:
            job.Close()
        raise


def terminate_process_tree(process: OwnedProcess, force: bool = True) -> None:
    """Kill the owned tree even after its launcher exits.

    Windows Job termination is immediate for either force value. POSIX gives a
    non-forced stop a two-second grace period before killing the process group.
    """
    if process._closed:
        return
    if os.name == "nt":
        from tools.execution.windows import terminate_job

        terminate_job(process._job)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except OSError:
            try:
                process._process.kill() if force else process._process.terminate()
            except OSError:
                pass
        if not force:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def close_process(process: OwnedProcess) -> None:
    """Idempotently kill descendants, reap the launcher and close pipe/owner handles."""
    if process._closed:
        return
    try:
        terminate_process_tree(process)
    finally:
        try:
            if process._job is not None:
                process._job.Close()
        finally:
            process._closed = True
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()


def process_identity(pid: int) -> str | None:
    """Return a process birth identity, not merely PID liveness."""
    if os.name == "nt":
        from tools.execution.windows import identity

        return identity(pid)
    try:
        stat = open(f"/proc/{pid}/stat", encoding="utf-8")
        with stat:
            fields = stat.read().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (OSError, IndexError):
        return None
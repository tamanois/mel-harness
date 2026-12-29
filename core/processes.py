"""Child processes whose whole descendant tree shares one owned lifetime.

POSIX children start in their own session, so the tree is the process group and is
signalled with ``killpg``. On Windows each child is created suspended, assigned to a
kill-on-close Job Object (:mod:`core.winproc`) and only then resumed, so nothing it
starts can escape; the job also dies with this process. Callers get one API:
:func:`spawn` to start, :func:`kill_tree` to kill, :meth:`OwnedProcess.release` to
kill what is left and free the owner handle.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
from typing import Any

IS_WINDOWS = os.name == "nt"

_CREATE_SUSPENDED = 0x00000004
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


class OwnedProcess:
    """A ``Popen`` plus the Windows job that owns its descendants.

    Every ``Popen`` attribute and method is delegated, so it drops in wherever a
    ``Popen`` was used; ``kill()``/``terminate()`` keep their single-process meaning.
    """

    def __init__(self, process: subprocess.Popen, job: Any = None) -> None:
        self._process = process
        self._job = job

    def __getattr__(self, name: str) -> Any:
        return getattr(self._process, name)

    def release(self) -> None:
        """Kill any descendant still running and close the owner handle (idempotent)."""
        job, self._job = self._job, None
        if job is not None:
            job.terminate()
            job.close()


def spawn(argv: list[str], **kwargs: Any) -> OwnedProcess:
    """Start ``argv`` as the root of an owned process tree.

    Accepts ``Popen`` keyword arguments (never ``shell=True``). A Windows child that
    cannot be assigned to its job is a failed launch, never an uncontained process.
    """
    if kwargs.get("shell"):
        raise ValueError("spawn requires an argv list, not shell=True")
    if not IS_WINDOWS:
        kwargs["start_new_session"] = True
        return OwnedProcess(subprocess.Popen(argv, **kwargs))

    from core.winproc import Job

    job = Job()
    process: subprocess.Popen | None = None
    try:
        kwargs["creationflags"] = (
            kwargs.get("creationflags", 0)
            | _CREATE_SUSPENDED
            | _CREATE_NEW_PROCESS_GROUP
            | _CREATE_NO_WINDOW
        )
        process = subprocess.Popen(argv, **kwargs)
        job.assign_and_resume(process.pid)
        return OwnedProcess(process, job)
    except BaseException:
        if process is not None:
            try:
                process.kill()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        job.close()
        raise


def kill_tree(process: Any, *, force: bool = True) -> None:
    """Kill the process's whole tree; never raises for an already-gone process.

    Windows ends the job at once whatever ``force`` says. POSIX sends SIGKILL (or
    SIGTERM when not ``force``) to the process group, falling back to the process
    itself when the group cannot be resolved.
    """
    job = getattr(process, "_job", None) if isinstance(process, OwnedProcess) else None
    if job is not None:
        job.terminate()
        return
    if IS_WINDOWS:
        _kill_single(process, force)
        return
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(os.getpgid(process.pid), sig)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        _kill_single(process, force)


def split_command(command: str) -> tuple[list[str], dict[str, str]]:
    """Split a launcher command string into ``(argv, extra environment)``.

    POSIX uses ``shlex`` unchanged. Windows follows the platform's own command-line
    rules (``shlex`` would eat backslashes), resolves the launcher through ``PATH``
    and ``PATHEXT`` so ``npx`` finds ``npx.cmd``, and turns a leading
    ``env NAME=value ...`` prefix into environment variables, since Windows has no
    ``env`` program.
    """
    if not IS_WINDOWS:
        return shlex.split(command), {}
    argv = _windows_split(command)
    environment: dict[str, str] = {}
    while argv:
        if argv[0].lower() in ("env", "env.exe"):
            argv.pop(0)
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[0]):
            name, _, value = argv.pop(0).partition("=")
            environment[name] = value
        else:
            break
    if argv:
        resolved = shutil.which(argv[0])
        if resolved:
            argv[0] = resolved
    return argv, environment


def _windows_split(command: str) -> list[str]:
    import ctypes
    from ctypes import wintypes

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    count = ctypes.c_int(0)
    # An empty string would make Windows return the current executable's path.
    pointer = shell32.CommandLineToArgvW(command.strip() or " ", ctypes.byref(count))
    if not pointer:
        raise ValueError(f"cannot parse command: {command!r}")
    try:
        arguments = [pointer[index] for index in range(count.value)]
    finally:
        kernel32.LocalFree(pointer)
    return [] if not command.strip() else arguments


def _kill_single(process: Any, force: bool) -> None:
    try:
        process.kill() if force else process.terminate()
    except OSError:
        pass


def kill_group(pgid: int) -> None:
    """SIGKILL a POSIX process group by id; a no-op on Windows, where job objects die with their owner."""
    if IS_WINDOWS:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def terminate(
    process: Any, *, force: bool = False, grace: float = 2.0, reap: float = 2.0
) -> None:
    """Stop the whole tree, politely first unless ``force``, then reap the leader.

    POSIX sends SIGTERM to the process group, waits up to ``grace`` seconds and
    escalates to SIGKILL; the group id is read once up front so stragglers are still
    reached after the leader has exited. Windows has no graceful signal for an owned
    tree, so its job ends at once. The leader is awaited for at most ``reap`` seconds.
    """
    if IS_WINDOWS:
        kill_tree(process)
    else:
        try:
            group: int | None = os.getpgid(process.pid)
        except (ProcessLookupError, PermissionError, OSError, AttributeError):
            group = None
        if not _signal_group(process, group, force):
            return
        if not force:
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                if not _signal_group(process, group, True):
                    return
    try:
        process.wait(timeout=reap)
    except subprocess.TimeoutExpired:
        pass


def _signal_group(process: Any, group: int | None, force: bool) -> bool:
    """Signal ``group`` (or the lone process); False when there was nothing to signal."""
    if group is None:
        _kill_single(process, force)
        return True
    try:
        os.killpg(group, signal.SIGKILL if force else signal.SIGTERM)
    except OSError:
        return False
    return True


def release(process: Any) -> None:
    """:meth:`OwnedProcess.release` for anything; a plain ``Popen`` has nothing to free."""
    releaser = getattr(process, "release", None)
    if isinstance(process, OwnedProcess) and callable(releaser):
        releaser()

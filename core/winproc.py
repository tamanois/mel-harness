"""Windows Job Objects through ``ctypes`` (no third-party dependency).

Only imported on Windows, by :mod:`core.processes`. A job object created with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` owns every process assigned to it and every
descendant they start: terminating the job, closing its last handle, or the owner
process dying all kill the whole tree. That is the Windows counterpart of a POSIX
session/process group, and it is stronger: nothing escapes through a double fork.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_KILL_ON_JOB_CLOSE = 0x2000
#: PROCESS_TERMINATE | PROCESS_SET_QUOTA | PROCESS_SUSPEND_RESUME.
_PROCESS_ACCESS = 0x0001 | 0x0100 | 0x0800


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
_NTDLL = ctypes.WinDLL("ntdll")


def _bind(library: ctypes.WinDLL, name: str, argtypes: list, restype: object = wintypes.BOOL):
    function = getattr(library, name)
    function.argtypes = argtypes
    function.restype = restype
    return function


_CreateJobObject = _bind(
    _KERNEL32, "CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE
)
_SetInformationJobObject = _bind(
    _KERNEL32,
    "SetInformationJobObject",
    [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD],
)
_AssignProcessToJobObject = _bind(
    _KERNEL32, "AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE]
)
_TerminateJobObject = _bind(_KERNEL32, "TerminateJobObject", [wintypes.HANDLE, wintypes.UINT])
_OpenProcess = _bind(
    _KERNEL32, "OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
)
_CloseHandle = _bind(_KERNEL32, "CloseHandle", [wintypes.HANDLE])
_NtResumeProcess = _bind(_NTDLL, "NtResumeProcess", [wintypes.HANDLE], ctypes.c_long)


def _check(result: object) -> object:
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


class Job:
    """One kill-on-close job object."""

    def __init__(self) -> None:
        self._handle: int | None = _check(_CreateJobObject(None, None))  # type: ignore[assignment]
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        try:
            _check(
                _SetInformationJobObject(
                    self._handle,
                    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    ctypes.byref(limits),
                    ctypes.sizeof(limits),
                )
            )
        except BaseException:
            self.close()
            raise

    def assign_and_resume(self, pid: int) -> None:
        """Put a process created ``CREATE_SUSPENDED`` into this job, then let it run.

        The child executes no user code before it is contained, so an early
        grandchild can never escape the job.
        """
        if self._handle is None:
            raise OSError("job object is closed")
        process = _check(_OpenProcess(_PROCESS_ACCESS, False, pid))
        try:
            _check(_AssignProcessToJobObject(self._handle, process))
            status = _NtResumeProcess(process)
            if status < 0:
                raise OSError(f"NtResumeProcess failed: NTSTATUS {status & 0xFFFFFFFF:#x}")
        finally:
            _CloseHandle(process)

    def terminate(self, exit_code: int = 1) -> None:
        """Kill every process in the job at once."""
        if self._handle is not None:
            _TerminateJobObject(self._handle, exit_code)

    def close(self) -> None:
        """Release the handle; the kill-on-close limit kills anything still running."""
        handle, self._handle = self._handle, None
        if handle is not None:
            _CloseHandle(handle)

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.close()
        except Exception:  # noqa: BLE001 - never raise from a finalizer
            pass

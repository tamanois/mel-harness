"""Windows Job Object adapter, including a dependency-free native backend."""

from __future__ import annotations

import ctypes
from ctypes import wintypes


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


def _api(name, arguments, result=wintypes.BOOL):
    function = getattr(ctypes.WinDLL("kernel32", use_last_error=True), name)
    function.argtypes = arguments
    function.restype = result
    return function


def _check(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


class JobHandle:
    def __init__(self):
        self.native = None
        self.pywin = None
        try:
            import win32job
        except ImportError:
            self.native = _check(_api("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE)(None, None))
            try:
                limits = _ExtendedLimits()
                limits.BasicLimitInformation.LimitFlags = 0x2000
                _check(_api("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD])(self.native, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
            except BaseException:
                self.Close()
                raise
        else:
            self.pywin = win32job.CreateJobObject(None, None)
            try:
                limits = win32job.QueryInformationJobObject(self.pywin, win32job.JobObjectExtendedLimitInformation)
                limits["BasicLimitInformation"]["LimitFlags"] = win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(self.pywin, win32job.JobObjectExtendedLimitInformation, limits)
            except BaseException:
                self.Close()
                raise

    def Close(self):
        if self.pywin is not None:
            self.pywin.Close()
            self.pywin = None
        if self.native is not None:
            _check(_api("CloseHandle", [wintypes.HANDLE])(self.native))
            self.native = None


def assign_process(job, pid):
    handle = _check(_api("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE)(0x0901, False, pid))
    try:
        if job.pywin is not None:
            import win32job

            win32job.AssignProcessToJobObject(job.pywin, handle)
        else:
            _check(_api("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE])(job.native, handle))
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [wintypes.HANDLE]
        resume.restype = ctypes.c_long
        status = resume(handle)
        if status < 0:
            raise OSError(f"NtResumeProcess failed: NTSTATUS {status & 0xffffffff:#x}")
    finally:
        _check(_api("CloseHandle", [wintypes.HANDLE])(handle))


def terminate_job(job):
    if job.pywin is not None:
        import win32job

        win32job.TerminateJobObject(job.pywin, 1)
    else:
        _check(_api("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT])(job.native, 1))


def identity(pid):
    handle = _api("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE)(0x1000, False, pid)
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        _check(_api("GetExitCodeProcess", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)])(handle, ctypes.byref(code)))
        if code.value != 259:
            return None
        times = (wintypes.FILETIME * 4)()
        _check(_api("GetProcessTimes", [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4)(handle, *[ctypes.byref(value) for value in times]))
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        _check(_api("CloseHandle", [wintypes.HANDLE])(handle))
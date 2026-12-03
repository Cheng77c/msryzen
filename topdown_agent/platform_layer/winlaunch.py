"""winlaunch: the one launcher every program the product starts on Windows goes through.

Design §3, §3.1 (docs/design/desktop-native-windows.md). It is the Python
successor of ``desktop/winbridge`` (tdbridge.exe, kept as the reference): the
same command line, control channel, result JSON, lifecycle kinds, job nesting,
restricted token, hidden console, limits and disk watchdog — run by the
bundled, PSF-signed ``python.exe`` so the release carries no binary of its own
that Smart App Control would have to judge (desk-S4C).

    python.exe -I <this file> --kind task|session|shared|service|host
               (--control-handle H | --parent-pid PID)...
               (--status-handle H | --result FILE)...
               --env-file FILE [--cwd DIR] [--token auto|restricted|inherit]
               [--mem-limit BYTES] [--cpu-seconds N] [--wall-seconds S]
               [--disk-watch DIR --disk-min-free BYTES]
               [--command-line LINE]
               -- C:\\ABSOLUTE\\PROGRAM.exe ARGS...

``-I`` (isolated): the launcher reads no PYTHON* variable, no user site and
does not put the caller's working directory on ``sys.path``; it imports the
standard library only, so it runs from any interpreter without the backend's
packages. ``python -m topdown_agent.platform_layer.winlaunch`` works as well.

Command line. By default the program's command line is ARGS quoted by the
MSVCRT rules (``subprocess.list2cmdline``), which a Win32 program reads back
exactly. ``--command-line LINE`` hands LINE to CreateProcessW **as is**, with
the program (then the only thing after ``--``) as lpApplicationName: for
programs that parse their command line by other rules. MSYS/Cygwin programs
(Git Bash) expand an unquoted ``*``, ``{a,b}`` and ``@file`` themselves, so the
caller quotes every argument its own way (``service/gitbash.py``) and nothing
between it and bash may re-quote (desk-S2B2).

Business I/O. The program inherits the launcher's stdin, stdout and stderr
handles themselves (and nothing else: PROC_THREAD_ATTRIBUTE_HANDLE_LIST): no
copy, no buffering, no reordering, no truncation; back-pressure is the pipe's
own. The launcher then closes its copies, so the caller sees EOF when the
program's tree does. A program reading EOF on stdin is its own business,
never a cancellation.

Control channel, separate from stdin (either or both):
  - ``--control-handle H``: an inherited pipe read end. A line ``cancel`` ends
    the job as ``cancelled``; EOF or a read error ends it as ``parent_lost``.
  - ``--parent-pid PID``: when that process exits the job ends as
    ``parent_lost`` (for callers that cannot hand over a handle: the MCP SDK).

Result channel (either or both):
  - ``--status-handle H``: an inherited pipe write end. One JSON line
    ``{"event":"started",...}`` once the program runs inside its job, then
    one ``{"event":"result",...}`` at the end.
  - ``--result FILE``: the result object, written to FILE.tmp then renamed.

A caller that gets no result while the launcher is gone records
``launcher_lost``: the launcher holds the only job handle and set
KILL_ON_JOB_CLOSE, so the system takes the tree down with it.

Environment: exactly what ``--env-file`` (UTF-8 JSON object) says; nothing is
inherited but SYSTEMROOT when the file lacks it (without it a child cannot
even start Winsock; Go's os/exec adds it the same way).

Jobs. The program starts suspended, joins a new job (KILL_ON_JOB_CLOSE plus
the limits) and only then runs, so nothing it starts escapes; breakaway is not
allowed. A launcher that already sits in a job (the lifecycle job of ``host``)
nests the new job inside it. A job acts only on violations of limits it set
itself (``limit_from_message``), so ``host``, which sets none, never ends
because a task below it hit a limit.

Limits: memory = JOB_OBJECT_LIMIT_JOB_MEMORY (committed bytes, enforced by the
system as an allocation cap; ending the job on the notification is best
effort); CPU = JOB_OBJECT_LIMIT_JOB_TIME (user time of the whole job); wall =
the launcher's clock; disk = free space of ``--disk-watch``'s volume, checked
every second. A per-file size limit does not exist on Windows and is refused
(``--file-size-limit``), not dropped.

Speed: every process of a ``task`` or ``service`` tree is opted out of execution-speed
throttling (EcoQoS: SetProcessInformation(ProcessPowerThrottling), control
EXECUTION_SPEED, state 0) — the main process before it runs, each descendant
when the job reports it (JOB_OBJECT_MSG_NEW_PROCESS); the setting is not
inherited. On a hybrid laptop CPU (i7-13850HX, desk-S5 2222) MaxQuant's
workers otherwise ran on the efficiency cores: "Preparing searches" 512 s,
with the opt-out 253 s (Linux 383 s) (D153). Services got the same opt-out after
winpc (i7-14650HX) showed the backend's import of its own modules taking 11.2 s
inside a hidden service tree against 6.1 s run from a shell, and 4.3 s through a
``task`` launcher against 7.1 s directly (same bundle, startup-perf L1/w1): the
service's real worker is a grandchild of the venv trampoline, so the descendants
matter as much as the main process. ``session``/``shared`` trees stay as they are.

Token: with ``--token auto`` (default) an elevated caller's token is replaced
by a restricted one (Administrators and Power Users deny-only, privileges
dropped, Medium integrity): PostgreSQL refuses to run as an administrator.
The program gets a hidden console of its own (CREATE_NO_WINDOW).

Every kind ends its whole tree when the main process exits; ``service`` and
``host`` take no limits. What "cancel one call" means for a ``shared`` process
is the caller's business: it simply does not send ``cancel``.

Not carried over from tdbridge: the T4 legacy invocation (no ``--kind``) and
``--localappdata``, used only by the frozen WSL path (service/winbridge.py),
which keeps its own tdbridge.exe.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

TASK, SESSION, SHARED, SERVICE, HOST = "task", "session", "shared", "service", "host"
KINDS = (TASK, SESSION, SHARED, SERVICE, HOST)

EXITED = "exited"
CANCELLED = "cancelled"
PARENT_LOST = "parent_lost"
SPAWN_FAILED = "spawn_failed"
LIMIT_MEM = "limit:MEM"
LIMIT_CPU = "limit:CPU"
LIMIT_WALL = "limit:WALL"
LIMIT_DISK = "limit:DISK"

# JOB_OBJECT_MSG_* the launcher can act on
MSG_END_OF_JOB_TIME = 1
MSG_NEW_PROCESS = 6
MSG_PROCESS_MEMORY_LIMIT = 9
MSG_JOB_MEMORY_LIMIT = 10

# kinds whose whole process tree opts out of EcoQoS (see "Speed" above)
UNTHROTTLED_KINDS = (TASK, SERVICE, SESSION, SHARED)

EXIT_LAUNCHER_ERROR = 2
EXIT_TERMINATED = 1
CLEAR_DEADLINE_S = 10.0
DISK_INTERVAL_S = 1.0


class UsageError(ValueError):
    pass


class Options:
    def __init__(self) -> None:
        self.kind = ""
        self.result_path = ""
        self.status_handle = 0
        self.control_handle = 0
        self.parent_pid = 0
        self.env_file = ""
        self.cwd = ""
        self.token = "auto"
        self.mem_limit = 0
        self.cpu_seconds = 0
        self.wall_seconds = 0.0
        self.disk_watch = ""
        self.disk_min_free = 0
        self.command_line: str | None = None
        self.argv: list[str] = []

    def own(self) -> tuple[bool, bool]:
        """(memory, cpu): the limits this launcher's own job carries."""
        return self.mem_limit > 0, self.cpu_seconds > 0


def limit_from_message(msg: int, own: tuple[bool, bool]) -> tuple[str, bool]:
    """The one notification filter (design §2, cx 严重 5).

    A nested job's notifications may also reach every ancestor job's port, so
    the lifecycle job can hear about every task that hits its limit. A job
    acts on a limit message only when it set that limit itself.
    """
    mem, cpu = own
    if msg in (MSG_JOB_MEMORY_LIMIT, MSG_PROCESS_MEMORY_LIMIT):
        return LIMIT_MEM, mem
    if msg == MSG_END_OF_JOB_TIME:
        return LIMIT_CPU, cpu
    return "", False


def is_limit_message(msg: int) -> bool:
    return msg in (MSG_JOB_MEMORY_LIMIT, MSG_PROCESS_MEMORY_LIMIT, MSG_END_OF_JOB_TIME)


def is_windows_abs(p: str) -> bool:
    """A drive-letter path (C:\\x, C:/x) or a UNC path."""
    return (len(p) >= 3 and p[0].isascii() and p[0].isalpha() and p[1] == ":" and p[2] in "\\/") \
        or p.startswith("\\\\")


def parse_args(args: list[str]) -> Options:
    o = Options()
    args = list(args)
    i = 0

    def value(name: str) -> str:
        nonlocal i
        if i + 1 >= len(args):
            raise UsageError(f"{name} needs a value")
        i += 1
        return args[i]

    def number(name: str) -> int:
        v = value(name)
        if not v.isdigit():
            raise UsageError(f"{name}: invalid number {v!r}")
        return int(v)

    kind_set = False
    while i < len(args):
        a = args[i]
        if a == "--":
            o.argv = args[i + 1:]
            break
        if a.startswith("--") and "=" in a:           # --flag=value too
            k, v = a.split("=", 1)
            args[i:i + 1] = [k, v]
            a = k
        if a == "--kind":
            o.kind = value(a)
            kind_set = True
        elif a == "--result":
            o.result_path = value(a)
        elif a == "--status-handle":
            o.status_handle = number(a)
        elif a == "--control-handle":
            o.control_handle = number(a)
        elif a == "--parent-pid":
            o.parent_pid = number(a)
        elif a == "--env-file":
            o.env_file = value(a)
        elif a == "--cwd":
            o.cwd = value(a)
        elif a == "--token":
            o.token = value(a)
        elif a == "--mem-limit":
            o.mem_limit = number(a)
        elif a == "--cpu-seconds":
            o.cpu_seconds = number(a)
        elif a == "--wall-seconds":
            v = value(a)
            try:
                o.wall_seconds = float(v)
            except ValueError:
                raise UsageError(f"--wall-seconds: invalid number {v!r}") from None
            if o.wall_seconds < 0:
                raise UsageError("--wall-seconds must not be negative")
        elif a == "--disk-watch":
            o.disk_watch = value(a)
        elif a == "--disk-min-free":
            o.disk_min_free = number(a)
        elif a == "--command-line":
            o.command_line = value(a)
        elif a == "--file-size-limit":
            raise UsageError("--file-size-limit: Windows has no per-file size limit; "
                             "use --disk-watch/--disk-min-free (free space watchdog) instead")
        else:
            raise UsageError(f"unknown argument {a!r}")
        i += 1
    if not o.argv:
        raise UsageError("missing -- COMMAND")
    if not kind_set:
        raise UsageError("--kind is required (the T4 legacy invocation is tdbridge.exe's only)")
    _validate(o)
    return o


def _validate(o: Options) -> None:
    if o.kind not in KINDS:
        raise UsageError(f"--kind {o.kind!r}: want task, session, shared, service or host")
    if o.token not in ("auto", "restricted", "inherit"):
        raise UsageError(f"--token {o.token!r}: want auto, restricted or inherit")
    if not o.result_path and not o.status_handle:
        raise UsageError("need somewhere to report: --status-handle and/or --result")
    if not o.control_handle and not o.parent_pid:
        raise UsageError("need a control channel: --control-handle and/or --parent-pid")
    if not o.env_file:
        raise UsageError("--env-file is required: the environment is given, never inherited")
    if not is_windows_abs(o.argv[0]):
        raise UsageError(f"the program must be an absolute path: {o.argv[0]!r}")
    if o.kind in (SERVICE, HOST) and (o.mem_limit or o.cpu_seconds or o.wall_seconds or o.disk_watch):
        raise UsageError(f"--kind {o.kind} takes no limits")
    if bool(o.disk_watch) != bool(o.disk_min_free):
        raise UsageError("--disk-watch and --disk-min-free go together")
    if o.command_line is not None:
        if len(o.argv) != 1:
            raise UsageError("--command-line: only the program goes after -- (the line is its whole "
                             "command line)")
        if not o.command_line.strip() or "\0" in o.command_line:
            raise UsageError("--command-line must not be empty")


def command_line_of(o: Options) -> str:
    """What CreateProcessW gets as lpCommandLine: --command-line verbatim, or
    ARGS quoted by the MSVCRT rules."""
    return o.command_line if o.command_line is not None else subprocess.list2cmdline(o.argv)


def read_env_file(path: str) -> dict[str, str]:
    """A UTF-8 JSON object {"NAME": "value"}; names sorted as Windows expects."""
    with open(path, encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise ValueError(f"env file {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"env file {path}: not a JSON object")
    for k, v in data.items():
        if not isinstance(v, str) or not k or "=" in k or "\0" in k or "\0" in v:
            raise ValueError(f"env file {path}: bad entry {k!r}")
    return dict(sorted(data.items(), key=lambda kv: kv[0].upper()))


def new_result(o: Options) -> dict:
    """The result object, in tdbridge's field order; omitted fields are added when set."""
    r: dict = {"kind": o.kind, "reason": "", "exit_code": None}
    if o.mem_limit:
        r["mem_limit_bytes"] = o.mem_limit
    if o.cpu_seconds:
        r["cpu_limit_seconds"] = o.cpu_seconds
    if o.wall_seconds:
        r["wall_limit_seconds"] = o.wall_seconds
    r.update({"windows_job_commit_peak_bytes": 0, "cpu_user_seconds": 0.0, "wall_seconds": 0.0,
              "total_processes": 0, "leftover_at_main_exit": 0, "active_after": 0,
              "tree_cleared": False, "caller_elevated": False,
              "ignored_child_limit_notifications": 0, "job_messages": {},
              "unthrottled_processes": 0, "unthrottle_failures": 0,
              "file_size_limit": "unsupported"})
    return r


# ── Windows ──────────────────────────────────────────────────────────────────

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes as W

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)

    INFINITE = 0xFFFFFFFF
    WAIT_OBJECT_0 = 0
    SYNCHRONIZE = 0x00100000
    DUPLICATE_SAME_ACCESS = 0x2
    CREATE_SUSPENDED = 0x4
    CREATE_UNICODE_ENVIRONMENT = 0x400
    EXTENDED_STARTUPINFO_PRESENT = 0x80000
    CREATE_NO_WINDOW = 0x08000000
    STARTF_USESTDHANDLES = 0x100
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x20002
    JOB_OBJECT_LIMIT_JOB_TIME = 0x4
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectBasicAccountingInformation = 1
    JobObjectAssociateCompletionPortInformation = 7
    JobObjectExtendedLimitInformation = 9
    TOKEN_ALL_ACCESS = 0xF01FF
    TokenUser, TokenOwner, TokenDefaultDacl, TokenElevation, TokenIntegrityLevel = 1, 4, 6, 20, 25
    DISABLE_MAX_PRIVILEGE = 0x1
    SE_GROUP_INTEGRITY = 0x20
    SDDL_REVISION_1 = 1
    INVALID_HANDLE_VALUE = W.HANDLE(-1).value
    PROCESS_SET_INFORMATION = 0x0200
    ProcessPowerThrottling = 4
    PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1

    class POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [("Version", W.DWORD), ("ControlMask", W.DWORD), ("StateMask", W.DWORD)]

    class BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", W.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", W.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount",
                                                   "OtherOperationCount", "ReadTransferCount",
                                                   "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class ASSOCIATE_PORT(ctypes.Structure):
        _fields_ = [("CompletionKey", ctypes.c_void_p), ("CompletionPort", W.HANDLE)]

    class ACCOUNTING(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", W.DWORD), ("TotalProcesses", W.DWORD),
                    ("ActiveProcesses", W.DWORD), ("TotalTerminatedProcesses", W.DWORD)]

    class STARTUPINFOW(ctypes.Structure):
        _fields_ = [("cb", W.DWORD), ("lpReserved", W.LPWSTR), ("lpDesktop", W.LPWSTR),
                    ("lpTitle", W.LPWSTR), ("dwX", W.DWORD), ("dwY", W.DWORD), ("dwXSize", W.DWORD),
                    ("dwYSize", W.DWORD), ("dwXCountChars", W.DWORD), ("dwYCountChars", W.DWORD),
                    ("dwFillAttribute", W.DWORD), ("dwFlags", W.DWORD), ("wShowWindow", W.WORD),
                    ("cbReserved2", W.WORD), ("lpReserved2", ctypes.c_void_p), ("hStdInput", W.HANDLE),
                    ("hStdOutput", W.HANDLE), ("hStdError", W.HANDLE)]

    class STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]

    class PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [("hProcess", W.HANDLE), ("hThread", W.HANDLE), ("dwProcessId", W.DWORD),
                    ("dwThreadId", W.DWORD)]

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", W.DWORD)]

    def _sig(dll, name, res, *argtypes):
        f = getattr(dll, name)
        f.restype, f.argtypes = res, list(argtypes)
        return f

    _GetCurrentProcess = _sig(k32, "GetCurrentProcess", W.HANDLE)
    _CloseHandle = _sig(k32, "CloseHandle", W.BOOL, W.HANDLE)
    _GetStdHandle = _sig(k32, "GetStdHandle", W.HANDLE, W.DWORD)
    _DuplicateHandle = _sig(k32, "DuplicateHandle", W.BOOL, W.HANDLE, W.HANDLE, W.HANDLE,
                            ctypes.POINTER(W.HANDLE), W.DWORD, W.BOOL, W.DWORD)
    _CreateJobObjectW = _sig(k32, "CreateJobObjectW", W.HANDLE, ctypes.c_void_p, W.LPCWSTR)
    _SetInformationJobObject = _sig(k32, "SetInformationJobObject", W.BOOL, W.HANDLE, ctypes.c_int,
                                    ctypes.c_void_p, W.DWORD)
    _QueryInformationJobObject = _sig(k32, "QueryInformationJobObject", W.BOOL, W.HANDLE, ctypes.c_int,
                                      ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD))
    _AssignProcessToJobObject = _sig(k32, "AssignProcessToJobObject", W.BOOL, W.HANDLE, W.HANDLE)
    _TerminateJobObject = _sig(k32, "TerminateJobObject", W.BOOL, W.HANDLE, W.UINT)
    _TerminateProcess = _sig(k32, "TerminateProcess", W.BOOL, W.HANDLE, W.UINT)
    _CreateIoCompletionPort = _sig(k32, "CreateIoCompletionPort", W.HANDLE, W.HANDLE, W.HANDLE,
                                   ctypes.c_size_t, W.DWORD)
    _GetQueuedCompletionStatus = _sig(k32, "GetQueuedCompletionStatus", W.BOOL, W.HANDLE,
                                      ctypes.POINTER(W.DWORD), ctypes.POINTER(ctypes.c_size_t),
                                      ctypes.POINTER(ctypes.c_void_p), W.DWORD)
    _InitializeProcThreadAttributeList = _sig(k32, "InitializeProcThreadAttributeList", W.BOOL,
                                              ctypes.c_void_p, W.DWORD, W.DWORD, ctypes.POINTER(ctypes.c_size_t))
    _UpdateProcThreadAttribute = _sig(k32, "UpdateProcThreadAttribute", W.BOOL, ctypes.c_void_p, W.DWORD,
                                      ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                      ctypes.c_void_p)
    _DeleteProcThreadAttributeList = _sig(k32, "DeleteProcThreadAttributeList", None, ctypes.c_void_p)
    _CreateProcessW = _sig(k32, "CreateProcessW", W.BOOL, W.LPCWSTR, W.LPWSTR, ctypes.c_void_p,
                           ctypes.c_void_p, W.BOOL, W.DWORD, ctypes.c_void_p, W.LPCWSTR,
                           ctypes.c_void_p, ctypes.POINTER(PROCESS_INFORMATION))
    _CreateProcessAsUserW = _sig(adv, "CreateProcessAsUserW", W.BOOL, W.HANDLE, W.LPCWSTR, W.LPWSTR,
                                 ctypes.c_void_p, ctypes.c_void_p, W.BOOL, W.DWORD, ctypes.c_void_p,
                                 W.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(PROCESS_INFORMATION))
    _ResumeThread = _sig(k32, "ResumeThread", W.DWORD, W.HANDLE)
    _WaitForSingleObject = _sig(k32, "WaitForSingleObject", W.DWORD, W.HANDLE, W.DWORD)
    _GetExitCodeProcess = _sig(k32, "GetExitCodeProcess", W.BOOL, W.HANDLE, ctypes.POINTER(W.DWORD))
    _OpenProcess = _sig(k32, "OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
    _SetProcessInformation = _sig(k32, "SetProcessInformation", W.BOOL, W.HANDLE, ctypes.c_int,
                                  ctypes.c_void_p, W.DWORD)
    _GetDiskFreeSpaceExW = _sig(k32, "GetDiskFreeSpaceExW", W.BOOL, W.LPCWSTR, ctypes.POINTER(ctypes.c_uint64),
                                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64))
    _ExitProcess = _sig(k32, "ExitProcess", None, W.UINT)
    _LocalFree = _sig(k32, "LocalFree", ctypes.c_void_p, ctypes.c_void_p)
    _OpenProcessToken = _sig(adv, "OpenProcessToken", W.BOOL, W.HANDLE, W.DWORD, ctypes.POINTER(W.HANDLE))
    _GetTokenInformation = _sig(adv, "GetTokenInformation", W.BOOL, W.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                W.DWORD, ctypes.POINTER(W.DWORD))
    _SetTokenInformation = _sig(adv, "SetTokenInformation", W.BOOL, W.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                W.DWORD)
    _CreateRestrictedToken = _sig(adv, "CreateRestrictedToken", W.BOOL, W.HANDLE, W.DWORD, W.DWORD,
                                  ctypes.c_void_p, W.DWORD, ctypes.c_void_p, W.DWORD, ctypes.c_void_p,
                                  ctypes.POINTER(W.HANDLE))
    _ConvertStringSidToSidW = _sig(adv, "ConvertStringSidToSidW", W.BOOL, W.LPCWSTR, ctypes.POINTER(ctypes.c_void_p))
    _ConvertSidToStringSidW = _sig(adv, "ConvertSidToStringSidW", W.BOOL, ctypes.c_void_p,
                                   ctypes.POINTER(W.LPWSTR))
    _GetLengthSid = _sig(adv, "GetLengthSid", W.DWORD, ctypes.c_void_p)
    _ConvertSD = _sig(adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW", W.BOOL, W.LPCWSTR, W.DWORD,
                      ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(W.DWORD))
    _GetSecurityDescriptorDacl = _sig(adv, "GetSecurityDescriptorDacl", W.BOOL, ctypes.c_void_p,
                                      ctypes.POINTER(W.BOOL), ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(W.BOOL))


class WinError(OSError):
    def __init__(self, what: str, code: int | None = None) -> None:
        if code is None:
            code = ctypes.get_last_error()
        super().__init__(f"{what}: {ctypes.FormatError(code).strip()} (error {code})")
        self.code = code


def _check(ok, what: str):
    if not ok:
        raise WinError(what)
    return ok


def _string_sid(text: str):
    p = ctypes.c_void_p()
    _check(_ConvertStringSidToSidW(text, ctypes.byref(p)), f"ConvertStringSidToSid({text})")
    return p


def child_token(mode: str) -> tuple[int | None, bool]:
    """(token or None, caller elevated). "auto" restricts only an elevated caller."""
    cur = W.HANDLE()
    _check(_OpenProcessToken(_GetCurrentProcess(), TOKEN_ALL_ACCESS, ctypes.byref(cur)), "OpenProcessToken")
    try:
        elev, n = W.DWORD(), W.DWORD()
        _check(_GetTokenInformation(cur, TokenElevation, ctypes.byref(elev), 4, ctypes.byref(n)),
               "GetTokenInformation(Elevation)")
        elevated = bool(elev.value)
        if mode == "inherit" or (mode == "auto" and not elevated):
            return None, elevated
        return _normal_user_token(cur), elevated
    finally:
        _CloseHandle(cur)


def _normal_user_token(cur) -> int:
    """What a UAC-filtered desktop user has, the way pg_ctl's CreateRestrictedProcess
    (and tdbridge's token_windows.go) build it: Administrators and Power Users
    deny-only, every privilege but SeChangeNotify dropped, the user's own SID as
    owner and in the default DACL (without it the child cannot open its own
    process or token: initdb's "could not open process token: error code 5"),
    integrity Medium."""
    admins, power = _string_sid("S-1-5-32-544"), _string_sid("S-1-5-32-547")
    deny = (SID_AND_ATTRIBUTES * 2)(SID_AND_ATTRIBUTES(admins.value, 0), SID_AND_ATTRIBUTES(power.value, 0))
    out = W.HANDLE()
    _check(_CreateRestrictedToken(cur, DISABLE_MAX_PRIVILEGE, 2, deny, 0, None, 0, None, ctypes.byref(out)),
           "CreateRestrictedToken")
    _LocalFree(admins)
    _LocalFree(power)
    try:
        n = W.DWORD()
        _GetTokenInformation(cur, TokenUser, None, 0, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        _check(_GetTokenInformation(cur, TokenUser, buf, n, ctypes.byref(n)), "GetTokenInformation(User)")
        user_sid = SID_AND_ATTRIBUTES.from_buffer(buf).Sid
        s = W.LPWSTR()
        _check(_ConvertSidToStringSidW(user_sid, ctypes.byref(s)), "ConvertSidToStringSid")
        user_text = s.value
        _LocalFree(s)
        sd = ctypes.c_void_p()
        _check(_ConvertSD(f"D:(A;;GA;;;{user_text})(A;;GA;;;SY)", SDDL_REVISION_1, ctypes.byref(sd), None),
               "ConvertStringSecurityDescriptorToSecurityDescriptor")
        present, defaulted, dacl = W.BOOL(), W.BOOL(), ctypes.c_void_p()
        _check(_GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)),
               "GetSecurityDescriptorDacl")
        ptr = ctypes.c_void_p(dacl.value)
        _check(_SetTokenInformation(out, TokenDefaultDacl, ctypes.byref(ptr), ctypes.sizeof(ptr)),
               "SetTokenInformation(DefaultDacl)")
        owner = ctypes.c_void_p(user_sid)
        _check(_SetTokenInformation(out, TokenOwner, ctypes.byref(owner), ctypes.sizeof(owner)),
               "SetTokenInformation(Owner)")
        medium = _string_sid("S-1-16-8192")
        label = SID_AND_ATTRIBUTES(medium.value, SE_GROUP_INTEGRITY)
        _check(_SetTokenInformation(out, TokenIntegrityLevel, ctypes.byref(label),
                                    ctypes.sizeof(label) + _GetLengthSid(medium)),
               "SetTokenInformation(IntegrityLevel)")
        _LocalFree(medium)
        _LocalFree(sd)
        return out.value
    except BaseException:
        _CloseHandle(out)
        raise


def unthrottle(process) -> bool:
    """Opt one process out of execution-speed throttling (see "Speed" above)."""
    state = POWER_THROTTLING_STATE(PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                   PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0)
    return bool(_SetProcessInformation(process, ProcessPowerThrottling, ctypes.byref(state),
                                       ctypes.sizeof(state)))


def assign_to_job(job, process) -> None:
    """Join the job (a seam: the fault-injection harness in the tests replaces it)."""
    _check(_AssignProcessToJobObject(job, process), "AssignProcessToJobObject")


def _env_block(env: dict[str, str]) -> ctypes.Array:
    text = "".join(f"{k}={v}\0" for k, v in env.items()) + "\0"
    return (ctypes.c_wchar * len(text))(*text)


def _inheritable_std_handles() -> list[int | None]:
    """Inheritable duplicates of this process's stdin/stdout/stderr (None where there is none)."""
    out: list[int | None] = []
    me = _GetCurrentProcess()
    for which in (-10 & 0xFFFFFFFF, -11 & 0xFFFFFFFF, -12 & 0xFFFFFFFF):
        h = _GetStdHandle(which)
        dup = W.HANDLE()
        if h and h != INVALID_HANDLE_VALUE and _DuplicateHandle(me, h, me, ctypes.byref(dup), 0, True,
                                                                 DUPLICATE_SAME_ACCESS):
            out.append(dup.value)
        else:
            out.append(None)
    return out


class Launcher:
    def __init__(self, o: Options) -> None:
        self.o = o
        self.started = time.monotonic()
        self.res = new_result(o)
        self.job = None
        self.port = None
        self.status_fd: int | None = None
        if o.status_handle:
            self.status_fd = msvcrt.open_osfhandle(o.status_handle, os.O_WRONLY)
        self._status_lock = threading.Lock()
        self._msg_lock = threading.Lock()
        self._once = threading.Lock()
        self.reason: str | None = None

    # the first reason wins; ending the job is what every reason means
    def stop(self, why: str) -> None:
        with self._once:
            if self.reason is not None:
                return
            self.reason = why
            if self.job:
                _TerminateJobObject(self.job, EXIT_TERMINATED)

    def emit(self, obj: dict) -> None:
        if self.status_fd is None:
            return
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with self._status_lock:
            try:
                os.write(self.status_fd, data)
            except OSError:
                pass

    def finish(self) -> int:
        with self._msg_lock:
            self.res["wall_seconds"] = time.monotonic() - self.started
            if self.reason is not None:
                self.res["reason"] = self.reason
            res = dict(self.res)
        if self.o.result_path:
            _write_json_file(self.o.result_path, res)
        self.emit({"event": "result", **res})
        if res["reason"] == EXITED:
            return int(res["exit_code"])
        if res["reason"] == SPAWN_FAILED:
            return EXIT_LAUNCHER_ERROR
        return EXIT_TERMINATED

    def spawn_failed(self, code: int, message: str) -> int:
        with self._once:
            self.reason = SPAWN_FAILED
        self.res["error"] = message
        if code:
            self.res["error_code"] = code
        return self.finish()

    def accounting(self) -> ACCOUNTING:
        acct = ACCOUNTING()
        _QueryInformationJobObject(self.job, JobObjectBasicAccountingInformation, ctypes.byref(acct),
                                   ctypes.sizeof(acct), None)
        return acct

    def wait_cleared(self) -> tuple[int, bool]:
        """"The tree is gone" means the job counts 0 processes."""
        deadline = time.monotonic() + CLEAR_DEADLINE_S
        while True:
            n = self.accounting().ActiveProcesses
            if n == 0:
                return 0, True
            if time.monotonic() > deadline:
                return n, False
            time.sleep(0.05)

    def drain(self, timeout_ms: int) -> bool:
        """Read one job notification; False when none arrived in time."""
        msg, key, ov = W.DWORD(), ctypes.c_size_t(), ctypes.c_void_p()
        if not _GetQueuedCompletionStatus(self.port, ctypes.byref(msg), ctypes.byref(key), ctypes.byref(ov),
                                          timeout_ms):
            return False
        m = msg.value
        with self._msg_lock:
            self.res["job_messages"][str(m)] = self.res["job_messages"].get(str(m), 0) + 1
        if m == MSG_NEW_PROCESS and self.o.kind in UNTHROTTLED_KINDS and ov.value and ov.value != self.res.get("pid"):
            self._unthrottle_pid(ov.value)
        reason, act = limit_from_message(m, self.o.own())
        if act:
            self.stop(reason)
        elif is_limit_message(m):
            with self._msg_lock:
                self.res["ignored_child_limit_notifications"] += 1
        return True

    def _count_unthrottled(self, ok: bool) -> None:
        with self._msg_lock:
            self.res["unthrottled_processes" if ok else "unthrottle_failures"] += 1

    def _unthrottle_pid(self, pid: int) -> None:
        h = _OpenProcess(PROCESS_SET_INFORMATION, False, pid)
        if not h:                        # already gone, or not ours to change
            self._count_unthrottled(False)
            return
        try:
            self._count_unthrottled(unthrottle(h))
        finally:
            _CloseHandle(h)

    def _watch_notifications(self) -> None:
        while True:
            self.drain(INFINITE)

    def _watch_control(self) -> None:
        o = self.o
        if o.control_handle:
            fd = msvcrt.open_osfhandle(o.control_handle, os.O_RDONLY)

            def read() -> None:
                try:
                    with os.fdopen(fd, "rb", buffering=0) as ctl:
                        buf = b""
                        while chunk := ctl.read(4096):
                            buf += chunk
                            *lines, buf = buf.split(b"\n")
                            if any(line.strip() == b"cancel" for line in lines):
                                self.stop(CANCELLED)
                except OSError:
                    pass
                self.stop(PARENT_LOST)          # EOF or error: the caller is gone
            threading.Thread(target=read, daemon=True, name="control").start()
        if o.parent_pid:
            h = _OpenProcess(SYNCHRONIZE, False, o.parent_pid)
            if not h:
                self.stop(PARENT_LOST)
                return

            def wait() -> None:
                _WaitForSingleObject(h, INFINITE)
                self.stop(PARENT_LOST)
            threading.Thread(target=wait, daemon=True, name="parent").start()

    def _watch_disk(self) -> None:
        free, total, tfree = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        while True:
            if _GetDiskFreeSpaceExW(self.o.disk_watch, ctypes.byref(free), ctypes.byref(total),
                                    ctypes.byref(tfree)) and free.value < self.o.disk_min_free:
                self.res["disk_free_bytes_at_limit"] = free.value
                self.stop(LIMIT_DISK)
                return
            time.sleep(DISK_INTERVAL_S)

    def run(self) -> int:
        o = self.o
        try:
            env = read_env_file(o.env_file)
        except (OSError, ValueError) as exc:
            return self.spawn_failed(0, str(exc))
        if not any(k.upper() == "SYSTEMROOT" for k in env):
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
            env = dict(sorted(env.items(), key=lambda kv: kv[0].upper()))

        job = _CreateJobObjectW(None, None)
        if not job:
            return self.spawn_failed(ctypes.get_last_error(), "CreateJobObject failed")
        # Never closed and not inheritable: if the launcher dies the kernel closes
        # the only handle and KILL_ON_JOB_CLOSE ends the tree.
        self.job = job
        info = EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if o.mem_limit:
            info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = o.mem_limit
        if o.cpu_seconds:
            info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_TIME
            info.BasicLimitInformation.PerJobUserTimeLimit = o.cpu_seconds * 10_000_000
        if not _SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                        ctypes.sizeof(info)):
            return self.spawn_failed(ctypes.get_last_error(), "SetInformationJobObject(limits) failed")
        port = _CreateIoCompletionPort(INVALID_HANDLE_VALUE, None, 0, 1)
        if not port:
            return self.spawn_failed(ctypes.get_last_error(), "CreateIoCompletionPort failed")
        self.port = port
        assoc = ASSOCIATE_PORT(1, port)
        if not _SetInformationJobObject(job, JobObjectAssociateCompletionPortInformation, ctypes.byref(assoc),
                                        ctypes.sizeof(assoc)):
            return self.spawn_failed(ctypes.get_last_error(), "SetInformationJobObject(port) failed")

        # Watched from before the spawn: a caller that is already gone must not
        # get a program started on its behalf.
        self._watch_control()

        try:
            token, elevated = child_token(o.token)
        except WinError as exc:
            return self.spawn_failed(exc.code, f"restricted token: {exc}")
        self.res["caller_elevated"] = elevated
        self.res["token"] = "restricted" if token else "inherited"

        std = _inheritable_std_handles()
        inherit = [h for h in std if h is not None]
        si = STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(si)
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput, si.StartupInfo.hStdOutput, si.StartupInfo.hStdError = std
        flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT
        attrs = None
        handles = (W.HANDLE * max(1, len(inherit)))(*inherit)
        if inherit:
            size = ctypes.c_size_t()
            _InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
            attrs = ctypes.create_string_buffer(size.value)
            if not (_InitializeProcThreadAttributeList(attrs, 1, 0, ctypes.byref(size))
                    and _UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles,
                                                   ctypes.sizeof(W.HANDLE) * len(inherit), None, None)):
                return self.spawn_failed(ctypes.get_last_error(), "PROC_THREAD_ATTRIBUTE_HANDLE_LIST failed")
            si.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
        pi = PROCESS_INFORMATION()
        cmdline = ctypes.create_unicode_buffer(command_line_of(o))
        block = _env_block(env)
        args = (o.argv[0], cmdline, None, None, bool(inherit), flags, block, o.cwd or None,
                ctypes.byref(si), ctypes.byref(pi))
        ok = _CreateProcessAsUserW(token, *args) if token else _CreateProcessW(*args)
        err = ctypes.get_last_error()
        if attrs is not None:
            _DeleteProcThreadAttributeList(attrs)
        for h in inherit:
            _CloseHandle(h)
        if token:
            _CloseHandle(token)
        if not ok:
            return self.spawn_failed(err, f"start {o.argv[0]}: {ctypes.FormatError(err).strip()}")
        self.res["pid"] = pi.dwProcessId
        try:
            assign_to_job(job, pi.hProcess)
        except WinError as exc:
            # End what was created before reporting (design §3.1 spawn_failed).
            _TerminateProcess(pi.hProcess, EXIT_LAUNCHER_ERROR)
            _WaitForSingleObject(pi.hProcess, INFINITE)
            return self.spawn_failed(exc.code, str(exc))
        if o.kind in UNTHROTTLED_KINDS:
            self._count_unthrottled(unthrottle(pi.hProcess))
        if self.reason is not None:
            # the control channel ended the job before it began: never resumed
            _TerminateJobObject(job, EXIT_TERMINATED)
        elif _ResumeThread(pi.hThread) == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            _TerminateJobObject(job, EXIT_LAUNCHER_ERROR)
            _WaitForSingleObject(pi.hProcess, INFINITE)
            return self.spawn_failed(err, "ResumeThread failed")
        _CloseHandle(pi.hThread)
        # The program holds its own copies; ours would only delay the caller's EOF
        # past the end of the program's tree.
        for which in (-10 & 0xFFFFFFFF, -11 & 0xFFFFFFFF, -12 & 0xFFFFFFFF):
            h = _GetStdHandle(which)
            if h and h != INVALID_HANDLE_VALUE:
                _CloseHandle(h)
        self.emit({"event": "started", "pid": pi.dwProcessId, "token": self.res["token"]})

        threading.Thread(target=self._watch_notifications, daemon=True, name="notify").start()
        if o.wall_seconds > 0:
            t = threading.Timer(o.wall_seconds, self.stop, (LIMIT_WALL,))
            t.daemon = True
            t.start()
        if o.disk_watch:
            threading.Thread(target=self._watch_disk, daemon=True, name="disk").start()

        _WaitForSingleObject(pi.hProcess, INFINITE)
        # A refused allocation may be what made the program exit: read what is queued.
        while self.drain(0):
            pass
        acct = self.accounting()
        with self._msg_lock:
            self.res["total_processes"] = acct.TotalProcesses
            self.res["leftover_at_main_exit"] = acct.ActiveProcesses
            self.res["cpu_user_seconds"] = acct.TotalUserTime / 1e7
        if o.cpu_seconds and acct.TotalUserTime >= o.cpu_seconds * 10_000_000:
            self.stop(LIMIT_CPU)          # the notification is not guaranteed to arrive
        self.stop(EXITED)                 # no-op when a reason already won; else ends stragglers
        active, cleared = self.wait_cleared()
        ext = EXTENDED_LIMIT()
        if _QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(ext),
                                      ctypes.sizeof(ext), None):
            peak = ext.PeakJobMemoryUsed
        else:
            peak = 0
        code = W.DWORD()
        _GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
        with self._msg_lock:
            self.res["active_after"], self.res["tree_cleared"] = active, cleared
            self.res["windows_job_commit_peak_bytes"] = peak
            self.res["exit_code"] = code.value
        return self.finish()


def _write_json_file(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        _stderr(f"winlaunch: write result: {exc}")


def _stderr(text: str) -> None:
    try:
        sys.stderr.write(text + "\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def main(argv: list[str] | None = None) -> int:
    try:
        opts = parse_args(sys.argv[1:] if argv is None else argv)
    except UsageError as exc:
        _stderr(f"winlaunch: {exc}")
        return EXIT_LAUNCHER_ERROR
    if sys.platform != "win32":
        _stderr("winlaunch: Windows only")
        return EXIT_LAUNCHER_ERROR
    return Launcher(opts).run()


def _exit(code: int) -> None:
    """ExitProcess takes the full 32-bit code (a program's NTSTATUS exit code
    included), which sys.exit cannot pass on; daemon threads end with it."""
    if sys.platform == "win32":
        _ExitProcess(code & 0xFFFFFFFF)
    sys.exit(code)


if __name__ == "__main__":
    _exit(main())

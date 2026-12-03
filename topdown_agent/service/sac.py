"""Windows Smart App Control (SAC): recognise a tool it blocked, after the tool failed.

SAC (Windows 11) refuses to load an unsigned binary that has no reputation, and
the user cannot allow it file by file. The tool then dies in a way that says
nothing useful: a .NET program exits 0xE0434352 with a FileLoadException, a
native one fails with STATUS_INVALID_IMAGE_HASH (0xC0000428). When SAC blocks
an unsigned user binary (e.g. MaxQuantCmd.exe), the node reports only the raw
exit code (e.g. 3762504530).

:func:`diagnose` turns such a failure into ``BLOCKED_BY_SMART_APP_CONTROL`` with
a message that says what happened and what the user can do. It claims a block
only when SAC is enforced right now (registry ``VerifiedAndReputablePolicyState``
= 1) **and** the failure itself points at a code-integrity refusal: the exit
status STATUS_INVALID_IMAGE_HASH, the HRESULT 0x800711C7 ("an Application
Control policy has blocked this file") in the tool's output, or a
CodeIntegrity block event (3033/3077) for the tool's program or a file in its
directory since the run started. A bare 0xE0434352 is any unhandled .NET
exception, so on its own it is not taken as a block.

The event log is read in-process through wevtapi (no child process), best
effort: any failure to read it means "no file names", never an error.
"""
from __future__ import annotations

import ctypes
import logging
import ntpath
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from topdown_agent import platform_layer

logger = logging.getLogger(__name__)

ERROR_CODE = "BLOCKED_BY_SMART_APP_CONTROL"
POLICY_KEY = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
POLICY_VALUE = "VerifiedAndReputablePolicyState"   # 0 off, 1 enforced, 2 evaluation
STATUS_INVALID_IMAGE_HASH = 0xC0000428
#: What a process that loads a policy-refused file (e.g. an unsigned executable
#: or DLL) can exit with: STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION.
STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION = 0xC0E90002
ERROR_APPLICATION_CONTROL_BLOCKED = 4551          # the WinError a refused CreateProcess reports
CI_CHANNEL = "Microsoft-Windows-CodeIntegrity/Operational"
BLOCK_EVENT_IDS = (3033, 3077)
EVENT_RETRIES = 6
EVENT_RETRY_SECONDS = 0.5
#: What a blocked load prints: the HRESULT, in the forms .NET renders it.
_MARKERS = ("0x800711c7", "[winerror 4551]", "application control policy has blocked this file",
            "应用程序控制策略已阻止此文件")


#: Everything after the sentence that names the program: why it happens and what the user can do.
#: The agent's per-turn block says it once, whole, instead of cutting it from every row.
HANDLING = (
    "这是 Windows 自带的安全功能对未签名、或在微软那里没有信誉记录的程序做的拦截，"
    "与本软件及数据本身无关。该拦截的判定会随时间变化，稍后重新运行这一步有可能通过；若持续被拦截，可选的处理方式："
    "① 向该软件的发布方索取带数字签名的版本；"
    "② 在「Windows 安全中心 → 应用和浏览器控制 → 智能应用控制」中关闭该功能"
    "（这会降低整台电脑的防护；较新的 Windows 版本关闭后可在同一位置重新开启，"
    "较早的版本关闭后需要重置系统才能再次开启，请自行权衡或咨询贵单位的 IT 管理员）；"
    "③ 在未开启智能应用控制的电脑上运行这一步。"
)


def block_message(program: str, blocked_files: Iterable[str] = (), *, file_known: bool = True) -> str:
    """What happened and what the user can do; the one wording every SAC verdict uses."""
    name = os.path.basename(program) or program
    files = ""
    blocked = tuple(blocked_files)
    if blocked:
        files = "（被拦截的文件：" + "、".join(blocked[:5]) + "）"
    elif not file_known:
        files = "（未能确定被拦截的文件）"
    return f"Windows 的「智能应用控制」拦截了 {name}{files}，程序没能运行起来。{HANDLING}"


def block_summary(message: str) -> str:
    """`message` without the handling advice (which is said once elsewhere)."""
    return message.split(HANDLING, 1)[0].rstrip()


@dataclass(frozen=True)
class Diagnosis:
    program: str
    exit_code: int
    blocked_files: tuple[str, ...] = field(default_factory=tuple)
    #: Full paths of the refused files (drive letter included) when the log named them, else
    #: the program that was started. What the tool-state record is made from.
    blocked_paths: tuple[str, ...] = field(default_factory=tuple)
    evidence: tuple[str, ...] = field(default_factory=tuple)
    #: False when the log named no file of this program and the program stands in for it.
    file_known: bool = True

    @property
    def message(self) -> str:
        return block_message(self.program, self.blocked_files, file_known=self.file_known)

    def as_metadata(self) -> dict[str, Any]:
        return {"smart_app_control": {"program": self.program, "exit_code": self.exit_code,
                                      "blocked_files": list(self.blocked_files),
                                      "blocked_paths": list(self.blocked_paths),
                                      "evidence": list(self.evidence)}}


# ── the two things read from Windows ─────────────────────────────────────

def policy_state(winreg: Any = None) -> int | None:
    """The registry value: 0 off, 1 enforced, 2 evaluation; None when it cannot be read
    (older Windows, no access). The desktop shell's install preload skips on 0 only (desk-S4D)."""
    try:
        if winreg is None:
            import winreg as _winreg  # type: ignore[import-not-found]
            winreg = _winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, POLICY_KEY, 0, winreg.KEY_READ) as key:
            value, _type = winreg.QueryValueEx(key, POLICY_VALUE)
        return int(value)
    except Exception:  # noqa: BLE001 — "cannot tell" is an answer
        return None


def enforced(winreg: Any = None) -> bool:
    """SAC is in enforcement mode. Unreadable or absent (older Windows) = False."""
    return policy_state(winreg) == 1


def _event_xml(seconds: int, limit: int = 64, event_ids: tuple[int, ...] = BLOCK_EVENT_IDS) -> list[str]:
    """The newest CodeIntegrity block events of the last `seconds`, as XML (wevtapi)."""
    from ctypes import wintypes as W
    wevt = ctypes.WinDLL("wevtapi", use_last_error=True)
    wevt.EvtQuery.restype = W.HANDLE
    wevt.EvtQuery.argtypes = [W.HANDLE, W.LPCWSTR, W.LPCWSTR, W.DWORD]
    wevt.EvtNext.restype = W.BOOL
    wevt.EvtNext.argtypes = [W.HANDLE, W.DWORD, ctypes.POINTER(W.HANDLE), W.DWORD, W.DWORD,
                             ctypes.POINTER(W.DWORD)]
    wevt.EvtRender.restype = W.BOOL
    wevt.EvtRender.argtypes = [W.HANDLE, W.HANDLE, W.DWORD, W.DWORD, ctypes.c_void_p,
                               ctypes.POINTER(W.DWORD), ctypes.POINTER(W.DWORD)]
    wevt.EvtClose.argtypes = [W.HANDLE]
    ids = " or ".join(f"EventID={i}" for i in event_ids)
    query = f"*[System[({ids}) and TimeCreated[timediff(@SystemTime) <= {max(1, seconds) * 1000}]]]"
    EVT_QUERY_CHANNEL_PATH, EVT_QUERY_REVERSE = 0x1, 0x200
    EVT_RENDER_EVENT_XML = 1
    h = wevt.EvtQuery(None, CI_CHANNEL, query, EVT_QUERY_CHANNEL_PATH | EVT_QUERY_REVERSE)
    if not h:
        # A normal user's token cannot open this channel under medium integrity.
        raise ctypes.WinError(ctypes.get_last_error())
    out: list[str] = []
    try:
        batch = (W.HANDLE * 16)()
        while len(out) < limit:
            got = W.DWORD(0)
            if not wevt.EvtNext(h, 16, batch, 1000, 0, ctypes.byref(got)):
                break
            for i in range(got.value):
                ev = batch[i]
                try:
                    used, props = W.DWORD(0), W.DWORD(0)
                    wevt.EvtRender(None, ev, EVT_RENDER_EVENT_XML, 0, None, ctypes.byref(used),
                                   ctypes.byref(props))
                    buf = ctypes.create_unicode_buffer(used.value // 2 + 1)
                    if wevt.EvtRender(None, ev, EVT_RENDER_EVENT_XML, used, buf, ctypes.byref(used),
                                      ctypes.byref(props)):
                        out.append(buf.value)
                finally:
                    wevt.EvtClose(ev)
    finally:
        wevt.EvtClose(h)
    return out


_DATA = re.compile(r"<Data Name=['\"]([^'\"]+)['\"]>([^<]*)</Data>")


def blocked_loads(seconds: int, reader: Callable[[int], list[str]] | None = None) -> list[tuple[str, str]] | None:
    """(process, file) of the CodeIntegrity block events of the last `seconds`;
    None when the log cannot be read: the names are a courtesy, never a reason to fail."""
    try:
        xmls = (reader or _event_xml)(seconds)
    except Exception as exc:  # noqa: BLE001
        logger.info("smart app control: the CodeIntegrity log is not readable here: %r", exc)
        return None
    found: list[tuple[str, str]] = []
    for xml in xmls:
        data = dict(_DATA.findall(xml))
        f = data.get("File Name") or data.get("FileName") or ""
        p = data.get("Process Name") or data.get("ProcessName") or ""
        if f and (p, f) not in found:
            found.append((p, f))
    return found


def on_windows() -> bool:
    return platform_layer.IS_WINDOWS


# ── the verdict ──────────────────────────────────────────────────────────

def _lexical(path: str) -> str:
    """One spelling: ``/`` -> ``\\``, ``\\?\\`` and ``\\?\\UNC\\`` removed, normalised, lower case."""
    p = path.replace("/", "\\")
    if p[:8].upper() == "\\\\?\\UNC\\":
        p = "\\\\" + p[8:]
    elif p.startswith("\\\\?\\"):
        p = p[4:]
    return ntpath.normpath(p).lower()


def norm(path: str) -> str:
    """Canonical spelling of a program or record file: pure string work, no
    system call, so it is safe on the query path and under a lock, and a key never changes with
    what Windows can answer."""
    return _lexical(path)


#: {kernel device (lower case): [drive letters "c:", ...]}, built by `build_device_table` in the
#: background detection (one QueryDosDeviceW per letter A-Z). None until built.
_devices: dict[str, list[str]] | None = None


def _win_device_table() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            buf = ctypes.create_unicode_buffer(1024)
            if k32.QueryDosDeviceW(f"{letter}:", buf, 1024):
                out.setdefault(buf.value.lower(), []).append(f"{letter.lower()}:")
    except Exception:  # noqa: BLE001
        return {}
    return out


def build_device_table(reader: Callable[[], dict[str, list[str]]] | None = None) -> dict[str, list[str]]:
    """(Re)build the device table; blocking, call it from a worker thread only."""
    global _devices
    _devices = (reader or _win_device_table)()
    return _devices


def event_candidates(path: str, table: dict[str, list[str]]) -> list[str]:
    """An event's file as the DOS paths it can be reached by (one per drive letter of its volume).
    A device the table does not hold (a directory-mounted volume, a network drive) gives none: the
    event is not recognised. Known limitation. A file already in drive form is its own candidate."""
    p = _lexical(path)
    m = re.match(r"^(\\device\\[^\\]+)(.*)$", p)
    if not m:
        return [p]
    return [letter + m.group(2) for letter in table.get(m.group(1), ())]


def _related(program: str, candidate: str) -> bool:
    """The file is the program itself or sits in the program's own directory (normalised paths)."""
    return candidate == program or ntpath.dirname(candidate) == ntpath.dirname(program)


def diagnose(exit_code: int | None, log_lines: Iterable[str], *, program: str, started: float,
             is_enforced: Callable[[], bool] | None = None,
             reader: Callable[[int], list[str]] | None = None,
             sleep: Callable[[float], None] = time.sleep,
             ) -> Diagnosis | None:
    """A Diagnosis when this failure was SAC blocking `program`, else None.

    `started` is the run's wall-clock start (time.time()): only block events
    since then count. Windows only; None everywhere else.
    """
    if not on_windows() and is_enforced is None:
        return None
    if exit_code in (None, 0) or not (is_enforced or enforced)():
        return None
    code = exit_code & 0xFFFFFFFF
    evidence: list[str] = []
    if code == STATUS_INVALID_IMAGE_HASH:
        evidence.append("exit status 0xC0000428 (STATUS_INVALID_IMAGE_HASH)")
    if code == STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION:
        evidence.append("exit status 0xC0E90002 (STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION)")
    text = "\n".join(log_lines).lower()
    if any(m in text for m in _MARKERS):
        evidence.append("the tool's output reports HRESULT 0x800711C7 (blocked by an Application Control policy)")
    seconds = int(time.time() - started) + 5
    prog = norm(program)
    for attempt in range(EVENT_RETRIES + 1):
        every = blocked_loads(seconds + attempt, reader)
        # rebuilt on the spot, never the cached one: a letter may have changed volume since (this runs in
        # the diagnosing thread after a failure, not on the query path)
        table = build_device_table() if every else {}
        loads = []
        for p, f in every or ():
            hit = [c for c in event_candidates(f, table) if _related(prog, c)]
            if hit:
                # the refused file as a path the probe can open: beside the program it was reached by
                loads.append((p, program if hit[0] == prog else ntpath.join(ntpath.dirname(program), ntpath.basename(f))))
        if loads or every is None or attempt == EVENT_RETRIES:
            break
        sleep(EVENT_RETRY_SECONDS)
    logger.info("smart app control: %d block event(s) in the last %ds, %d for %s",
                len(every or ()), seconds, len(loads), program)
    if loads:
        evidence.append("CodeIntegrity block events for the program's files since the run started")
    if not evidence:
        return None
    files = tuple(dict.fromkeys(os.path.basename(f.replace("\\", "/")) for _p, f in loads))
    paths = tuple(dict.fromkeys(f for _p, f in loads)) or (program,)
    return Diagnosis(program, code, files, paths, tuple(evidence), file_known=bool(loads))


def _spawn_error_code(error: BaseException | str) -> int | None:
    """The Windows error code of a refused creation: the OSError's own, or what the launcher
    reported (Outcome.detail["error_code"], the only place the launcher path leaves it)."""
    seen = []
    if isinstance(error, BaseException):
        seen += [error, error.__cause__]
        outcome = getattr(error, "outcome", None)
        detail = getattr(outcome, "detail", None)
        if isinstance(detail, dict):
            seen.append(detail.get("error_code"))
    for item in seen:
        value = getattr(item, "winerror", None) if isinstance(item, BaseException) else item
        try:
            if value is not None and int(value) == ERROR_APPLICATION_CONTROL_BLOCKED:
                return ERROR_APPLICATION_CONTROL_BLOCKED
        except (TypeError, ValueError):
            continue
    return None


def diagnose_spawn(error: BaseException | str, *, program: str,
                   is_enforced: Callable[[], bool] | None = None) -> Diagnosis | None:
    """A Diagnosis when the process was refused at creation (e.g. at launch with
    no exit status). The error code 4551 decides, whatever the language of Windows;
    language of Windows; the policy's sentence only supplements it. The program started is the
    blocked file. Windows with SAC enforced only."""
    if not on_windows() and is_enforced is None:
        return None
    if not (is_enforced or enforced)():
        return None
    text = str(error).lower()
    if _spawn_error_code(error) is None and not any(m in text for m in _MARKERS):
        return None
    return Diagnosis(program, ERROR_APPLICATION_CONTROL_BLOCKED,
                     (os.path.basename(program.replace("\\", "/")),), (program,),
                     ("the process was refused at creation (error 4551, blocked by an Application Control policy)",))

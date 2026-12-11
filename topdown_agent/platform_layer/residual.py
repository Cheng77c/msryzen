"""Find and end what a lost backend left behind, by identity (DEC-012c §4).

An ``identity`` is the dict ``ProcessHandle.identity`` gives once a task has
started (``platform_layer.proc``). A pid alone proves nothing after a restart
(it may be reused), so everything here checks the creation time, with the same
source on both sides (psutil's ``create_time()``, one clock tick of slack), and
**never ends a process whose identity does not match**:

* Linux. A different ``boot_id`` or a different (or unknown) pid namespace
  (``pid_ns``, ``tool_pid_ns``: inode of ``/proc/<pid>/ns/pid``; a restarted
  container keeps the boot_id but renumbers every pid) means nothing is touched.
  The supervisor is ended (SIGKILL to its group) only if it is alive and its
  creation time matches. The tool group is acted on only if its leader (pid ==
  ``tool_pgid``, a zombie counts) still exists with the registered creation
  time; members must share its pgid, session (``tool_sid``) and pid namespace
  and not be older than it. A group whose leader is gone is not told from a
  stranger's and is left alone. Each member is re-checked right before its own
  SIGKILL (never ``killpg`` by number). Remaining race, accepted and documented:
  a member that leaves and a stranger that takes its pid between the check and
  the signal, within microseconds.

``terminate_residual`` returns what it did; ``is_alive`` answers on the same
rules. Both block: from the event loop call them through ``asyncio.to_thread``.
"""
from __future__ import annotations

import math
import os
import signal
import time
from typing import Any, Mapping

_TICK_FALLBACK = 100


def _tolerance() -> float:
    try:
        return 1.0 / os.sysconf("SC_CLK_TCK") + 1e-6
    except (AttributeError, ValueError, OSError):
        return 1.0 / _TICK_FALLBACK + 1e-6


def current_boot_id() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
            return fh.read().strip()
    except OSError:
        return None


def current_pid_ns() -> int | None:
    """Inode of this process's pid namespace (pids mean nothing across namespaces)."""
    return _pid_ns_of("self")


def _pid_ns_of(pid) -> int | None:
    try:
        return os.stat(f"/proc/{pid}/ns/pid").st_ino
    except OSError:
        return None


def _ctime_of(pid: int, zombie_ok: bool = False) -> float | None:
    """psutil's creation time of a live process (a zombie only with ``zombie_ok``); None otherwise."""
    import psutil
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE and not zombie_ok:
            return None
        return p.create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
        return None


def _matches(pid: int, ctime: float | None) -> bool:
    if ctime is None:
        return False
    got = _ctime_of(pid)
    return got is not None and abs(got - float(ctime)) <= _tolerance()


def _group_members(identity: Mapping[str, Any]) -> tuple[list[int], str | None]:
    """Live non-zombie processes of the tool group, or ([], why we do not act).

    Stricter than "same pgid, not older than the leader" (that matched strangers once pids
    were reused): the leader must still exist (a zombie counts, its creation time is
    readable) and must be the registered one; members must share the session (setsid made
    it the group's), the pgid and the pid namespace. A group whose leader is gone cannot be
    told from a stranger's, so it is left alone."""
    import psutil
    pgid, sid, want = identity.get("tool_pgid"), identity.get("tool_sid"), identity.get("tool_ctime")
    if not pgid or not sid or want is None:
        return [], "no_tool_identity"
    pgid, want = int(pgid), float(want)
    leader = _ctime_of(pgid, zombie_ok=True)
    if leader is None:
        return [], "leader_gone_unverifiable"
    if abs(leader - want) > _tolerance():
        return [], "pgid_reused"        # a stranger holds the leader's pid
    ns = identity.get("tool_pid_ns")
    members = []
    for p in psutil.process_iter():
        try:
            if p.status() == psutil.STATUS_ZOMBIE or os.getpgid(p.pid) != pgid or os.getsid(p.pid) != int(sid):
                continue
            if _pid_ns_of(p.pid) != ns or p.create_time() < want - _tolerance():
                continue
            members.append(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError, PermissionError):
            continue
    return members, None


def _recheck_and_kill(pid: int, identity: Mapping[str, Any]) -> bool:
    import psutil
    if _guard_member(pid):
        return False
    try:
        p = psutil.Process(pid)
        if (p.status() == psutil.STATUS_ZOMBIE or os.getpgid(pid) != int(identity["tool_pgid"])
                or os.getsid(pid) != int(identity["tool_sid"])
                or _pid_ns_of(pid) != identity.get("tool_pid_ns")
                or p.create_time() < float(identity["tool_ctime"]) - _tolerance()):
            return False
        os.kill(pid, signal.SIGKILL)
        return True
    except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError, PermissionError):
        return False


def _same_world(identity: Mapping[str, Any]) -> str | None:
    """None when boot and pid namespace are the registered ones, else why not."""
    boot = identity.get("boot_id")
    if not boot or boot != current_boot_id():
        return "boot_id_differs"
    ns = current_pid_ns()
    if identity.get("pid_ns") is None or identity.get("tool_pid_ns") is None or ns is None:
        return "pid_ns_unknown"
    if identity["pid_ns"] != ns or identity["tool_pid_ns"] != ns:
        return "pid_ns_differs"
    return None


# ── hard guards (DEC-029) ────────────────────────────────────────────────────
# The identity may come from a database row that is stale or damaged. Whatever it says, these
# are never signalled: pid/pgid <= 1 (init, supervisord), the caller's own process group or
# session, the caller itself and its ancestors. Each is a separate entry so a test can remove
# one and see its case go red. They run on the identity and again on every member right
# before its signal.


class _Caller:
    def __init__(self) -> None:
        import psutil
        self.pid = os.getpid()
        self.pgid = os.getpgrp() if hasattr(os, "getpgrp") else -1      # (none on Windows)
        self.sid = os.getsid(0) if hasattr(os, "getsid") else -1
        me = psutil.Process()
        self.family = {self.pid, *(p.pid for p in me.parents())}


def _g_pid_le_1(pids, pgids, caller) -> bool:
    return any(x is not None and int(x) <= 1 for x in (*pids, *pgids))


def _g_callers_group(pids, pgids, caller) -> bool:
    mine = (caller.pgid, caller.sid)
    return any(x is not None and int(x) in mine for x in pgids)


def _g_caller_or_ancestor(pids, pgids, caller) -> bool:
    return any(x is not None and int(x) in caller.family for x in pids)


GUARDS: dict[str, Any] = {
    "pid_le_1": _g_pid_le_1,
    "callers_group": _g_callers_group,
    "caller_or_ancestor": _g_caller_or_ancestor,
}


def _guard(pids, pgids) -> str | None:
    """The name of the first guard that refuses this target, else None."""
    caller = _Caller()
    for name, fn in GUARDS.items():
        if fn(pids, pgids, caller):
            return name
    return None


def _guard_member(pid: int) -> str | None:
    try:
        return _guard([pid], [os.getpgid(pid), os.getsid(pid)])
    except (ProcessLookupError, PermissionError):
        return "unreadable"


def _is_our_supervisor(pid: int) -> bool:
    """The command line of ``pid`` is our supervisor script (``python -I supervisor.py ...``)."""
    import psutil
    from . import proc
    try:
        cmd = psutil.Process(pid).cmdline()
        want = os.path.realpath(proc.supervisor_command()[-1])
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return False
    return len(cmd) >= 3 and cmd[1] == "-I" and os.path.realpath(cmd[2]) == want


SUPERVISOR_CHECK = {"supervisor_cmdline": _is_our_supervisor}


def _linux_terminate(identity: Mapping[str, Any], out: dict) -> None:
    why = _same_world(identity)
    if why:
        out["skipped"].append({"what": "all", "reason": why})
        return
    sup, sup_ctime = identity.get("supervisor_pid"), identity.get("supervisor_ctime")
    refused = _guard([identity.get("supervisor_pid"), identity.get("tool_pid")],
                     [identity.get("supervisor_pid"), identity.get("tool_pgid"), identity.get("tool_sid")])
    if refused:
        out["skipped"].append({"what": "all", "reason": f"guard:{refused}"})
        return
    if sup:
        if not _matches(int(sup), sup_ctime):
            out["skipped"].append({"what": "supervisor", "pid": int(sup), "reason": "gone_or_identity_mismatch"})
        elif not all(fn(int(sup)) for fn in SUPERVISOR_CHECK.values()):
            out["skipped"].append({"what": "supervisor", "pid": int(sup), "reason": "guard:supervisor_cmdline"})
        elif os.getpgid(int(sup)) != int(sup):
            out["skipped"].append({"what": "supervisor", "pid": int(sup), "reason": "not_a_group_leader"})
        else:
            try:
                os.killpg(int(sup), signal.SIGKILL)         # the supervisor's own session
                out["terminated"].append({"what": "supervisor", "pid": int(sup)})
            except (ProcessLookupError, PermissionError) as exc:
                out["skipped"].append({"what": "supervisor", "pid": int(sup), "reason": type(exc).__name__})
    pgid = identity.get("tool_pgid")
    if not pgid:
        return
    for _ in range(5):                                      # members that fork meanwhile
        members, why = _group_members(identity)
        if why:
            out["skipped"].append({"what": "tool_group", "pgid": int(pgid), "reason": why})
            return
        if not members:
            return
        for pid in members:
            if _recheck_and_kill(pid, identity):
                out["terminated"].append({"what": "tool", "pid": pid})
            else:
                out["skipped"].append({"what": "tool", "pid": pid, "reason": "changed_before_signal"})
        time.sleep(0.05)


def _linux_alive(identity: Mapping[str, Any]) -> bool:
    if _same_world(identity):
        return False
    sup = identity.get("supervisor_pid")
    if sup and _matches(int(sup), identity.get("supervisor_ctime")):
        return True
    pgid = identity.get("tool_pgid")
    if pgid:
        members, _ = _group_members(identity)
        return bool(members)
    return False


# ── the interface ────────────────────────────────────────────────────────────


def _windows_guard(pid: int) -> str | None:
    if pid <= 4:
        return "pid_le_4"
    if pid == os.getpid():
        return "self"
    import psutil

    try:
        ancestors = {p.pid for p in psutil.Process(os.getpid()).parents()}
    except (psutil.Error, OSError):
        return "ancestors_unknown"
    if pid in ancestors:
        return "ancestor"
    return None


def _valid_windows_identity(identity: Mapping[str, Any]) -> tuple[int, float] | None:
    pid = identity.get("tool_pid")
    ctime = identity.get("tool_ctime")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if isinstance(ctime, bool) or not isinstance(ctime, (int, float)) or not math.isfinite(ctime):
        return None
    return pid, float(ctime)


def _windows_terminate(identity: Mapping[str, Any], out: dict) -> None:
    from . import process_ops

    parsed = _valid_windows_identity(identity)
    if parsed is None:
        out["skipped"].append({"what": "tool", "pid": identity.get("tool_pid"), "reason": "missing_identity"})
        return
    pid, ctime = parsed
    if (reason := _windows_guard(pid)) is not None:
        out["skipped"].append({"what": "tool", "pid": pid, "reason": f"guard:{reason}"})
        return
    if not _matches(pid, ctime):
        out["skipped"].append({"what": "tool", "pid": pid, "reason": "gone_or_reused"})
        return
    process_ops.kill_process_tree_windows(pid, force=False)
    for _ in range(10):
        if not _matches(pid, ctime):
            break
        time.sleep(0.05)
    if _matches(pid, ctime):
        process_ops.kill_process_tree_windows(pid, force=True)
    if _matches(pid, ctime):
        out["skipped"].append({"what": "tool", "pid": pid, "reason": "still_alive"})
    else:
        out["terminated"].append({"what": "tool", "pid": pid})


def _windows_alive(identity: Mapping[str, Any]) -> bool:
    parsed = _valid_windows_identity(identity)
    if parsed is None:
        return False
    pid, ctime = parsed
    if _windows_guard(pid) is not None:
        return False
    return _matches(pid, ctime)


def terminate_residual(identity: Mapping[str, Any] | None) -> dict:
    """BLOCKING (scans the process table, sleeps between rounds): call it with
    ``asyncio.to_thread`` from the event loop. End what ``identity`` names, if and only if it still is that. Returns
    ``{"platform", "terminated": [{what, pid}], "skipped": [{what, reason, ...}]}``."""
    out: dict = {"platform": (identity or {}).get("platform"), "terminated": [], "skipped": []}
    if not identity:
        out["skipped"].append({"what": "all", "reason": "no_identity"})
        return out
    plat = identity.get("platform")
    if plat == "linux":
        _linux_terminate(identity, out)
    elif plat == "windows":
        _windows_terminate(identity, out)
    else:
        out["skipped"].append({"what": "all", "reason": f"unknown_platform:{plat}"})
    return out


def is_alive(identity: Mapping[str, Any] | None) -> bool:
    """BLOCKING (scans the process table): call it with ``asyncio.to_thread`` from the event
    loop. Whether what ``identity`` names is still running (same identity rules)."""
    if not identity:
        return False
    plat = identity.get("platform")
    if plat == "linux":
        return _linux_alive(identity)
    if plat == "windows":
        return _windows_alive(identity)
    return False

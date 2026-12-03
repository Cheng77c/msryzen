"""Per-tool resource quotas for tool subprocesses (L3 sandbox — resource limits).

All functions here are stateless. Memory is enforced by the runner's RSS
watchdog (see tree_rss_bytes), NOT by an rlimit: RLIMIT_AS counts virtual
address space and would spuriously kill wine/mono/.NET tools that reserve
huge VSZ, and RLIMIT_RSS is a no-op on modern Linux. CPU time, single-file
size and core dumps are safe to cap via rlimit for every tool.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import math
import os
import pathlib
import re
import shutil
import threading
import tomllib
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import psutil

from .models import ParamError
from . import bounded_walk
from topdown_agent.workspace import layout

log = logging.getLogger(__name__)

# SIGXCPU fires at the soft CPU limit (its default action terminates the
# process); the hard limit's SIGKILL is a backstop a grace period later, so a
# tool that doesn't die instantly on SIGXCPU is still reaped as -SIGXCPU (and
# classified RESOURCE_LIMIT_EXCEEDED) rather than -SIGKILL.
CPU_HARD_GRACE_SECONDS = 60


# Fraction of physical memory a JVM tool's heap may claim. The rest covers the
# JVM's own off-heap (metaspace, thread stacks, direct buffers, GC structures)
# and the OS. 70% is the usual safe split for these long-running batch tools.
JVM_HEAP_FRACTION = 0.70

# How many JVM tools may be in flight at once, and the ceiling one heap may
# reach however big the machine is. The fraction alone is a *per-process* budget
# that silently assumes a single tool: on a 252 GB machine it hands every
# MSFragger `-Xmx176G`, so two concurrent searches promise 352 GB and the cgroup
# kills them. Dividing by the concurrency makes the budget machine-wide; the cap
# keeps a single heap off absurd values (and past ~32 GB the JVM loses
# compressed oops, so the extra tens of GB buy little).
JVM_DEFAULT_MAX_CONCURRENCY = 1
JVM_DEFAULT_HEAP_CAP_GB = 64

# A heap is also bounded by what is free when the tool starts, not only by what
# the machine has: on a 63.6 GB Windows box with 38.8 GB of commit left, a 45 GB
# MSFragger heap died at startup ("paging file is too small"). The same room the
# msfragger plan keeps for the JVM's off-heap (msfragger_memory.OVERHEAD_*) is
# kept back from the free figure. Below half of the tool's declared floor there
# is no point starting: the tool is refused with a written message instead.
JVM_AVAIL_MARGIN_MIN_GIB = 3.0
JVM_AVAIL_MARGIN_FRACTION = 0.10
JVM_MIN_NEED_FRACTION = 0.5
# Used for the free figure when the machine cannot be read (a psutil error): a
# bad reading must not fail the submission, and must not be an optimistic guess.
JVM_UNREADABLE_AVAILABLE_FRACTION = 0.5

# Entry points for both, highest precedence first: the environment (what a batch
# script or a container spec can reach), then `[tools.<name>.jvm]` in
# tool_service.toml, then its global `[jvm]` section, then the defaults above.
JVM_MAX_CONCURRENCY_ENV = "TD_JVM_MAX_CONCURRENCY"
JVM_HEAP_CAP_GB_ENV = "TD_JVM_HEAP_CAP_GB"


_LINE_AT_END = re.compile(r"\(at line (\d+), column \d+\)\s*$")
_TOOL_TABLE = re.compile(
    r"""^\s*\[\s*tools\s*\.\s*(?:"([^"\n]+)"|'([^'\n]+)'|([A-Za-z0-9_-]+))""", re.MULTILINE)
KIND_DUPLICATE = "重复声明的表"
KIND_SYNTAX = "语法错误"
KIND_ENCODING = "编码不是 UTF-8"
KIND_VALUE = "取值类型不对或工具未注册"
_SEMANTIC_REJECTED: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


def _stat_key(p: pathlib.Path) -> tuple[int, int]:
    st = p.stat()
    return (st.st_mtime_ns, st.st_size)


def _scan_text(raw: bytes) -> str:
    """Best-effort text of a file that may not be UTF-8 (UTF-16 from Windows editors)."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    head = raw[:200]
    if b"\x00" in head:
        even = head[0::2].count(0) > head[1::2].count(0)
        return raw.decode("utf-16-be" if even else "utf-16-le", "replace")
    return raw.decode("utf-8", "replace")


def _problem(p: pathlib.Path, kind: str, line: int | None, raw: bytes) -> dict[str, Any]:
    """A user-facing record. Only the path, line and a fixed category: the raw
    parser message quotes table names and values from the file, and a config
    file can hold credentials (proxy URLs, tokens)."""
    from .specs import TOOL_SPECS
    where = f"第 {line} 行" if line else ("文件末尾" if kind in (KIND_SYNTAX, KIND_DUPLICATE) else "")
    names = {a or b or c for a, b, c in _TOOL_TABLE.findall(_scan_text(raw))}
    named = sorted(n for n in names if n in TOOL_SPECS)
    return {"file": str(p), "line": line, "kind": kind, "tools": named,
            "message": f"工具配置文件 {p} 无效（{where + '：' if where else ''}{kind}）"}


def syntax_problem(p: pathlib.Path) -> dict[str, Any] | None:
    """None when `p` is readable UTF-8 TOML; else the record for why not."""
    raw = p.read_bytes()
    try:
        tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        return _problem(p, KIND_ENCODING, raw[:exc.start].count(b"\n") + 1, raw)
    except tomllib.TOMLDecodeError as exc:
        msg = str(exc)
        m = _LINE_AT_END.search(msg)
        kind = KIND_DUPLICATE if msg.startswith("Cannot declare") else KIND_SYNTAX
        return _problem(p, kind, int(m.group(1)) if m else None, raw)
    return None


def reject_config(p: pathlib.Path, exc: BaseException) -> None:
    """Remember that `p` parses but its contents are unusable (a value of the wrong type)."""
    _SEMANTIC_REJECTED[str(p)] = (_stat_key(p), _problem(p, KIND_VALUE, None, p.read_bytes()))
    _forget_choice()


def _problem_for(p: pathlib.Path) -> dict[str, Any] | None:
    try:
        key = _stat_key(p)
    except OSError:
        return {"file": str(p), "line": None, "kind": KIND_SYNTAX, "tools": [],
                "message": f"工具配置文件 {p} 无效（无法读取）"}
    try:
        verdict = syntax_problem(p)
    except OSError:
        verdict = _problem(p, KIND_SYNTAX, None, b"")
    if verdict is not None:
        return verdict
    sem = _SEMANTIC_REJECTED.get(str(p))
    return sem[1] if sem and sem[0] == key else None


def discover_config_paths() -> list[pathlib.Path]:
    """Every existing tool_service.toml, in priority order: $TOOL_SERVICE_CONFIG, cwd, then ~/.config."""
    from topdown_agent.config import settings
    return settings.tool_service_config_paths()


_RESOLVED: tuple[pathlib.Path | None, list[dict[str, Any]]] | None = None
_RESOLVED_FOR: str | None = None   # $TOOL_SERVICE_CONFIG the choice was made under


def _compute_resolution() -> tuple[pathlib.Path | None, list[dict[str, Any]]]:
    skipped: list[dict[str, Any]] = []
    for p in discover_config_paths():
        bad = _problem_for(p)
        if bad is None:
            return p, skipped
        skipped.append(bad)
    return None, skipped


def _forget_choice() -> None:
    global _RESOLVED
    _RESOLVED = None
    _jvm_sections.cache_clear()


def reset_resolution() -> None:
    """Forget the chosen file and every verdict. Only process start (`ToolService.auto`) and tests call this."""
    _SEMANTIC_REJECTED.clear()
    _forget_choice()


def resolve_config() -> tuple[pathlib.Path | None, list[dict[str, Any]]]:
    """The first *usable* config file, and a record for each earlier one that was not.

    Decided once per process and then fixed: ToolService keeps the config it
    started with, so every other reader (jvm sizing, web_fetch, the network
    policy) must read that same file even if it is edited later. The first call
    touches the disk (cwd, stat, read) — never make it from the event loop;
    `ToolService.auto()` makes it at startup.
    """
    global _RESOLVED, _RESOLVED_FOR
    from topdown_agent.config import settings
    env = settings.tool_service_config_env()
    # A different $TOOL_SERVICE_CONFIG is a different process setup (tests, a
    # launcher re-pointing it); the file's *contents* changing is not.
    if _RESOLVED is None or env != _RESOLVED_FOR:
        _RESOLVED, _RESOLVED_FOR = _compute_resolution(), env
    return _RESOLVED


def discover_config_path() -> pathlib.Path | None:
    """Where the effective tool_service.toml lives (see `resolve_config`)."""
    return resolve_config()[0]


def config_warnings(*, cached_only: bool = False) -> list[dict[str, Any]]:
    """Unusable config files, each with what was used instead.

    `cached_only` never touches the disk (empty before the first resolution):
    for the per-turn prompt, which is built on the event loop.
    """
    if cached_only and _RESOLVED is None:
        return []
    path, skipped = resolve_config()
    instead = f"已改用 {path}" if path else "已改用内置默认配置"
    return [{**w, "fallback": instead,
             "text": f"{w['message']}，已忽略该文件，{instead}。修改配置文件后需重启后端才生效。"}
            for w in skipped]


@lru_cache(maxsize=1)
def _jvm_sections() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(global [jvm], {tool: [tools.<tool>.jvm]}) from tool_service.toml.

    Cached: `default_ram_gb` runs inside `build_command`, which is called on the
    event loop, and a per-call read would be one more blocking syscall there.
    A malformed or missing file simply means "no overrides" — heap sizing must
    not be what makes a tool refuse to start. Call `_jvm_sections.cache_clear()`
    after changing the file (tests do).
    """
    path = discover_config_path()
    if path is None:
        return {}, {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}
    glob = data.get("jvm") if isinstance(data.get("jvm"), dict) else {}
    per_tool = {
        str(name): dict(section["jvm"])
        for name, section in (data.get("tools") or {}).items()
        if isinstance(section, dict) and isinstance(section.get("jvm"), dict)
    }
    return dict(glob), per_tool


def _positive_int(value: Any, fallback: int) -> int:
    with suppress(TypeError, ValueError):
        parsed = int(value)
        if parsed > 0:
            return parsed
    return fallback


def jvm_limits(tool: str | None = None) -> tuple[int, int]:
    """(max concurrent JVM tools, heap cap in GB) in force for `tool`."""
    glob, per_tool = _jvm_sections()
    section = {**glob, **(per_tool.get(tool or "") or {})}
    concurrency = _positive_int(
        os.environ.get(JVM_MAX_CONCURRENCY_ENV),
        _positive_int(section.get("max_concurrency"), JVM_DEFAULT_MAX_CONCURRENCY),
    )
    cap = _positive_int(
        os.environ.get(JVM_HEAP_CAP_GB_ENV),
        _positive_int(section.get("heap_cap_gb"), JVM_DEFAULT_HEAP_CAP_GB),
    )
    return concurrency, cap


def _windows_commit_available_bytes() -> int | None:
    """Commit charge still available (GlobalMemoryStatusEx.ullAvailPageFile).

    This, not free physical memory, is what a JVM's heap commit fails against
    (pagefile exhaustion: free physical memory can exceed free commit). None off Windows."""
    if os.name != "nt":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPageFile)


def safe_usable_mem_bytes() -> int:
    """`_usable_mem_bytes()`, but a failing read gives 16 GiB (logged) rather than an exception:
    sizing a heap must not be what makes a submission fail."""
    try:
        return int(_usable_mem_bytes())
    except Exception:                                    # noqa: BLE001 - see docstring
        log.warning("usable memory could not be read; assuming 16 GiB", exc_info=True)
        return 16 * 1024**3


def available_mem_bytes() -> int:
    """Memory free right now: physical available (and, in a capped container, the
    cap minus its usage), and on Windows also the free commit charge, whichever
    is smallest. Read when a tool is about to start, never cached.

    Each source is read on its own: one that fails is skipped and the smallest of
    the others stands (a failed commit read must not throw away a physical reading
    of 1 GiB). With none readable the answer is half of the usable memory (logged)."""
    known: list[int] = []
    try:
        known.append(int(psutil.virtual_memory().available))
    except Exception:                                    # noqa: BLE001
        log.warning("physical free memory could not be read", exc_info=True)
    try:
        total = int(psutil.virtual_memory().total)
        for limit_file, usage_file in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
             "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ):
            with suppress(OSError, ValueError):
                raw = pathlib.Path(limit_file).read_text(encoding="utf-8").strip()
                if raw != "max":
                    limit = int(raw)
                    if 0 < limit < total:
                        used = int(pathlib.Path(usage_file).read_text(encoding="utf-8").strip())
                        known.append(max(0, limit - used))
    except Exception:                                    # noqa: BLE001
        log.warning("container free memory could not be read", exc_info=True)
    try:
        commit = _windows_commit_available_bytes()
        if commit is not None:
            known.append(int(commit))
    except Exception:                                    # noqa: BLE001
        log.warning("Windows free commit could not be read", exc_info=True)
    if known:
        return min(known)
    log.warning("free memory could not be read; assuming %d%% of usable memory",
                int(JVM_UNREADABLE_AVAILABLE_FRACTION * 100))
    return int(safe_usable_mem_bytes() * JVM_UNREADABLE_AVAILABLE_FRACTION)


def heap_cap_from_available_gb(available_bytes: int) -> int:
    """Largest -Xmx (GB) that fits in `available_bytes` once the off-heap margin is kept back."""
    gib = available_bytes / 1024**3
    return max(0, int(gib - max(JVM_AVAIL_MARGIN_MIN_GIB, JVM_AVAIL_MARGIN_FRACTION * gib)))


def available_gib_for_heap(heap_gb: int) -> int:
    """The least free memory (GiB, rounded up) a heap of `heap_gb` fits in: the inverse of
    `heap_cap_from_available_gb`, for the words of a refusal."""
    need = heap_gb + JVM_AVAIL_MARGIN_MIN_GIB
    if heap_gb > 0 and heap_gb / (1 - JVM_AVAIL_MARGIN_FRACTION) > need:
        need = heap_gb / (1 - JVM_AVAIL_MARGIN_FRACTION)
    return math.ceil(need)


class InsufficientMemoryError(ParamError):
    """Not enough free memory to start a JVM tool; the message says what to do."""


class HeapsHeld(InsufficientMemoryError):
    """Refused only because running JVM jobs hold their heaps: with those given back
    it would fit, so the start waits for one of them to end (`wait_for_heap_release`) instead of
    failing. ``releases`` is `lease_releases()` as read before the held heaps were counted."""

    def __init__(self, message: str, releases: int) -> None:
        super().__init__(message)
        self.releases = releases


@dataclass(frozen=True, slots=True)
class HeapDecision:
    """What a JVM tool's heap was sized to. ``requested_gb`` is an explicit ``ram_gb`` (None when
    the default sizing chose); ``min_gb`` the least heap this launch can run with; ``wanted_gb``
    what the sizing asked for before free memory cut it (None: not cut)."""
    tool: str
    heap_gb: int
    min_gb: int
    requested_gb: int | None = None
    wanted_gb: int | None = None

    @property
    def wanted(self) -> int:
        return self.heap_gb if self.wanted_gb is None else self.wanted_gb

    @property
    def lowered(self) -> bool:
        return self.requested_gb is not None and self.heap_gb != self.requested_gb


# Heaps promised to JVM runs, each held whole until its process has exited. Free memory
# read for a later start already shows what the JVMs have touched, and the whole heap is taken
# off as well: that counts the resident part twice, which errs on the side of refusing. RSS is
# not used to offset it: it also holds non-heap memory and child processes.
_LEASES: dict[int, "HeapLease"] = {}
_LEASE_LOCK = threading.Lock()
_LEASE_IDS = itertools.count(1)
_LEASE_RELEASES = 0     # how many leases have been given back so far (waiters compare it)


class HeapLease:
    def __init__(self, heap_gb: int) -> None:
        self.id = next(_LEASE_IDS)
        self.heap_bytes = heap_gb * 1024**3

    def release(self) -> None:
        global _LEASE_RELEASES
        with _LEASE_LOCK:
            if _LEASES.pop(self.id, None) is not None:
                _LEASE_RELEASES += 1


def _leased_bytes() -> int:
    return sum(lease.heap_bytes for lease in list(_LEASES.values()))


def _refusal(tool: str, min_gb: int, available_bytes: int, held_bytes: int) -> InsufficientMemoryError:
    held = f"，其中约 {held_bytes / 1024**3:.1f} GB 已预留给正在运行的其他 JVM 作业" if held_bytes else ""
    return InsufficientMemoryError(
        f"可用内存不足，无法启动 {tool}：它至少需要 {min_gb} GB 的 Java 堆，加上系统余量，"
        f"可用内存要在约 {available_gib_for_heap(min_gb)} GB 以上；当前可用约 "
        f"{available_bytes / 1024**3:.1f} GB{held}。"
        "请关闭其他占用内存的程序或分析任务后重试；Windows 上也可增大虚拟内存（页面文件），"
        "或换用内存更大的机器。")


def lease_releases() -> int:
    return _LEASE_RELEASES


def leased_bytes() -> int:
    return _leased_bytes()


def _fit(tool: str, min_gb: int, available_bytes: int, held_bytes: int = 0,
         releases: int | None = None) -> int:
    fit = heap_cap_from_available_gb(max(0, available_bytes - held_bytes))
    if fit < min_gb:
        refusal = _refusal(tool, min_gb, max(0, available_bytes - held_bytes), held_bytes)
        # The free reading already lacks what the holders have touched: it plus what they hold is
        # the most there can be once they end. Below even that, waiting cannot help.
        if (releases is not None and held_bytes
                and heap_cap_from_available_gb(available_bytes + held_bytes) >= min_gb):
            raise HeapsHeld(str(refusal), releases)
        raise refusal
    return fit


async def wait_for_heap_release(releases: int, cancel_requested: asyncio.Event | None,
                                poll_seconds: float = 1.0) -> bool:
    """Wait until a lease has been given back since ``releases`` was read: True; False when the run
    is cancelled first. The holders are running processes, each under its own run limits."""
    while _LEASE_RELEASES == releases:
        if cancel_requested is not None and cancel_requested.is_set():
            return False
        if cancel_requested is None:
            await asyncio.sleep(poll_seconds)
        else:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(cancel_requested.wait(), poll_seconds)
    return not (cancel_requested is not None and cancel_requested.is_set())


_BUILT = threading.local()


def note_decision(decision: HeapDecision | None) -> None:
    """A command builder tells the runner, through this thread, which heap it chose; the builder
    itself changes nothing it was given (a reused params dict must not keep a heap)."""
    _BUILT.decision = decision


def take_decision() -> HeapDecision | None:
    """What `note_decision` was last given on this thread, once."""
    decision = getattr(_BUILT, "decision", None)
    _BUILT.decision = None
    return decision


def free_for_new_jvm() -> int:
    """Free memory a JVM about to be built may count on: what is free now, less what running JVM
    jobs hold but have not yet used."""
    return max(0, available_mem_bytes() - _leased_bytes())


def require_fit(tool: str, min_gb: int, free_bytes: int) -> int:
    """The largest heap `free_bytes` allows; `InsufficientMemoryError` when that is below ``min_gb``."""
    return _fit(tool, min_gb, free_bytes)


def lease_heap(decision: HeapDecision) -> tuple[int, HeapLease]:
    """The heap a JVM may start with now, and the lease that holds it. Read, decide and
    register under one lock, so two starts at once cannot both take the same free memory.
    Raises `InsufficientMemoryError` when less than ``decision.min_gb`` fits."""
    with _LEASE_LOCK:
        avail = available_mem_bytes()
        held = _leased_bytes()
        fit = _fit(decision.tool, decision.min_gb, avail, held, _LEASE_RELEASES)
        heap = min(decision.heap_gb, fit)
        lease = HeapLease(heap)
        _LEASES[lease.id] = lease
    return heap, lease


async def lease_heap_async(decision: HeapDecision) -> tuple[int, HeapLease]:
    """`lease_heap` off the event loop. A cancelled caller does not stop the worker thread, which
    still registers its lease afterwards: that lease is given back here, the caller never gets it."""
    task = asyncio.ensure_future(asyncio.to_thread(lease_heap, decision))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        def give_back(done: "asyncio.Future[tuple[int, HeapLease]]") -> None:
            if not done.cancelled() and done.exception() is None:
                done.result()[1].release()
        task.add_done_callback(give_back)
        raise


def size_heap(declared: int, *, tool: str | None = None, requested: Any = None,
              min_gb: int | None = None, total_mem_bytes: int | None = None,
              available_bytes: int | None = None) -> HeapDecision:
    """JVM heap (-Xmx, in GB), sized from the machine it runs on and the memory free now.

    A fixed fallback wastes whatever the job was given: e.g. a search moved to
    a 128 GB machine to avoid OOM still fails with ``OutOfMemoryError: Java
    heap space`` if the heap stays at a hardcoded 8 GB while ~90 GiB sits idle.

    The budget is machine-wide, not per-process: the memory fraction is divided
    by how many JVM tools may run at once and clamped to a ceiling, both of them
    configurable (see `jvm_limits`). ``declared`` is the tool's own default and
    acts as a floor for that sizing. An explicit ``requested`` (``ram_gb``) replaces the
    sizing, but not the limit below.

    Free memory bounds every heap, explicit or not: it is lowered to what fits (free memory
    less the off-heap margin, less what running JVM jobs hold but have not yet used), even
    under ``declared``; and when less than ``min_gb`` fits the tool is refused with
    `InsufficientMemoryError`. ``min_gb`` defaults to half of ``declared``. Free memory is
    read live when the machine itself is being sized (``total_mem_bytes`` not given) and
    this is not a validation preview, which starts nothing.
    """
    from .hookkit import previewing
    live = available_bytes is None and total_mem_bytes is None and not previewing()
    if live:
        available_bytes = available_mem_bytes()
    if total_mem_bytes is None:
        total_mem_bytes = safe_usable_mem_bytes()
    concurrency, cap_gb = jvm_limits(tool)
    sized = min(int(total_mem_bytes / 1024**3 * JVM_HEAP_FRACTION / concurrency), cap_gb)
    ask = None
    with suppress(TypeError, ValueError):
        ask = int(requested) if requested else None
    heap = ask if ask else max(declared, sized)
    least = min_gb if min_gb is not None else max(1, math.ceil(declared * JVM_MIN_NEED_FRACTION))
    wanted = heap
    if available_bytes is not None:
        releases = _LEASE_RELEASES
        held = _leased_bytes() if live else 0
        heap = min(heap, _fit(tool or "该工具", least, available_bytes, held,
                              releases if live else None))
    # MSFragger echoes its own `JVM started with N GB memory`, but the other
    # seven JVM tools print nothing — this line is the only record of how the
    # number was reached when a run dies of OOM.
    log.info(
        "JVM heap for %s: -Xmx%dG (usable %.0f GiB x %.2f / %d concurrent, "
        "cap %d GiB, tool floor %d GiB, requested %s, minimum %d GiB, free %s)",
        tool or "jvm tool", heap, total_mem_bytes / 1024**3, JVM_HEAP_FRACTION,
        concurrency, cap_gb, declared, ask, least,
        "n/a" if available_bytes is None else f"{available_bytes / 1024**3:.1f} GiB",
    )
    return HeapDecision(tool or "jvm tool", heap, least, ask, wanted if wanted != heap else None)


def default_ram_gb(declared: int, *, total_mem_bytes: int | None = None,
                   tool: str | None = None, available_bytes: int | None = None) -> int:
    """`size_heap(...).heap_gb` for the callers that only want the number."""
    return size_heap(declared, tool=tool, total_mem_bytes=total_mem_bytes,
                     available_bytes=available_bytes).heap_gb


def _usable_mem_bytes() -> int:
    """Memory this process may actually use: the smaller of /proc/meminfo and
    the cgroup cap.

    With lxcfs the two agree (the container sees its own quota). Without it,
    /proc/meminfo leaks the *host's* memory while the cgroup still caps the
    container — sizing a heap off the host figure there would get the JVM
    OOM-killed by the cgroup, i.e. the very failure this sizing exists to
    prevent. Taking the min is correct under both setups.
    """
    total = psutil.virtual_memory().total
    for cgroup_file in (
        "/sys/fs/cgroup/memory.max",                    # cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # cgroup v1
    ):
        with suppress(OSError, ValueError):
            raw = pathlib.Path(cgroup_file).read_text(encoding="utf-8").strip()
            if raw != "max":                # v2 writes "max" when uncapped
                limit = int(raw)
                # v1 spells "uncapped" as a huge sentinel, not a real limit.
                if 0 < limit < total:
                    total = limit
    return total


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    cpu_seconds: int | None = None
    rss_bytes: int | None = None
    fsize_bytes: int | None = None
    nproc: int | None = None   # default off — see spec §3.4 (uid-global semantics)
    core: int = 0
    # Enforced by the runner's wait loop, not by an rlimit — there is no rlimit
    # for "stop being slow". They cover the dimension the other three miss: a
    # tool blocked on IO or spinning in a wait burns no CPU, allocates nothing
    # and writes nothing, so cpu_seconds/rss/fsize all let it run forever.
    #   wall_seconds  — total time since spawn.
    #   stall_seconds — time with no stdout AND no mtime change under the
    #                   output directory. Catches the same hang in minutes
    #                   instead of hours.
    # None or 0 means unlimited, matching fsize_gb's existing convention.
    wall_seconds: float | None = None
    stall_seconds: int | None = None


def files_cut_at_size_limit(
    root: str | os.PathLike[str], limit_bytes: int, since: float, *,
    max_entries: int = 200_000,
) -> list[str]:
    """Files under ``root`` written since ``since`` whose size is exactly the
    per-file limit: the write was cut off there.

    A process that exceeds RLIMIT_FSIZE is killed by SIGXFSZ and says so — but
    Python ignores that signal, so a script (and any library it calls, OpenMS
    included) just gets a failed write it may never check, and the file ends at
    the limit with no error anywhere (leaving later XML/text parsers to fail
    with "premature end of data")."""
    return bounded_walk.file_inventory(root, since, size=limit_bytes, max_entries=max_entries)


#: Written by the product itself while a command runs — workflow runs under
#: ``PRODUCT_RUNS_DIR``, memory, spilled tool output, run records — not by the command.
_NOT_THE_COMMANDS = frozenset({layout.PRODUCT_RUNS_DIR})


def files_written_since(root: str | os.PathLike[str], since: float, *,
                        max_entries: int = 200_000) -> list[str]:
    """Regular files under ``root`` last written at or after ``since``, leaving
    out what the product writes on its own meanwhile (``PRODUCT_RUNS_DIR``, dot
    directories): a timed-out command was said to have been "writing" the
    agent's memory notes and a background workflow's outputs."""
    return bounded_walk.file_inventory(root, since, prune_dot=True, max_entries=max_entries)


def inventory_note(paths) -> str:
    report = getattr(paths, "report", {})
    return (f"[File inventory is partial: {report}]" if report.get("stop_reason", "complete") != "complete" else "")


def stopped_writing_note(paths: list[str], root: str) -> str:
    """What the agent reads about files that appeared in the directory while a
    command ran until it was stopped. Other jobs may write there at the same time,
    so these are not claimed to be this command's: a repair script killed at its
    timeout can leave a half-written mzML behind."""
    names = ", ".join(os.path.relpath(p, root) for p in paths[:5])
    more = f" and {len(paths) - 5} more" if len(paths) > 5 else ""
    return (f"[Written in the directory while this command ran: {names}{more}. Parallel "
            "jobs write there too, so these are not necessarily from this command; any that "
            "is this command's output may be incomplete. Check each before using it.]")


def size_limit_note(paths: list[str], limit_bytes: int, root: str) -> str:
    """What the agent reads about files cut off at the per-file limit."""
    names = ", ".join(os.path.relpath(p, root) for p in paths[:5])
    more = f" and {len(paths) - 5} more" if len(paths) > 5 else ""
    gib = limit_bytes / 1024**3
    return (f"[File size limit: {names}{more} stopped at exactly {gib:g} GiB, the "
            "per-file write limit here, so it is incomplete even if nothing reported "
            "an error. Write it smaller: compressed, or split into parts.]")


def resolve_limits(
    tool_name: str,
    limits_default: dict[str, Any],
    tool_limits: dict[str, dict[str, Any]] | None = None,
    *,
    total_mem_bytes: int | None = None,
    cores: int | None = None,
) -> ResourceLimits:
    """Merge global defaults with per-tool overrides and convert to concrete bytes.

    ``cores``: RLIMIT_CPU counts CPU time summed over every thread, so a
    32-thread TopPIC burned an "8 h" cpu_seconds budget in 15 min of wall time.
    Given the cores a tool may use, cpu_seconds is read as per-core seconds.
    """
    merged: dict[str, Any] = dict(limits_default)
    if tool_limits and tool_name in tool_limits:
        merged.update(tool_limits[tool_name])

    if total_mem_bytes is None:
        total_mem_bytes = psutil.virtual_memory().total

    rss_bytes: int | None = None
    if merged.get("rss_percent") is not None:
        rss_bytes = int(total_mem_bytes * float(merged["rss_percent"]) / 100.0)
    if merged.get("rss_bytes_abs") is not None:   # absolute override (tests / advanced)
        rss_bytes = int(merged["rss_bytes_abs"])

    fsize_bytes: int | None = None
    # fsize_gb <= 0 means "no RLIMIT_FSIZE" (unlimited). Needed for .NET tools
    # like MaxQuant: the CoreCLR runtime ftruncates large memory-mapped files,
    # which RLIMIT_FSIZE counts by target size and kills with SIGXFSZ before any
    # real output is written — even though actual disk usage stays tiny.
    if merged.get("fsize_gb") is not None and float(merged["fsize_gb"]) > 0:
        fsize_bytes = int(float(merged["fsize_gb"]) * 1024**3)

    cpu_seconds = int(merged["cpu_seconds"]) if merged.get("cpu_seconds") is not None else None
    if cpu_seconds is not None and cores:
        cpu_seconds *= cores
    nproc = int(merged["nproc"]) if merged.get("nproc") is not None else None

    def _seconds(key: str) -> int | None:
        raw = merged.get(key)
        if raw is None:
            return None
        value = int(raw)
        return value if value > 0 else None   # 0 spells "unlimited", as fsize_gb does

    # core is intentionally fixed at 0 (disable core dumps) — no config path.
    return ResourceLimits(
        cpu_seconds=cpu_seconds,
        rss_bytes=rss_bytes,
        fsize_bytes=fsize_bytes,
        nproc=nproc,
        wall_seconds=_seconds("wall_seconds"),
        stall_seconds=_seconds("stall_seconds"),
    )


def prlimit_available() -> bool:
    return shutil.which("prlimit") is not None


def build_prlimit_prefix(limits: ResourceLimits) -> list[str]:
    """Build a ['prlimit', '--cpu=..', ..., '--'] command prefix.

    Memory (rss_bytes) is deliberately NOT emitted — it is the watchdog's job.
    --core=0 is always set (disable core dumps).
    """
    flags = [f"--core={limits.core}"]
    if limits.cpu_seconds is not None:
        flags.append(f"--cpu={limits.cpu_seconds}:{limits.cpu_seconds + CPU_HARD_GRACE_SECONDS}")
    if limits.fsize_bytes is not None:
        flags.append(f"--fsize={limits.fsize_bytes}")
    if limits.nproc is not None:
        flags.append(f"--nproc={limits.nproc}")
    return ["prlimit", *flags, "--"]


def build_setrlimit_preexec(limits: ResourceLimits) -> Callable[[], None]:
    """Fallback when prlimit(1) is absent: setrlimit in the forked child.

    Same dimensions as build_prlimit_prefix (no memory rlimit).
    """
    import resource

    def _apply() -> None:
        # soft == hard: the child cannot raise its own limit back up.
        resource.setrlimit(resource.RLIMIT_CORE, (limits.core, limits.core))
        if limits.cpu_seconds is not None:
            resource.setrlimit(
                resource.RLIMIT_CPU,
                (limits.cpu_seconds, limits.cpu_seconds + CPU_HARD_GRACE_SECONDS),
            )
        if limits.fsize_bytes is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (limits.fsize_bytes, limits.fsize_bytes))
        if limits.nproc is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (limits.nproc, limits.nproc))

    return _apply


_TORN_PROC_READ = (psutil.Error, OSError, IndexError, ValueError)


def tree_cpu_seconds(root_pid: int) -> float:
    """CPU seconds (user + system) used so far by root_pid and its descendants,
    read the way tree_rss_bytes reads memory: a process that vanishes or a torn
    /proc read is skipped, never raised."""
    try:
        root = psutil.Process(root_pid)
    except _TORN_PROC_READ:
        return 0.0
    procs = [root]
    with suppress(*_TORN_PROC_READ):
        procs.extend(root.children(recursive=True))
    total = 0.0
    for p in procs:
        with suppress(*_TORN_PROC_READ):
            t = p.cpu_times()
            total += t.user + t.system
    return total


def tree_rss_bytes(root_pid: int) -> int:
    """Sum RSS of root_pid and all descendants.

    wine/mono/.NET tools fork helper processes; a single-pid read would
    undercount, so we walk the whole tree. Missing/denied processes are
    skipped (the tree changes under us mid-walk). A poll that cannot be taken
    is skipped too: psutil's children() reads /proc/<pid>/stat of every process
    on the host and lets a torn read through raw (IndexError on an empty stat,
    ValueError on a cut one, OSError such as EBADF), and this runs in the
    run's watchdog, whose exception would fail a healthy run.
    """
    try:
        root = psutil.Process(root_pid)
    except _TORN_PROC_READ:
        return 0
    procs = [root]
    with suppress(*_TORN_PROC_READ):
        procs.extend(root.children(recursive=True))
    total = 0
    for p in procs:
        with suppress(*_TORN_PROC_READ):
            total += p.memory_info().rss
    return total

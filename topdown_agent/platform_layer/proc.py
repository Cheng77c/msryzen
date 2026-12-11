"""Start a child process and own its whole tree.

Callers say *what kind* of process they start; this module decides how it is
contained, limited and ended:

==========  ===========================  ====================================
kind        example                      ``stop()`` means
==========  ===========================  ====================================
TASK        tool run, bash, hook, doctor  end this call's whole tree
SESSION     python kernel                 end the session's tree (= reset)
SHARED      MCP server                    end the process — which cancelling
                                          *one call* never does: the caller
                                          just abandons the request
SERVICE     PG, viewer, Next              end the service; takes no limits
==========  ===========================  ====================================

``spawn()`` returns only once the process runs and raises ``SpawnFailed``
otherwise. ``wait()`` and ``stop()`` return an ``Outcome`` whose ``reason`` is
one of ``exited``, ``cancelled``, ``limit:<DIM>``, ``parent_lost``,
``spawn_failed`` or ``launcher_lost``.

**POSIX** keeps the service's own rules: CPU time, file size and core dumps by
``prlimit(1)`` or, without it, ``setrlimit`` in the tool's child (TASK — the
runner's rule) or not at all (SESSION/SHARED — the kernel's rule); memory by
the tree-RSS watchdog and wall time by a clock (the runner's); ending a SESSION
or SHARED process with SIGKILL at once (the kernel's ``kill_process_tree``).
``-SIGXCPU`` and ``-SIGXFSZ`` read as ``limit:CPU`` and ``limit:FSIZE``.

On Linux a TASK goes through ``platform_layer/supervisor.py`` (run as
``python -I``): the backend holds the only write end of a control pipe, so the
tool tree ends with the backend (``parent_lost``), and ``stop()``/the limits
go through that pipe — SIGTERM, ``kill_grace_seconds``, SIGKILL, and the
supervisor reports only once the whole tree is gone. The supervisor and the
tool are in two sessions; ``handle.identity`` names both
(``platform_layer.residual`` ends what a lost backend left, by identity).
Where the supervisor does not answer in time the backend SIGKILLs both groups.
SERVICE, SESSION and SHARED are unchanged, and so is a TASK started with
``outlives_backend=True`` (the AutoSearch runner). Other POSIX systems (no /proc) also
run unchanged and have no ``identity``.

**Windows** runs every kind (including ``outlives_backend=True``) via ``proc_windows.py`` / ``winlaunch.py`` (Job
object + control pipe; backend exit ends the tree as ``parent_lost``). ``rss_bytes`` caps Job commit memory;
``fsize_bytes``/``nproc`` warn once and are not applied; ``kill_grace_seconds``/``rss_poll_seconds``/``graceful_exit``
are ignored; bare ``argv[0]`` resolves via ``env`` PATH; ``result_path`` is honored for every kind.
"""
from __future__ import annotations

import asyncio
import atexit
import enum
import errno
import json
import logging
import os
import re
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from . import process_ops

if TYPE_CHECKING:
    from topdown_agent.service.limits import ResourceLimits

log = logging.getLogger(__name__)

PIPE = asyncio.subprocess.PIPE
DEVNULL = asyncio.subprocess.DEVNULL
STDOUT = asyncio.subprocess.STDOUT

EXITED = "exited"
CANCELLED = "cancelled"
PARENT_LOST = "parent_lost"
SPAWN_FAILED = "spawn_failed"
LAUNCHER_LOST = "launcher_lost"

#: The interpreter that runs the launcher; default: this process's base
#: interpreter (never a venv's redirecting python.exe, which would sit between
#: the caller and the launcher).
LAUNCHER_PYTHON_ENV = "TOPDOWN_WINLAUNCH_PYTHON"
#: The Linux supervisor script; default: supervisor.py next to this file.
SUPERVISOR_SCRIPT_ENV = "TOPDOWN_SUPERVISOR_SCRIPT"

#: How long ``stop()`` waits for the tree to end before it kills the supervisor
#: itself: design §3.1's 15 s.
STOP_DEADLINE_S = 15.0
START_TIMEOUT_S = 30.0
_REAP_TIMEOUT_S = 5.0          # the kernel's reap wait after SIGKILL
_RUN_SYNC_DRAIN_S = 2.0        # run_sync: how long output may still come once the process has ended (runner.pump's)
_LINE_END_RE = re.compile(rb"\r\n|\r|\n")   # run_sync's on_line: a "\r" redraw is a line too
_WALL_TICK_S = 0.1             # the runner's loop tick, which checks wall time


class Kind(str, enum.Enum):
    TASK = "task"
    SESSION = "session"
    SHARED = "shared"
    SERVICE = "service"


@dataclass(frozen=True, slots=True)
class Outcome:
    reason: str
    exit_code: int | None
    wall_seconds: float
    #: Peak memory of the tree, by ``memory_measure``; None when never measured.
    peak_memory_bytes: int | None = None
    memory_measure: str = "rss_tree"
    #: Whether the process tree was cleared at the end; None where unknown.
    tree_cleared: bool | None = None
    error: str | None = None
    #: What the supervisor reported, verbatim.
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def limit(self) -> str | None:
        """``MEM``/``CPU``/``WALL``/``FSIZE`` for a limit, else None."""
        return self.reason.split(":", 1)[1] if self.reason.startswith("limit:") else None


_MAIN_LOOP: asyncio.AbstractEventLoop | None = None


def register_main_loop(loop: asyncio.AbstractEventLoop) -> None:
    """The backend registers the loop it serves on (lifespan). uvloop lets only one loop of the
    process fork at a time and fails the other with ``RuntimeError("Racing with another loop
    to spawn a process")`` (it aborts the process in the worse cases), so ``run_sync`` called
    from a plain thread hands its spawn to this loop instead of starting a loop of its own."""
    global _MAIN_LOOP
    _MAIN_LOOP = loop


def unregister_main_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _MAIN_LOOP
    if _MAIN_LOOP is loop:
        _MAIN_LOOP = None


class SpawnFailed(OSError):
    """The process never ran. ``outcome.reason`` is spawn_failed or launcher_lost."""

    def __init__(self, outcome: Outcome, *, not_started: bool = False) -> None:
        super().__init__(outcome.error or outcome.reason)
        self.outcome = outcome
        self.not_started = not_started      # no process was created: starting again is safe


def not_started_ebadf(exc: BaseException) -> bool:
    """True when ``exc`` is an EBADF that ``spawn`` raised before any process existed
    (a descriptor of the start-up was invalid). Starting again is then safe; every
    other failure is final."""
    cause = exc.__cause__ if isinstance(exc, SpawnFailed) else exc
    return (isinstance(cause, OSError) and cause.errno == errno.EBADF
            and bool(getattr(exc, "not_started", False)))


async def spawn(
    kind: Kind,
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: str | os.PathLike[str],
    limits: "ResourceLimits | None" = None,
    stdin: int | None = DEVNULL,
    stdout: int | None = PIPE,
    stderr: int | None = PIPE,
    kill_grace_seconds: float = 10.0,
    rss_poll_seconds: float = 5.0,
    limit: int = 2**16,
    result_path: str | os.PathLike[str] | None = None,
    outlives_backend: bool = False,
    graceful_exit: bool = False,
    sandbox_status_token: str | None = None,
) -> "ProcessHandle":
    """Start ``argv`` as a process of ``kind``. The environment is exactly ``env``.

    ``kill_grace_seconds`` and ``rss_poll_seconds`` are the runner's ``kill_grace_seconds`` and ``heartbeat_interval``.

    ``result_path`` (Linux TASK / all Windows kinds): the launcher's result record is also written there (temp file,
    fsync, rename), so what happened to the tree survives the backend. Its directory must exist.

    ``outlives_backend`` (POSIX): a TASK meant to live on when the backend goes (the AutoSearch runner, found by its
    pidfile) starts unsupervised, as before. Everything else is tied to the backend.

    ``graceful_exit`` (POSIX): give the remaining process group the configured grace period after the task exits.
    ``sandbox_status_token`` (Linux TASK): receive the original wait status from the program inside the sandbox.

    **Windows**: every kind (including ``outlives_backend=True``) uses ``winlaunch.py`` (Job object + control pipe,
    ``parent_lost`` on backend exit); ``rss_bytes`` caps Job commit memory, ``fsize_bytes``/``nproc`` warn once and
    are not applied, ``kill_grace_seconds``/``rss_poll_seconds``/``graceful_exit`` are ignored, bare ``argv[0]``
    resolves against ``env`` PATH, and ``result_path`` is honored for every kind.
    """
    kind = Kind(kind)
    argv = [os.fspath(a) for a in argv]
    if not argv:
        raise ValueError("empty argv")
    if kind is Kind.SERVICE and limits is not None:
        raise ValueError("a service takes no limits")
    if _windows_platform():
        from . import proc_windows
        return await proc_windows.spawn_windows(
            kind, argv, proc_windows.WindowsSpawnOptions(
                env=env, cwd=os.fspath(cwd), limits=limits, stdin=stdin, stdout=stdout,
                stderr=stderr, limit=limit, result_path=result_path,
                sandbox_status_token=sandbox_status_token))
    cls = (_SupervisedHandle if kind is Kind.TASK and not outlives_backend and _supervised_platform()
           else _PosixHandle)
    if sandbox_status_token and cls is not _SupervisedHandle:
        raise ValueError("sandbox wait status requires the Linux supervisor")
    return await cls.start(
        kind, argv, env=env, cwd=os.fspath(cwd), limits=limits,
        stdin=stdin, stdout=stdout, stderr=stderr,
        kill_grace_seconds=kill_grace_seconds, rss_poll_seconds=rss_poll_seconds, limit=limit,
        graceful_exit=graceful_exit,
        **({"result_path": result_path, "sandbox_status_token": sandbox_status_token}
           if cls is _SupervisedHandle else {}))


class ProcessHandle:
    """A started process of some ``kind``. Streams are the child's own."""

    kind: Kind
    pid: int
    stdin: asyncio.StreamWriter | None
    stdout: asyncio.StreamReader | None
    stderr: asyncio.StreamReader | None

    _proc: asyncio.subprocess.Process

    #: Who to find again after a restart (``platform_layer.residual``): a dict with
    #: platform, supervisor_pid, supervisor_ctime, tool_pid, tool_pgid, tool_ctime,
    #: boot_id on Linux, or the same plus launcher_pid/launcher_ctime (tool_pgid and
    #: boot_id None) on Windows. None until started, and None on unsupervised paths.
    identity: dict | None = None

    @property
    def returncode(self) -> int | None:
        """None while running. On Windows the launcher's, which outlives the tree."""
        return self._proc.returncode

    def release_pipes(self) -> None:
        """Close the launcher's stdout/stderr transport: the descriptors go back, the
        readers see end of file. Nothing is done to the process that holds the other end
        (a process outside the tree may hold it for ever), and a launcher that has not
        ended is left alone."""
        transport = getattr(self._proc, "_transport", None)
        if transport is not None and self._proc.returncode is not None:
            with suppress(Exception):
                transport.close()

    async def wait(self) -> Outcome:  # pragma: no cover - interface
        raise NotImplementedError

    async def stop(self) -> Outcome:  # pragma: no cover - interface
        """End the whole tree now (reason ``cancelled`` unless it already ended)."""
        raise NotImplementedError


# ── POSIX ────────────────────────────────────────────────────────────────────


class _PosixHandle(ProcessHandle):
    def __init__(self, kind: Kind, proc: asyncio.subprocess.Process, started: float,
                 limits: "ResourceLimits | None", kill_grace_seconds: float,
                 rss_poll_seconds: float, graceful_exit: bool = False) -> None:
        self.kind = kind
        self._proc = proc
        self.pid = proc.pid
        self.stdin, self.stdout, self.stderr = proc.stdin, proc.stdout, proc.stderr
        self._started = started
        self._limits = limits
        self._grace = kill_grace_seconds
        self._rss_poll = rss_poll_seconds
        self._graceful_exit = graceful_exit
        self._reason: str | None = None
        self._peak_rss: int | None = None
        self._outcome: Outcome | None = None
        self._watchdog = asyncio.ensure_future(self._watch())

    @classmethod
    async def start(cls, kind: Kind, argv: list[str], *, env: Mapping[str, str], cwd: str,
                    limits: "ResourceLimits | None", stdin: int | None, stdout: int | None,
                    stderr: int | None, kill_grace_seconds: float, rss_poll_seconds: float,
                    limit: int, graceful_exit: bool = False) -> "_PosixHandle":
        from topdown_agent.service.limits import (
            build_prlimit_prefix, build_setrlimit_preexec, prlimit_available)

        preexec = None
        if limits is not None:
            # prlimit_available probes PATH (blocking): off the event loop.
            if await asyncio.to_thread(prlimit_available):
                argv = build_prlimit_prefix(limits) + argv
            elif kind is Kind.TASK and process_ops.supports_rlimits():
                # The runner's fallback; the kernel runs without quotas instead.
                preexec = build_setrlimit_preexec(limits)
        started = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=cwd, env=dict(env), stdin=stdin, stdout=stdout, stderr=stderr,
                **process_ops.subprocess_spawn_kwargs(preexec), limit=limit)
        except OSError as exc:
            raise SpawnFailed(Outcome(reason=SPAWN_FAILED, exit_code=None,
                                      wall_seconds=time.monotonic() - started,
                                      error=f"cannot start {argv[0]}: {exc}")) from exc
        return cls(kind, proc, started, limits, kill_grace_seconds, rss_poll_seconds, graceful_exit)

    async def _watch(self) -> None:
        """The runner's wall clock and tree-RSS watchdog, for every kind given limits."""
        limits = self._limits
        wall = limits.wall_seconds if limits is not None else None
        rss = limits.rss_bytes if limits is not None else None
        if not wall and rss is None:
            return
        from topdown_agent.service.limits import tree_rss_bytes

        last_rss = time.monotonic()
        while self._running():
            now = time.monotonic()
            if wall and now - self._started >= wall:
                await self._end("limit:WALL")
                return
            if rss is not None and now - last_rss >= self._rss_poll:
                last_rss = now
                used = await asyncio.to_thread(tree_rss_bytes, self.pid)
                self._peak_rss = max(self._peak_rss or 0, used)
                if used > rss:
                    await self._end("limit:MEM")
                    return
            await self._tick()

    def _running(self) -> bool:
        return self._proc.returncode is None

    async def _tick(self) -> None:
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(self._proc.wait()), timeout=_WALL_TICK_S)

    async def _end(self, reason: str) -> None:
        if self._reason is None and self._proc.returncode is None:
            self._reason = reason
        if self.kind in (Kind.SESSION, Kind.SHARED):
            await _kill_tree_now(self._proc)
        else:
            await _kill_group_graceful(self._proc, self._grace)

    async def wait(self) -> Outcome:
        if self._outcome is not None:
            return self._outcome
        code = await self._proc.wait()
        with suppress(asyncio.CancelledError):
            await self._watchdog
        if self._graceful_exit:
            await _finish_process_group(self.pid, self._grace)
        reason = self._reason or process_ops.rlimit_exit_reason(code) or EXITED
        self._outcome = Outcome(reason=reason, exit_code=code,
                                wall_seconds=round(time.monotonic() - self._started, 3),
                                peak_memory_bytes=self._peak_rss, memory_measure="rss_tree")
        return self._outcome

    async def stop(self) -> Outcome:
        await self._end(CANCELLED)
        return await self.wait()


def _windows_platform() -> bool:
    """Windows uses ``winlaunch.py`` (Job Object + control pipe) for every spawn."""
    return sys.platform == "win32"


def _supervised_platform() -> bool:
    """The supervisor reads /proc: Linux. (Other POSIX runs the unsupervised way.)"""
    return sys.platform.startswith("linux")


def supervisor_command() -> list[str]:
    """How the supervisor is started: ``[python, "-I", supervisor.py]`` (same interpreter
    discovery as the Windows launcher: ``sys.executable`` is not always an interpreter
    in a packaged build)."""
    python = os.environ.get(LAUNCHER_PYTHON_ENV) or getattr(sys, "_base_executable", "") or sys.executable
    script = os.environ.get(SUPERVISOR_SCRIPT_ENV) or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "supervisor.py")
    return [python, "-I", script]


def _rlimit_args(limits: "ResourceLimits | None") -> list[str]:
    """``setrlimit`` as the supervisor's arguments (what ``build_setrlimit_preexec`` does)."""
    if limits is None:
        return []
    from topdown_agent.service.limits import CPU_HARD_GRACE_SECONDS
    args = ["--rlimit", f"core={limits.core}"]
    if limits.cpu_seconds is not None:
        args += ["--rlimit", f"cpu={limits.cpu_seconds}:{limits.cpu_seconds + CPU_HARD_GRACE_SECONDS}"]
    if limits.fsize_bytes is not None:
        args += ["--rlimit", f"fsize={limits.fsize_bytes}"]
    if limits.nproc is not None:
        args += ["--rlimit", f"nproc={limits.nproc}"]
    return args


def _psutil_ctime(pid: int) -> float | None:
    import psutil
    try:
        return psutil.Process(pid).create_time()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


class _StatusPipe:
    """The parent's read end of the supervisor's status pipe: its bytes go into a
    ``StreamReader`` through ``loop.add_reader``, and this object closes the descriptor,
    once. (Not ``loop.connect_read_pipe``: uvloop's transport closes the descriptor in libuv
    and then closes the file object a second time, a ``close`` of a number another thread
    may have reused by then, which is where EBADF and SIGABRT came from.)"""

    def __init__(self, loop: asyncio.AbstractEventLoop, fd: int, reader: asyncio.StreamReader) -> None:
        self._loop, self._fd, self._reader = loop, fd, reader
        os.set_blocking(fd, False)
        loop.add_reader(fd, self._ready)

    def _ready(self) -> None:
        try:
            data = os.read(self._fd, 65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""
        if data:
            self._reader.feed_data(data)
        else:
            self._reader.feed_eof()
            self.close()

    def close(self) -> None:
        fd, self._fd = self._fd, -1
        self._reader.feed_eof()                 # whoever waits for the status is let go
        if fd >= 0:
            with suppress(Exception):
                self._loop.remove_reader(fd)
            with suppress(OSError):         # the one close of the one owner: a fallback only
                os.close(fd)


class _SupervisedHandle(_PosixHandle):
    """A Linux TASK run under ``supervisor.py``. ``pid`` is the tool's (the root of the
    RSS tree and of the runner's liveness probe); ``_proc`` is the supervisor."""

    _TERM_WAIT_S = 15.0         # on top of the grace: the supervisor's own clearing bound

    @classmethod
    async def start(cls, kind: Kind, argv: list[str], *, env: Mapping[str, str], cwd: str,
                    limits: "ResourceLimits | None", stdin: int | None, stdout: int | None,
                    stderr: int | None, kill_grace_seconds: float, rss_poll_seconds: float,
                    limit: int, result_path: str | os.PathLike[str] | None = None,
                    graceful_exit: bool = False,
                    sandbox_status_token: str | None = None) -> "_SupervisedHandle":
        from topdown_agent.service.limits import build_prlimit_prefix, prlimit_available

        rlimits: list[str] = []
        if limits is not None:
            # prlimit_available probes PATH (blocking): off the event loop (and off the
            # default pool, which a busy backend may have full).
            if await _pool_call(prlimit_available):
                argv = build_prlimit_prefix(limits) + argv
            else:
                rlimits = _rlimit_args(limits)      # on the tool's child, never the supervisor
        started = time.monotonic()
        try:
            env_file, ctl_r, ctl_w, st_r, st_w = await _prepare_supervisor_files(env)
        except OSError as exc:
            exc.not_started = True                  # type: ignore[attr-defined]  # nothing exists yet
            raise
        # fd ownership: every parent descriptor is in ``mine`` until handed on. ctl_r and st_w
        # go to the supervisor (pass_fds) and are closed here right after; st_r goes to the
        # _StatusPipe, ctl_w to the handle: each of them closes its descriptor once.
        mine = {ctl_r, ctl_w, st_r, st_w}
        status_pipe: _StatusPipe | None = None
        supervisor = handle = None

        def close_fd(fd: int) -> None:
            if fd in mine:
                mine.discard(fd)
                with suppress(OSError):
                    os.close(fd)

        try:
            try:
                try:
                    for fd in (ctl_r, st_w):        # pass_fds: valid at the moment of the spawn
                        os.fstat(fd)
                except OSError as exc:
                    raise SpawnFailed(Outcome(reason=SPAWN_FAILED, exit_code=None,
                                              wall_seconds=time.monotonic() - started,
                                              error=f"cannot start the supervisor: {exc}"),
                                      not_started=True) from exc     # nothing was forked yet
                supervisor = await asyncio.create_subprocess_exec(
                    *supervisor_command(), "--control-fd", str(ctl_r), "--status-fd", str(st_w),
                    "--env-file", env_file, "--grace", repr(float(kill_grace_seconds)), *rlimits,
                    *(["--graceful-exit", "1"] if graceful_exit else []),
                    *(["--sandbox-status-token", sandbox_status_token] if sandbox_status_token else []),
                    *(["--result", os.fspath(result_path)] if result_path is not None else []),
                    "--", *argv,
                    cwd=cwd, env={}, stdin=stdin, stdout=stdout, stderr=stderr,
                    start_new_session=True, pass_fds=(ctl_r, st_w), limit=limit)
            except SpawnFailed:
                raise
            except OSError as exc:
                raise SpawnFailed(Outcome(reason=SPAWN_FAILED, exit_code=None,
                                          wall_seconds=time.monotonic() - started,
                                          error=f"cannot start the supervisor: {exc}")) from exc
            close_fd(ctl_r)
            close_fd(st_w)
            reader = asyncio.StreamReader()
            status_pipe = _StatusPipe(asyncio.get_running_loop(), st_r, reader)
            mine.discard(st_r)                      # the status pipe owns it now
            handle = cls(kind, supervisor, started, limits, kill_grace_seconds, rss_poll_seconds,
                         ctl_w=ctl_w, reader=reader, status_pipe=status_pipe)
            mine.discard(ctl_w)                     # the handle owns it now
            try:
                await asyncio.wait_for(handle._first.wait(), timeout=START_TIMEOUT_S)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(supervisor.pid, signal.SIGKILL)
            await _pool_call(_unlink, env_file)
            env_file = None
        except BaseException:
            # Cancelled or failed anywhere between "prepared" and "returned": the caller gets no
            # handle, so nothing may keep running. Closing the control pipe's write end is the
            # supervisor's EOF (it then ends the tool's group, DEC-012c); a handle that exists
            # is stopped outright. The env file (the backend's whole environment) goes last.
            for fd in list(mine):
                close_fd(fd)
            await _finish_shielded(_abort_start(handle, env_file))
            if status_pipe is not None:
                status_pipe.close()
            raise
        if handle._started_event is not None:
            handle._adopt(handle._started_event)
            return handle
        if handle._result is None:
            with suppress(ProcessLookupError):
                os.killpg(supervisor.pid, signal.SIGKILL)
        raise SpawnFailed(await handle.wait())

    def __init__(self, kind: Kind, proc: asyncio.subprocess.Process, started: float,
                 limits: "ResourceLimits | None", kill_grace_seconds: float,
                 rss_poll_seconds: float, *, ctl_w: int, reader: asyncio.StreamReader,
                 status_pipe: "_StatusPipe") -> None:
        self._ctl_w: int | None = ctl_w
        self._reader = reader
        self._status_pipe = status_pipe
        self._result: dict | None = None
        self._started_event: dict | None = None
        self._first = asyncio.Event()          # "started", "result" or EOF arrived
        self._eof = asyncio.Event()            # the supervisor's end of the status pipe closed: it is gone
        self._lock = asyncio.Lock()
        self._tool_pgid = 0
        super().__init__(kind, proc, started, limits, kill_grace_seconds, rss_poll_seconds)
        self._watchdog.cancel()        # the watchdog needs the tool's pid: started by _adopt
        self.supervisor_pid = proc.pid
        self.pid = 0                   # the tool's, once started
        self._reader_task = asyncio.ensure_future(self._read_status())

    async def _read_status(self) -> None:
        """The one reader of the status pipe. Its EOF (only the supervisor holds the write end)
        says the supervisor is done, whatever a tool descendant does with the tool's stdout."""
        try:
            while line := await self._reader.readline():
                with suppress(ValueError):
                    ev = json.loads(line)
                    if ev.get("event") == "started":
                        self._started_event = ev
                    elif ev.get("event") == "result":
                        self._result = ev
                    self._first.set()
        finally:
            self._status_pipe.close()
            self._first.set()
            self._eof.set()

    def _running(self) -> bool:
        return not self._eof.is_set()

    async def _tick(self) -> None:
        await asyncio.sleep(_WALL_TICK_S)

    def _adopt(self, ev: dict) -> None:
        import psutil
        self.pid = int(ev["tool_pid"])
        self._watchdog = asyncio.ensure_future(self._watch())
        self._tool_pgid = int(ev["tool_pgid"])
        tick = int(ev.get("clk_tck") or 100)
        boot = psutil.boot_time()

        def ctime(pid: int, ticks: int | None) -> float | None:
            got = _psutil_ctime(pid)
            if got is None and ticks is not None:   # reaped already: psutil's own formula
                got = ticks / tick + boot
            return got

        self.identity = {
            "platform": "linux",
            "supervisor_pid": int(ev["supervisor_pid"]),
            "supervisor_ctime": ctime(int(ev["supervisor_pid"]), ev.get("supervisor_start_ticks")),
            "tool_pid": self.pid, "tool_pgid": self._tool_pgid,
            "tool_ctime": ctime(self.pid, ev.get("tool_start_ticks")),
            "boot_id": ev.get("boot_id"),
            "pid_ns": ev.get("pid_ns"), "tool_pid_ns": ev.get("tool_pid_ns"),
            "tool_sid": ev.get("tool_sid"),
        }

    def _request_cancel(self, reason: str) -> None:
        fd = self._ctl_w
        if fd is not None:
            with suppress(OSError):
                os.write(fd, f"cancel {reason}\n".encode())

    async def _end(self, reason: str) -> None:
        if self._reason is None and self._running():
            self._reason = reason
        self._request_cancel(reason)
        try:
            await asyncio.wait_for(asyncio.shield(self._eof.wait()), timeout=self._grace + self._TERM_WAIT_S)
        except asyncio.TimeoutError:
            self._backstop()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._eof.wait(), timeout=_REAP_TIMEOUT_S)

    def _backstop(self) -> None:
        """The supervisor did not answer in time: SIGKILL both groups (not once it has reported)."""
        if self._result is not None:
            return
        for pgid in (self._tool_pgid, self._proc.pid):
            if pgid:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgid, signal.SIGKILL)

    async def wait(self) -> Outcome:
        async with self._lock:
            return await self._wait()

    async def _wait(self) -> Outcome:
        if self._outcome is not None:
            return self._outcome
        await self._eof.wait()          # not _proc.wait(): that also waits for the tool's stdout to close
        for _ in range(int(_REAP_TIMEOUT_S / 0.01)):
            if self._proc.returncode is not None:
                break
            await asyncio.sleep(0.01)
        code = self._proc.returncode
        with suppress(asyncio.CancelledError):
            await self._watchdog
        fd, self._ctl_w = self._ctl_w, None
        if fd is not None:
            with suppress(OSError):
                os.close(fd)
        wall = round(time.monotonic() - self._started, 3)
        r = self._result
        if r is None:
            self._backstop()           # lost the supervisor: do not leave the tool behind
            self._outcome = Outcome(
                reason=LAUNCHER_LOST, exit_code=None, wall_seconds=wall, peak_memory_bytes=self._peak_rss,
                error=f"the supervisor ended (exit code {code}) without a result")
            return self._outcome
        reason, exit_code = str(r.get("reason")), r.get("exit_code")
        if self._reason is not None:
            reason = self._reason
        elif reason == EXITED:
            if r.get("signal") == signal.SIGXCPU:
                reason = "limit:CPU"
            elif r.get("signal") == signal.SIGXFSZ:
                reason = "limit:FSIZE"
        self._outcome = Outcome(reason=reason, exit_code=exit_code, wall_seconds=wall,
                                peak_memory_bytes=self._peak_rss, memory_measure="rss_tree",
                                tree_cleared=r.get("tree_cleared"), error=r.get("error") or None,
                                detail=r)
        return self._outcome


async def _finish_process_group(pgid: int, grace_seconds: float) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(min(_WALL_TICK_S, max(0, deadline - time.monotonic())))
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


async def _signal_target(pid: int, *, force: bool) -> None:
    with suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(os.getpgid(pid), signal.SIGKILL if force else signal.SIGTERM)


async def _kill_group_graceful(process: asyncio.subprocess.Process, grace_seconds: float) -> None:
    """The runner's ``_kill_group_async``: SIGTERM the group, SIGKILL after the grace."""
    if process.returncode is not None:
        return
    await _signal_target(process.pid, force=False)
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=grace_seconds)
        return
    await _signal_target(process.pid, force=True)
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=5)


async def _kill_tree_now(proc: asyncio.subprocess.Process) -> None:
    """The kernel's ``kill_process_tree``: SIGKILL the group and the child, then reap."""
    if proc.returncode is not None:
        return
    await _signal_target(proc.pid, force=True)
    with suppress(ProcessLookupError):
        proc.kill()
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_REAP_TIMEOUT_S)


def _unlink(path: str) -> None:
    with suppress(OSError):
        os.unlink(path)


# The supervisor's start-up files are made, and removed, on a small pool of their own: the
# default pool may be full of the backend's other work, and none of this may queue behind it.
_SUP_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="proc-sup")
_ENV_DIR_PREFIX = "supervisor-env-d-"
_ENV_DIRS: dict[str, str] = {}
_ENV_DIR_LOCK = threading.Lock()


def _env_dir() -> str:
    """This process's private (0700) directory for env files, made on first use. The same
    first use sweeps what dead processes of an earlier run left in the temp dir: an env file
    holds the backend's whole environment, so a crash must not leave it lying there."""
    tmp = tempfile.gettempdir()
    with _ENV_DIR_LOCK:
        d = _ENV_DIRS.get(tmp)
        if d is not None and os.path.isdir(d):
            return d
        import psutil
        import shutil
        for name in os.listdir(tmp):
            if not name.startswith(_ENV_DIR_PREFIX):
                continue
            full = os.path.join(tmp, name)
            try:
                pid = int(name[len(_ENV_DIR_PREFIX):].split("-", 1)[0])
                if os.stat(full).st_uid == os.getuid() and not psutil.pid_exists(pid):
                    shutil.rmtree(full, ignore_errors=True)
            except (ValueError, OSError):
                continue
        d = tempfile.mkdtemp(prefix=f"{_ENV_DIR_PREFIX}{os.getpid()}-", dir=tmp)
        _ENV_DIRS[tmp] = d
        atexit.register(shutil.rmtree, d, True)
        return d


class _Prepared:
    """Hand-over from the preparing thread: what it made is released by whoever finds the
    other side gone (the thread, when the caller was cancelled first)."""
    __slots__ = ("lock", "abandoned", "files")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.abandoned = False
        self.files: tuple[str, int, int, int, int] | None = None


def _prepare_supervisor_files_sync(
    env: Mapping[str, str], box: _Prepared, *,
    prefix: str = "supervisor-env-", use_private_dir: bool = True, nonblocking_ctl: bool = True,
) -> None:
    """Env file and control/status pipes, made in one go (pool thread)."""
    fd, env_file = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=_env_dir() if use_private_dir else None)
    fds: list[int] = []
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fd = -1
            json.dump(dict(env), fh)          # ASCII escapes: surrogate-escaped bytes round-trip
        fds.extend((*os.pipe(), *os.pipe()))
        if nonblocking_ctl:
            os.set_blocking(fds[1], False)
    except BaseException:
        if fd >= 0:
            fds.append(fd)
        _release_supervisor_files_sync(env_file, *fds)
        raise
    files = (env_file, fds[0], fds[1], fds[2], fds[3])
    with box.lock:
        if not box.abandoned:
            box.files = files
            return
    _release_supervisor_files_sync(*files)


def _release_supervisor_files_sync(env_file: str, *fds: int) -> None:
    for f in fds:
        with suppress(OSError):
            os.close(f)
    _unlink(env_file)


async def _pool_call(fn: Any, *args: Any) -> Any:
    """``fn`` on the supervisor pool, run to its end even if the caller is cancelled meanwhile
    (a cleanup must not be abandoned half-way); the cancel then propagates. The job is a bare
    concurrent future: the loop shutting down cannot cancel it before it starts."""
    fut = asyncio.wrap_future(_SUP_POOL.submit(fn, *args))
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        await asyncio.wait({fut})
        raise


async def _finish_shielded(coro: Any) -> None:
    """Drive a cleanup coroutine to its end although the caller is already being cancelled."""
    task = asyncio.ensure_future(coro)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait({task})
    except Exception:
        log.exception("cleanup after an aborted start failed")


async def _abort_start(
    handle: "ProcessHandle | None", env_file: str | None,
    launcher_proc: asyncio.subprocess.Process | None = None,
) -> None:
    if handle is not None:
        with suppress(Exception):
            await handle.stop()
    elif launcher_proc is not None:
        with suppress(ProcessLookupError, OSError):
            launcher_proc.kill()
    if env_file is not None:
        await _pool_call(_unlink, env_file)


async def _prepare_supervisor_files(env: Mapping[str, str], worker: Any = None) -> tuple[str, int, int, int, int]:
    """Run ``worker`` (default ``_prepare_supervisor_files_sync``) off the event loop; release on cancel."""
    box = _Prepared()
    fut = asyncio.wrap_future(_SUP_POOL.submit(worker or _prepare_supervisor_files_sync, dict(env), box))
    try:
        await asyncio.shield(fut)
    except BaseException:
        with box.lock:
            box.abandoned = True
            files, box.files = box.files, None
        if files is not None:
            _SUP_POOL.submit(_release_supervisor_files_sync, *files)
        raise
    with box.lock:
        files, box.files = box.files, None
    assert files is not None
    return files


# ── for callers that are not coroutines, or that do not start the process ────


def run_sync(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: str | os.PathLike[str],
    limits: "ResourceLimits | None" = None,
    merge_stderr: bool = False,
    on_line: Any = None,
    on_poll: Any = None,
) -> tuple[Outcome, bytes, bytes]:
    """Run a TASK to its end from synchronous code: (outcome, stdout, stderr).

    For the entries that are plain functions (the tools doctor, hookkit's
    workspace helpers, the AutoSearch search runner). ``on_line(bytes)`` sees
    each stdout line as it arrives; a line ends at "\\n" or at "\\r" (tools may
    redraw a progress line with "\\r" for a whole phase, and a caller
    watching for progress would otherwise see nothing until the phase ends).
    A timeout is ``limits.wall_seconds``: the
    launcher ends the tree and the outcome reads ``limit:WALL``. Runs an event
    loop of its own, on a private thread when this thread already runs one.
    ``on_poll(pid)`` may sample this task's process tree; it runs off that loop.
    """
    async def _read(stream: asyncio.StreamReader | None, lines: Any, buf: bytearray) -> None:
        if stream is None:
            return
        pending = b""
        while chunk := await stream.read(65536):
            buf += chunk
            if lines is not None:
                *whole, pending = _LINE_END_RE.split(pending + chunk)
                for line in whole:
                    lines(line + b"\n")
        if lines is not None and pending:
            lines(pending)

    async def _go(lines: Any = on_line) -> tuple[Outcome, bytes, bytes]:
        handle = await spawn(Kind.TASK, argv, env=env, cwd=cwd, limits=limits,
                             stdin=DEVNULL, stdout=PIPE,
                             stderr=STDOUT if merge_stderr else PIPE)
        out, err = bytearray(), bytearray()
        gave_up = False
        tasks = [asyncio.ensure_future(_read(handle.stdout, lines, out)),
                 asyncio.ensure_future(_read(handle.stderr, None, err))]
        readers = asyncio.gather(*tasks)
        try:
            while not readers.done():
                if on_poll is not None:
                    await asyncio.to_thread(on_poll, handle.pid)
                await asyncio.wait({readers}, timeout=0.2)
                if handle.returncode is not None and not readers.done():
                    # The launcher is gone. The pipes normally close with it; a process
                    # outside the tree can keep them open for ever (runner.pump's rule:
                    # the drain has a limit counted from the program's end).
                    await asyncio.wait({readers}, timeout=_RUN_SYNC_DRAIN_S)
                    if not readers.done():
                        gave_up = True
                        for t in tasks:
                            t.cancel()
                        handle.release_pipes()
                    break
            if gave_up:
                await asyncio.gather(readers, return_exceptions=True)  # waits for the cancelled reads
            else:
                readers.result()           # re-raises a failed read or on_line, after the cleanup below
        except BaseException:
            # on_line raised, a read failed, or this call was cancelled: end the tree first
            for t in tasks:
                t.cancel()
            await handle.stop()
            # Collect the readers' cancellation so no gathered exception is left unretrieved.
            await asyncio.gather(readers, return_exceptions=True)
            raise
        return await handle.wait(), bytes(out), bytes(err)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        main = _MAIN_LOOP
        if main is not None and main.is_running() and not main.is_closed():
            return _run_on_main_loop(main, _go, on_line)
        return asyncio.run(_go())
    box: dict[str, Any] = {}

    def _thread() -> None:
        try:
            box["value"] = asyncio.run(_go())
        except BaseException as exc:  # noqa: BLE001 — re-raised in the caller
            box["error"] = exc

    worker = threading.Thread(target=_thread, name="proc-run-sync")
    worker.start()
    worker.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def _run_on_main_loop(main: asyncio.AbstractEventLoop, make: Any, on_line: Any) -> tuple[Outcome, bytes, bytes]:
    """``run_sync`` from a thread without a loop: the spawn and the reading run on the main
    loop (nothing else forks then); ``on_line`` still runs here, on the calling thread, fed
    through a queue. A main loop that closes while this waits ends as a CANCELLED outcome."""
    import concurrent.futures
    import queue
    started = time.monotonic()
    lines: queue.Queue = queue.Queue()
    finished = threading.Event()
    sink = None if on_line is None else (lambda line: lines.put(line))

    def _aborted(why: str) -> tuple[Outcome, bytes, bytes]:
        return (Outcome(reason=CANCELLED, exit_code=None, wall_seconds=time.monotonic() - started,
                        error=f"the event loop of the backend ended: {why}"), b"", b"")

    async def _hosted() -> tuple[Outcome, bytes, bytes]:
        try:
            return await make(sink)
        finally:
            finished.set()

    try:
        fut = asyncio.run_coroutine_threadsafe(_hosted(), main)
    except RuntimeError as exc:                 # closed between the check and the call
        return _aborted(str(exc))

    def _drain() -> None:
        while True:
            try:
                on_line(lines.get_nowait())
            except queue.Empty:
                return

    try:
        while True:
            try:
                value = fut.result(timeout=0.05)
                break
            except concurrent.futures.TimeoutError:
                if main.is_closed() or not main.is_running():
                    fut.cancel()
                    return _aborted("it stopped while the run was in progress")
                if on_line is not None:
                    _drain()
            except concurrent.futures.CancelledError:
                if on_line is not None:
                    _drain()
                return _aborted("the run was cancelled")
        if on_line is not None:
            _drain()
        return value
    except BaseException:
        # on_line raised (or this thread was interrupted): end the tree on the main loop first
        fut.cancel()
        finished.wait(30)
        raise


__all__ = [
    "CANCELLED", "DEVNULL", "EXITED", "LAUNCHER_LOST", "LAUNCHER_PYTHON_ENV",
    "PARENT_LOST", "PIPE", "SPAWN_FAILED", "STDOUT", "SUPERVISOR_SCRIPT_ENV", "Kind",
    "Outcome", "ProcessHandle", "SpawnFailed", "not_started_ebadf", "run_sync",
    "spawn", "supervisor_command",
]

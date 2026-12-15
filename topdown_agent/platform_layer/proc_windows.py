"""Windows Job-object subprocess spawning via ``winlaunch.py``.

Every ``platform_layer.proc.spawn`` call on Windows runs through this module so
the child tree is contained inside a Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` and tied to the backend over a control pipe.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import proc, winlaunch

if TYPE_CHECKING:
    from topdown_agent.service.limits import ResourceLimits

log = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000
_STATUS_TOTAL_S = 60.0
_EventQueue = asyncio.Queue[dict[str, Any] | None]
_WARNED_UNSUPPORTED_LIMITS: set[tuple[str, ...]] = set()
_WARNED_LIMITS_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class WindowsSpawnOptions:
    """Configuration forwarded from ``proc.spawn`` to the Windows launcher."""

    env: Mapping[str, str]
    cwd: str
    limits: ResourceLimits | None = None
    stdin: Any = None
    stdout: Any = None
    stderr: Any = None
    limit: int = 2**16
    result_path: str | os.PathLike[str] | None = None
    sandbox_status_token: str | None = None
    command_line: str | None = None


def launcher_command() -> list[str]:
    """Return ``[python.exe, "-I", winlaunch.py]`` using the base interpreter."""
    python = proc.supervisor_command()[0]
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "winlaunch.py")
    return [python, "-I", script]


def unsupported_limits(limits: ResourceLimits | None) -> tuple[str, ...]:
    """Return limit field names in ``limits`` that ``winlaunch.py`` cannot enforce."""
    if limits is None:
        return ()
    return tuple(n for n, v in (("fsize_bytes", limits.fsize_bytes), ("nproc", limits.nproc)) if v is not None)


def _log_unsupported_limits(unsupported: tuple[str, ...]) -> None:
    with _WARNED_LIMITS_LOCK:
        first = unsupported not in _WARNED_UNSUPPORTED_LIMITS
        _WARNED_UNSUPPORTED_LIMITS.add(unsupported)
    log.log(logging.WARNING if first else logging.DEBUG,
            "not enforceable on Windows, not applied: %s", ", ".join(unsupported))


def _append_limit(args: list[str], flag: str, value: int | float | None, *, as_int: bool) -> None:
    if value is None:
        return
    if value < 0:
        raise ValueError(f"{flag} must not be negative")
    if value > 0:
        args.extend((flag, str(int(value) if as_int else value)))


def limit_args(limits: ResourceLimits | None) -> list[str]:
    """Translate enforceable ``ResourceLimits`` into ``winlaunch.py`` CLI flags."""
    if limits is None:
        return []
    args: list[str] = []
    _append_limit(args, "--mem-limit", limits.rss_bytes, as_int=True)
    _append_limit(args, "--cpu-seconds", limits.cpu_seconds, as_int=True)
    _append_limit(args, "--wall-seconds", limits.wall_seconds, as_int=False)
    return args


def build_launcher_argv(
    kind: proc.Kind, argv: Sequence[str], opts: WindowsSpawnOptions, *,
    env_file: str, handles: tuple[int, int], launcher: Sequence[str] | None = None,
) -> list[str]:
    """Build the complete ``winlaunch.py`` command line for ``create_subprocess_exec``."""
    cmd = list(launcher) if launcher is not None else launcher_command()
    h_ctl, h_st = handles
    args = [*cmd, "--kind", kind.value, "--control-handle", str(h_ctl), "--status-handle", str(h_st),
            "--env-file", env_file, "--cwd", opts.cwd, *limit_args(opts.limits)]
    if opts.result_path is not None:
        args.extend(("--result", os.fspath(opts.result_path)))
    if opts.command_line is not None:
        if len(argv) != 1:
            raise ValueError("command_line takes the program alone after --")
        args.extend(("--command-line", opts.command_line))
    return [*args, "--", *argv]


def _resolve_program(program: str, env: Mapping[str, str], cwd: str) -> str | None:
    if winlaunch.is_windows_abs(program) or (os.name != "nt" and os.path.isabs(program)):
        return program
    path = next((v for k, v in env.items() if k.upper() == "PATH"), os.defpath)
    found = shutil.which(program, path=path)
    if found is None:
        return None
    if os.name == "nt" and not winlaunch.is_windows_abs(found):
        return os.path.abspath(os.path.join(cwd, found))
    return found


async def _resolve_argv(argv: list[str], opts: WindowsSpawnOptions, started: float) -> list[str]:
    resolved = await proc._pool_call(_resolve_program, argv[0], opts.env, opts.cwd)
    if resolved is None:
        out = proc.Outcome(
            reason=proc.SPAWN_FAILED, exit_code=None, wall_seconds=time.monotonic() - started,
            memory_measure="windows_job_commit", error=f"cannot find program {argv[0]!r} on PATH",
        )
        raise proc.SpawnFailed(out, not_started=True)
    return [resolved, *argv[1:]]


def _windows_startup(ctl_r: int, st_w: int) -> tuple[int, int, Any]:
    """Prepare inheritable OS handles and STARTUPINFO restricting handle inheritance."""
    import msvcrt
    import subprocess

    h_ctl, h_st = msvcrt.get_osfhandle(ctl_r), msvcrt.get_osfhandle(st_w)
    os.set_handle_inheritable(h_ctl, True)
    os.set_handle_inheritable(h_st, True)
    si = subprocess.STARTUPINFO()
    si.lpAttributeList = {"handle_list": [h_ctl, h_st]}  # only launcher pipes + stdio reach winlaunch
    return h_ctl, h_st, si


def _prepare_windows_files_sync(env: Mapping[str, str], box: proc._Prepared) -> None:
    proc._prepare_supervisor_files_sync(
        env, box, prefix="winlaunch-env-", use_private_dir=False, nonblocking_ctl=False,
    )


def _feed_status_line(line: bytes, loop: asyncio.AbstractEventLoop, events: _EventQueue) -> None:
    with suppress(ValueError):
        loop.call_soon_threadsafe(events.put_nowait, json.loads(line))


def _read_status(fd: int, loop: asyncio.AbstractEventLoop, events: _EventQueue) -> None:
    """Read newline-delimited JSON status events from the launcher until EOF."""
    try:
        with os.fdopen(fd, "rb") as fh:
            for line in fh:
                _feed_status_line(line, loop, events)
    except OSError:
        pass
    finally:
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(events.put_nowait, None)


async def _spawn_launcher_proc(
    full_argv: list[str], opts: WindowsSpawnOptions, si: Any, started: float,
) -> asyncio.subprocess.Process:
    from . import windows_required_env

    env = {"SYSTEMROOT": windows_required_env().get("SYSTEMROOT", r"C:\Windows")}
    try:
        return await asyncio.create_subprocess_exec(
            *full_argv, stdin=opts.stdin, stdout=opts.stdout, stderr=opts.stderr, cwd=opts.cwd,
            env=env, startupinfo=si, creationflags=_CREATE_NO_WINDOW, close_fds=True, limit=opts.limit,
        )
    except OSError as exc:
        err = f"cannot start the launcher {full_argv[0]}: {exc}"
        out = proc.Outcome(reason=proc.SPAWN_FAILED, exit_code=None, wall_seconds=time.monotonic() - started,
                           memory_measure="windows_job_commit", error=err)
        raise proc.SpawnFailed(out, not_started=True) from exc


async def _await_first_event(handle: _WindowsHandle) -> dict[str, Any] | None:
    try:
        first = await asyncio.wait_for(handle._events.get(), timeout=proc.START_TIMEOUT_S)
    except TimeoutError:
        with suppress(ProcessLookupError, OSError):
            handle._proc.kill()
        return None
    if first is None:
        handle._events.put_nowait(None)  # re-enqueue EOF so wait() ends instead of blocking
    return first


class _WindowsHandle(proc.ProcessHandle):
    """Handle for a process tree supervised by ``winlaunch.py`` inside a Job Object."""

    def __init__(
        self, kind: proc.Kind, launcher_proc: asyncio.subprocess.Process, *,
        ctl_w: int | None, events: _EventQueue, started: float,
    ) -> None:
        self.kind, self._proc, self.launcher_pid, self.pid = kind, launcher_proc, launcher_proc.pid, 0
        self.stdin, self.stdout, self.stderr = launcher_proc.stdin, launcher_proc.stdout, launcher_proc.stderr
        self._ctl_w, self._events, self._started = ctl_w, events, started
        self._result: dict[str, Any] | None = None
        self._outcome: proc.Outcome | None = None
        self._lock, self._ctl_lock, self._giveup = asyncio.Lock(), threading.Lock(), asyncio.Event()
        self._command, self._saw_started = "", False
        self._exit_deadline: float | None = None

    @classmethod
    async def start(cls, kind: proc.Kind, argv: list[str], opts: WindowsSpawnOptions) -> _WindowsHandle:
        if opts.sandbox_status_token:
            raise ValueError("sandbox wait status requires the Linux supervisor")
        limit_args(opts.limits)
        if unsupported := unsupported_limits(opts.limits):
            _log_unsupported_limits(unsupported)
        started = time.monotonic()
        argv = await _resolve_argv(argv, opts, started)
        env_file, ctl_r, ctl_w, st_r, st_w = await proc._prepare_supervisor_files(
            opts.env, _prepare_windows_files_sync,
        )
        mine = {ctl_r, ctl_w, st_r, st_w}
        launcher_proc: asyncio.subprocess.Process | None = None
        handle: _WindowsHandle | None = None

        def close_fd(fd: int) -> None:
            if fd in mine:
                mine.discard(fd)
                with suppress(OSError):
                    os.close(fd)

        try:
            h_ctl, h_st, si = _windows_startup(ctl_r, st_w)
            full_argv = build_launcher_argv(kind, argv, opts, env_file=env_file, handles=(h_ctl, h_st))
            launcher_proc = await _spawn_launcher_proc(full_argv, opts, si, started)
            close_fd(ctl_r)
            close_fd(st_w)
            events: _EventQueue = asyncio.Queue()
            threading.Thread(target=_read_status, args=(st_r, asyncio.get_running_loop(), events),
                             daemon=True, name=f"winlaunch-status-{launcher_proc.pid}").start()
            mine.discard(st_r)
            handle = cls(kind, launcher_proc, ctl_w=ctl_w, events=events, started=started)
            mine.discard(ctl_w)
            handle._command = f"{argv[0].replace('\\', '/').rsplit('/', 1)[-1]} ({len(argv) - 1} arguments)"
            first = await _await_first_event(handle)
            await proc._pool_call(proc._unlink, env_file)
            env_file = None
            return await handle._finish_start(first)
        except BaseException:
            for fd in list(mine):
                close_fd(fd)
            await proc._finish_shielded(proc._abort_start(handle, env_file, launcher_proc))
            raise

    async def _finish_start(self, first: dict[str, Any] | None) -> _WindowsHandle:
        if first is not None and first.get("event") == "started":
            self._saw_started = True
            self.pid = int(first.get("pid") or 0)
            self._set_identity()
            return self
        if first is not None and first.get("event") == "result":
            self._result = first
        raise proc.SpawnFailed(await self.wait())

    def _set_identity(self) -> None:
        l_ctime = proc._psutil_ctime(self.launcher_pid)
        self.identity = {
            "platform": "windows", "supervisor_pid": self.launcher_pid, "supervisor_ctime": l_ctime,
            "launcher_pid": self.launcher_pid, "launcher_ctime": l_ctime,
            "tool_pid": self.pid, "tool_pgid": None, "tool_ctime": proc._psutil_ctime(self.pid), "boot_id": None,
        }

    async def wait(self) -> proc.Outcome:
        async with self._lock:
            if self._outcome is not None:
                return self._outcome
            code = await self._launcher_exit()
            await self._collect_result()
            await proc._pool_call(self._close_control)
            self._drain_events()
            self._outcome = self._to_outcome(code)
            return self._outcome

    async def _collect_result(self) -> None:
        while self._result is None and not self._drain_events():
            remaining = (self._exit_deadline or 0.0) - time.monotonic()
            if remaining <= 0 or self._giveup.is_set():
                break
            try:
                event = await asyncio.wait_for(self._events.get(), timeout=min(remaining, 0.2))
            except TimeoutError:
                continue
            self._take(event)
            if event is None:
                break

    def _take(self, event: dict[str, Any] | None) -> None:
        if event is not None and event.get("event") == "started":
            self._saw_started = True
        if event is not None and event.get("event") == "result" and self._result is None:
            self._result = event

    def _drain_events(self) -> bool:
        while self._result is None and not self._events.empty():
            event = self._events.get_nowait()
            self._take(event)
            if event is None:
                return True
        return self._result is not None

    async def _launcher_exit(self) -> int | None:
        waiter = asyncio.ensure_future(self._proc.wait())
        waiter.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        try:
            while self._proc.returncode is None and not waiter.done() and not self._giveup.is_set():
                await asyncio.wait({waiter}, timeout=0.2)
            if self._exit_deadline is None:
                self._exit_deadline = time.monotonic() + _STATUS_TOTAL_S
            while self._pipes_open():
                remaining = self._exit_deadline - time.monotonic()
                if remaining <= 0 or self._giveup.is_set():
                    self.release_pipes()
                    break
                await asyncio.sleep(min(remaining, 0.05))
            return self._proc.returncode
        finally:
            if not waiter.done():
                waiter.cancel()

    def _pipes_open(self) -> bool:
        t = getattr(self._proc, "_transport", None)
        return t is not None and not getattr(t, "_finished", False) and not t.is_closing()

    def _to_outcome(self, launcher_code: int | None) -> proc.Outcome:
        r = self._result
        if r is None:
            what = ("the outcome of the program cannot be confirmed" if self._saw_started
                    else "the program was not started")
            err = f"the launcher ended (exit code {launcher_code}) without a result; {what}: {self._command}"
            return proc.Outcome(reason=proc.LAUNCHER_LOST, exit_code=None, memory_measure="windows_job_commit",
                                wall_seconds=round(time.monotonic() - self._started, 3), error=err)
        return proc.Outcome(
            reason=str(r.get("reason")), exit_code=r.get("exit_code"), wall_seconds=float(r.get("wall_seconds") or 0.0),
            peak_memory_bytes=r.get("windows_job_commit_peak_bytes"), memory_measure="windows_job_commit",
            tree_cleared=r.get("tree_cleared"), error=r.get("error") or None, detail=r,
        )

    async def stop(self) -> proc.Outcome:
        """End the job tree within STOP_DEADLINE_S + _REAP_TIMEOUT_S."""
        if self._outcome is None and self._ctl_w is not None:
            await proc._pool_call(self._write_control)
        try:
            return await asyncio.wait_for(asyncio.shield(self.wait()), timeout=proc.STOP_DEADLINE_S)
        except TimeoutError:
            with suppress(ProcessLookupError, OSError):
                self._proc.kill()
        try:
            return await asyncio.wait_for(asyncio.shield(self.wait()), timeout=proc._REAP_TIMEOUT_S)
        except TimeoutError:
            self._giveup.set()
            self.release_pipes()
            return await self.wait()

    def _write_control(self) -> None:
        with self._ctl_lock:
            if self._ctl_w is not None:
                with suppress(OSError):
                    os.set_blocking(self._ctl_w, False)
                    os.write(self._ctl_w, b"cancel\n")

    def _close_control(self) -> None:
        with self._ctl_lock:
            fd, self._ctl_w = self._ctl_w, None
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)


async def spawn_windows(kind: proc.Kind, argv: list[str], opts: WindowsSpawnOptions) -> _WindowsHandle:
    """Spawn a process on Windows through ``winlaunch.py`` inside a Job Object."""
    return await _WindowsHandle.start(kind, argv, opts)

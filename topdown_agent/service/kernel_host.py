"""Long-lived sandboxed processes: the per-thread Python kernel.

`bash` spawns one sandbox per command, so nothing survives it — every step of
an exploration re-reads the file, re-parses it and re-fits the model. This
module keeps one Python interpreter alive per thread inside the *same* bwrap
sandbox `bash` uses (`sandbox.build_bwrap_argv`, same allow/deny lists, same
seccomp filter, same `/tmp`), so variables and the working directory carry
across calls while the filesystem boundary does not move.

Two things here are worth knowing before changing anything:

**The protocol runs over a file descriptor the executed code cannot reach.**
The child dups its stdout aside at startup and only writes framed JSON there;
fd 1 and fd 2 are then pointed at a temp file that has no name (unlinked or
O_TMPFILE on POSIX, delete-on-close on Windows, where an open file cannot be
unlinked). Anything the code
prints — including output from processes it spawns, which inherit fds and know
nothing about `sys.stdout` — lands in that file and is read back after the
call. Had the protocol shared fd 1, one `print` inside user code would have
corrupted the response stream.

**The process is a SESSION of `platform_layer.proc`** (design §3, §3.1): it
lives across calls, and cancelling or timing out a call ends the whole
session — the tree is killed and the next call starts a new interpreter.

**Killing our child kills everything it started.** The sandbox runs with
`--unshare-pid`, so the command is PID 1 of its own namespace and bwrap is its
parent; `--die-with-parent` makes bwrap SIGKILL that init when bwrap itself
dies, and the namespace takes the rest of the tree with it. Verified against a
grandchild sleeper (`tests/service/test_kernel_host.py`), which is the case
that matters: a timed-out `subprocess.Popen` must not outlive the call.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import sys
import time
from contextlib import suppress
from dataclasses import dataclass

from topdown_agent.platform_layer import IS_WINDOWS, proc, process_ops
from topdown_agent.service import gitbash
from topdown_agent.service.limits import (
    ResourceLimits,
    build_prlimit_prefix,
    prlimit_available,
    resolve_limits,
)
from topdown_agent.service.sandbox import (
    DEFAULT_DENY_WRITE,
    SandboxConfigError,
    SandboxUnavailable,
    build_bwrap_argv,
    build_direct_argv,
    check_sandbox,
    default_deny_read,
    fresh_proc_mountable,
    is_desktop,
    lease_mount_points,
    lease_tmp_mount_points,
    network_allowed,
    plan_with_mount_cleanup,
    pin_demo_mounts,
    spawn_args,
    package_dir,
    session_package_dir,
    prepare_empty_dir,
    prepare_demo_package_dir,
    require_demo_writable_mounts,
    release_mount_points,
    shell_writable_mounts,
    thread_workspace_root,
    validate_demo_mount_plan,
)

logger = logging.getLogger(__name__)

#: One call's wall-clock budget. Same number as `bash`'s: the kernel is the
#: interactive sibling of that tool, and a call that needs longer belongs in a
#: script task (`run_workflow`), which has hours and keeps its provenance.
DEFAULT_EXEC_TIMEOUT_S = 120
MAX_EXEC_TIMEOUT_S = 600


def _timeout_bounds_message(timeout_s: int) -> str:
    return (
        f"timeout_s ({timeout_s}s) must be between 1 and {MAX_EXEC_TIMEOUT_S}s; "
        "use bash or run_workflow for longer computations."
    )
#: How long a kernel may sit unused before it is reclaimed. A kernel is an idle
#: process plus whatever the agent left in memory; an abandoned thread should
#: not hold either overnight.
KERNEL_IDLE_SECONDS = 3600
#: Starting an interpreter under bwrap takes well under a second; this ceiling
#: only has to be larger than a loaded machine's worst case.
START_TIMEOUT_S = 60
#: Upper bound on what one call may send back over the pipe. Beyond it the
#: child sends head and tail and reports the true size, so a runaway loop costs
#: a bounded transfer instead of the interpreter's whole memory.
MAX_TRANSFER_CHARS = 1_000_000
#: asyncio's StreamReader defaults to a 64 KiB line limit, and one response is
#: a single line; JSON escaping can expand control bytes sixfold.
_STREAM_LIMIT = 16 * 1024 * 1024
_REAP_TIMEOUT_S = 10

#: CPU seconds are cumulative over the *session*, not one call, so the bash
#: tool's 600 would kill a kernel that did ten minutes of honest numeric work
#: spread over an afternoon. Runaway loops are caught by the per-call wall
#: clock above; this is the backstop behind it. Memory is carried for parity
#: with the runner's config shape and is NOT enforced here — same as `bash`,
#: which has no RSS watchdog either (see the report).
KERNEL_LIMITS_DEFAULT = {"cpu_seconds": 3600, "fsize_gb": 8, "rss_percent": 50}


_WINDOWS_KERNEL_LIMITS = {"rss_percent": KERNEL_LIMITS_DEFAULT["rss_percent"]}


class SandboxSpawnError(RuntimeError):
    """The sandbox could not be built or started. Message is user-facing."""


# ── the program that runs inside the sandbox ────────────────────────────────
# Sent base64-encoded so no quoting rule of the shell in between can touch it
# (`build_bwrap_argv` hands the command to `bash -c`). `exec` replaces that
# shell, keeping the process tree one level shallower and signals direct.

_BOOTSTRAP = r'''
import ast, json, os, sys, tempfile, time, traceback

_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000000

# The response channel: a dup of the original stdout. Everything the user's
# code prints goes to the temp file that replaces fds 1 and 2 below, so no
# amount of printing can interleave with a response.
_proto = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
# Unnamed: nothing to clean up, nothing for anyone else to read. Not
# mkstemp + unlink: Windows cannot unlink a file that is open; there
# TemporaryFile is delete-on-close, and 1 and 2 keep it open.
_tmp = tempfile.TemporaryFile(prefix=".kernel-")
os.dup2(_tmp.fileno(), 1)
os.dup2(_tmp.fileno(), 2)
_tmp.close()

_globals = {"__name__": "__main__", "__doc__": None}


def _send(obj):
    _proto.write(json.dumps(obj) + "\n")
    _proto.flush()


def _take_output():
    """Everything written to fd 1/2 since the last call, head+tail capped."""
    sys.stdout.flush()
    sys.stderr.flush()
    size = os.lseek(1, 0, os.SEEK_END)
    truncated = size > _LIMIT
    if not truncated:
        os.lseek(1, 0, os.SEEK_SET)
        raw = os.read(1, size) if size else b""
    else:
        half = _LIMIT // 2
        os.lseek(1, 0, os.SEEK_SET)
        head = os.read(1, half)
        os.lseek(1, size - half, os.SEEK_SET)
        tail = os.read(1, half)
        raw = head + ("\n... [%d characters omitted] ...\n" % (size - 2 * half)).encode() + tail
    os.ftruncate(1, 0)
    os.lseek(1, 0, os.SEEK_SET)
    return raw.decode("utf-8", "replace"), size, truncated


def _run_user_code(code):
    """Exec the block; eval a trailing expression so its value comes back."""
    tree = ast.parse(code, "<kernel>", "exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
        if tree.body:
            exec(compile(tree, "<kernel>", "exec"), _globals)
        return eval(compile(ast.Expression(last.value), "<kernel>", "eval"), _globals)
    exec(compile(tree, "<kernel>", "exec"), _globals)
    return None


def _format_error(exc):
    """The user's frames only — ours would just be noise they cannot act on."""
    parts = traceback.format_exception(type(exc), exc, exc.__traceback__)
    kept = [p for p in parts[1:] if 'File "<string>"' not in p]
    return "".join(parts[:1] + kept)


_send({"event": "ready", "pid": os.getpid(), "cwd": os.getcwd()})

while True:
    line = sys.stdin.readline()
    if not line:
        break
    try:
        request = json.loads(line)
    except ValueError:
        continue
    started = time.monotonic()
    value = error = None
    try:
        value = _run_user_code(request.get("code") or "")
    except SystemExit as exc:
        # Contained on purpose: `sys.exit()` inside an exploration should end
        # that snippet, not throw away every variable in the session.
        error = "SystemExit: %r — the kernel did not exit; variables are kept" % (exc.code,)
    except BaseException as exc:
        error = _format_error(exc)
    output, size, truncated = _take_output()
    _send({
        "event": "result",
        "output": output,
        "output_bytes": size,
        "truncated": truncated,
        "value": None if value is None else repr(value),
        "error": error,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "cwd": os.getcwd(),
    })
'''


def _bootstrap_code() -> str:
    encoded = base64.b64encode(_BOOTSTRAP.encode("utf-8")).decode("ascii")
    return f"import base64;exec(base64.b64decode('{encoded}'))"


def _bootstrap_command() -> str:
    # base64's alphabet has no shell metacharacter, so the double quotes hold.
    return f'exec python3 -u -c "{_bootstrap_code()}" {MAX_TRANSFER_CHARS}'


def runtime_python() -> str:
    """The interpreter that runs the session on Windows: the runtime's own, by absolute path.

    The base interpreter, not the venv's python.exe: that one is only a forwarder
    and would sit between the launcher's job and the interpreter that does the work.
    """
    return getattr(sys, "_base_executable", None) or sys.executable


def kernel_problem() -> str | None:
    """Why the python_kernel tool cannot run here, or None. Only Windows launches the interpreter itself."""
    if not IS_WINDOWS:
        return None
    exe = runtime_python()
    return None if os.path.isfile(exe) else f"the runtime's python.exe is missing: {exe}"


def venv_python_dir() -> str:
    """The directory of the interpreter the backend itself runs: the venv that holds the
    runtime's packages (the bundle puts only python.exe there)."""
    return os.path.dirname(sys.executable)


def _windows_argv(workspace: str) -> tuple[list[str], dict[str, str]]:
    """The kernel on Windows: argv and environment, no shell in between.

    The base interpreter is told which venv it serves the way multiprocessing
    does it, through ``__PYVENV_LAUNCHER__``, so the venv's packages are found.
    """
    base = runtime_python()
    env = gitbash.windows_env(cwd=workspace, path_dirs=[venv_python_dir()])
    if os.path.normcase(base) != os.path.normcase(sys.executable):
        env["__PYVENV_LAUNCHER__"] = sys.executable
    return [base, "-u", "-c", _bootstrap_code(), str(MAX_TRANSFER_CHARS)], env


# ── sandbox plumbing ────────────────────────────────────────────────────────


async def build_sandbox_argv(
    command: str,
    *,
    workspace: str,
    limits_key: str,
    limits_default: dict,
    thread_id: str | None = None,
) -> tuple[list[str], list[str]]:
    """argv and host mount points for one long-lived sandboxed process.

    Mirrors what `agent.tools.bash_ops.run_sandboxed` sets up for a one-shot
    command — the same writable roots, deny lists, thread mask, package dir and
    `/tmp`. The two tools must not have different boundaries, or the safer one
    is only ever a detour.

    The mount points must be computed here, before the process runs: afterwards
    the directories bwrap created are indistinguishable from the ones the
    session itself made.

    In the `desktop` profile there is no bwrap and therefore no mount points to
    claim: the list comes back empty and the caller's release path is a no-op.
    """
    from topdown_agent.service.sandbox import require_demo_execution_plan

    try:
        demo_plan = require_demo_execution_plan(workspace)
    except SandboxConfigError as exc:
        raise SandboxSpawnError(str(exc)) from exc
    if is_desktop():
        if demo_plan:
            raise SandboxSpawnError("a demo-approved command requires the sandbox")
        argv = build_direct_argv(command=command, cwd=workspace)
        return await _with_limits(argv, limits_key, limits_default), []

    try:
        bwrap = await asyncio.to_thread(check_sandbox)
    except SandboxUnavailable as exc:
        raise SandboxSpawnError(str(exc)) from exc

    try:
        empty_dir = await prepare_empty_dir()
        allow_write, tmp_dir, pkg_dir = await asyncio.to_thread(
            shell_writable_mounts, workspace, package_dir(), session_package_dir, thread_id=thread_id)
        await asyncio.to_thread(require_demo_writable_mounts, workspace, allow_write, tmp_dir, pkg_dir)
        if demo_plan:
            await asyncio.to_thread(validate_demo_mount_plan, demo_plan, workspace,
                                    package_dir(), session_package_dir, thread_id=thread_id)
            workspace = demo_plan["workspace"]
            allow_write, tmp_dir, pkg_dir = (demo_plan["allow_write"], demo_plan["tmp_dir"],
                                            demo_plan["package_dir"])
        if pkg_dir is not None:
            if demo_plan:
                await asyncio.to_thread(prepare_demo_package_dir, demo_plan)
            else:
                await asyncio.to_thread(os.makedirs, pkg_dir, exist_ok=True)
                await asyncio.to_thread(
                    os.makedirs, os.path.join(pkg_dir, "R"), exist_ok=True)
    except (SandboxConfigError, OSError) as exc:
        raise SandboxSpawnError(f"cannot prepare the sandbox directories: {exc}") from exc

    deny_write = list(DEFAULT_DENY_WRITE)

    def _plan() -> tuple[list[str], list[str]]:
        if demo_plan and is_desktop():
            raise SandboxConfigError("a demo-approved command requires the sandbox")
        require_demo_writable_mounts(workspace, allow_write, tmp_dir, pkg_dir)
        mount_points = lease_mount_points(
            allow_write=allow_write, deny_write=deny_write, package_dir=pkg_dir,
            tmp_dir=tmp_dir,
        )
        try:
            if demo_plan:
                validate_demo_mount_plan(demo_plan, workspace, package_dir(), session_package_dir, thread_id=thread_id)
                mount_points = pin_demo_mounts(demo_plan, mount_points)
            argv = build_bwrap_argv(
                bwrap=bwrap,
                command=command,
                allow_write=allow_write,
                deny_read=default_deny_read(),
                deny_write=deny_write,
                cwd=workspace,
                unshare_pid=True,
                fresh_proc=fresh_proc_mountable(bwrap),
                allow_network=network_allowed(),
                package_dir=pkg_dir,
                empty_dir=empty_dir,
                tmp_dir=tmp_dir,
                thread_workspace_root=thread_workspace_root(),
                **({"bind_fds": mount_points.fds} if demo_plan else {}),
            )
            if demo_plan:
                validate_demo_mount_plan(demo_plan, workspace, package_dir(), session_package_dir, thread_id=thread_id)
            lease_tmp_mount_points(mount_points, argv, tmp_dir=tmp_dir, allow_write=allow_write, package_dir=pkg_dir)
        except BaseException:
            release_mount_points(mount_points)
            raise
        return argv, mount_points

    try:
        argv, mount_points = await plan_with_mount_cleanup(_plan)
    except (SandboxConfigError, OSError) as exc:
        raise SandboxSpawnError(str(exc)) from exc

    try:
        return await _with_limits(argv, limits_key, limits_default), mount_points
    except BaseException:
        await asyncio.to_thread(release_mount_points, mount_points)
        raise


async def _with_limits(argv: list[str], limits_key: str, limits_default: dict) -> list[str]:
    """Prefix the resource quotas, in either profile.

    They are not part of the sandbox — prlimit bounds CPU and file size for a
    process however it was started, and a runaway loop on the user's own desktop
    is still a runaway loop.
    """
    if await asyncio.to_thread(prlimit_available):
        limits = resolve_limits(limits_key, limits_default, None)
        return build_prlimit_prefix(limits) + argv
    return argv


async def kill_process_tree(proc) -> None:
    """SIGKILL a sandboxed process and everything it started.

    Both halves earn their place: the process group covers anything that
    escaped before bwrap took over (the `prlimit` and `sh` links in the chain),
    and killing our direct child is what tears down the PID namespace holding
    the sandboxed tree.
    """
    if proc is None or proc.returncode is not None:
        return
    process_ops.kill_process_group(proc.pid)
    with suppress(ProcessLookupError):
        proc.kill()
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_REAP_TIMEOUT_S)


# ── the kernel ──────────────────────────────────────────────────────────────


@dataclass
class ExecResult:
    """One `execute` call's outcome, already decoded from the wire protocol."""

    ok: bool
    output: str = ""
    output_bytes: int = 0
    truncated: bool = False
    value: str | None = None
    error: str | None = None
    duration_ms: int = 0
    cwd: str = ""
    restarted: bool = False
    timed_out: bool = False


class PythonKernel:
    """One interpreter, alive across calls, rooted at one workspace."""

    def __init__(self, workspace: str, *, exec_timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
                 thread_id: str | None = None):
        if exec_timeout_s <= 0 or exec_timeout_s > MAX_EXEC_TIMEOUT_S:
            raise ValueError(_timeout_bounds_message(exec_timeout_s))
        self.workspace = workspace
        self.exec_timeout_s = exec_timeout_s
        self.thread_id = thread_id
        self.last_used = time.monotonic()
        self.started_at: float | None = None
        self.exec_count = 0
        self.closed = False
        self._proc: proc.ProcessHandle | None = None
        self._mount_points: list[str] = []
        self._lock = asyncio.Lock()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def execute(self, code: str, *, timeout_s: int | None = None) -> ExecResult:
        """Run *code* in the session; restarts a dead kernel and never raises."""
        limit = self.exec_timeout_s if timeout_s is None else timeout_s
        if limit <= 0 or limit > MAX_EXEC_TIMEOUT_S:
            return ExecResult(ok=False, error=_timeout_bounds_message(limit))
        async with self._lock:
            restarted = False
            if not self.alive:
                try:
                    await self._start()
                except SandboxSpawnError as exc:
                    return ExecResult(ok=False, error=str(exc), restarted=True)
                restarted = True
            self.last_used = time.monotonic()
            self.exec_count += 1
            started = time.monotonic()
            try:
                self._proc.stdin.write((json.dumps({"code": code}) + "\n").encode())
                await self._proc.stdin.drain()
                line = await asyncio.wait_for(
                    self._proc.stdout.readline(), timeout=limit)
            except asyncio.CancelledError:
                # Cancelling a call resets the session (design §3.1): the code
                # may still be running, and nothing short of ending the tree
                # stops it. The next call starts a new kernel (restarted).
                await self._kill()
                raise
            except asyncio.TimeoutError:
                await self._kill()
                return ExecResult(
                    ok=False, restarted=restarted, timed_out=True,
                    duration_ms=int((time.monotonic() - started) * 1000),
                    error=(f"execution exceeded {limit}s; the whole process tree was "
                           "killed and every variable in the kernel is lost. The next "
                           "call starts a new kernel."),
                )
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                await self._kill()
                return ExecResult(ok=False, restarted=restarted,
                                  error=f"the kernel process is no longer available: {exc}")
            if not line:
                await self._kill()
                return ExecResult(
                    ok=False, restarted=restarted,
                    error=("the kernel process exited unexpectedly (a resource limit "
                           "may have been hit); variables are lost."))
            try:
                message = json.loads(line)
            except ValueError:
                await self._kill()
                return ExecResult(ok=False, restarted=restarted,
                                  error="the kernel returned an unparsable response; it has been reset.")
            self.last_used = time.monotonic()
            return ExecResult(
                ok=message.get("error") is None,
                output=message.get("output") or "",
                output_bytes=int(message.get("output_bytes") or 0),
                truncated=bool(message.get("truncated")),
                value=message.get("value"),
                error=message.get("error"),
                duration_ms=int(message.get("duration_ms") or 0),
                cwd=message.get("cwd") or "",
                restarted=restarted,
            )

    async def reset(self) -> None:
        """Throw the interpreter away. The next call starts a fresh one."""
        async with self._lock:
            await self._kill()

    async def close(self) -> None:
        """Stop the interpreter and undo what bwrap left in the workspace."""
        async with self._lock:
            await self._kill()
            self.closed = True

    # ── internals ───────────────────────────────────────────────────────────

    async def _launch_args(self) -> tuple[list[str], dict[str, str], ResourceLimits | None, list[str]]:
        """argv, environment, limits and host mount points of the kernel process on this platform."""
        if IS_WINDOWS:
            if (why := kernel_problem()) is not None:
                raise SandboxSpawnError(why)
            argv, env = _windows_argv(self.workspace)
            # Memory only, as on POSIX: CPU seconds of the Job are summed over every
            # thread, which would end a multi-threaded numpy session early.
            return argv, env, resolve_limits("python_kernel", _WINDOWS_KERNEL_LIMITS, None), []
        argv, mount_points = await build_sandbox_argv(
            _bootstrap_command(), workspace=self.workspace,
            limits_key="python_kernel", limits_default=KERNEL_LIMITS_DEFAULT,
            thread_id=self.thread_id,
        )
        try:
            argv, spawn_env = spawn_args(argv)
        except OSError as exc:
            await asyncio.to_thread(release_mount_points, mount_points)
            raise SandboxSpawnError(f"cannot start the kernel process: {exc}") from exc
        return argv, dict(os.environ) if spawn_env is None else spawn_env, None, mount_points

    async def _start(self) -> None:
        argv, env, limits, mount_points = await self._launch_args()
        try:
            # A SESSION: its own process group (job on Windows), so a timeout
            # can take the tree down without touching anything else here.
            handle = await proc.spawn(
                proc.Kind.SESSION, argv, env=env,
                cwd=self.workspace, limits=limits,
                stdin=proc.PIPE, stdout=proc.PIPE, stderr=proc.DEVNULL,
                limit=_STREAM_LIMIT,
            )
        except OSError as exc:
            await asyncio.to_thread(release_mount_points, mount_points)
            raise SandboxSpawnError(f"cannot start the kernel process: {exc}") from exc

        self._proc = handle
        self._mount_points = mount_points
        try:
            hello = await asyncio.wait_for(handle.stdout.readline(), START_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self._kill()
            raise SandboxSpawnError("the kernel timed out while starting") from None
        if not hello:
            # bwrap refuses on stderr, which we discard; its exit code is all
            # that is left and it is what the message has to carry.
            await self._kill()
            raise SandboxSpawnError(
                f"the kernel could not start: the runtime's python.exe exited with code {handle.returncode}"
                if IS_WINDOWS else
                f"the kernel could not start inside the sandbox (bwrap exit code {handle.returncode})")
        self.started_at = time.monotonic()
        self.closed = False

    async def _kill(self) -> None:
        handle, self._proc = self._proc, None
        if handle is not None:
            # A SESSION's stop: SIGKILL the group and the child, then reap
            # (the kernel's own kill_process_tree, moved into proc); on
            # Windows the job ends, the whole tree with it.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(handle.stop()),
                                       timeout=proc.STOP_DEADLINE_S + _REAP_TIMEOUT_S)
        if handle is not None and handle.stdin is not None:
            with suppress(OSError, RuntimeError):
                handle.stdin.close()
        if self._mount_points:
            # bwrap writes its bind mount points through to the real workspace;
            # left alone the empty `.git` it creates makes every host-side git
            # command in that directory report "not a git repository".
            points, self._mount_points = self._mount_points, []
            await asyncio.to_thread(release_mount_points, points)


# ── per-thread registry ─────────────────────────────────────────────────────

_kernels: dict[str, PythonKernel] = {}
_registry_lock = asyncio.Lock()


async def get_kernel(thread_id: str, workspace: str) -> PythonKernel:
    """The kernel for *thread_id*, created on first use.

    A thread whose workspace changed gets a fresh kernel: the old one's cwd,
    open files and sandbox all point at the previous root, and silently
    carrying them over would make `open('data.csv')` read someone else's file.
    """
    async with _registry_lock:
        await _reclaim_idle(keep=thread_id)
        existing = _kernels.get(thread_id)
        if existing is not None and existing.workspace == workspace:
            return existing
        if existing is not None:
            await existing.close()
        kernel = PythonKernel(workspace, thread_id=thread_id)
        _kernels[thread_id] = kernel
        return kernel


async def drop_kernel(thread_id: str) -> None:
    """Stop and forget one thread's kernel."""
    async with _registry_lock:
        kernel = _kernels.pop(thread_id, None)
    if kernel is not None:
        await kernel.close()


async def shutdown_all() -> None:
    """Stop every kernel (test teardown, server shutdown)."""
    async with _registry_lock:
        kernels = list(_kernels.values())
        _kernels.clear()
    for kernel in kernels:
        await kernel.close()


async def _reclaim_idle(*, keep: str) -> None:
    now = time.monotonic()
    for thread_id, kernel in list(_kernels.items()):
        if thread_id == keep:
            continue
        if now - kernel.last_used >= KERNEL_IDLE_SECONDS:
            _kernels.pop(thread_id, None)
            await kernel.close()

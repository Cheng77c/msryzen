"""Subprocess launch, sandbox/Wine environment preparation, and receipt gating."""
from __future__ import annotations

import asyncio
import errno
import logging
import os
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from topdown_agent import platform_layer, wine_display
from topdown_agent.platform_layer import bwrap_probe, proc, process_ops
from topdown_agent.runtime import run_records, task_lifecycle

from .. import beneath_io, stepplan, toolsandbox, trust
from ..limits import resolve_limits
from ..models import ToolResult, ToolServiceConfig
from ..specs import ToolSpec
from . import results
from .context import RunContext, _inventory_thread, _publish_identity

_RECEIPT_GATE_WAIT_S = 120.0
# Enough for a structured-error line; a longer one is cut and reads as a plain failure.
_STDERR_TAIL_BYTES = 64 * 1024


def _pid_alive(pid: int) -> bool:
    """Check if a process is still running without reaping it."""
    return process_ops.pid_alive(pid)


def _tool_env(config: ToolServiceConfig, spec: ToolSpec | None = None) -> dict[str, str]:
    """The environment every tool starts with: the service's own plus [env],
    plus DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 for a spec that asks for it
    (``ToolSpec.invariant_globalization``).
    """
    env = os.environ.copy()
    env.update(config.env)
    if spec is not None and spec.invariant_globalization:
        env["DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"] = "1"
    return platform_layer.with_windows_runtime_path(env)


def _env_for_program(argv: list[str], env: dict[str, str]) -> dict[str, str]:
    """The environment for one program: ``env`` less what breaks that program.

    Wine 9.0 corrupts its heap at startup whenever TMPDIR is set, whatever its
    value (SIGABRT "free(): invalid pointer" or SIGSEGV; even `wine cmd /c ver`),
    and the in-tree wine tools run unsandboxed on the backend's own
    environment — a backend started with TMPDIR makes all of them fail. The
    sandboxes already leave TMPDIR out.
    """
    if not argv or not wine_display.is_wine(argv[0]):
        return env
    return {k: v for k, v in env.items() if k != "TMPDIR"}


def _ensure_step_run_dir(output_root: Path, workspace_root: str | Path | None = None) -> Path:
    with beneath_io.anchor_scope(workspace_root):
        beneath_io.ensure_root_dir(output_root)
        beneath_io.mkdir_p(output_root, run_records.RUN_SUBDIR)
    return output_root / run_records.RUN_SUBDIR


async def _step_result_path(
    output_root: Path, run_id: Any, step_no: int, workspace_root: str | Path | None = None,
) -> Path:
    """Where the launcher or supervisor records how this step's tree ended:
    ``<node>/.run/proc-<run id>-<step>.json``. The directory is made here, before the
    spawn (the launcher does not make it)."""
    name = f"proc-{run_id or 'run'}-{step_no}.json"
    if len(beneath_io.split_rel(name)) != 1:
        raise beneath_io.BeneathPathError(f"unsafe step result filename: {name}")
    run_dir = await asyncio.to_thread(_ensure_step_run_dir, output_root, workspace_root)
    return run_dir / name


class _PtyReaderProtocol(asyncio.StreamReaderProtocol):
    """StreamReaderProtocol for a PTY master: the EIO a master read gets once every
    slave end is closed is the end of the output, not an error.

    asyncio hands that EIO to ``connection_lost`` and the reader stores it as its
    exception; ``StreamReader.read()`` raises a stored exception BEFORE it looks at
    the buffer, so whatever the pump had not yet read — a crashing .NET tool's whole
    stack trace — was thrown away."""

    def connection_lost(self, exc: BaseException | None) -> None:
        if isinstance(exc, OSError) and exc.errno == errno.EIO:
            exc = None
        super().connection_lost(exc)


async def _spawn_retrying(*args: Any, **kwargs: Any) -> proc.ProcessHandle:
    """``proc.spawn``, once more when it failed with EBADF before any process existed (a
    descriptor of the start-up was invalid: proof that nothing ran). Any other failure,
    and a second EBADF, goes up as it is."""
    try:
        return await proc.spawn(*args, **kwargs)
    except OSError as exc:
        if not proc.not_started_ebadf(exc):
            raise
        logging.getLogger(__name__).warning(
            "spawn failed with EBADF before the process started; retrying once: %s", exc)
        return await proc.spawn(*args, **kwargs)


async def _spawn_step(
    argv: list[str], *, cwd: str, env: dict[str, str], use_pty: bool,
    limits: Any,
    config: ToolServiceConfig, result_path: Path | None = None, graceful_exit: bool = False,
    sandbox_status_token: str | None = None, split_stderr: bool = False,
) -> tuple[proc.ProcessHandle, Any, Callable[[], None]]:
    """Start one program of a run as a TASK and return (handle, output reader, cleanup).

    Everything that bounds it — its own process group, the rlimits,
    the tree-RSS watchdog, the wall clock, ending the tree — is
    ``platform_layer.proc``'s; ``kill_grace_seconds`` and ``heartbeat_interval``
    are the grace before SIGKILL and the RSS poll, as they always were.

    PIPE path (use_pty=False): the cheap default — stdout=PIPE, stderr→stdout
    (``split_stderr``: its own pipe ``handle.stderr``, on either path), stdin inherited.

    PTY path (use_pty=True): stdout+stderr point at a pseudo-terminal
    slave so programs that only line-flush when stdout ``isatty()`` (the
    .NET/wine tools and C++ iostream tools) flush per line
    instead of block-buffering until exit. We read the master end via a
    StreamReader; ``cleanup()`` closes the master transport.
    """
    common: dict[str, Any] = dict(
        env=env, cwd=cwd, limits=limits, result_path=result_path,
        kill_grace_seconds=config.kill_grace_seconds,
        rss_poll_seconds=config.heartbeat_interval,
        **({"graceful_exit": True} if graceful_exit else {}),
        **({"sandbox_status_token": sandbox_status_token} if sandbox_status_token else {}))
    if not use_pty:
        handle = await _spawn_retrying(proc.Kind.TASK, argv, stdin=None,
                                  stdout=proc.PIPE, stderr=proc.PIPE if split_stderr else proc.STDOUT, **common)
        return handle, handle.stdout, (lambda: None)

    master_fd, slave_fd = process_ops.open_pty(raw_output=True)
    try:
        handle = await _spawn_retrying(proc.Kind.TASK, argv, stdin=proc.DEVNULL,
                                  stdout=slave_fd, stderr=proc.PIPE if split_stderr else slave_fd, **common)
    except BaseException:
        os.close(master_fd)
        os.close(slave_fd)
        raise
    os.close(slave_fd)  # child holds its own dup; parent only reads the master
    loop = asyncio.get_event_loop()
    reader = asyncio.StreamReader()
    proto = _PtyReaderProtocol(reader)
    transport, _ = await loop.connect_read_pipe(
        lambda: proto, os.fdopen(master_fd, "rb", 0)
    )

    def _cleanup() -> None:
        with suppress(Exception):
            transport.close()

    return handle, reader, _cleanup


async def _drain(reader: Any) -> None:
    with suppress(Exception):
        while await reader.read(65536):
            pass


async def _stop(handle: proc.ProcessHandle, reader: Any, grace_seconds: float) -> None:
    """End one step's whole tree, reading its output meanwhile.

    asyncio reaps a child only once its pipes are closed, and a pipe nobody
    reads stops being read — so a tree killed mid-burst would never be reaped
    without the drain. Bounded, as the old SIGTERM/SIGKILL wait was. While the backend
    stops, it waits a short grace only, so the run's result is recorded before the stores
    close; the end of the tree goes on unwatched.
    """
    if handle.stdin is not None:
        with suppress(Exception):
            handle.stdin.close()
    drain = asyncio.ensure_future(_drain(reader)) if reader is not None else None
    try:
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(handle.stop()), timeout=(
                task_lifecycle.SHUTDOWN_STOP_SECONDS if task_lifecycle.shutting_down()
                else grace_seconds + proc.STOP_DEADLINE_S))
    finally:
        if drain is not None:
            drain.cancel()


async def _receipt_committed(gate: asyncio.Event,
                             cancel_requested: asyncio.Event | None) -> Literal["ok", "cancel", "timeout"]:
    """Wait until the caller has committed the receipt token (gate set): "ok". A cancel
    arriving first is "cancel", the wait running out "timeout"; either way the
    program must not start."""
    if gate.is_set():
        return "ok"
    waits = [asyncio.ensure_future(gate.wait())]
    if cancel_requested is not None:
        waits.append(asyncio.ensure_future(cancel_requested.wait()))
    try:
        await asyncio.wait(waits, timeout=_RECEIPT_GATE_WAIT_S, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for w in waits:
            w.cancel()
    if cancel_requested is not None and cancel_requested.is_set():
        return "cancel"
    return "ok" if gate.is_set() else "timeout"


@dataclass(slots=True)
class PreparedLaunch:
    """Resolved argv, environment, and runtime flags for launching a step."""

    argv: list[str]
    step_env: dict[str, str]
    is_wine: bool
    display_state: str
    error: ToolResult | None = None


async def configure_runtime(ctx: RunContext) -> None:
    """Resolve resource limits, sandbox isolation, network access, and Wine runtime."""
    spec = ctx.cfg.spec
    cfg = ctx.cfg.config
    ctx.limits = resolve_limits(
        spec.name, cfg.limits_default, cfg.tool_limits,
        cores=(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
               else os.cpu_count() or 1),
    )
    want_sandbox, _ = await _inventory_thread(toolsandbox.should_sandbox, spec)
    is_wrapper = toolsandbox.is_wrapper_pack(spec)
    if not want_sandbox and is_wrapper:
        ok, _ = await _inventory_thread(toolsandbox.script_sandbox_status)
        want_sandbox = ok
    ctx.want_sandbox = want_sandbox
    ctx.execution["sandbox"] = "bwrap" if want_sandbox else "none"
    ctx.bridged = want_sandbox and spec.network and toolsandbox.network_allowed() and not is_wrapper
    ctx.execution["network"] = ("proxied" if ctx.bridged else "off") if want_sandbox else "host"
    if want_sandbox:
        # The sandbox clears the environment itself; passing the service's own env alongside puts it back.
        ctx.env = {"PATH": ctx.env.get("PATH", "/usr/bin:/bin")}
    elif is_wrapper:
        from ..executors import script_support

        ctx.env = script_support.wrapper_script_env(ctx.env)
    ctx.declared_wine = toolsandbox.wine_runtime(spec)


async def wait_receipt_gate(ctx: RunContext) -> ToolResult | None:
    """Block before spawning until the registration receipt token has committed."""
    gate = ctx.cfg.receipt_gate
    if gate is None:
        return None
    gate_state = await _receipt_committed(gate, ctx.cfg.cancel_requested)
    if gate_state == "timeout":
        return results.from_ctx(
            ctx, "failed", error_code="RECEIPT_GATE_TIMEOUT",
            error_message=(
                f"{ctx.cfg.spec.name} 未启动：运行登记在 {int(_RECEIPT_GATE_WAIT_S)} 秒内"
                "没有完成，工具没有被拉起"
            ),
        )
    if gate_state != "ok":
        return await results.cancelled(ctx)
    return None


def _prepare_wine(
    ctx: RunContext, argv: list[str], step_env: dict[str, str],
) -> tuple[list[str], dict[str, str], str]:
    if ctx.want_sandbox:
        display_state = "Xvfb" if toolsandbox.display_launcher() else "none"
    else:
        argv, step_env, display_state = wine_display.wrap(argv, step_env)
        if len(ctx.plan.steps) == 1:
            ctx.execution["argv"] = list(argv)
    ctx.execution["display_environment"] = display_state
    if display_state == "none" and wine_display.MISSING_DISPLAY_WARNING not in ctx.display_warnings:
        ctx.display_warnings.append(wine_display.MISSING_DISPLAY_WARNING)
    return argv, step_env, display_state


def _wrapper_sandbox_scope(ctx: RunContext) -> tuple[Path | None, tuple[str, ...], bool]:
    return toolsandbox.resolve_wrapper_sandbox_scope(
        ctx.cfg.spec, ctx.runtime_params.get("_workspace_root"), extra_ro=ctx.cfg.extra_ro,
    )


def _wrapper_sandbox_inputs(ctx: RunContext) -> tuple[Path, ...]:
    from ..executors import script as wrapper_exec

    return wrapper_exec.wrapper_sandbox_inputs(
        ctx.cfg.spec, ctx.prepared_inputs, ctx.runtime_params, ctx.cfg.output_root,
    )


def _sandbox_error_result(ctx: RunContext, code: str | None, message: str | None) -> ToolResult:
    spec = ctx.cfg.spec
    detail = message or ""
    if code == "TOOL_LOCATION_REFUSED":
        return results.from_ctx(
            ctx, "failed", error_code="TOOL_LOCATION_REFUSED",
            error_message=f"{spec.name} 未启动：工具程序位于沙箱不允许的目录，不能在沙箱中运行（{detail}）",
        )
    if code == "SANDBOX_CONFIG_ERROR":
        return results.from_ctx(
            ctx, "failed", error_code="SANDBOX_CONFIG_ERROR",
            error_message=f"{spec.name} could not start safely: {detail}",
        )
    return results.from_ctx(
        ctx, "failed", error_code="SANDBOX_UNAVAILABLE",
        error_message=detail or toolsandbox.script_sandbox_unavailable_message(),
    )


async def _sandbox_argv(ctx: RunContext, argv: list[str], is_wine: bool) -> tuple[list[str], ToolResult | None]:
    from ..sandbox import SandboxConfigError

    spec = ctx.cfg.spec
    workspace_root = ctx.runtime_params.get("_workspace_root")
    if toolsandbox.is_wrapper_pack(spec):
        pack_root, extra_ro, use_picked = _wrapper_sandbox_scope(ctx)
        binary = str(ctx.runtime_params.get("binary_path") or "") or (argv[0] if argv else None)
        launcher = toolsandbox.resolve_wrapper_launcher(spec, ctx.runtime_params)
        plan = await _inventory_thread(
            toolsandbox.prepare_script_sandbox,
            toolsandbox.ScriptSandboxRequest(
                command=argv,
                origin=spec.origin,
                output_root=ctx.cfg.output_root,
                inputs=_wrapper_sandbox_inputs(ctx),
                extra_ro=extra_ro,
                pack_root=pack_root,
                workspace_root=workspace_root,
                binary=binary,
                launcher=launcher,
                use_picked_pack_scope=use_picked,
            ),
        )
        if plan.argv is None:
            return argv, _sandbox_error_result(ctx, plan.error_code, plan.error_message)
        wrapped = plan.argv
        if plan.sandboxed and spec.invariant_globalization:
            wrapped = toolsandbox.inject_bwrap_env(wrapped, {"DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1"})
        return wrapped, None
    pack_root = trust.pack_dir_for(spec, workspace_root)
    launcher = str(ctx.runtime_params.get("launcher_path") or spec.launcher or "") or None
    if toolsandbox.available():
        ok, reason = await _inventory_thread(toolsandbox.bwrap_functional)
        if not ok:
            msg = f"{reason}; untrusted tools require isolation. {bwrap_probe.bwrap_remediation(reason)}"
            return argv, _sandbox_error_result(ctx, "SANDBOX_UNAVAILABLE", msg)
    try:
        built = await _inventory_thread(
            toolsandbox.build_argv, argv,
            output_root=ctx.cfg.output_root,
            inputs=tuple(ctx.prepared_inputs),
            extra_ro=ctx.cfg.extra_ro,
            binary=str(ctx.runtime_params.get("binary_path") or ""),
            allow_network=ctx.bridged,
            wine=is_wine,
            **({"launcher": launcher} if launcher else {}),
            **({"workspace_root": workspace_root} if workspace_root else {}),
            **({"pack_root": pack_root} if pack_root is not None else {}),
            **({"capture_status": True} if is_wine else {}),
        )
    except toolsandbox.SandboxUnavailable as exc:
        return argv, _sandbox_error_result(ctx, "SANDBOX_UNAVAILABLE", str(exc))
    except toolsandbox.ProgramLocationRefused as exc:
        return argv, _sandbox_error_result(ctx, "TOOL_LOCATION_REFUSED", str(exc))
    except SandboxConfigError as exc:
        return argv, _sandbox_error_result(ctx, "SANDBOX_CONFIG_ERROR", str(exc))
    return built, None


def _reverify_sandbox_before_spawn(ctx: RunContext, prepared: PreparedLaunch) -> None:
    """Re-verify executable, launcher, extra mounts and wine prefix right before spawning."""
    spec = ctx.cfg.spec
    workspace_root = ctx.runtime_params.get("_workspace_root")
    if toolsandbox.is_wrapper_pack(spec):
        pack_root, extra_ro, use_picked = _wrapper_sandbox_scope(ctx)
        sbx_inputs = _wrapper_sandbox_inputs(ctx)
        scope = toolsandbox.picked_pack_scope(pack_root) if use_picked and pack_root is not None else nullcontext()
    else:
        pack_root, extra_ro, scope = trust.pack_dir_for(spec, workspace_root), ctx.cfg.extra_ro, nullcontext()
        sbx_inputs = tuple(ctx.prepared_inputs)
    binary = str(ctx.runtime_params.get("binary_path") or "") or None
    launcher = toolsandbox.resolve_wrapper_launcher(spec, ctx.runtime_params)
    with scope:
        toolsandbox.verify_launch_mounts(
            prepared.argv,
            programs=(binary, launcher),
            pack_root=pack_root,
            wine=prepared.is_wine,
            mounts=(extra_ro, sbx_inputs, workspace_root or None),
        )


async def prepare_step(ctx: RunContext, step: stepplan.Run) -> PreparedLaunch:
    """Resolve Wine wrapping and sandbox bwrap arguments for a single ``stepplan.Run``."""
    argv = list(step.argv)
    is_wine = ctx.declared_wine or wine_display.is_wine(argv[0])
    ctx.last_program = argv[0] if argv and os.path.isabs(argv[0]) else None
    step_env = _env_for_program(argv, ctx.env)
    display_state = ""
    if toolsandbox.is_wrapper_pack(ctx.cfg.spec):
        refusal = await _inventory_thread(toolsandbox.script_sandbox_refusal, ctx.cfg.spec.origin)
        if refusal is not None:
            return PreparedLaunch(
                argv=argv, step_env=step_env, is_wine=is_wine, display_state=display_state,
                error=_sandbox_error_result(ctx, "SANDBOX_UNAVAILABLE", refusal),
            )
    if is_wine:
        argv, step_env, display_state = _prepare_wine(ctx, argv, step_env)
    if ctx.want_sandbox:
        argv, err = await _sandbox_argv(ctx, argv, is_wine)
        if err is not None:
            return PreparedLaunch(
                argv=argv, step_env=step_env, is_wine=is_wine,
                display_state=display_state, error=err,
            )
    return PreparedLaunch(argv=argv, step_env=step_env, is_wine=is_wine, display_state=display_state)


async def start_step(
    ctx: RunContext, step_no: int, step: stepplan.Run, limits: Any, prepared: PreparedLaunch,
) -> None:
    """Spawn a single step process and publish its identity to ``on_identity``."""
    if ctx.want_sandbox:
        await _inventory_thread(_reverify_sandbox_before_spawn, ctx, prepared)
    wrapper = toolsandbox.is_wrapper_pack(ctx.cfg.spec)
    ctx.stderr_tail = b""
    ctx.handle, reader, cleanup = await _spawn_step(
        prepared.argv,
        cwd=step.cwd or str(ctx.cfg.output_root),
        env=prepared.step_env,
        use_pty=process_ops.supports_pty() and ctx.cfg.spec.tty_output and not step.prepare,
        limits=limits,
        config=ctx.cfg.config,
        result_path=await _step_result_path(
            ctx.cfg.output_root, ctx.runtime_params.get("run_id"), step_no,
            ctx.runtime_params.get("_workspace_root"),
        ),
        **({"graceful_exit": True}
           if prepared.is_wine and not ctx.want_sandbox and prepared.display_state == "Xvfb" else {}),
        **({"sandbox_status_token": wine_display.SANDBOX_WAIT_FD}
           if prepared.is_wine and ctx.want_sandbox else {}),
        split_stderr=wrapper,
    )
    if wrapper and ctx.handle.stderr is not None:
        reader, cleanup = _merge_stderr(ctx, reader, ctx.handle.stderr, cleanup)
    ctx.reader, ctx.pty_cleanup = reader, cleanup
    _publish_identity(ctx.cfg.on_identity, ctx.handle)


_MERGE_QUEUE_CHUNKS = 64      # x 64 KiB reads: what a wrapper may run ahead of the monitor


class _MergedReader:
    """``read(n)`` over a bounded queue of output chunks; ``b""`` once the sources end.

    A full queue stops the forwarders reading their pipes, so a chatty tool blocks on
    its own writes as with a single pipe instead of growing host memory."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=_MERGE_QUEUE_CHUNKS)
        self._rest = b""
        self._eof = False

    async def read(self, n: int = -1) -> bytes:
        if not self._rest and not self._eof:
            chunk = await self.queue.get()
            self._eof = chunk is None
            self._rest = chunk or b""
        cut = len(self._rest) if n < 0 else n
        out, self._rest = self._rest[:cut], self._rest[cut:]
        return out


async def _forward(src: Any, merged: _MergedReader, keep: Callable[[bytes], None] | None) -> bool:
    """Copy ``src`` into ``merged`` until EOF (True); a read failure is logged (False)."""
    try:
        while chunk := await src.read(65536):
            if keep is not None:
                keep(chunk)
            await merged.queue.put(chunk)
    except OSError as exc:
        if exc.errno == errno.EIO:  # a PTY master once the child closed its side: plain EOF
            return True
        logging.getLogger(__name__).exception("reading the tool's output failed; ending its stream")
        return False
    except Exception:  # isolation point: a failed read ends this run's output, it must not kill the monitor
        logging.getLogger(__name__).exception("reading the tool's output failed; ending its stream")
        return False
    return True


async def _end_when_done(forwarders: tuple[asyncio.Task[bool], ...], merged: _MergedReader) -> None:
    for fut in asyncio.as_completed(forwarders):
        if not await fut:
            break
    for task in forwarders:
        task.cancel()
    await merged.queue.put(None)


def _merge_stderr(
    ctx: RunContext, out_reader: Any, err_reader: Any, cleanup: Callable[[], None],
) -> tuple[_MergedReader, Callable[[], None]]:
    """Feed a wrapper's stdout and stderr into one reader for the monitor (log, progress
    and stall watch see both), keeping a stderr tail apart for the structured-error
    protocol. The launched program shares that stderr, so the guarantee is narrow: only
    exit code 2 with a well-formed JSON last stderr line counts, and its message is
    capped and stripped of control characters before anyone reads it."""
    merged = _MergedReader()

    def _keep(chunk: bytes) -> None:
        ctx.stderr_tail = (ctx.stderr_tail + chunk)[-_STDERR_TAIL_BYTES:]

    forwarders = (asyncio.ensure_future(_forward(out_reader, merged, None)),
                  asyncio.ensure_future(_forward(err_reader, merged, _keep)))
    ctx.stream_tasks = (*forwarders, asyncio.ensure_future(_end_when_done(forwarders, merged)))

    def _cleanup() -> None:
        for task in ctx.stream_tasks:
            task.cancel()
        ctx.stream_tasks = ()
        cleanup()

    return merged, _cleanup

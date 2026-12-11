"""Live stdout/PTY log pumping, progress reporting, and stall watchdog."""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_records

from .. import stepplan, tool_text, toolsandbox_mounts
from ..checks import parse_progress
from ..limits import tree_cpu_seconds
from .context import RunContext, _emit_progress, _inventory_thread, _utcnow
from .launch import _pid_alive

_logger = logging.getLogger(__name__)


def _write_status_safely(output_root: Path, workspace_root: str | Path | None, status: dict[str, Any]) -> None:
    payload = {**status, "updated_at": datetime.now(UTC).isoformat()}
    try:
        toolsandbox_mounts.write_host_run_json(
            output_root, "status.json", payload, workspace_root=workspace_root,
        )
    except (OSError, TypeError, ValueError, toolsandbox_mounts.ProgramLocationRefused):
        _logger.warning("status record not written for %s", output_root, exc_info=True)

# Split on \r\n, \n, or bare \r so that carriage-return-only progress lines
# (common in console progress tools) are treated as line separators.
_LINE_SEP_RE = re.compile(rb"\r\n|\n|\r")

# ANSI CSI escape sequences (cursor hide/show "[?25l", erase-line "[K", colors).
# A program writing to a PTY thinks it's on a console and emits these; strip
# them so captured log lines stay readable. Only applied to tty_output tools.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# After a program has exited, how long its output pipe may take to reach EOF.
_PIPE_DRAIN_SECONDS = 2.0

#: A step whose process tree spent at least this share of one core over a
#: silent stall window is computing, not hung: retention-time alignment in
#: large cohorts can run one task for over 30 minutes writing and printing nothing,
#: and a multi-hour cohort run would be killed as stalled without this guard.
#: The bar is a share of the window, not any CPU at all: a hung JVM still
#: spends a little on its GC and compiler threads, well under 1% of a core.
_STALL_CPU_SHARE = 0.05


def _computing(cpu_spent: float, window_s: float) -> bool:
    """Whether ``cpu_spent`` CPU seconds over ``window_s`` wall seconds is work."""
    return window_s > 0 and cpu_spent >= _STALL_CPU_SHARE * window_s


# Past that limit: how many 20 ms reads of what is still readable before the pipe is cut.
_FINAL_READS = 50


def _entry_mtime(dfd: int, entry: os.DirEntry[str], beneath_mod: Any) -> float:
    try:
        st = beneath_mod.stat_entry(dfd, entry.name, follow=False)
    except (OSError, beneath_mod.BeneathPathError):
        return 0.0
    return 0.0 if entry.is_dir(follow_symlinks=False) else st.st_mtime


def _newest_output_mtime(output_root: Path) -> float:
    """Newest mtime under `output_root`, as a wall-clock timestamp.

    ``.run/`` is skipped: the heartbeat rewrites ``status.json`` there every few
    seconds, so counting it would mean a stalled tool always looks busy —
    the watchdog would never fire and would read as working. Blocking: call
    through ``asyncio.to_thread``.
    """
    newest = 0.0
    from .. import beneath_io

    try:
        for dfd, _rel_dir, entries in beneath_io.walk_fd(
            output_root, skip_names=frozenset({run_records.RUN_SUBDIR}),
        ):
            for entry in entries:
                newest = max(newest, _entry_mtime(dfd, entry, beneath_io))
    except (FileNotFoundError, beneath_io.BeneathPathError, OSError):
        return newest
    return newest


async def pump(ctx: RunContext, step: stepplan.Run, limits: Any) -> tuple[str, float] | None:
    """Read one step's output to its end. ("cancel", 0) / ("stall", idle)
    when the step has to be stopped; None once its output has ended."""
    handle = ctx.handle
    reader = ctx.reader
    output_root = ctx.cfg.output_root
    cancel_requested = ctx.cfg.cancel_requested
    config = ctx.cfg.config
    on_progress = ctx.cfg.on_progress
    started_at = ctx.started_at
    started_monotonic = ctx.started_monotonic
    log_fh = ctx.log_fh
    log_tail = ctx.log_tail
    spec = ctx.cfg.spec
    runtime_params = ctx.runtime_params
    _read_buf = b""
    # Progress, for the stall watchdog: the monotonic clock says how long
    # we have been waiting, the wall clock is what an output file's mtime
    # can be compared against. A step starting counts as progress.
    last_activity_mono = time.monotonic()
    last_activity_wall = time.time()
    # CPU the step's process tree spends counts as progress too (see
    # _STALL_CPU_SHARE). The Windows launcher's pid is not the tool's tree:
    # files and output alone there, as before.
    pid = getattr(handle, "pid", 0) or 0
    last_cpu = await asyncio.to_thread(tree_cpu_seconds, pid) if pid else 0.0
    last_cpu_mono = last_activity_mono
    # Once the program is gone its pipe is read on to EOF: what it said last is
    # what the failure message quotes. A child that inherited the pipe keeps it
    # open for good, so that drain has a total time limit.
    drain_deadline: float | None = None
    final_reads = 0
    late = False            # bytes still came after the limit
    cut = False             # stopped reading while the writer was still going
    truncated = False
    while True:
        now = time.monotonic()
        if drain_deadline is None and (
                handle.returncode is not None
                or not _pid_alive(handle.pid)):
            # The limit runs from the moment the program is gone, not from a
            # read timeout: a child that keeps writing never times a read out.
            drain_deadline = now + _PIPE_DRAIN_SECONDS
        final = drain_deadline is not None and now >= drain_deadline
        if limits.stall_seconds and now - last_activity_mono >= limits.stall_seconds:
            # stdout has been silent for the whole window. That alone does
            # not mean stalled — a search can run for an hour writing only
            # to its output files — so the directory is the tiebreak, and
            # it is walked only here, once a window, rather than on every
            # heartbeat.
            newest = await _inventory_thread(_newest_output_mtime, output_root)
            cpu = await asyncio.to_thread(tree_cpu_seconds, pid) if pid else last_cpu
            computing = _computing(cpu - last_cpu, now - last_cpu_mono)
            last_cpu, last_cpu_mono = cpu, now
            if newest > last_activity_wall:
                last_activity_wall = newest
                last_activity_mono = now
            elif computing:
                last_activity_mono = now
            else:
                return ("stall", round(now - last_activity_mono, 3))
        if cancel_requested is not None and cancel_requested.is_set():
            return ("cancel", 0.0)
        try:
            if final:
                # Past the limit: only what is readable right now. Reads that keep
                # returning data past a bounded number mean the writer outlives
                # the limit: stop, and say the log is cut.
                final_reads += 1
                if final_reads > _FINAL_READS:
                    cut = True
                    raise OSError("drain limit reached")     # handled as EOF below
                chunk = await asyncio.wait_for(reader.read(4096), timeout=0.02)
            else:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=0.1)
        except asyncio.TimeoutError:
            # MUST precede the OSError handler below: since Python 3.11
            # asyncio.TimeoutError IS the builtin TimeoutError, which is a
            # *subclass of OSError*. If OSError were checked first it would
            # swallow every read timeout, set chunk=b"" and break the loop
            # at the first >100ms gap in tool output — freezing log capture
            # for the rest of the run (the tool keeps going but its stdout
            # is never drained again). Order matters.
            #
            # Detect if the process died while stdout pipe is still held open
            # (e.g. OOM kill with orphaned children keeping the pipe fd).
            # We avoid os.waitpid to not conflict with asyncio's child watcher.
            # (Windows: the launcher ends the tree when the program exits,
            # so the pipe closes with it; there is nothing to probe.)
            if not final:
                if time.monotonic() - ctx.last_emit >= config.heartbeat_interval:
                    ctx.last_progress = replace(
                        ctx.last_progress,
                        last_log_line=ctx.last_progress.last_log_line,
                        timestamp=_utcnow(),
                        elapsed_seconds=round(time.monotonic() - started_monotonic, 3),
                    )
                    await _emit_progress(on_progress, ctx.last_progress)
                    await asyncio.to_thread(
                        _write_status_safely, output_root, ctx.runtime_params.get("_workspace_root"),
                        run_records.running_status(ctx.last_progress, started_at))
                    ctx.last_emit = time.monotonic()
                # Flush lines that were written then went quiet, so a tool that
                # emits a burst and stalls still surfaces those lines on disk.
                if time.monotonic() - ctx.last_flush >= config.log_flush_interval:
                    await asyncio.to_thread(log_fh.flush)
                    ctx.last_flush = time.monotonic()
                continue
            chunk = b""      # past the limit and nothing readable: stop here
            cut = late or time.monotonic() - last_activity_mono < 0.5   # still writing a moment ago
        except OSError:
            # PTY master read after the child closes the slave raises EIO on
            # some kernels instead of a clean empty read — treat as EOF.
            # (Reached only for genuine OS errors; timeouts are handled above.)
            chunk = b""
        if final and chunk:
            late = True
        if cut and not truncated:
            truncated = ctx.output_cut = True
            log_fh.write(f"[output truncated: the program kept writing more than "
                         f"{_PIPE_DRAIN_SECONDS:.0f} s after it exited]\n")
        if not chunk:
            # Flush any remaining buffered bytes as a final line
            if _read_buf:
                chunk = _read_buf + b"\n"
                _read_buf = b""
            else:
                return None
        # Bytes on stdout are progress, whatever they say.
        last_activity_mono = time.monotonic()
        last_activity_wall = time.time()
        # A prepare step's lines go to the log like the tool's: notes it prints
        # (e.g. scan renumbering, report name-prefix match) are
        # read from the log tail by the agent, and were dropped here before.
        _read_buf += chunk
        parts = _LINE_SEP_RE.split(_read_buf)
        _read_buf = parts.pop()  # keep incomplete trailing segment
        for raw in parts:
            if not raw:
                continue
            decoded = tool_text.decode_line(raw, config.log_encoding, config.log_decode_errors)
            if spec.tty_output:
                decoded = _ANSI_RE.sub("", decoded)
            # No per-line flush: the log file lives on the NFS workspace,
            # and flushing every line forces an NFS round-trip that — with
            # many concurrent pipelines spewing progress lines — blocks the
            # shared event loop hard enough to starve the orphan-node
            # watchers -> pipelines hang unresolved. Instead we flush on an
            # interval below (config.log_flush_interval), bounding the
            # round-trips to one per tool per interval. This is what makes
            # the top-down Logs panel — which polls this file by byte
            # offset — show output during the run rather than only at exit.
            log_fh.write(decoded + "\n")
            if decoded:
                log_tail.append(decoded)
            parsed = parse_progress(spec, decoded, runtime_params, started_at, time.monotonic() - started_monotonic)
            if parsed is not None:
                ctx.last_progress = replace(
                    parsed,
                    last_log_line=decoded,
                    timestamp=_utcnow(),
                    elapsed_seconds=round(time.monotonic() - started_monotonic, 3),
                )
                await _emit_progress(on_progress, ctx.last_progress)
                ctx.last_emit = time.monotonic()
            elif time.monotonic() - ctx.last_emit >= config.heartbeat_interval:
                ctx.last_progress = replace(
                    ctx.last_progress,
                    last_log_line=decoded,
                    timestamp=_utcnow(),
                    elapsed_seconds=round(time.monotonic() - started_monotonic, 3),
                )
                await _emit_progress(on_progress, ctx.last_progress)
                await asyncio.to_thread(
                    _write_status_safely, output_root, ctx.runtime_params.get("_workspace_root"),
                    run_records.running_status(ctx.last_progress, started_at))
                ctx.last_emit = time.monotonic()

        if time.monotonic() - ctx.last_flush >= config.log_flush_interval:
            await asyncio.to_thread(log_fh.flush)
            ctx.last_flush = time.monotonic()

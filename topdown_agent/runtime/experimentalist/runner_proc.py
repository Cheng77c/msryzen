"""Runner process launching, liveness checking, reaping, and termination."""
from __future__ import annotations

import asyncio
import errno
import logging
import os
import signal
import sqlite3
import stat
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.platform_layer import proc, supervisor
from topdown_agent.runtime import deletion_gate, run_io, run_table
from topdown_agent.service import beneath_io
from topdown_agent.workspace import layout

from .store import ExperimentalistStore, parse_run_metadata

logger = logging.getLogger(__name__)

_RUNS_SUFFIX = Path(layout.PRODUCT_RUNS_DIR).parts

#: The runners this backend started, by run directory: their launcher handles.
#: A run directory missing here had its runner started by an earlier backend.
_RUNNERS: dict[str, proc.ProcessHandle] = {}
#: One ``wait()`` per runner, so its outcome is collected (and, on Windows, the
#: launcher's control pipe closed) whether or not anyone asks.
_WAITERS: set[asyncio.Future] = set()


def _bridge() -> Any:
    """Resolve ``agent_bridge`` dynamically so test monkeypatches apply."""
    return sys.modules.get("topdown_agent.runtime.experimentalist.agent_bridge") or sys.modules[__name__]


def _candidate_ws_from_path(raw: Path | str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if len(p.parts) >= len(_RUNS_SUFFIX) and p.parts[-len(_RUNS_SUFFIX):] == _RUNS_SUFFIX:
        return p.parents[len(_RUNS_SUFFIX) - 1]
    par = p.parent
    if len(par.parts) >= len(_RUNS_SUFFIX) and par.parts[-len(_RUNS_SUFFIX):] == _RUNS_SUFFIX:
        return par.parents[len(_RUNS_SUFFIX) - 1]
    return None


def _is_symlinked_path(path: Path) -> bool:
    return os.path.realpath(path) != os.path.abspath(path)


def _has_symlink_between(anc: Path, own_anc: Path) -> bool:
    cur = own_anc
    while cur != anc and cur.parent != cur:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return False


def crosses_other_workspace(
    cand: Path, db_real: str | None, registered_workspaces: set[str] | frozenset[str],
) -> bool:
    """Return whether *cand* lies at or beneath another registered workspace root."""
    if not registered_workspaces:
        return False
    abs_cand, own_anc = Path(os.path.abspath(os.fspath(cand))), None
    for anc in (abs_cand, *abs_cand.parents):
        real_anc = os.path.realpath(anc)
        if db_real is not None and real_anc == db_real:
            own_anc = anc
        elif real_anc in registered_workspaces and (
            own_anc is None or not (db_real and path_bounds.str_within(real_anc, db_real))
            or _has_symlink_between(anc, own_anc)
        ):
            return True
    return False


def _workspace_alias_for_path(raw: Path | str | None, db_real: str | None) -> Path | None:
    if (cand := _candidate_ws_from_path(raw)) is not None or not raw or db_real is None:
        return cand
    cur = Path(os.path.abspath(os.fspath(raw)))
    for anc in reversed((cur, *cur.parents)):
        if layout.PRODUCT_DIR not in anc.parts and os.path.realpath(anc) == db_real:
            return anc
    return None


def derive_workspace_candidates(
    ws_db: Path | None, *paths: Path | str | None,
    registered_workspaces: set[str] | frozenset[str] = frozenset(),
) -> tuple[Path, ...]:
    """Build literal-prefix-compatible workspace anchors matching the DB workspace."""
    out: list[Path] = []
    db_real = os.path.realpath(ws_db) if ws_db is not None else None
    if ws_db is not None:
        out.append(ws_db)
        if db_real is not None and os.path.abspath(os.fspath(ws_db)) != db_real:
            out.append(Path(db_real))
    for raw in paths:
        if (cand := _workspace_alias_for_path(raw, db_real)) is None:
            continue
        if db_real is None:
            if not _is_symlinked_path(cand):
                out.append(cand)
        elif os.path.realpath(cand) == db_real and not crosses_other_workspace(cand, db_real, registered_workspaces):
            out.append(cand)
    return tuple(dict.fromkeys(out))


def matching_anchor(target: Path | str, anchors: tuple[Path, ...]) -> Path | None:
    """Return the deepest anchor in *anchors* covering *target*, or None."""
    raw = os.fspath(target)
    if not raw or "\x00" in raw or ".." in Path(raw).parts:
        return None
    abs_target = os.path.abspath(raw)
    best_depth, best_anchor = -1, None
    for cand in anchors:
        if (match := beneath_io._best_anchor_match(abs_target, (cand,))) is None:
            continue
        depth = len(Path(abs_target).parts) - len(match[1])
        if depth > best_depth:
            best_depth, best_anchor = depth, cand
    return best_anchor


@contextmanager
def multi_anchor_scope(anchors: tuple[Path, ...]) -> Iterator[None]:
    """Bind all workspace anchors so literal prefix matching holds for symlinked roots."""
    with ExitStack() as stack:
        for anchor in anchors:
            stack.enter_context(beneath_io.anchor_scope(anchor))
        yield


def call_with_anchors(anchors: tuple[Path, ...], fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke *fn* inside ``multi_anchor_scope(anchors)`` for worker thread calls."""
    with multi_anchor_scope(anchors):
        return fn(*args, **kwargs)


def match_registered_workspace(workspaces: set[str], *paths: Path | str | None) -> Path | None:
    """Return the deepest uncrossed registered workspace matching any path from root downward."""
    for raw in paths:
        if not raw:
            continue
        p, found = Path(os.path.abspath(os.fspath(raw))), None
        for anc in reversed((p, *p.parents)):
            if (anc.name == layout.PRODUCT_DIR or anc.is_symlink()) and found is not None:
                break
            if (real := os.path.realpath(anc)) in workspaces:
                found = Path(real)
        if found is not None:
            return found
    return None


async def list_registered_workspaces(store: Any) -> set[str]:
    """Return resolved paths of all workspace roots registered in *store*."""
    if not hasattr(store, "read"):
        return set()
    async with store.read() as db, db.execute("SELECT abs_path FROM roots WHERE kind = 'workspace'") as cur:
        rows = await cur.fetchall()
    return {os.path.realpath(r[0]) for r in rows if r and r[0]}


async def resolve_registered_workspace_for_path(store: Any, path: Path | str) -> Path | None:
    """Resolve a DB-registered workspace root for *path* via ``roots``."""
    workspaces = await list_registered_workspaces(store)
    return match_registered_workspace(workspaces, path) if workspaces else None


async def resolve_run_anchors(
    store: Any, thread_id: str | None, *paths: Path | str | None,
    workspace_root: Path | str | None = None,
) -> tuple[Path, ...]:
    """Resolve DB workspace anchor plus verified lexical symlink aliases."""
    ws_db = Path(workspace_root) if workspace_root else await run_io.resolve_workspace_root(store, thread_id)
    registered = await list_registered_workspaces(store) if ws_db is not None else frozenset()
    return derive_workspace_candidates(ws_db, *paths, registered_workspaces=registered)


def _open_runner_log(outputs_dir: Path, log_path: Path, log_mode: str) -> Any:
    beneath_io.ensure_root_dir(outputs_dir)
    with beneath_io.open_root(outputs_dir) as rfd, suppress(FileNotFoundError):
        if stat.S_ISLNK(os.stat("runner.pid", dir_fd=rfd, follow_symlinks=False).st_mode):
            raise beneath_io.BeneathPathError("target refused: runner.pid is a symlink")
    root, rel = run_io.beneath_loc(log_path, (outputs_dir,))
    if "a" in log_mode:
        fd = run_io.open_append(root, rel)
    else:
        fd = beneath_io.open_write(root, rel, mkdir_parents=False, truncate=True)
    try:
        fh = os.fdopen(fd, log_mode)
    except BaseException:
        os.close(fd)
        raise
    getattr(fh, "raw", fh).name = str(log_path)
    return fh


def _write_pidfile(outputs_dir: Path, pid: int) -> None:
    beneath_io.write_text_atomic(outputs_dir, "runner.pid", str(pid), mkdir_parents=False)


async def _launch_runner(
    *, outputs_dir: Path, log_path: Path, log_mode: str, cmd: list[str], cwd: str,
) -> int:
    """Start the runner as a TASK of ``platform_layer.proc`` and keep its handle.

    TASK, not SHARED (design §3, §3.1). The runner belongs to one sweep run, not
    to the backend: nothing multiplexes calls onto it — the RPC goes the other
    way, the runner calls ``POST /internal/autosearch-store`` and waits out a
    restarting backend itself (remote_store.py) — so SHARED's "cancelling a call
    never ends the process" has nothing to apply to. Its one cancel is abort,
    which means end the run's whole tree (TopPIC included): TASK's. On POSIX
    TASK also stops the way ``_terminate_runner`` always did, SIGTERM to the
    group (SIGKILL after the grace), where SHARED would SIGKILL at once. Both
    kinds are the same to the launcher; neither outlives the backend on
    Windows, and on POSIX neither is tied to it.
    """
    b = _bridge()
    try:
        log_fd = await asyncio.to_thread(_open_runner_log, outputs_dir, log_path, log_mode)
    except Exception as exc:
        exc.not_started = True
        raise
    try:
        try:
            handle = await b.proc.spawn(
                b.proc.Kind.TASK, cmd, env=b._runner_env(), cwd=cwd,
                stdin=b.proc.DEVNULL, stdout=log_fd, stderr=log_fd, outlives_backend=True,
            )
        except b.proc.SpawnFailed as exc:
            # The platform layer chains the OS error when process creation itself fails.
            if exc.outcome.reason == b.proc.SPAWN_FAILED and isinstance(exc.__cause__, OSError):
                exc.not_started = True
            raise
    finally:
        await asyncio.to_thread(log_fd.close)  # the runner holds its own copy
    # The pidfile: what a later backend on POSIX finds the runner by, and what
    # tells any backend that a runner was started here (see _runner_pid_state).
    try:
        await asyncio.to_thread(_write_pidfile, outputs_dir, handle.pid)
    except BaseException:
        await handle.stop()
        raise
    b._RUNNERS[str(outputs_dir)] = handle
    waiter = asyncio.ensure_future(handle.wait())
    b._WAITERS.add(waiter)
    waiter.add_done_callback(b._WAITERS.discard)
    return handle.pid


async def _watch_unregistered_autosearch(
    store: ExperimentalistStore, run_id: str, outputs_dir: Path, timeout_s: float,
    *, thread_id: str | None = None,
) -> None:
    b = _bridge()
    anchors = await resolve_run_anchors(store, thread_id, outputs_dir)
    deadline = time.monotonic() + max(0.01, float(timeout_s))
    while time.monotonic() < deadline:
        if await store.get_run(run_id) is not None:
            return
        if await asyncio.to_thread(call_with_anchors, anchors, b._runner_pid_state, outputs_dir) == "dead":
            await store.discard_unregistered_autosearch_run(run_id)
            return
        await asyncio.sleep(min(0.05, max(0.005, deadline - time.monotonic())))
    await store.discard_unregistered_autosearch_run(run_id)


def _create_run_dir_strict(outputs_dir: Path) -> None:
    beneath_io.ensure_root_dir(outputs_dir.parent)
    with beneath_io.open_root(outputs_dir.parent) as pfd:
        try:
            os.mkdir(outputs_dir.name, 0o755, dir_fd=pfd)
        except FileExistsError as exc:
            st = os.stat(outputs_dir.name, dir_fd=pfd, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                raise beneath_io.BeneathPathError("target refused: outputs_dir is a symlink") from exc
            raise ValueError(
                f"run_id {outputs_dir.name!r} already has an output directory; use a different run_id or omit it"
            ) from exc


async def _spawn_runner(
    *, outputs_dir: Path, config_path: Path, config_yaml: str, log_path: Path, cmd: list[str], cwd: str,
) -> int:
    """Write the run's config, then start the runner (fresh log)."""
    def _prepare() -> None:
        import yaml

        from .config import RunConfig, validate_input_file

        cfg = RunConfig.from_dict(yaml.safe_load(config_yaml))
        spectrum = cfg.dataset_path if cfg.mode == "toppic" else cfg.mzml_path
        if spectrum is None:
            raise ValueError("Spectrum input is required")
        validate_input_file(spectrum)
        validate_input_file(cfg.fasta_path, fasta=True)
        _create_run_dir_strict(outputs_dir)
        root, rel = run_io.beneath_loc(config_path, (outputs_dir,))
        beneath_io.write_text_atomic(root, rel, config_yaml, mkdir_parents=False)

    await asyncio.to_thread(_prepare)
    return await _bridge()._launch_runner(
        outputs_dir=outputs_dir, log_path=log_path, log_mode="wb", cmd=cmd, cwd=cwd,
    )


def _is_queued(outputs_dir: Path) -> bool:
    data = run_io.read_json_beneath(outputs_dir, "queue.json")
    return isinstance(data, dict) and data.get("queued") is True


async def _respawn_runner(*, log_path: Path, cmd: list[str], cwd: str) -> int:
    """Resume helper: start the runner again, appending to its log."""
    return await _bridge()._launch_runner(
        outputs_dir=log_path.parent, log_path=log_path, log_mode="ab", cmd=cmd, cwd=cwd,
    )


async def _wait_runner_gone(outputs_dir: Path, timeout: float, *, run_id: str | None = None) -> bool:
    """True once the runner is no longer alive, within ``timeout`` seconds."""
    b = _bridge()
    deadline = time.monotonic() + timeout
    while await asyncio.to_thread(b._runner_pid_state_for_run, outputs_dir, run_id) == "alive":
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.2)
    return True


def _stale_or_dead_reason(r: dict[str, Any], outputs_dir: Path) -> str | None:
    """Return reap reason when runner process is dead or heartbeat stale, else None."""
    b = _bridge()
    if r["state"] == "CREATED":
        return "dead_process" if b._created_runner_pid_state(outputs_dir, r["run_id"]) == "dead" else None
    pid_state = b._runner_pid_state(outputs_dir)
    if pid_state == "dead":
        return "dead_process"
    hb = r.get("heartbeat_at") if pid_state == "absent" and r["state"] == "RUNNING" else None
    return "stale_heartbeat" if hb and _seconds_since(hb) > b.STALE_THRESHOLD else None


async def _reap_orphan_autosearch_row(exp_store: ExperimentalistStore, r: dict[str, Any]) -> str | None:
    """Reconcile one active autosearch ``runs`` row whose ``sweep_runs`` row is missing."""
    out_raw = parse_run_metadata(r.get("metadata_json")).get("outputs_dir")
    anchors = await resolve_run_anchors(exp_store, str(r["thread_id"]), out_raw) if out_raw else ()
    if (
        isinstance(out_raw, str)
        and out_raw
        and await asyncio.to_thread(call_with_anchors, anchors, _bridge()._runner_pid_state, Path(out_raw)) == "alive"
    ):
        return None
    await exp_store.reap_orphan_run(str(r["run_id"]), run_table.BACKEND_CRASH)
    return str(r["run_id"])


async def _reap_sweep_row(exp: ExperimentalistStore, tid: str, sweep_id: str, sweep: dict[str, Any]) -> str | None:
    if sweep["state"] not in ("CREATED", "RUNNING"):
        await exp.sync_runs_from_sweep(sweep)
        return None
    out_raw = sweep.get("outputs_dir")
    if not out_raw:
        return None
    anchors = await resolve_run_anchors(exp, tid, out_raw)
    reason = await asyncio.to_thread(call_with_anchors, anchors, _stale_or_dead_reason, sweep, Path(out_raw))
    if reason and await exp.mark_interrupted(sweep_id, reason, expected_state=sweep["state"]):
        return sweep_id
    return None


async def reap_dead_autosearch_runs(job_store: Any) -> list[str]:
    """Startup scan: keep live detached autosearch runners; mark dead ones INTERRUPTED + outbox."""
    b = _bridge()
    exp = b.ExperimentalistStore(job_store)
    q = ("SELECT run_id, thread_id, state, metadata_json FROM runs "
         "WHERE kind = 'autosearch' AND state IN ('QUEUED', 'RUNNING')")
    async with job_store.read() as db:
        deleting = {str(x[0]) for x in await (await db.execute("SELECT thread_id FROM pending_deletions")).fetchall()}
        rows = [dict(x) for x in await (await db.execute(q)).fetchall()]
    reaped: list[str] = []
    for r in rows:
        tid, rid = str(r["thread_id"]), str(r["run_id"])
        if tid in deleting or deletion_gate.is_deleting(tid):
            continue
        sweep_id = str(parse_run_metadata(r.get("metadata_json")).get("sweep_run_id") or rid)
        if (sweep := await exp.get_run(sweep_id)) is None:
            done_id = await _reap_orphan_autosearch_row(exp, r)
        else:
            done_id = await _reap_sweep_row(exp, tid, sweep_id, sweep)
        if done_id is not None:
            reaped.append(done_id)
    return reaped


def _seconds_since(iso: str) -> float:
    """Seconds elapsed since an _utcnow()-formatted timestamp (UTC).

    Returns 0.0 (treated as 'fresh') for an unparseable value so a malformed
    heartbeat can never trigger a reap or 500 a status read."""
    try:
        t = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)
    except (ValueError, TypeError):
        return 0.0
    return (datetime.now(UTC) - t).total_seconds()


def _created_runner_pid_state(outputs_dir: Path, run_id: str) -> str:
    b = _bridge()
    if b.IS_WINDOWS:
        handle = b._RUNNERS.get(str(outputs_dir))
        # An earlier backend's control channel can take time to stop its job.
        return "alive" if handle is None or handle.returncode is None else "dead"
    return _runner_pid_state_for_run(outputs_dir, run_id)


def _runner_pid_state_for_run(outputs_dir: Path, run_id: str | None) -> str:
    b = _bridge()
    state = b._runner_pid_state(outputs_dir)
    if (state != "alive" or run_id is None or b.IS_WINDOWS
            or b._RUNNERS.get(str(outputs_dir)) is not None):
        return state
    # A missing or unreadable identity cannot overrule the liveness result.
    return "dead" if _runner_pid_state_details(outputs_dir, run_id=run_id) == "dead" else state


def _runner_pid_state(outputs_dir: Path) -> str:
    return _runner_pid_state_details(outputs_dir)


def _is_zombie_pid(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return False
    parts = raw.rsplit(b")", 1)
    if len(parts) != 2:
        return False
    fields = parts[1].split()
    return bool(fields) and fields[0] in (b"Z", b"X")


def _read_proc_cmdline(pid: int) -> bytes | str:
    b = _bridge()
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ESRCH):
            try:
                b.os.kill(pid, 0)  # existence check only; no signal is delivered
            except ProcessLookupError:
                return "dead"
            except (OSError, OverflowError, ValueError):
                pass
            return "dead" if _is_zombie_pid(pid) else "alive"
        return "alive"
    return cmdline or ("dead" if _is_zombie_pid(pid) else "alive")


def _consume_global_flags(args: list[str]) -> int:
    index = 0
    while index < len(args):
        if args[index] in ("--db", "--backend") and index + 1 < len(args):
            index += 2
        elif args[index].startswith(("--db=", "--backend=")):
            index += 1
        else:
            break
    return index


def _extract_config_arg(args: list[str]) -> str | None:
    config = None
    for i, arg in enumerate(args):
        if arg == "--config":
            config = args[i + 1] if i + 1 < len(args) else None
        elif arg.startswith("--config="):
            config = arg[len("--config="):]
    return config


def _expected_config_path(outputs_dir: Path, *, strict: bool) -> Path | None:
    with beneath_io.open_root(outputs_dir) as rfd:
        if strict:
            st = beneath_io.stat_entry(rfd, "config.yaml", follow=False)
            if not stat.S_ISREG(st.st_mode):
                return None
        else:
            with suppress(FileNotFoundError):
                beneath_io.stat_beneath(rfd, "config.yaml")
        return Path(os.path.realpath(f"/proc/self/fd/{rfd}")) / "config.yaml"


def _literal_abs_config(pid: int, config: str) -> Path | None:
    raw = Path(config)
    if ".." in raw.parts:
        return None
    if not raw.is_absolute():
        raw = Path(os.readlink(f"/proc/{pid}/cwd")) / raw
    return Path(os.path.normpath(os.fspath(raw)))


def _same_verified_run_config(actual: Path, outputs_dir: Path) -> bool:
    expected_dir = Path(os.path.normpath(os.fspath(outputs_dir)))
    if actual == expected_dir / "config.yaml":
        return True
    cand_act = _candidate_ws_from_path(actual.parent)
    cand_exp = _candidate_ws_from_path(expected_dir)
    if cand_act is None or cand_exp is None:
        return False
    real_exp = os.path.realpath(cand_exp)
    if os.path.realpath(cand_act) != real_exp:
        return False
    if path_bounds.str_within(real_exp, os.path.realpath(cand_act.parent)):
        return False
    return actual.relative_to(cand_act) == (expected_dir / "config.yaml").relative_to(cand_exp)


def _strict_config_matches(pid: int, config: str, outputs_dir: Path) -> str:
    try:
        actual = _literal_abs_config(pid, config)
        if actual is None or actual.name != "config.yaml":
            return "mismatch"
        with beneath_io.open_root(outputs_dir) as rfd:
            st = beneath_io.stat_entry(rfd, "config.yaml", follow=False)
            if not stat.S_ISREG(st.st_mode):
                return "mismatch"
        return "matched" if _same_verified_run_config(actual, outputs_dir) else "mismatch"
    except beneath_io.BeneathPathError:
        return "mismatch"
    except (OSError, RuntimeError, ValueError):
        return "unknown"


def _matches_config_path(pid: int, config: str, outputs_dir: Path, *, strict: bool = False) -> str:
    if strict:
        return _strict_config_matches(pid, config, outputs_dir)
    try:
        actual_config = Path(config)
        if not actual_config.is_absolute():
            actual_config = Path(f"/proc/{pid}/cwd").resolve(strict=True) / actual_config
        expected = _expected_config_path(outputs_dir, strict=False)
        if expected is None or actual_config.resolve() != expected:
            return "mismatch"
    except beneath_io.BeneathPathError:
        return "mismatch"
    except (OSError, RuntimeError, ValueError):
        return "unknown"
    return "matched"


def _classify_runner_cmdline(
    cmdline: bytes, pid: int, outputs_dir: Path, run_id: str | None, *, strict: bool = False,
) -> str:
    argv = [_bridge().os.fsdecode(part) for part in cmdline.split(b"\0")]
    try:
        args = argv[argv.index("topdown_agent.cli.run") + 1:]
    except ValueError:
        return "mismatch"
    index = _consume_global_flags(args)
    if index >= len(args) or args[index] not in ("start", "resume"):
        return "unknown"
    if (args[index] == "resume" and run_id is not None and index + 1 < len(args)
            and args[index + 1] and not args[index + 1].startswith("-")
            and args[index + 1] != run_id):
        return "mismatch"
    config = _extract_config_arg(args[index + 1:])
    if not config or config.startswith("-"):
        return "unknown"
    return _matches_config_path(pid, config, outputs_dir, strict=strict)


def _cmdline_matches_run(cmdline: bytes, pid: int, outputs_dir: Path, run_id: str | None) -> str:
    verdict = _classify_runner_cmdline(cmdline, pid, outputs_dir, run_id, strict=False)
    return "dead" if verdict == "mismatch" else "alive"


def _read_pidfile(outputs_dir: Path, *, raise_on_beneath: bool) -> int | None:
    if raise_on_beneath:
        try:
            with beneath_io.open_root(outputs_dir):
                pass
        except FileNotFoundError:
            return None
    try:
        return int(run_io.read_text_beneath(outputs_dir, "runner.pid").strip())
    except beneath_io.BeneathPathError:
        if raise_on_beneath:
            raise
        return None
    except (OSError, ValueError):
        return None


def _runner_pid_state_details(
    outputs_dir: Path, *, run_id: str | None = None, raise_on_beneath: bool = False,
) -> str:
    """Liveness of the detached runner. Returns one of:

    - "absent": no pidfile (never spawned, or legacy) -- cannot conclude death
    - "dead":   the runner has ended
    - "alive":  the runner is still running

    A runner this backend started is judged by its launcher handle. For an
    earlier backend's Windows runner, this preserves the existing RUNNING
    behavior; CREATED uses _created_runner_pid_state instead. On POSIX, a
    readable command line can also identify a PID reused by a different run.
    """
    b = _bridge()
    handle = b._RUNNERS.get(str(outputs_dir))
    if handle is not None:
        return "alive" if handle.returncode is None else "dead"
    pid = _read_pidfile(outputs_dir, raise_on_beneath=raise_on_beneath)
    if pid is None:
        return "absent"
    if b.IS_WINDOWS:
        return "dead"
    if pid <= 0:
        return "alive"  # invalid pidfile cannot establish that the runner exited
    cmdline = _read_proc_cmdline(pid)
    if isinstance(cmdline, str):
        return cmdline
    return _cmdline_matches_run(cmdline, pid, outputs_dir, run_id)


def _strict_runner_pid_state(outputs_dir: Path) -> str:
    return _runner_pid_state_details(outputs_dir, raise_on_beneath=True)


async def _stop_runner(outputs_dir: Path) -> bool:
    """End the runner's whole tree now. True iff a running runner was stopped.

    Through its launcher handle when this backend started it (Windows: the job
    ends, §3.1's 15 s; POSIX: SIGTERM to the group, SIGKILL after the grace).
    Otherwise, on POSIX, by the pidfile (``_terminate_runner``); on Windows
    there is nothing left to stop (see ``_runner_pid_state``).
    """
    b = _bridge()
    handle = b._RUNNERS.get(str(outputs_dir))
    if handle is not None:
        if handle.returncode is not None:
            return False
        await handle.stop()
        return True
    if b.IS_WINDOWS:
        return False
    return await asyncio.to_thread(_terminate_runner, outputs_dir)


def _verified_leader_pgid(outputs_dir: Path, pid: int) -> int | None:
    if pid <= 0:
        logger.warning("refusing to terminate runner in %s: non-positive pid %s", outputs_dir, pid)
        return None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return None
    if pgid != pid:
        logger.warning(
            "refusing to terminate pid %s in %s: not process-group leader (pgid=%s)",
            pid, outputs_dir, pgid,
        )
        return None
    return pgid


def _verified_runner_cmdline(outputs_dir: Path, pid: int) -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    if not cmdline:
        logger.warning("refusing to terminate pid %s in %s: empty cmdline", pid, outputs_dir)
        return False
    verdict = _classify_runner_cmdline(cmdline, pid, outputs_dir, None, strict=True)
    if verdict != "matched":
        logger.warning(
            "refusing to terminate pid %s in %s: cmdline check failed (%s)",
            pid, outputs_dir, verdict,
        )
        return False
    return True


def _terminate_runner(outputs_dir: Path) -> bool:
    """Best-effort SIGTERM to the detached runner's process group.

    Reads the pidfile written at spawn and verifies positive PID, group-leader
    identity, literal CLI ``--config`` match, and unchanged start time before
    signalling. Returns True iff a signal was sent.
    """
    try:
        pid = int(run_io.read_text_beneath(outputs_dir, "runner.pid").strip())
    except (OSError, ValueError, beneath_io.BeneathPathError) as exc:
        if isinstance(exc, beneath_io.BeneathPathError):
            logger.warning("refusing to terminate runner in %s: %s", outputs_dir, exc)
        return False
    if (pgid := _verified_leader_pgid(outputs_dir, pid)) is None:
        return False
    if (start_before := supervisor._start_ticks(pid)) is None:
        return False
    if not _verified_runner_cmdline(outputs_dir, pid):
        return False
    start_after = supervisor._start_ticks(pid)
    if start_after != start_before or _verified_leader_pgid(outputs_dir, pid) != pgid:
        logger.warning("refusing to terminate pid %s in %s: process identity changed", pid, outputs_dir)
        return False
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _ro_connect(db_path: Path) -> sqlite3.Connection | None:
    try:
        resolved = db_path.resolve(strict=True)
    except OSError:
        return None
    return sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=2)


def ro_lookup_thread_workspace(db_path: Path, thread_id: str) -> str | None:
    """Read a thread's registered workspace_root from *db_path* in read-only mode."""
    if (conn := _ro_connect(db_path)) is None:
        return None
    try:
        row = conn.execute(
            "SELECT r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id WHERE t.thread_id = ?",
            (thread_id,),
        ).fetchone()
        return str(row[0]) if row and row[0] else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def ro_list_registered_workspaces(db_path: Path) -> set[str]:
    """Read all registered workspace root realpaths from *db_path* in read-only mode."""
    if (conn := _ro_connect(db_path)) is None:
        return set()
    try:
        out: set[str] = set()
        for sql in (
            "SELECT r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id",
            "SELECT abs_path FROM roots WHERE kind = 'workspace'",
        ):
            with suppress(sqlite3.Error):
                rows = conn.execute(sql).fetchall()
                out.update(os.path.realpath(str(r[0])) for r in rows if r and r[0])
        return out
    finally:
        conn.close()


def verify_passed_anchors(passed: tuple[Path, ...], ws: Path | None, registered: set[str] | frozenset[str]) -> None:
    """Refuse explicit --anchor arguments that do not match the bound thread workspace."""
    if ws is None:
        return
    ws_real = os.path.realpath(ws)
    for anc in passed:
        if os.path.realpath(anc) != ws_real or crosses_other_workspace(anc, ws_real, registered):
            logger.warning("refusing passed --anchor %s for thread workspace %s", anc, ws)
            raise beneath_io.BeneathPathError(f"anchor refused: {anc} does not match thread workspace")


@contextmanager
def host_read_scope_for_run(
    ws: Path | str | None, outputs_dir: Path | str | None, *, db_path: Path | str | None = None,
    registered_workspaces: set[str] | frozenset[str] = frozenset(), require_existing_scope: bool = False,
) -> Iterator[None]:
    """Bind host_read_scope and config input read validation bounds for a run."""
    from topdown_agent.service import toolsandbox_host
    from topdown_agent.workspace.paths import workspace_registered_roots

    from .config import bind_fact_registered_roots, input_read_scope

    db_arg = Path(os.fspath(db_path)) if db_path is not None else None
    reg_roots = ((workspace_registered_roots(ws, database=db_arg) if db_arg else workspace_registered_roots(ws))
                 if ws is not None else None)
    with (toolsandbox_host.host_read_scope(output_root=outputs_dir, workspace_root=ws),
          bind_fact_registered_roots(reg_roots),
          input_read_scope(ws, output_root=outputs_dir, registered_roots=reg_roots,
                           registered_workspaces=registered_workspaces,
                           require_existing_scope=require_existing_scope)):
        yield

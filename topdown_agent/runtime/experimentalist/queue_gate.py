"""Cross-process FIFO admission for AutoSearch runners."""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from topdown_agent.platform_layer import file_lock
from topdown_agent.platform_layer.file_lock import LockTimeout
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io


def queue_directory(args) -> Path:
    """The admission queue shared by every runner of one state directory.

    ``--db`` names the state database ``<state>/db-vN/jobs.db``; the queue lives in
    ``<state>``, outside the versioned data directory. Without it, the outputs root.
    """
    if getattr(args, "db", None):
        return Path(os.path.abspath(os.path.expanduser(str(args.db)))).parent.parent / ".autosearch_queue"
    return Path(os.path.abspath(os.path.expanduser(str(args.outputs)))) / ".autosearch_queue"


def _limit() -> int:
    raw = os.environ.get("AUTOSEARCH_MAX_CONCURRENT", "1")
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError("AUTOSEARCH_MAX_CONCURRENT must be a positive integer") from exc
    if limit < 1:
        raise ValueError("AUTOSEARCH_MAX_CONCURRENT must be a positive integer")
    return limit


def _open_lock_stream(directory: Path, lock_name: str) -> Any:
    fd = beneath_io.open_file(directory, lock_name, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        return os.fdopen(fd, "a+b")
    except BaseException:
        os.close(fd)
        raise


def _wait_flock(fh: Any, lock_path: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not file_lock.lock_handle(fh, blocking=False):
        if time.monotonic() >= deadline:
            raise LockTimeout(f"{lock_path}: still locked by another process after {timeout:g}s")
        time.sleep(file_lock._POLL_S)


@contextmanager
def _exclusive_beneath(directory: Path, lock_name: str, *, timeout: float | None = None):
    wait = file_lock.DEFAULT_TIMEOUT_S if timeout is None else timeout
    lock_path = directory / lock_name
    tlock = file_lock._thread_lock(lock_path)
    if not tlock.acquire(timeout=max(wait, 0)):
        raise LockTimeout(f"{lock_path}: still locked by another thread after {wait:g}s")
    try:
        with _open_lock_stream(directory, lock_name) as fh:
            _wait_flock(fh, lock_path, wait)
            try:
                yield
            finally:
                file_lock.unlock_handle(fh)
    finally:
        tlock.release()


def _drop_entry_quiet(directory: Path, name: str) -> None:
    with suppress(FileNotFoundError):
        beneath_io.drop_entry(directory, name)


def _read_counter(directory: Path) -> int:
    try:
        return int(run_io.read_text_beneath(directory, "counter", encoding="ascii"))
    except FileNotFoundError:
        return 0


def _new_ticket(directory: Path):
    beneath_io.ensure_root_dir(directory)
    with _exclusive_beneath(directory, "queue.lock"):
        number = _read_counter(directory) + 1
        beneath_io.write_text_atomic(directory, "counter", str(number), mkdir_parents=False)
        tname = f"ticket-{number:020d}.json"
        lname = f"ticket-{number:020d}.lock"
        lock = _exclusive_beneath(directory, lname)
        lock.__enter__()
        try:
            beneath_io.write_text_atomic(directory, tname, json.dumps({"running": False}), mkdir_parents=False)
        except BaseException:
            lock.__exit__(None, None, None)
            raise
    return directory / tname, lock


def _prune_stale_ticket(directory: Path, name: str) -> bool:
    beneath_io.stat_beneath(directory, name)
    lname = Path(name).with_suffix(".lock").name
    try:
        with _exclusive_beneath(directory, lname, timeout=0):
            _drop_entry_quiet(directory, name)
        _drop_entry_quiet(directory, lname)
        return True
    except LockTimeout:
        return False


def _collect_live_tickets(directory: Path, own_name: str) -> list[tuple[str, bool]]:
    live: list[tuple[str, bool]] = []
    names = sorted(
        e.name for e in beneath_io.listdir(directory)
        if e.name.startswith("ticket-") and e.name.endswith(".json")
    )
    for name in names:
        if name != own_name and _prune_stale_ticket(directory, name):
            continue
        data = json.loads(run_io.read_text_beneath(directory, name))
        live.append((name, bool(data.get("running"))))
    return live


def _claim(directory: Path, own: Path, limit: int) -> bool:
    with _exclusive_beneath(directory, "queue.lock"):
        live = _collect_live_tickets(directory, own.name)
        running = sum(active for _, active in live)
        waiting = [name for name, active in live if not active]
        if running < limit and waiting and own.name == waiting[0]:
            beneath_io.write_text_atomic(directory, own.name, json.dumps({"running": True}), mkdir_parents=False)
            return True
        return False


@contextmanager
def reserved_ticket(directory: Path):
    """Reserve the FIFO position before the run can be acknowledged."""
    directory = Path(directory)
    ticket, lock = _new_ticket(directory)
    try:
        yield ticket
    finally:
        with _exclusive_beneath(directory, "queue.lock"):
            _drop_entry_quiet(directory, ticket.name)
            lock.__exit__(None, None, None)
            _drop_entry_quiet(directory, ticket.with_suffix(".lock").name)


def _write_queue_marker(outputs: Path) -> None:
    beneath_io.ensure_root_dir(outputs)
    payload = json.dumps({"queued": True, "enqueued_at": datetime.now(timezone.utc).isoformat()})
    beneath_io.write_text_atomic(outputs, "queue.json", payload, mkdir_parents=False)


@asynccontextmanager
async def queue_slot(store, run_id: str, outputs: Path, directory: Path, *, ticket=None):
    """Yield whether a slot was obtained; release it on exit or cancellation."""
    limit = _limit()
    outputs = Path(outputs)
    wrote_marker = False
    with nullcontext(ticket) if ticket is not None else reserved_ticket(directory) as own:
        try:
            _write_queue_marker(outputs)
            wrote_marker = True
            while True:
                row = await store.get_run(run_id)
                if row is None or row.get("state") in {"ABORTED", "PAUSED"}:
                    _drop_entry_quiet(outputs, "queue.json")
                    wrote_marker = False
                    yield False
                    return
                if _claim(Path(directory), own, limit):
                    row = await store.get_run(run_id)
                    _drop_entry_quiet(outputs, "queue.json")
                    wrote_marker = False
                    yield bool(row and row.get("state") not in {"ABORTED", "PAUSED"})
                    return
                await asyncio.sleep(0.5)
        finally:
            if wrote_marker:
                _drop_entry_quiet(outputs, "queue.json")

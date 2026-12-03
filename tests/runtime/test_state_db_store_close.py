"""D124 guardrail: the cached state-DB stores must release their worker threads.

aiosqlite runs every connection on a background thread that is NOT a daemon and
only exits once the connection is closed. A store that stays reachable with an
open connection keeps that thread parked on its queue, ``threading._shutdown()``
waits on it, and the interpreter never returns — a pytest run prints its summary
line and then hangs, usually losing the run's buffered output with it.

Both tests keep a reference to the stores on purpose. Without one, CPython's
refcounting fires ``Connection.__del__`` the moment ``cache_clear()`` drops the
cache, and ``__del__`` stops the thread itself — which papers over a missing
``close()`` and would leave this guardrail green against the very regression it
exists to catch. A live reference is also the normal case in the product
(``JobManager`` holds the JobStore).
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from tests.helpers.state import state_env
from topdown_agent.runtime import state_db

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _worker_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if "_connection_worker_thread" in t.name}


async def test_aclose_stores_joins_the_connection_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    await state_db.aclose_stores()
    before = _worker_threads()

    job_store = state_db.get_job_store()
    thread_store = state_db.get_thread_store()
    await job_store.initialize()
    await thread_store.initialize()

    opened = _worker_threads() - before
    # The two stores share one Database, so one connection and one worker thread (L8 §9.2).
    assert job_store.database is thread_store.database
    assert len(opened) == 1, (
        f"前置条件不成立：两个 store 共用一个连接，应新增 1 个 aiosqlite 工作线程，实际新增 "
        f"{len(opened)} 个，这条护栏此时证明不了任何事"
    )

    await state_db.aclose_stores()

    for t in opened:
        t.join(timeout=5.0)
    still_alive = sorted(t.name for t in opened if t.is_alive())
    assert not still_alive, (
        f"aclose_stores() 之后 aiosqlite 工作线程仍存活: {still_alive}。"
        "它们不是 daemon，threading._shutdown() 会一直等，解释器退不出去（D124）。"
        "cache_clear() 之前必须 await store.close()。"
    )


def test_a_process_that_used_the_cached_stores_still_exits() -> None:
    """End-to-end: the interpreter has to return, not merely the test."""
    script = textwrap.dedent(
        """
        import asyncio, os, sys, tempfile
        sys.path.insert(0, __REPO__)
        os.environ["STUDIO_STATE_DIR"] = tempfile.mkdtemp()
        from topdown_agent.runtime.state_db import (
            aclose_stores, get_job_store, get_thread_store,
        )

        async def main():
            job_store, thread_store = get_job_store(), get_thread_store()
            await job_store.initialize()
            await thread_store.initialize()
            await aclose_stores()
            return job_store, thread_store

        kept = asyncio.run(main())   # outlives aclose_stores on purpose
        print("done", len(kept))
        """
    ).replace("__REPO__", repr(str(_REPO_ROOT)))  # repr: a Windows path has backslashes

    try:
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            "用过 state_db 缓存 store 的子解释器在 60s 内没能退出：aiosqlite 的"
            "非守护工作线程还活着，threading._shutdown() 卡住了（D124）"
        )
    assert proc.returncode == 0, proc.stderr
    assert "done 2" in proc.stdout

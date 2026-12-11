"""One JobStore and one ThreadStore per process, on one Database (one connection, one lock).

Every write goes through the state Database's lock. That only holds if every backend
user of the state database gets the stores from ``runtime.state_db``.
"""
from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime import state_db

REPO = Path(__file__).resolve().parents[2]

# Files that may call ``JobStore(`` / ``ThreadStore(`` directly. Paths relative
# to the repo root, posix form.
#   state_db.py   - the one place that builds the process-wide stores.
#   cli/run.py    - ``python -m topdown_agent.cli.run``: its own short-lived process.
#   launcher/autosearch_stop.py - ``msryzen stop``: a short-lived launcher CLI process outside the
#                   backend that marks AutoSearch jobs on an explicit state dir; state_db's
#                   process-wide singleton reads STUDIO_STATE_DIR and cannot target that dir.
CONSTRUCTION_ALLOWLIST = {
    "topdown_agent/runtime/state_db.py",
    "topdown_agent/cli/run.py",
    "topdown_agent/launcher/autosearch_stop.py",
}
_STORE_NAMES = {"JobStore", "ThreadStore"}


def _scan_source(rel: str, source: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name in _STORE_NAMES:
            out.append(f"{rel}:{node.lineno}: {name}(")
    return out


def violations(root: Path = REPO) -> list[str]:
    out: list[str] = []
    files = list((root / "topdown_agent").rglob("*.py")) + [root / "studio_entry.py"]
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in CONSTRUCTION_ALLOWLIST:
            continue
        out += _scan_source(rel, p.read_text(encoding="utf-8"))
    return sorted(out)


def test_no_direct_store_construction_in_backend() -> None:
    assert violations() == [], (
        "backend code must get stores from runtime.state_db, not construct them"
    )


def test_scanner_catches_an_extra_construction_point() -> None:
    """Rule 17: the scan has to go red on a construction point nobody listed."""
    assert _scan_source("x.py", "s = JobStore(p)\n") == ["x.py:1: JobStore("]
    assert _scan_source("x.py", "import m\nt = m.ThreadStore(p)\n") == ["x.py:2: ThreadStore("]
    assert _scan_source("x.py", "class A(JobStore): pass\nx: JobStore = None\n") == []


def test_extra_construction_point_in_a_real_tree_is_reported(tmp_path: Path) -> None:
    pkg = tmp_path / "topdown_agent" / "runtime"
    pkg.mkdir(parents=True)
    (pkg / "state_db.py").write_text("s = JobStore(p)\n")          # allowed
    (pkg / "sneaky.py").write_text("def f(p):\n    return ThreadStore(p)\n")
    (tmp_path / "studio_entry.py").write_text("store = JobStore(db)\n")
    assert violations(tmp_path) == [
        "studio_entry.py:1: JobStore(",
        "topdown_agent/runtime/sneaky.py:2: ThreadStore(",
    ]


async def test_job_manager_create_shares_the_singleton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime.job_manager import JobManager

    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    await state_db.aclose_stores()
    try:
        jm = JobManager.create(object(), tmp_path)  # type: ignore[arg-type]
        assert jm.job_store is state_db.get_job_store()
    finally:
        await state_db.aclose_stores()


async def test_two_users_of_one_path_write_through_one_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent's JobManager and an API handler write the same thread at once."""
    from topdown_agent.runtime.job_manager import JobManager

    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    await state_db.aclose_stores()
    try:
        agent_side = JobManager.create(object(), tmp_path).job_store  # type: ignore[arg-type]
        api_side = state_db.get_job_store()
        await agent_side.initialize()
        await api_side.initialize()

        # While one side holds its transaction, the other side's lock must be
        # seen as taken: the same Database, so the same lock.
        async with agent_side.transaction():
            assert api_side.database._lock._lock.locked()

        errs: list[BaseException] = []

        async def writer(s, i):  # type: ignore[no-untyped-def]
            try:
                for k in range(15):
                    await s.update_agent_note(f"nope-{i}-{k}", "x")
            except BaseException as e:  # noqa: BLE001
                errs.append(e)

        await asyncio.gather(*[writer(agent_side if i % 2 else api_side, i) for i in range(20)])
        assert errs == []
    finally:
        await state_db.aclose_stores()


def _inner_lock(store):  # type: ignore[no-untyped-def]
    lock = store.database._lock
    while not isinstance(lock, asyncio.Lock):
        lock = lock._lock
    return lock


def _bound_to_closed_loop(store) -> bool:  # type: ignore[no-untyped-def]
    loop = getattr(_inner_lock(store), "_loop", None)
    return loop is not None and loop.is_closed()


async def _contend(js, ts) -> list[BaseException]:  # type: ignore[no-untyped-def]
    """Concurrent writers on both stores: contention is what binds an asyncio lock."""
    async def jw(i: int) -> None:
        await js.update_agent_note(f"nope-{i}", "x")

    async def tw(i: int) -> None:
        await ts.get_thread(f"th-{i}")

    res = await asyncio.gather(
        *[jw(i) for i in range(6)], *[tw(i) for i in range(6)], return_exceptions=True,
    )
    return [r for r in res if isinstance(r, BaseException)]


def test_locks_contended_in_a_temporary_loop_work_in_the_next_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """studio_entry builds inside asyncio.run(); the serving loop is another one."""
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    js, ts = state_db.get_job_store(), state_db.get_thread_store()
    try:
        async def assembly() -> list[BaseException]:
            await js.initialize()
            await ts.initialize()
            return await _contend(js, ts)

        assert asyncio.run(assembly()) == []
        assert not _bound_to_closed_loop(js) and not _bound_to_closed_loop(ts)

        async def serving() -> list[BaseException]:
            return await _contend(js, ts)

        assert asyncio.run(serving()) == []

        async def cleanup() -> None:
            await state_db.aclose_stores()
        asyncio.run(cleanup())
    finally:
        state_db.get_job_store.cache_clear()
        state_db.get_thread_store.cache_clear()


@pytest.mark.parametrize("make", ["loop_lock", "guarded_lock"])
def test_waiter_woken_then_cancelled_leaves_no_binding_for_the_next_loop(make: str) -> None:
    """The last event in the first loop is a woken waiter being cancelled: no
    later release exists to clear the lock's binding to that loop."""
    from topdown_agent.db.connection import _GuardedLock, _LoopLock

    lock = _LoopLock() if make == "loop_lock" else _GuardedLock()

    async def first_loop() -> None:
        gate = asyncio.Event()

        async def holder() -> None:
            async with lock:
                await gate.wait()
            waiter.cancel()  # woken by the release above, cancelled before it runs

        async def waiter_body() -> None:
            async with lock:
                pass

        h = asyncio.ensure_future(holder())
        await asyncio.sleep(0)  # the holder has the lock
        waiter = asyncio.ensure_future(waiter_body())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(h, waiter, return_exceptions=True)

    async def next_loop() -> list[BaseException]:
        async def c() -> None:
            async with lock:
                await asyncio.sleep(0)

        res = await asyncio.gather(*[c() for _ in range(4)], return_exceptions=True)
        return [r for r in res if isinstance(r, BaseException)]

    asyncio.run(first_loop())
    assert asyncio.run(next_loop()) == []


_CHILD = r"""
import asyncio, os, sys, threading
import topdown_agent.config as config
config.run_preflight = lambda **kw: None
import topdown_agent.agent.graph as graph
class _G:
    def compile(self, *a, **kw):
        from types import SimpleNamespace
        return SimpleNamespace(get_name=lambda: "agent", with_config=lambda **kw: object())
graph.build_agent_graph = lambda *a, **kw: _G()
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore
built = {"JobStore": [], "ThreadStore": []}
for cls in (JobStore, ThreadStore):
    orig = cls.__init__
    def wrap(self, *a, _o=orig, _n=cls.__name__, **kw):
        built[_n].append(str(getattr(a[0], "db_path", a[0])) if a else str(kw))
        return _o(self, *a, **kw)
    cls.__init__ = wrap
_orig_recover = None
from topdown_agent.runtime.job_manager import JobManager as _JM
_orig_recover = _JM.recover_jobs
async def _recover_with_contention(self, *a, **kw):
    # startup-time lock contention, inside studio_entry's temporary loop
    js = self.job_store
    await asyncio.gather(*[js.update_agent_note(f"boot{i}", "x") for i in range(6)])
    return await _orig_recover(self, *a, **kw)
_JM.recover_jobs = _recover_with_contention
import studio_entry
from topdown_agent.api import deps
from topdown_agent.runtime import state_db
from topdown_agent.runtime.job_manager import JobManager
jm = deps.get_job_manager()
def _inner(s):
    l = s.database._lock
    while not isinstance(l, asyncio.Lock):
        l = l._lock
    return l
for name, s in (("JOB", deps.get_job_store()), ("THREAD", deps.get_thread_store())):
    loop = getattr(_inner(s), "_loop", None)
    print(f"{name}_LOCK_BOUND_TO_CLOSED_LOOP:", loop is not None and loop.is_closed(), flush=True)
async def _serving():
    js, ts = deps.get_job_store(), deps.get_thread_store()
    r = await asyncio.gather(
        *[js.update_agent_note(f"x{i}", "x") for i in range(6)],
        *[ts.get_thread(f"t{i}") for i in range(6)], return_exceptions=True)
    print("SERVING_ERRORS:", [repr(e) for e in r if isinstance(e, BaseException)], flush=True)
asyncio.run(_serving())
deps.get_thread_store()
print("JM_IS_API_STORE:", jm.job_store is deps.get_job_store(), flush=True)
print("CREATE_IS_API_STORE:", JobManager.create(object(), __import__("pathlib").Path(sys.argv[1])).job_store is deps.get_job_store(), flush=True)
for k, v in built.items():
    real = {os.path.realpath(p) for p in v}
    print(f"BUILT {k}: calls={len(v)} distinct_paths={len(real)}", flush=True)
os._exit(0)
"""


def test_backend_assembly_builds_one_store_per_path(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    env = {
        **os.environ,
        "STUDIO_STATE_DIR": str(state),
        "STUDIO_WORKSPACE": str(tmp_path / "ws"),
        "STUDIO_MEMORY_DIR": str(tmp_path / "mem"),
        "LLM_API_KEY": "not-a-real-key",   # settings need one; the model is never called
        "HOME": str(tmp_path / "home"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("STUDIO_DESKTOP_TOKEN", None)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path / "ws")], cwd=REPO, env=env,
        capture_output=True, text=True, timeout=120,
    )
    out = proc.stdout
    assert "BUILT JobStore" in out, out + proc.stderr[-3000:]
    assert "JM_IS_API_STORE: True" in out, out
    assert "CREATE_IS_API_STORE: True" in out, out
    assert "JOB_LOCK_BOUND_TO_CLOSED_LOOP: False" in out, out
    assert "THREAD_LOCK_BOUND_TO_CLOSED_LOOP: False" in out, out
    assert "SERVING_ERRORS: []" in out, out
    assert "BUILT JobStore: calls=1 distinct_paths=1" in out, out
    assert "BUILT ThreadStore: calls=1 distinct_paths=1" in out, out

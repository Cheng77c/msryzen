"""Test fixtures for API layer characterization + regression tests.

Provides a TestClient bound to a fresh JobStore in a tempdir, and clears the
lru_cache on the store factory between tests so each test gets isolation.

Phase 1C addition: the Drafts/Runs endpoints depend on a JobManager injected
via ``deps.set_job_manager``. The ``api_client`` fixture wires a lightweight
fake ToolService so drafts can be submitted in tests without spawning real
wine/TopFD subprocesses.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def generated_frontend_schemas(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Sync schemas into an isolated temp directory per worker so xdist never races on the repo."""
    import shutil
    import subprocess

    src_repo = Path(__file__).resolve().parents[2]
    src_script = src_repo / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"
    if shutil.which("node") is None:
        pytest.skip("needs node on PATH")
    iso_repo = tmp_path_factory.mktemp("fe-schemas") / "repo"
    iso_script = iso_repo / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"
    iso_script.parent.mkdir(parents=True)
    shutil.copyfile(src_script, iso_script)
    shutil.copytree(src_repo / "topdown_agent" / "schemas", iso_repo / "topdown_agent" / "schemas")
    done = subprocess.run(["node", str(iso_script)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    return iso_repo


class _FakeHandle:
    """Minimal RunHandle stand-in that completes immediately with a success."""

    def __init__(self, run_id: str, tool: str, output_dir: str) -> None:
        self.run_id = run_id
        self.log_file: str | None = None
        self._event = asyncio.Event()
        self._event.set()
        self._tool = tool
        self._output_dir = output_dir

    @property
    def done(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "completed"

    async def wait(self, timeout: float | None = None):  # type: ignore[no-untyped-def]
        from topdown_agent.runtime.models import _utcnow
        from topdown_agent.service.models import ToolResult
        now = _utcnow()
        return ToolResult(
            tool=self._tool,
            run_id=self.run_id,
            status="completed",
            output_dir=self._output_dir or "/tmp/out",
            output_files=(),
            params_used={},
            exit_code=0,
            started_at=now,
            finished_at=now,
            duration_seconds=0.0,
        )

    def cancel(self) -> bool:
        return False

    def get_progress(self) -> None:
        return None

    @property
    def result(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("not yet")


class _FakeService:
    """ToolService stand-in that immediately completes any submit."""

    def __init__(self) -> None:
        self._counter = 0
        self.calls: list[dict[str, Any]] = []

    async def submit(
        self, tool: str, specs: list[Any], output_dir: str, params: dict[str, Any],
        **kwargs: Any,
    ) -> _FakeHandle:
        self._counter += 1
        self.calls.append({"tool": tool, **kwargs})
        return _FakeHandle(f"run-{self._counter}", tool, output_dir)

    def list_tools(self) -> list[str]:
        return [
            "msconvert", "topfd", "toppic", "flashdeconv",
            "pbfgen", "promex", "mspathfindert",
        ]

    def locate(self, spec: Any) -> tuple[str, str | None]:
        """Where the program is: a stand-in that is always there, so a tool is
        available to every test that does not make it otherwise. (The real
        `ToolService.locate` is what the product asks; see service/tool_status.)"""
        return "/bin/true", None


async def _close_stores() -> None:
    """Close the process-wide stores' connections after the TestClient's loop is gone.

    A request that started a run leaves a watcher task behind; when the portal's loop stops it is
    dropped mid-transaction and the store's asyncio lock stays held for good, so the orderly
    ``aclose_stores()`` can wait on it forever. After a short wait, stop the connections' worker
    threads directly: nothing else can be running, the loop that owned the lock no longer exists.
    """
    from topdown_agent.runtime import state_db
    from tests import _aiosqlite_guard

    # Not asyncio.wait_for: it awaits the cancelled task to the end, and aiosqlite's close() then
    # waits in its finally block for a stop request that a worker thread which already died (it
    # could not hand a result to the portal's closed loop) will never answer. The cancel is repeated
    # so it reaches that second wait too.
    closing = asyncio.ensure_future(state_db.aclose_stores())
    await asyncio.wait({closing}, timeout=3)
    if closing.done() and not closing.cancelled() and closing.exception() is None:
        return
    for _ in range(3):
        closing.cancel()
        await asyncio.wait({closing}, timeout=1)
        if closing.done():
            break
    if closing.done() and not closing.cancelled():
        closing.exception()  # retrieved: the failure is handled by the direct stop below
    stores = [g() for g in (state_db.get_job_store, state_db.get_thread_store) if g.cache_info().currsize]
    # the job and thread stores share one Database, hence one connection
    for conn in {id(c): c for c in (s.database._conn for s in stores) if c is not None}.values():
        _aiosqlite_guard.stop_connection(conn)
    for getter in (state_db.get_artifact_store, state_db.get_job_store, state_db.get_thread_store):
        getter.cache_clear()


_ACTIVE_CLIENT: TestClient | None = None


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """TestClient with STUDIO_WORKSPACE + injected JobManager for BE-5 endpoints."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))

    # Import lazily so env var is set before the factories are first called.
    from topdown_agent.api.app import app
    from topdown_agent.api.deps import (
        clear_job_manager, get_artifact_store, get_job_store, get_thread_store,
        get_user_ops_log, set_job_manager,
    )
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    get_job_store.cache_clear()
    get_artifact_store.cache_clear()
    get_thread_store.cache_clear()
    get_user_ops_log.cache_clear()

    store = get_job_store()
    jm = JobManager(
        service=_FakeService(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    set_job_manager(jm)

    # Use TestClient as a context manager so its blocking portal persists
    # across requests. Without this, background watcher tasks spawned by
    # JobManager.submit_* would be cancelled when the per-request portal
    # exits, leaving nodes stuck in RUNNING.
    global _ACTIVE_CLIENT
    with TestClient(app) as client:
        _ACTIVE_CLIENT = client
        try:
            yield client
        finally:
            _ACTIVE_CLIENT = None
            clear_job_manager()
            get_user_ops_log.cache_clear()
    # The portal's loop is gone; close the stores' connections (a bare cache_clear() leaks the
    # aiosqlite worker thread, see state_db.aclose_stores), which also clears the three caches.
    asyncio.run(_close_stores())


@pytest.fixture
def save_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the adapter's project root at ``tmp/proj`` so saves never touch the repo."""
    import topdown_agent.agent.adapter as adapter_mod
    proj = tmp_path / "proj"
    (proj / "templates").mkdir(parents=True)
    monkeypatch.setattr(adapter_mod, "__file__",
                        str(proj / "topdown_agent" / "agent" / "adapter.py"))
    return proj



def select_workspace_for_test(client: TestClient, thread_id: str, root: Path) -> None:
    """Seed a selected workspace on the app's own event loop."""
    from tests.helpers.state import seed_thread
    from topdown_agent.api.deps import get_thread_store

    assert client.portal is not None
    client.portal.call(seed_thread, get_thread_store(), thread_id, root)


def portal_run(fn: Any) -> Any:
    """Run an async helper on the active TestClient portal loop when available."""
    if _ACTIVE_CLIENT is not None and _ACTIVE_CLIENT.portal is not None:
        return _ACTIVE_CLIENT.portal.call(fn)
    return asyncio.run(fn())

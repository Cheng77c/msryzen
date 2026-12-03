"""P2-API (DEC-078 G1, G5): what /api/tools and /dag-tab-status say for the E track."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread, state_env
from topdown_agent.api.deps import get_job_manager, get_job_store
from topdown_agent.service import tool_settings, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

THERE = "/bin/true"
LICENSED = ("msfragger-closed", "ionquant", "diatracer")


def _slim() -> ToolService:
    names = {"topfd", *LICENSED}
    return ToolService(ToolServiceConfig(
        binaries={n: ToolBinaryConfig(binary=THERE, launcher="") for n in names},
        bundled_tools=frozenset(names)))


def _row(client: TestClient, name: str) -> dict:
    return next(t for t in client.get("/api/tools").json()["tools"] if t["name"] == name)


# ── G1 ──────────────────────────────────────────────────────────────────────

def _from_customer(monkeypatch, state: str = "installed") -> None:
    """Every tool resolves to a program the customer brought (the case a license is asked in)."""
    from dataclasses import replace
    real = tool_supply.resolve
    monkeypatch.setattr(tool_supply, "resolve",
                        lambda *a, **k: replace(real(*a, **k), state=state))


def test_every_row_carries_the_program_in_use(api_client: TestClient) -> None:
    get_job_manager()._service = _slim()
    rows = api_client.get("/api/tools").json()["tools"]
    assert rows and all("supply" in r for r in rows)
    top = _row(api_client, "topfd")
    assert top["supply"]["path"] == THERE
    assert {"version", "version_source", "license"} <= set(top["supply"])
    assert top["supply"]["license"] is None              # only three tools are license-bound


def test_a_bundled_tool_is_never_asked_for_a_license(api_client: TestClient) -> None:
    """The gate asks only of a program the customer brought: bundled + ok must not say invalid."""
    get_job_manager()._service = _slim()
    for name in LICENSED:
        row = _row(api_client, name)
        assert (row["source"], row["state"]) == ("bundled", "ok")
        assert row["supply"]["license"] == {
            "required": False, "confirmed": False, "expires": None, "problem": None}


def test_a_customer_program_is_asked_until_confirmed(api_client: TestClient, monkeypatch) -> None:
    get_job_manager()._service = _slim()
    _from_customer(monkeypatch)
    lic = _row(api_client, "ionquant")["supply"]["license"]
    assert lic["required"] is True and lic["confirmed"] is False and lic["problem"]
    tool_settings.set_license("ionquant", True)
    lic = _row(api_client, "ionquant")["supply"]["license"]
    assert lic["required"] is True and lic["confirmed"] is True and lic["problem"] is None


def test_only_a_license_change_moves_the_rev(api_client: TestClient, monkeypatch) -> None:
    """With the supply generation held still, the rev can move only through the row's own fields."""
    get_job_manager()._service = _slim()
    _from_customer(monkeypatch)
    monkeypatch.setattr(tool_supply, "generation", lambda: 0)
    rev = lambda: api_client.get("/api/tools").json()["rev"]          # noqa: E731
    first = rev()
    assert rev() == first                                   # nothing changed: same rev
    tool_settings.set_license("topfd", True)                # a tool with no license row: unrelated
    assert rev() == first
    tool_settings.set_license("ionquant", True)
    confirmed = rev()
    assert confirmed != first
    assert api_client.get("/dag-tab-status", params={
        "thread_id": "t-g1", "tab_id": "x"}).json()["rev"] == confirmed


def test_a_tool_not_in_use_has_no_path(api_client: TestClient) -> None:
    from dataclasses import replace
    get_job_manager()._service = _slim()
    row = _row(api_client, "topfd")
    assert row["supply"]["path"] == THERE
    svc = get_job_manager()._service
    real = svc.supply
    svc.supply = lambda spec: replace(real(spec), state="missing", binary="topfd")
    try:
        assert _row(api_client, "topfd")["supply"]["path"] is None
        svc.supply = lambda spec: replace(real(spec), state="unverified", binary="topfd")
        assert _row(api_client, "topfd")["supply"]["path"] is None
    finally:
        svc.supply = real


def test_the_version_moves_the_rev(api_client: TestClient, monkeypatch) -> None:
    get_job_manager()._service = _slim()
    before = api_client.get("/api/tools").json()["rev"]
    real = tool_supply.resolve

    def fake(*a, **k):
        from dataclasses import replace
        return replace(real(*a, **k), version="9.9", version_source="file_name")
    monkeypatch.setattr(tool_supply, "resolve", fake)
    body = api_client.get("/api/tools").json()
    assert body["rev"] != before
    assert _row(api_client, "topfd")["supply"]["version"] == "9.9"


# ── G5 ──────────────────────────────────────────────────────────────────────

def _status(client: TestClient, **extra) -> dict:
    return client.get("/dag-tab-status", params={
        "thread_id": "t-g5", "tab_id": "tab-g5", "panel": "bottom-up", **extra}).json()


def _create(client: TestClient, run_id: str, group: str) -> None:
    async def go() -> None:
        await seed_thread(get_job_store(), "t-g5")
        await get_job_store().create_run(
            run_id=run_id, thread_id="t-g5", panel="bottom-up", tab_id="tab-g5",
            job_group_id=group, plan={"steps": []})
    client.portal.call(go)


def test_status_has_no_run_before_any_run(api_client: TestClient) -> None:
    assert _status(api_client)["run"] is None


def test_a_queued_run_without_nodes_shows_in_status(api_client: TestClient) -> None:
    _create(api_client, "r1", "g1")
    body = _status(api_client)
    assert body["steps"] == {}
    assert {k: body["run"][k] for k in ("job_group_id", "state")} == {"job_group_id": "g1", "state": "QUEUED"}
    assert {k: _status(api_client, job_group_id="g1")["run"][k] for k in ("job_group_id", "state")} == {"job_group_id": "g1", "state": "QUEUED"}


def test_a_cancelling_run_is_passed_through(api_client: TestClient) -> None:
    _create(api_client, "r1", "g-cancel")

    async def go() -> None:
        assert await get_job_store().transition_run(run_id="r1", to="RUNNING")
        assert await get_job_store().transition_run(run_id="r1", to="CANCEL_REQUESTED")
    api_client.portal.call(go)
    assert {k: _status(api_client)["run"][k] for k in ("job_group_id", "state")} == {"job_group_id": "g-cancel", "state": "CANCEL_REQUESTED"}


def test_a_closed_tab_shows_no_run(api_client: TestClient) -> None:
    _create(api_client, "r1", "g-closed")
    assert _status(api_client)["run"]["state"] == "QUEUED"

    tab = {"tab_id": "tab-g5", "title": "t", "origin": "user", "panel": "bottom-up",
           "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [], "positions": {},
           "runs": [], "selection": [], "closed_at": "2026-10-03T08:00:00+00:00"}
    doc = {"schema_version": 3, "active_tab_id": "tab-g5",
           "panel_active": {"top-down": None, "bottom-up": "tab-g5"}, "tabs": [tab],
           "updated_at": "2026-10-03T00:00:00Z"}
    assert api_client.put("/graph-docs", json={"thread_id": "t-g5", "doc": doc, "base_version": 0}).status_code == 200
    assert _status(api_client)["run"] is None


def test_run_active_409_names_the_run(api_client: TestClient) -> None:
    ws = Path(os.environ["STUDIO_WORKSPACE"]) / "t-g5"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "x.raw").write_bytes(b"raw")
    assert api_client.put("/threads/t-g5/workspace", json={"path": str(ws)}).status_code == 200
    _create(api_client, "r1", "g-active")
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-g5", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(ws / "x.raw")], "tab_id": "tab-g5"})
    assert r.status_code == 409, r.text
    assert r.json()["error_code"] == "RUN_ACTIVE" and r.json()["job_group_id"] == "g-active"


# ── no disk on the event loop ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_disk_access_on_the_event_loop(monkeypatch, tmp_path) -> None:
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    from topdown_agent.api import tools_meta, trees
    from topdown_agent.runtime import state_db
    for getter in (state_db.get_job_store, state_db.get_thread_store):
        getter.cache_clear()                    # build the stores on the isolated path
    svc = _slim()
    monkeypatch.setattr(tools_meta, "_service", lambda: svc)
    bb = queue._enable_blockbuster()
    try:
        body = await tools_meta.list_tools()
        assert body["tools"] and all("supply" in t for t in body["tools"])
        await trees.dag_tab_status(thread_id="t-bb", tab_id="x")
    finally:
        bb.deactivate()
        await state_db.aclose_stores()

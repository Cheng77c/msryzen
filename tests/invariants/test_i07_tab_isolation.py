"""I7: tab isolation and safe writes to the graph document.

Properties, asserted for EVERY entry that writes the thread's graph document (REST routes
and the agent's adapter methods / tools, found from the route table and the code, not
listed by hand):

  P1 closed_at     a tab the user closed keeps its `closed_at` after the entry writes;
  P2 no resurrect  the entry was built on a document read BEFORE the user closed a tab
                   (the interleave is injected between its read and its write): the tab
                   is still closed afterwards;
  P3 active tab    (P3q quiet, P3r raced) an AGENT entry does not change the user's active tab, neither in a
                   quiet document nor when the user switched meanwhile;
  P4 no lost write a tab the user opened while the entry was between read and write
                   survives (the write is merged, replayed, or refused).

An entry the harness does not know is red (add it to ENTRIES), and so is a harness for an
entry the code no longer has. The unversioned writes (PUT /graph-docs without base_version,
POST /dag-snapshots[/v2]) are merged per tab by the server (DEC-054); the deprecated adapter
writers are gone. XFAIL stays as the place for a known gap, strict.
"""
from __future__ import annotations

import copy
import inspect
import re
import warnings
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from tests.invariants import _support_i347 as S
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.repos import graph_docs
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore

TID, PANEL = S.TID, S.PANEL
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ── environment ──────────────────────────────────────────────────────────────

class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


class Env:
    def __init__(self, store: JobStore, adapter: AgentAdapter, client: httpx.AsyncClient) -> None:
        self.store, self.adapter, self.client = store, adapter, client
        self.real_save = store.save_graph_doc          # the user's own, unwrapped writer
        self.interfered = False

    async def interfere(self) -> None:
        self.interfered = True
        await S.interfere(self.store, self.real_save)

    def hook(self) -> None:
        S.hook_first_write(self.store, self.real_save, self.interfere)

    async def seed(self, doc: dict) -> None:
        await self.real_save(TID, doc)

    async def doc(self) -> dict:
        return await self.store.get_graph_doc(TID)


@pytest_asyncio.fixture
async def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    from topdown_agent.api import dag as dag_api
    from topdown_agent.api.app import app

    with S.scratch("i07") as db_dir:                  # tmpfs: the store's migrations fsync a lot
        async for e in _env(tmp_path, db_dir, monkeypatch, dag_api, app):
            yield e


async def _env(tmp_path, db_dir, monkeypatch, dag_api, app):
    store = await make_job_store(db_dir)
    monkeypatch.setattr(dag_api, "get_job_store", lambda: store)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, _FakeService(), tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        yield Env(store, adapter, client)
    await store.close()


# ── the entries ──────────────────────────────────────────────────────────────
# Each runs one write of "add a step to tab A". An entry that reads and writes inside one
# call is hooked (the interleave fires before its first write); a REST entry reads, the
# user interferes, then it writes.

def _edited(steps: list[dict]) -> list[dict]:
    return [*steps, {"step_id": "added", "tool": "msconvert", "params": {}}]


async def _rest_put_versioned(env: Env, race: bool) -> None:
    got = (await env.client.get("/graph-docs", params={"thread_id": TID})).json()
    doc = copy.deepcopy(got["doc"])
    next(t for t in doc["tabs"] if t["tab_id"] == "tab-A")["steps"] = _edited(doc["tabs"][0]["steps"])
    if race:
        await env.interfere()
    r = await env.client.put("/graph-docs", json={"thread_id": TID, "doc": doc, "base_version": got["version"]})
    assert r.status_code in (200, 409), r.text


async def _rest_put_unversioned(env: Env, race: bool) -> None:
    got = (await env.client.get("/graph-docs", params={"thread_id": TID})).json()
    doc = copy.deepcopy(got["doc"])
    next(t for t in doc["tabs"] if t["tab_id"] == "tab-A")["steps"] = _edited(doc["tabs"][0]["steps"])
    if race:
        await env.interfere()
    r = await env.client.put("/graph-docs", json={"thread_id": TID, "doc": doc})
    assert r.status_code == 428, r.text


async def _rest_patch(env: Env, race: bool) -> None:
    got = (await env.client.get("/graph-docs", params={"thread_id": TID})).json()
    a = next(t for t in got["doc"]["tabs"] if t["tab_id"] == "tab-A")
    if race:
        await env.interfere()
    r = await env.client.patch("/graph-docs", json={"thread_id": TID, "ops": [{
        "op": "set_fields", "op_id": "i7", "panel": PANEL, "tab_id": "tab-A", "base_rev": a.get("rev", 0),
        "fields": {"steps": _edited(a["steps"])}}]})
    assert r.status_code in (200, 409), r.text


async def _rest_post_v2(env: Env, race: bool) -> None:
    snap = (await env.client.get("/dag-snapshots", params={"thread_id": TID, "panel": PANEL, "schema": "v2"})).json()["snapshot"]
    next(t for t in snap["tabs"] if t["tab_id"] == "tab-A")["steps"] = _edited(snap["tabs"][0]["steps"])
    if race:
        await env.interfere()
    r = await env.client.post("/dag-snapshots/v2", json={"thread_id": TID, "panel": PANEL, "snapshot": snap})
    assert r.status_code == 200, r.text


async def _rest_post_v1(env: Env, race: bool) -> None:
    snap = (await env.client.get("/dag-snapshots", params={"thread_id": TID, "panel": PANEL})).json()["snapshot"]
    if race:
        await env.interfere()
    r = await env.client.post("/dag-snapshots", json={
        "thread_id": TID, "panel": PANEL, "steps": _edited(snap["steps"]), "edges": snap["edges"],
        "selection": snap.get("selection") or [], "source": "user"})
    assert r.status_code == 200, r.text


async def _rest_delete_panel(env: Env, race: bool) -> None:
    if race:
        await env.interfere()
    r = await env.client.delete("/dag-snapshots", params={"thread_id": TID, "panel": PANEL})
    assert r.status_code == 200, r.text


async def _edit_workflow(env: Env, race: bool) -> None:
    import json
    if race:
        env.hook()
    tool = next(t for t in build_agent_tools(env.adapter) if t.name == "edit_workflow")
    out = json.loads(await tool.ainvoke(
        {"ops": [{"op": "add_step", "step_id": "added", "tool": "msconvert"}]},
        {"configurable": {"thread_id": TID}}))
    assert out["ok"] is True, out


def _adapter_entry(call):
    async def run(env: Env, race: bool) -> None:
        if race:
            env.hook()
        await call(env.adapter, env)
    return run


async def _raw_paths(a: AgentAdapter, env: Env) -> None:
    await a.set_tab_raw_paths(thread_id=TID, panel=PANEL, tab_id="tab-A", raw_paths=["/x.raw"])


# id -> (runner, is_agent). REST ids are "METHOD path"; agent ids are "adapter.<method>" / "tool.<name>".
ENTRIES: dict[str, tuple[Any, bool]] = {
    "PUT /graph-docs": (_rest_put_versioned, False),
    "PUT /graph-docs (no base_version)": (_rest_put_unversioned, False),
    "PATCH /graph-docs": (_rest_patch, False),
    "POST /dag-snapshots/v2": (_rest_post_v2, False),
    "POST /dag-snapshots": (_rest_post_v1, False),
    "DELETE /dag-snapshots": (_rest_delete_panel, False),
    "tool.edit_workflow": (_edit_workflow, True),
    "adapter.set_tab_raw_paths": (_adapter_entry(_raw_paths), True),
}
# An entry whose only graph-document write is a call to another entry (checked below): covered by it.
DELEGATES = {"adapter.submit_dag_oneshot": "adapter.set_tab_raw_paths"}
# A route the harness covers under a second name (same route, other usage).
ALIASES = {"PUT /graph-docs (no base_version)": "PUT /graph-docs"}

# Entries whose purpose is to destroy the panel's open tabs: P4 does not apply to them.
EXPLICIT_DELETE = {"DELETE /dag-snapshots"}


# ── enumeration: the entries are found, not listed ───────────────────────────

def _store_writers() -> set[str]:
    return {n for n, f in inspect.getmembers(graph_docs, inspect.isfunction)
            if not n.startswith("_") and "_write_graph_doc_locked" in inspect.getsource(f)}


def discover(adapter: AgentAdapter) -> set[str]:
    from topdown_agent.api.app import app

    writers = _store_writers()
    found: set[str] = set()
    for path, route in S.api_routes(app.routes):
        if S.writes_graph_doc(route.endpoint, writers):
            found |= {f"{m} {path}" for m in sorted(route.methods - {"HEAD", "OPTIONS"})}
    # adapter methods: directly, or through another method of the class (`self.name(`)
    methods = {n: f for n, f in inspect.getmembers(AgentAdapter, inspect.isfunction)}
    found |= {f"adapter.{n}" for n, f in methods.items()
              if S.writes_graph_doc(f, writers, siblings=methods)}
    for t in build_agent_tools(adapter):
        fn = getattr(t, "coroutine", None) or getattr(t, "func", None)
        if fn is not None and S.writes_graph_doc(fn, writers):
            found.add(f"tool.{t.name}")
    return found


def test_the_store_writers_are_the_ones_this_module_was_written_for() -> None:
    assert _store_writers() == set(S.STORE_WRITE_METHODS), (
        f"a JobStore method that writes the graph document is new or gone: {sorted(_store_writers())}; "
        "add it to STORE_WRITE_METHODS and cover the entries that use it")


@pytest.mark.asyncio
async def test_every_entry_that_writes_the_graph_document_has_a_harness_here(env: Env) -> None:
    found = discover(env.adapter)
    covered = {ALIASES.get(k, k) for k in ENTRIES} | set(DELEGATES)
    assert found == covered, (f"without a harness: {sorted(found - covered)}; "
                              f"harness for an entry that no longer exists: {sorted(covered - found)}")
    assert len(found) >= 8                       # the scan is not vacuous


# ── properties ───────────────────────────────────────────────────────────────

# (entry, property) -> why it fails. Empty since P0-6c (DEC-054): the unversioned writers merge per tab.
XFAIL: dict[tuple[str, str], str] = {}


def _params(props: list[str]):
    out = []
    for entry, (_run, is_agent) in ENTRIES.items():
        for prop in props:
            if prop.startswith("P3") and not is_agent:
                continue
            if prop == "P4" and entry in EXPLICIT_DELETE:
                continue
            marks = []
            if (entry, prop) in XFAIL:
                marks.append(pytest.mark.xfail(strict=True, reason=XFAIL[entry, prop]))
            out.append(pytest.param(entry, id=f"{entry}|{prop}", marks=marks))
    return out


def _tab(doc: dict, tab_id: str) -> dict | None:
    return next((t for t in doc["tabs"] if t["tab_id"] == tab_id), None)


async def _run(env: Env, entry: str, *, seed: dict, race: bool) -> dict:
    await env.seed(seed)
    await ENTRIES[entry][0](env, race)
    assert env.interfered == race, "the interleave did not happen where the entry reads and writes"
    return await env.doc()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", _params(["P1"]))
async def test_p1_a_closed_tab_keeps_its_closed_at(env: Env, entry: str) -> None:
    doc = await _run(env, entry, seed=S.seed_closed(), race=False)
    b = _tab(doc, "tab-B")
    assert b is not None and b.get("closed_at") == S.CLOSED_AT, b


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", _params(["P2"]))
async def test_p2_a_tab_closed_meanwhile_is_not_resurrected(env: Env, entry: str) -> None:
    doc = await _run(env, entry, seed=S.seed_open(), race=True)
    b = _tab(doc, "tab-B")
    assert b is not None and b.get("closed_at"), f"tab-B after the write: {b}"


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", _params(["P3q"]))
async def test_p3_an_agent_write_does_not_change_the_users_active_tab(env: Env, entry: str) -> None:
    quiet = await _run(env, entry, seed=S.seed_open(), race=False)
    assert quiet["active_tab_id"] == "tab-A" and quiet["panel_active"][PANEL] == "tab-A", (
        quiet["active_tab_id"], quiet["panel_active"])


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", _params(["P3r"]))
async def test_p3_nor_when_the_user_switched_meanwhile(env: Env, entry: str) -> None:
    raced = await _run(env, entry, seed=S.seed_open(), race=True)
    assert raced["active_tab_id"] == "tab-C" and raced["panel_active"][PANEL] == "tab-C", (
        raced["active_tab_id"], raced["panel_active"])


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", _params(["P4"]))
async def test_p4_a_tab_the_user_opened_meanwhile_survives(env: Env, entry: str) -> None:
    doc = await _run(env, entry, seed=S.seed_open(), race=True)
    c = _tab(doc, "tab-C")
    assert c is not None and not c.get("closed_at"), [t["tab_id"] for t in doc["tabs"]]


def test_a_delegating_entry_reaches_the_graph_document_only_through_its_delegate() -> None:
    for entry, delegate in DELEGATES.items():
        assert delegate in ENTRIES
        src = inspect.getsource(getattr(AgentAdapter, entry.split(".", 1)[1]))
        assert f"{delegate.split('.', 1)[1]}(" in src, f"{entry} no longer calls {delegate}"
        assert not any(re.search(rf"\b{w}\b", src) for w in S.STORE_WRITE_METHODS), (
            f"{entry} writes the graph document itself now: give it its own harness")

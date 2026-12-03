"""P5-W1: per-tab revisions and conditional per-tab writes (design 2.2, DEC-120 Q3/Q4/Q6, DEC-121 B2).

Every cell of the op x premise table is one test; replay, two-store concurrency, the write-point
guard and the rule-17 mutations sit at the end."""
from __future__ import annotations

import ast
import asyncio
import copy
import re
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.repos import graph_docs as store_mod
from topdown_agent.repos._json import dump_json
from topdown_agent.runtime.graph_doc import GraphDocError
from topdown_agent.runtime.store import JobStore

T = "t-patch"
STEPS_A = [{"step_id": "a", "tool": "msconvert"}]
STEPS_B = [{"step_id": "a", "tool": "msconvert"}, {"step_id": "b", "tool": "x"}]


def tab(tab_id: str = "A", panel: str = "top-down", **kw) -> dict:
    return {"tab_id": tab_id, "panel": panel, "title": "T", "steps": copy.deepcopy(STEPS_A), "edges": [],
            "positions": {}, "raw_paths": [], "runs": [], "selection": [], **kw}


def doc_of(*tabs: dict) -> dict:
    return {"schema_version": 3, "active_tab_id": None, "panel_active": {"top-down": None, "bottom-up": None},
            "tabs": list(tabs), "updated_at": "2026-10-01T00:00:00Z"}


def op(kind: str, op_id: str, **kw) -> dict:
    return {"op": kind, "op_id": op_id, **kw}


def sf(op_id: str, fields: dict, base_rev: int, tab_id: str = "A", panel: str = "top-down") -> dict:
    return op("set_fields", op_id, panel=panel, tab_id=tab_id, base_rev=base_rev, fields=fields)


@pytest_asyncio.fixture
async def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def seed(store: JobStore, *tabs: dict) -> None:
    await store.save_graph_doc(T, doc_of(*tabs), base_version=0)


async def get_tab(store: JobStore, tab_id: str = "A") -> dict:
    doc = await store.get_graph_doc(T)
    return next(t for t in doc["tabs"] if t["tab_id"] == tab_id)


def reasons(res: dict) -> list[str]:
    return [c["reason"] for c in res["conflicts"]]


# ── tab.rev / group_rev stamping: every write entrance goes through one function ──────────────

async def test_new_tab_rev_is_1_and_unchanged_rewrite_keeps_rev(store):
    await seed(store, tab())
    assert (await get_tab(store))["rev"] == 1
    doc = await store.get_graph_doc(T)
    await store.save_graph_doc(T, doc)                      # unversioned, same content
    assert (await get_tab(store))["rev"] == 1


async def test_changed_tab_rev_plus_1_and_only_changed_group_moves(store):
    await seed(store, tab())
    doc = await store.get_graph_doc(T)
    doc["tabs"][0]["steps"] = copy.deepcopy(STEPS_B)
    await store.save_graph_doc(T, doc)
    t = await get_tab(store)
    assert t["rev"] == 2 and t["group_rev"] == {"graph": 2, "inputs": 1, "meta": 1}


async def test_client_sent_rev_is_ignored(store):
    await seed(store, tab())
    doc = await store.get_graph_doc(T)
    doc["tabs"][0]["rev"] = 99
    doc["tabs"][0]["group_rev"] = {"graph": 99, "inputs": 99, "meta": 99}
    await store.save_graph_doc(T, doc)
    t = await get_tab(store)
    assert t["rev"] == 1 and t["group_rev"] == {"graph": 1, "inputs": 1, "meta": 1}


async def test_other_tabs_rev_untouched_by_a_write_to_one(store):
    await seed(store, tab("A"), tab("B"))
    await store.update_graph_tab(T, "top-down", "A", {"raw_paths": ["/x.mzML"]})
    assert (await get_tab(store, "A"))["rev"] == 2 and (await get_tab(store, "B"))["rev"] == 1


@pytest.mark.parametrize("entry", ["save_draft_dag_snapshot", "delete_draft_dag_snapshot", "update_graph_tab"])
async def test_every_legacy_entry_bumps_rev(store, entry):
    await seed(store, tab())
    if entry == "save_draft_dag_snapshot":
        await store.save_draft_dag_snapshot(T, "top-down", {
            "schema_version": 2, "active_tab_id": "A",
            "tabs": [{k: v for k, v in tab(steps=copy.deepcopy(STEPS_B)).items() if k != "panel"}]})
        assert (await get_tab(store))["rev"] == 2
    elif entry == "update_graph_tab":
        await store.update_graph_tab(T, "top-down", "A", {"raw_paths": ["/p"]})
        assert (await get_tab(store))["rev"] == 2
    else:
        await seed_other_panel(store)
        await store.delete_draft_dag_snapshot(T, "bottom-up")
        assert (await get_tab(store, "A"))["rev"] == 1       # untouched panel keeps its rev


async def seed_other_panel(store: JobStore) -> None:
    doc = await store.get_graph_doc(T)
    doc["tabs"].append(tab("Z", "bottom-up"))
    await store.save_graph_doc(T, doc)


# INSERT [OR x] INTO / REPLACE INTO / UPDATE [OR x] graph_docs (N3: `OR IGNORE` and friends too)
_GRAPH_DOCS_WRITE = re.compile(r"\b(?:INSERT(?: OR \w+)?|REPLACE) INTO GRAPH_DOCS\b|\bUPDATE(?: OR \w+)? GRAPH_DOCS\b")


def _sql_writes_to_graph_docs(source: str) -> list[tuple[str, int]]:
    """(enclosing function, line) of every string constant that writes the graph_docs table."""
    out = []
    tree = ast.parse(source)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if isinstance(n, ast.Constant) and isinstance(n.value, str):
                    s = " ".join(n.value.upper().split())
                    if _GRAPH_DOCS_WRITE.search(s):
                        out.append((fn.name, n.lineno))
    return out


def test_guard_only_the_one_write_point_writes_graph_docs():
    root = Path(store_mod.__file__).resolve().parents[1]
    found = []
    for p in root.rglob("*.py"):
        if "migrations" in p.parts:
            continue
        for fn, _ln in _sql_writes_to_graph_docs(p.read_text(encoding="utf-8")):
            found.append((p.name, fn))
    assert found == [("graph_docs.py", "_write_graph_doc_locked")], found


def test_guard_mutation_a_second_write_point_is_caught():          # rule 17
    src = '''
class S:
    async def _write_graph_doc_locked(self, db):
        await db.execute("INSERT INTO graph_docs (a) VALUES (1)")
    async def sneaky(self, db):
        await db.execute("UPDATE graph_docs SET doc_json = ?")
'''
    assert {f for f, _ in _sql_writes_to_graph_docs(src)} == {"_write_graph_doc_locked", "sneaky"}


# ── op x premise table ─────────────────────────────────────────────────────────────────────────

async def test_set_fields_base_rev_equal_applies(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)])
    assert res["applied"] == [0] and not res["conflicts"]
    t = await get_tab(store)
    assert t["steps"] == STEPS_B and t["rev"] == 2 and t["group_rev"]["graph"] == 2


async def test_set_fields_stale_base_rev_but_group_untouched_applies(store):
    await seed(store, tab())
    await store.patch_graph_doc(T, [sf("o1", {"raw_paths": ["/a"]}, 1)])              # inputs: rev 2
    res = await store.patch_graph_doc(T, [sf("o2", {"steps": copy.deepcopy(STEPS_B)}, 1)])   # graph, based on rev 1
    assert res["applied"] == [0] and not res["conflicts"]
    t = await get_tab(store)
    assert t["steps"] == STEPS_B and t["raw_paths"] == ["/a"] and t["rev"] == 3


async def test_set_fields_stale_base_rev_group_changed_conflicts_with_server_content(store):
    await seed(store, tab())
    await store.patch_graph_doc(T, [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)])
    res = await store.patch_graph_doc(T, [sf("o2", {"steps": [], "title": "mine"}, 1)])
    assert reasons(res) == ["group_changed"] and res["applied"] == []
    assert res["conflicts"][0]["current_tab"]["steps"] == STEPS_B
    assert res["doc"]["tabs"][0]["rev"] == 2
    assert (await get_tab(store))["title"] == "T"            # the whole op is refused, not half of it


async def test_set_fields_on_closed_tab_conflicts_tab_closed(store):
    await seed(store, tab(closed_at="2026-10-01T00:00:00Z"))
    res = await store.patch_graph_doc(T, [sf("o1", {"title": "x"}, 1)])
    assert reasons(res) == ["tab_closed"]


async def test_set_fields_missing_tab_is_a_deterministic_rejection(store):
    await seed(store, tab())
    with pytest.raises(GraphDocError) as e:
        await store.patch_graph_doc(T, [sf("o1", {"title": "x"}, 1, tab_id="nope")])
    assert e.value.code == "TAB_MISSING"


@pytest.mark.parametrize("field", ["runs", "agent_undo", "closed_at", "variant_of", "selection", "rev", "tab_id"])
async def test_set_fields_server_managed_field_is_rejected(store, field):
    await seed(store, tab())
    with pytest.raises(GraphDocError) as e:
        await store.patch_graph_doc(T, [sf("o1", {field: 1}, 1)])
    assert e.value.code == "INVALID_GRAPH_DOC"


async def test_create_tab_new_applies_with_rev_1(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [op("create_tab", "c1", panel="bottom-up", tab=tab("N", "bottom-up"))])
    assert res["applied"] == [0]
    assert (await get_tab(store, "N"))["rev"] == 1


async def test_create_tab_on_a_thread_without_a_doc_creates_it(store):
    res = await store.patch_graph_doc("t-new", [op("create_tab", "c1", panel="top-down", tab=tab("N"))])
    assert res["applied"] == [0] and res["doc"]["tabs"][0]["tab_id"] == "N"


async def test_create_tab_existing_conflicts_exists_even_if_closed(store):
    await seed(store, tab(closed_at="2026-10-01T00:00:00Z"))
    res = await store.patch_graph_doc(T, [op("create_tab", "c1", panel="top-down", tab=tab("A"))])
    assert reasons(res) == ["exists"]


async def test_create_tab_invalid_is_400(store):
    await seed(store, tab())
    with pytest.raises(GraphDocError):
        await store.patch_graph_doc(T, [op("create_tab", "c1", panel="top-down", tab={"tab_id": "", "panel": "top-down"})])


async def test_close_any_state_and_idempotent(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [op("close", "x1", panel="top-down", tab_id="A")])
    assert res["applied"] == [0]
    closed_at = (await get_tab(store))["closed_at"]
    res = await store.patch_graph_doc(T, [op("close", "x2", panel="top-down", tab_id="A")])
    assert res["applied"] == [0] and (await get_tab(store))["closed_at"] == closed_at


async def test_close_missing_tab_is_a_noop(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [op("close", "x1", panel="top-down", tab_id="nope")])
    assert res["applied"] == [0] and not res["conflicts"]


async def test_reopen_closed_tab_and_noop_when_open(store):
    await seed(store, tab(closed_at="2026-10-01T00:00:00Z"))
    await store.patch_graph_doc(T, [op("reopen", "r1", panel="top-down", tab_id="A")])
    assert "closed_at" not in await get_tab(store)
    rev = (await get_tab(store))["rev"]
    res = await store.patch_graph_doc(T, [op("reopen", "r2", panel="top-down", tab_id="A")])
    assert res["applied"] == [0] and (await get_tab(store))["rev"] == rev


def _samples_tab() -> dict:
    return tab(samples={"manifest_id": "m1", "version": 2, "excluded": ["s1"]})


def ex(op_id: str, samples: list[str], mid: str = "m1", ver: int = 2) -> dict:
    return op("exclude", op_id, panel="top-down", tab_id="A", samples=samples, run={"manifest_id": mid, "version": ver})


async def test_exclude_when_tab_still_references_the_run(store):
    await seed(store, _samples_tab())
    res = await store.patch_graph_doc(T, [ex("e1", ["S2", "s1"])])
    assert res["applied"] == [0]
    assert (await get_tab(store))["samples"]["excluded"] == ["s1", "S2"]         # case-insensitive de-dup


@pytest.mark.parametrize("mid,ver", [("m1", 3), ("m9", 2)])
async def test_exclude_when_the_tab_moved_to_another_manifest_conflicts(store, mid, ver):
    await seed(store, _samples_tab())
    res = await store.patch_graph_doc(T, [ex("e1", ["s2"], mid, ver)])
    assert reasons(res) == ["run_changed"]
    assert (await get_tab(store))["samples"]["excluded"] == ["s1"]


async def test_exclude_on_tab_without_samples_conflicts_run_changed(store):
    await seed(store, tab())
    assert reasons(await store.patch_graph_doc(T, [ex("e1", ["s2"])])) == ["run_changed"]


# ── after_conflict ─────────────────────────────────────────────────────────────────────────────

async def test_after_conflict_skips_same_tab_content_ops_but_not_other_tabs_or_lifecycle(store):
    await seed(store, tab("A"), tab("B"))
    await store.patch_graph_doc(T, [sf("p", {"steps": copy.deepcopy(STEPS_B)}, 1)])       # A.graph moved
    res = await store.patch_graph_doc(T, [
        sf("o1", {"steps": []}, 1),                       # conflicts
        sf("o2", {"title": "later"}, 1),                  # same tab, would pass on its own -> skipped
        sf("o3", {"title": "other"}, 1, tab_id="B"),      # other tab -> applied
        op("reopen", "o4", panel="top-down", tab_id="A"), # lifecycle -> applied regardless (R1-N8)
    ])
    assert reasons(res) == ["group_changed", "after_conflict"]
    assert res["applied"] == [2, 3]
    assert (await get_tab(store, "B"))["title"] == "other" and (await get_tab(store, "A"))["title"] == "T"


async def test_lifecycle_runs_before_content_so_a_closed_tab_stays_closed(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [sf("o1", {"title": "x"}, 1), op("close", "o2", panel="top-down", tab_id="A")])
    assert res["applied"] == [1] and reasons(res) == ["tab_closed"]
    assert (await get_tab(store)).get("closed_at")


async def test_after_conflict_after_failed_create_skips_that_tabs_later_ops(store):
    await seed(store, tab())
    res = await store.patch_graph_doc(T, [op("create_tab", "c1", panel="top-down", tab=tab("A")),
                                          sf("o2", {"title": "x"}, 1)])
    assert reasons(res) == ["exists", "after_conflict"]


# ── replay (E1) ────────────────────────────────────────────────────────────────────────────────

async def test_replay_set_fields_returns_the_original_result_not_a_409(store):
    await seed(store, tab())
    ops = [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)]
    first = await store.patch_graph_doc(T, ops)                  # the response is "lost"
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))   # same op_id, same base_rev
    assert first["applied"] == again["applied"] == [0] and not again["conflicts"]
    assert again["replayed"] == [0]
    assert (await get_tab(store))["rev"] == 2                    # not applied twice


async def test_replay_create_tab_is_applied_not_exists(store):
    ops = [op("create_tab", "c1", panel="top-down", tab=tab("N"))]
    await store.patch_graph_doc(T, ops)
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert again["applied"] == [0] and not again["conflicts"]


async def test_replay_of_a_conflict_returns_the_conflict_again_and_writes_no_version(store):
    await seed(store, tab())
    await store.patch_graph_doc(T, [sf("p", {"steps": copy.deepcopy(STEPS_B)}, 1)])
    ops = [sf("o1", {"steps": []}, 1)]
    first = await store.patch_graph_doc(T, ops)
    _d, v = await store.get_graph_doc_with_version(T)
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert reasons(first) == reasons(again) == ["group_changed"]
    assert (await store.get_graph_doc_with_version(T))[1] == v


async def test_replay_is_found_even_when_a_later_writer_changed_the_tab(store):
    await seed(store, tab())
    ops = [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)]
    await store.patch_graph_doc(T, ops)
    await store.patch_graph_doc(T, [sf("o2", {"steps": []}, 2)])
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert again["applied"] == [0] and not again["conflicts"]
    assert (await get_tab(store))["steps"] == []                 # the replay did not rewrite


async def test_window_is_256_ops_older_ones_are_judged_as_new(store):
    await seed(store, tab())
    first = [sf("old", {"title": "t0"}, 1)]
    await store.patch_graph_doc(T, first)
    for i in range(1, 260):
        await store.patch_graph_doc(T, [sf(f"w{i}", {"title": f"t{i}"}, 1 + i)])
    again = await store.patch_graph_doc(T, copy.deepcopy(first))              # base_rev 1, graph.. title is meta: changed since
    assert reasons(again) == ["group_changed"]
    async with store.read() as db:
        raw = await store_mod._load_graph_doc_locked(db, T)
    assert len(raw["applied_ops"]) == 256


async def test_window_drops_ops_older_than_24_hours(store, monkeypatch):
    await seed(store, tab())
    real = store_mod._utcnow
    monkeypatch.setattr(store_mod, "_utcnow", lambda: "2026-10-01T00:00:00Z")
    ops = [sf("o1", {"title": "a"}, 1)]
    await store.patch_graph_doc(T, ops)
    await store.patch_graph_doc(T, [sf("o2", {"raw_paths": ["/x"]}, 2)])
    monkeypatch.setattr(store_mod, "_utcnow", lambda: "2026-10-02T00:00:01Z")        # 24h and 1s later
    await store.patch_graph_doc(T, [sf("o3", {"raw_paths": ["/y"]}, 3)])
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert reasons(again) == ["group_changed"]
    monkeypatch.setattr(store_mod, "_utcnow", real)


async def test_applied_ops_survive_a_whole_document_put(store):
    await seed(store, tab())
    ops = [sf("o1", {"title": "a"}, 1)]
    await store.patch_graph_doc(T, ops)
    doc = await store.get_graph_doc(T)
    doc.pop("applied_ops", None)                                 # a client that never heard of it
    await store.save_graph_doc(T, doc)
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert again["applied"] == [0] and not again["conflicts"]


# ── two backends over one database file ────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def two(tmp_path: Path):  # type: ignore[no-untyped-def]
    a = await make_job_store(tmp_path)
    b = await make_job_store(tmp_path)
    yield a, b
    await a.close()
    await b.close()


async def test_two_backends_disjoint_groups_both_succeed(two):
    a, b = two
    for i in range(15):
        tid = f"t-dis{i}"
        await a.save_graph_doc(tid, doc_of(tab()), base_version=0)
        ra, rb = await asyncio.gather(
            a.patch_graph_doc(tid, [sf(f"a{i}", {"steps": copy.deepcopy(STEPS_B)}, 1)]),
            b.patch_graph_doc(tid, [sf(f"b{i}", {"raw_paths": ["/x"]}, 1)]))
        assert not ra["conflicts"] and not rb["conflicts"], (ra["conflicts"], rb["conflicts"])
        doc = await a.get_graph_doc(tid)
        assert doc["tabs"][0]["steps"] == STEPS_B and doc["tabs"][0]["raw_paths"] == ["/x"]
        assert doc["tabs"][0]["rev"] == 3


async def test_two_backends_same_group_one_wins_the_other_gets_server_content(two):
    a, b = two
    for i in range(15):
        tid = f"t-int{i}"
        await a.save_graph_doc(tid, doc_of(tab()), base_version=0)
        ra, rb = await asyncio.gather(
            a.patch_graph_doc(tid, [sf(f"a{i}", {"steps": copy.deepcopy(STEPS_B)}, 1)]),
            b.patch_graph_doc(tid, [sf(f"b{i}", {"steps": [{"step_id": "z", "tool": "q"}]}, 1)]))
        assert sorted([bool(ra["conflicts"]), bool(rb["conflicts"])]) == [False, True]
        loser = ra if ra["conflicts"] else rb
        winner_steps = (await a.get_graph_doc(tid))["tabs"][0]["steps"]
        assert loser["conflicts"][0]["current_tab"]["steps"] == winner_steps == loser["doc"]["tabs"][0]["steps"]


async def test_barrier_check_and_write_cannot_be_split_by_another_backend(two, monkeypatch):
    """Insert an Event between the premise check and the write of backend A: B must not get in between."""
    a, b = two
    await a.save_graph_doc(T, doc_of(tab()), base_version=0)
    inside, release = asyncio.Event(), asyncio.Event()
    real = store_mod._write_graph_doc_locked

    async def held(*args, **kw):
        inside.set()
        await release.wait()
        return await real(*args, **kw)
    monkeypatch.setattr(store_mod, "_write_graph_doc_locked", held)
    ta = asyncio.create_task(a.patch_graph_doc(T, [sf("a1", {"steps": copy.deepcopy(STEPS_B)}, 1)]))
    await inside.wait()
    tb = asyncio.create_task(b.patch_graph_doc(T, [sf("b1", {"steps": []}, 1)]))
    await asyncio.sleep(0.3)
    release.set()
    ra, rb = await asyncio.gather(ta, tb)
    assert not ra["conflicts"] and reasons(rb) == ["group_changed"]


# ── rule 17: the guards must be able to go red ─────────────────────────────────────────────────

async def test_mutation_without_op_id_dedup_the_replay_goes_red(store, monkeypatch):
    monkeypatch.setattr(store_mod, "_DEDUP_OPS", False, raising=False)
    await seed(store, tab())
    ops = [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)]
    await store.patch_graph_doc(T, ops)
    await store.patch_graph_doc(T, [sf("o2", {"raw_paths": ["/q"]}, 2)])         # keep tab.rev moving; same group unchanged
    await store.patch_graph_doc(T, [sf("o3", {"steps": copy.deepcopy(STEPS_A)}, 3)])
    again = await store.patch_graph_doc(T, copy.deepcopy(ops))
    assert again["conflicts"] and not again["applied"]           # exactly the 409 the dedup exists to prevent


async def test_mutation_without_the_conditional_write_the_concurrent_case_goes_red(store, monkeypatch):
    monkeypatch.setattr(store_mod, "_CHECK_PREMISE", False, raising=False)
    await seed(store, tab())
    await store.patch_graph_doc(T, [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)])
    res = await store.patch_graph_doc(T, [sf("o2", {"steps": []}, 1)])
    assert not res["conflicts"] and (await get_tab(store))["steps"] == []        # the lost update the check exists to prevent


async def test_damaged_revision_values_never_stop_a_write(store):
    """One bad stored record must not make the store unwritable (self-check list, item 3)."""
    await seed(store, tab())
    async with store.transaction() as db:
        raw = await store_mod._load_graph_doc_locked(db, T)
        raw["tabs"][0]["rev"] = "garbage"
        raw["tabs"][0]["group_rev"] = {"graph": "x", "inputs": None, "meta": [1]}
        raw["applied_ops"] = {"o": "junk", "p": {"o": "applied", "at": "not a date"}}
        await db.execute("UPDATE graph_docs SET doc_json = ? WHERE thread_id = ?", (dump_json(raw), T))
    res = await store.patch_graph_doc(T, [sf("n1", {"title": "ok"}, 0)])
    assert res["applied"] == [0] and (await get_tab(store))["rev"] == 1
    doc = await store.get_graph_doc(T)
    doc["tabs"][0]["steps"] = copy.deepcopy(STEPS_B)
    await store.save_graph_doc(T, doc)


# ── round 1 fixes (OPUS-1): N2 / N3 and the store half of B2 ─────────────────────────────────────

async def test_n2_precheck_that_went_stale_before_the_transaction_is_refused(store):
    await seed(store, tab())
    ops = [sf("o1", {"steps": copy.deepcopy(STEPS_B)}, 1)]      # a steps write: its pre-check reads the tab
    stamps = store_mod.doc_stamps(await store.get_graph_doc(T), ops)
    await store.patch_graph_doc(T, [sf("other", {"raw_paths": ["/a"]}, 1)])     # a concurrent writer, same tab
    with pytest.raises(store_mod.PatchPrecheckStale):
        await store.patch_graph_doc(T, ops, checked=stamps)
    assert (await get_tab(store))["steps"] == STEPS_A
    fresh = store_mod.doc_stamps(await store.get_graph_doc(T), ops)
    assert (await store.patch_graph_doc(T, ops, checked=fresh))["applied"] == [0]


async def test_n2_other_tabs_changing_does_not_stale_the_precheck(store):
    await seed(store, tab(), tab("B"))
    ops = [sf("o1", {"title": "x"}, 1)]
    stamps = store_mod.doc_stamps(await store.get_graph_doc(T), ops)
    await store.patch_graph_doc(T, [sf("other", {"title": "y"}, 1, tab_id="B")])
    assert (await store.patch_graph_doc(T, ops, checked=stamps))["applied"] == [0]


async def test_fix2_only_ops_whose_precheck_reads_the_tab_are_stamped(store):
    await seed(store, tab(), tab("B"))
    doc = await store.get_graph_doc(T)
    quiet = [sf("t", {"title": "x"}, 1), sf("p", {"positions": {"a": {"x": 1, "y": 1}}}, 1, tab_id="B"),
             op("close", "c", panel="top-down", tab_id="A"),
             op("create_tab", "n", panel="top-down", tab={"tab_id": "N", "title": "n"})]
    assert store_mod.doc_stamps(doc, quiet) == {}
    read = [sf("s", {"steps": STEPS_B}, 1), sf("m", {"samples": None}, 1, tab_id="B"),
            op("create_tab", "n2", panel="top-down", tab={"tab_id": "M", "samples": {"manifest_id": "x", "version": 1}})]
    assert set(store_mod.doc_stamps(doc, read)) == {("top-down", "A"), ("top-down", "B"), ("top-down", "M")}


async def test_b2_store_refuses_a_reused_op_id_with_other_content(store):
    await seed(store, tab())
    await store.patch_graph_doc(T, [sf("o1", {"title": "first"}, 1)])
    with pytest.raises(GraphDocError) as e:
        await store.patch_graph_doc(T, [sf("o1", {"title": "other"}, 2)])
    assert e.value.code == "OP_ID_CONFLICT"
    assert (await get_tab(store))["title"] == "first"


def test_n3_guard_also_catches_or_ignore_and_or_replace_writes():
    src = '''
class S:
    async def _write_graph_doc_locked(self, db):
        await db.execute("INSERT INTO graph_docs (a) VALUES (1)")
    async def a(self, db):
        await db.execute("INSERT OR IGNORE INTO graph_docs (a) VALUES (1)")
    async def b(self, db):
        await db.execute("insert or replace into\\n  graph_docs (a) values (1)")
    async def c(self, db):
        await db.execute("UPDATE OR ROLLBACK graph_docs SET doc_json = ?")
'''
    assert {f for f, _ in _sql_writes_to_graph_docs(src)} == {"_write_graph_doc_locked", "a", "b", "c"}


async def test_fix2_a_tab_from_before_epochs_gets_one_when_next_written(store):
    await seed(store, tab(), tab("B"))
    async with store.transaction() as db:
        raw = await store_mod._load_graph_doc_locked(db, T)
        for t in raw["tabs"]:
            t.pop("epoch")
        await db.execute("UPDATE graph_docs SET doc_json = ? WHERE thread_id = ?", (dump_json(raw), T))
    await store.patch_graph_doc(T, [sf("o1", {"title": "x"}, 1)])
    a, b = await get_tab(store), await get_tab(store, "B")
    assert isinstance(a.get("epoch"), str) and a["epoch"], a
    assert "epoch" not in b                             # a tab nobody wrote is left as it was
    await store.patch_graph_doc(T, [sf("o2", {"title": "y"}, 2)])
    assert (await get_tab(store))["epoch"] == a["epoch"]   # and the epoch it got stays

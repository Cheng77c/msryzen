"""P5-C0: backend half of the front/back contract fixtures (DESIGN §7).

Each case seeds a fresh in-memory store with deterministic data, calls the REAL route through
the ASGI test client, then checks the answer two ways: (1) it validates against the JSON Schema
in ``topdown_agent/schemas/contracts/`` and (2) after normalising the run-specific values it is
byte-for-byte the golden file in ``.../fixtures/<interface>/<case>.json``. The front end reads
the very same files (synced by ``agent-chat-ui/scripts/sync-tool-schemas.mjs``) and parses them
with its real client code, so a shape change on either side turns one of the two suites red.

Goldens change only through ``scripts/update_contracts.py`` (sets ``CONTRACTS_UPDATE=1``); the
diff goes to review. Schemas are written by hand from the front end's needs, never inferred
from the handlers (DESIGN §7.4).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from tests.helpers.state import record_tab_run, seed_thread, state_env
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact

REPO = Path(__file__).resolve().parent.parent.parent
CONTRACTS = REPO / "topdown_agent" / "schemas" / "contracts"
UPDATE = os.environ.get("CONTRACTS_UPDATE") == "1"

REV = "0123456789abcdef"
TS = "2026-01-01T00:00:00+00:00"


@pytest.fixture(autouse=True)
def isolated_contract_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This suite owns its database even when pytest's temp root is on /share;
    # the production path resolver would otherwise redirect it outside the sandbox.
    state_env(monkeypatch, tmp_path)


# ── seeds ────────────────────────────────────────────────────────────────────

def _node(node_id: str, status: str, at: str, *, step: str | None = None, tab: str | None = None,
          group: str | None = None, files: list[str] | None = None, meta: dict | None = None,
          root: str = "r-c", tool: str = "peptideprophet", out_dir: str | None = None,
          params: dict | None = None, duration: float | None = None) -> NodeFact:
    md = dict(meta or {})
    if tab:
        md["tab_id"] = tab
    if step:
        md["workflow_step_id"] = step
    return NodeFact(
        node_id=node_id, root_id=root, parent_node_id=None, job_group_id=group, tool=tool,
        status=status, submitted_at=at, output_files=files or [], inputs=[], metadata=md,
        output_dir=out_dir, params=params or {}, duration_seconds=duration,
        finished_at=at if duration is not None else None)


async def _seed_status_basic() -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    await store.insert_node(_node("n-old", "FAILED", "2026-05-22T00:00:01+00:00",
                                  step="peptideprophet", tab="tab-c"))
    await store.insert_node(_node("n-new", "COMPLETED", "2026-05-22T00:00:02+00:00",
                                  step="peptideprophet", tab="tab-c", files=["/out/pp.pep.xml"]))


async def _seed_verified_steps() -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    await store.insert_node(_node(
        "n-fv", "COMPLETED", "2026-05-22T00:00:01+00:00", step="convert", tab="tab-c",
        tool="demo-a", files=["/out/sample.mzML"],
        meta={"execution": {"verification": {"status": "format_valid", "reasons": []}}}))
    await store.insert_node(_node(
        "n-uv", "COMPLETED", "2026-05-22T00:00:02+00:00", step="search", tab="tab-c",
        tool="demo-b", files=["/out/broken.tsv"],
        meta={"execution": {"verification": {
            "status": "unverified",
            "reasons": [{
                "code": "format_invalid",
                "file": "broken.tsv",
                "message": "TSV has header only and no data rows",
            }],
        }}}))


async def _seed_status_flags() -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    await store.insert_node(_node(
        "n-q", "PENDING", "2026-05-22T00:00:01+00:00", step="convert[B]", tab="tab-c",
        meta={"queued": True, "resolved_inputs": [{
            "files": ["/data/b.raw"], "source_step_id": None, "source_tool": None,
            "wiring": "exposure", "role": "raw"}]}))
    await store.insert_node(_node(
        "n-s", "COMPLETED", "2026-05-22T00:00:02+00:00", step="search", tab="tab-c",
        files=["/out/s.tsv"],
        meta={"stale_reasons": [{"code": "param_changed", "message": "tolerance differs",
                                 "param": "tol", "run_id": "run-1", "extra": "dropped"}]}))


async def _seed_status_run_group() -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    for nid, status, at in (("n-bad", "FAILED", "2026-10-05T00:00:01+00:00"),
                            ("n-good", "COMPLETED", "2026-10-05T00:00:09+00:00")):
        await store.insert_node(_node(nid, status, at, step="convert[B]", tab="tab-c", group="g-c"))
    await store.create_run(run_id="run-c", thread_id="t-c", panel="bottom-up", tab_id="tab-c",
                           job_group_id="g-c", plan={})
    await store.transition_run(run_id="run-c", to="RUNNING")
    await store.enter_decision("run-c", {"failed": [{"step_id": "convert", "sample_key": "B",
                                                     "error_message": "cannot read"}],
                                         "skipped_steps": ["search"], "options": ["retry_failed"]})


_SHARD_PLAN = {"steps": [{"step_id": "convert", "map_over": "samples"}],
               "samples": {"manifest_id": "m1", "version": 1, "enabled": ["A", "B"]}}


async def _seed_run(state: str | None, plan: dict, *shards: tuple[str, str]) -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    await store.create_run(run_id="run-c", thread_id="t-c", panel="bottom-up", tab_id="tab-c",
                           job_group_id="g-c", plan=plan)
    for i, (shard, status) in enumerate(shards):
        await store.insert_node(_node(f"n-{shard}", status, f"2026-10-05T00:00:0{i + 1}+00:00",
                                      step=f"convert[{shard}]", tab="tab-c", group="g-c"))
    for to in {None: (), "RUNNING": ("RUNNING",), "CANCEL_REQUESTED": ("RUNNING", "CANCEL_REQUESTED"),
               "INTERRUPTED": ("RUNNING", "INTERRUPTED"), "FAILED": ("RUNNING", "FAILED")}[state]:
        await store.transition_run(run_id="run-c", to=to)


async def _seed_run_queued() -> None:
    await _seed_run(None, {})


async def _seed_run_running() -> None:
    await _seed_run("RUNNING", {})


async def _seed_run_cancelling() -> None:
    await _seed_run("CANCEL_REQUESTED", {}, ("A", "RUNNING"))


async def _seed_run_interrupted() -> None:
    await _seed_run("INTERRUPTED", {})


async def _seed_failed_shards() -> None:
    await _seed_run("FAILED", _SHARD_PLAN, ("A", "COMPLETED"), ("B", "FAILED"))


async def _seed_partial_shards() -> None:
    await _seed_run("RUNNING", _SHARD_PLAN, ("A", "COMPLETED"))


async def _seed_status_unplaced() -> None:
    store = get_job_store()
    await record_tab_run(store, run_id="dtr-u", thread_id="t-c", panel="bottom-up", tab_id="tab-c", job_group_id="g-u",
        dag_snapshot={"steps": []}, submitted_at="2026-05-22T00:00:05+00:00", ended="FAILED",
        step_errors={"search": {"status": "REFUSED", "error": "no database", "tool": "toppic"}})


async def _seed_tab_runs() -> None:
    store = get_job_store()
    await store.ensure_lineage_root("r-c", "/data/c.raw", thread_id="t-c")
    for i, at in ((1, "2026-05-18T10:00:00Z"), (2, "2026-05-18T11:00:00Z")):
        # one run in flight per tab: the first one ended before the second began
        await record_tab_run(store, run_id=f"dtr-{i}", thread_id="t-c", panel="bottom-up", tab_id="tab-c",
            job_group_id=f"g-{i}", dag_snapshot={"steps": [{"step_id": "convert"}]},
            submitted_at=at, ended="COMPLETED" if i == 1 else None)
    for nid, shard, at, status, dur in (("n-a", "A", "2026-05-18T10:00:01Z", "FAILED", None),
                                        ("n-b", "A", "2026-05-18T11:00:01Z", "COMPLETED", 12.5),
                                        ("n-c", "B", "2026-05-18T11:00:02Z", "COMPLETED", 3.0)):
        await store.insert_node(_node(nid, status, at, step=f"convert[{shard}]", tab="tab-c",
                                      files=[f"/out/{shard}.mzML"] if status == "COMPLETED" else [],
                                      tool="msconvert", params={"filter": "peakPicking"}, duration=dur))


async def _seed_decision_offered() -> None:
    store = get_job_store()
    await store.create_run(run_id="run-d", thread_id="t-c", panel="bottom-up", tab_id="tab-c",
                           job_group_id="g-d",
                           plan={"samples": {"manifest_id": "m1", "version": 3, "enabled": ["A"]}})
    await store.transition_run(run_id="run-d", to="RUNNING")
    await store.enter_decision("run-d", {
        "failed": [{"step_id": "convert", "sample_key": "B", "error_code": "FAILED",
                    "error_message": "cannot read"}],
        "skipped_steps": ["search"], "options": ["retry_failed", "exclude_and_continue"]})


async def _seed_decision_idle() -> None:
    await get_job_store().create_run(run_id="run-i", thread_id="t-c", panel="bottom-up",
                                     tab_id="tab-c", job_group_id="g-i", plan={})


V3_DOC = {
    "schema_version": 3,
    "active_tab_id": None,
    "panel_active": {"top-down": None, "bottom-up": "tab-9"},
    "tabs": [{
        "tab_id": "tab-9", "title": "Untitled-1", "origin": "user", "panel": "bottom-up",
        "source": "user", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "positions": {"a": {"x": 10, "y": 20}}, "runs": [], "selection": [],
    }],
    "updated_at": "2026-09-11T00:00:00Z",
}


# ── cases ────────────────────────────────────────────────────────────────────

class Case:
    def __init__(self, interface: str, name: str, schema: str, request: dict, status: int = 200,
                 seed: Callable[..., Any] | None = None, before: Callable[[TestClient, Path], None] | None = None,
                 patch: Callable[[pytest.MonkeyPatch], None] | None = None):
        self.interface, self.name, self.schema = interface, name, schema
        self.request, self.status, self.seed, self.before = request, status, seed, before
        self.patch = patch

    @property
    def id(self) -> str:
        return f"{self.interface}/{self.name}"

    @property
    def path(self) -> Path:
        return CONTRACTS / "fixtures" / self.interface / f"{self.name}.json"


def _stat(**q: str) -> dict:
    return {"method": "GET", "path": "/dag-tab-status",
            "query": {"thread_id": "t-c", "tab_id": "tab-c", "panel": "bottom-up", **q}}


def _log_before(c: TestClient, tmp: Path) -> None:
    run = tmp / "run"
    run.mkdir()
    (run / "msconvert_stdout.log").write_text("line one\nline two\n")


def _out_before(c: TestClient, tmp: Path) -> None:
    out = tmp / "n_out.tsv"
    out.write_text("h1\th2\nr1\tx\nr2\ty\nr3\tz\n")

    async def go() -> None:
        store = get_job_store()
        await seed_thread(store, "t-c")
        await store.ensure_lineage_root("r-o", str(tmp), thread_id="t-c")
        await store.insert_node(_node("n-o", "COMPLETED", "2026-05-22T00:00:01+00:00", root="r-o",
                                      files=[str(out)], tool="msconvert"))
    c.portal.call(go)


def _put_then(body: dict, *, first: bool = True) -> Callable[[TestClient, Path], None]:
    def go(c: TestClient, tmp: Path) -> None:
        if first:
            r = c.put("/graph-docs", json={"thread_id": "t-g", "doc": V3_DOC, "base_version": 0})
            assert r.status_code == 200, r.text
    return go


def _patch_after_put(c: TestClient, tmp: Path) -> None:
    _put_then({})(c, tmp)
    r = c.patch("/graph-docs", json={"thread_id": "t-g", "ops": [
        {"op": "set_fields", "op_id": "c-0", "panel": "bottom-up", "tab_id": "tab-9", "base_rev": 1,
         "fields": {"title": "Theirs"}}]})
    assert r.status_code == 200, r.text


def _always_stale(mp: pytest.MonkeyPatch) -> None:
    """Every pre-check reads a tab that changed before the write: the route gives up (503 BUSY)."""
    from topdown_agent.repos import graph_docs as store_mod

    ticks = iter(range(10_000))
    mp.setattr(store_mod, "doc_stamps", lambda doc, ops: {"tick": next(ticks)})


CASES: list[Case] = [
    Case("dag-tab-status", "empty", "dag-tab-status.json", _stat(thread_id="t-none")),
    Case("dag-tab-status", "latest-per-step", "dag-tab-status.json", _stat(), seed=_seed_status_basic),
    Case("dag-tab-status", "queued-and-stale", "dag-tab-status.json", _stat(), seed=_seed_status_flags),
    Case("dag-tab-status", "needs-decision", "dag-tab-status.json", _stat(job_group_id="g-c"),
         seed=_seed_status_run_group),
    Case("dag-tab-status", "unplaced-step", "dag-tab-status.json", _stat(), seed=_seed_status_unplaced),
    Case("dag-tab-status", "run-queued", "dag-tab-status.json", _stat(), seed=_seed_run_queued),
    Case("dag-tab-status", "run-running-no-node", "dag-tab-status.json", _stat(), seed=_seed_run_running),
    Case("dag-tab-status", "run-cancelling", "dag-tab-status.json", _stat(), seed=_seed_run_cancelling),
    Case("dag-tab-status", "run-interrupted", "dag-tab-status.json", _stat(), seed=_seed_run_interrupted),
    Case("dag-tab-status", "failed-shards", "dag-tab-status.json", _stat(), seed=_seed_failed_shards),
    Case("dag-tab-status", "partial-shards", "dag-tab-status.json", _stat(), seed=_seed_partial_shards),
    Case("dag-tab-status", "verified-steps", "dag-tab-status.json", _stat(), seed=_seed_verified_steps),
    Case("graph-docs", "get-missing", "graph-docs-get.json",
         {"method": "GET", "path": "/graph-docs", "query": {"thread_id": "t-g"}}),
    Case("graph-docs", "get-v3", "graph-docs-get.json",
         {"method": "GET", "path": "/graph-docs", "query": {"thread_id": "t-g"}},
         before=_put_then({})),
    Case("graph-docs", "put-200", "graph-docs-put-200.json",
         {"method": "PUT", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "doc": V3_DOC, "base_version": 0}}),
    Case("graph-docs", "put-409", "graph-docs-put-409.json",
         {"method": "PUT", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "doc": V3_DOC, "base_version": 0}}, status=409,
         before=_put_then({})),
    Case("graph-docs", "patch-200", "graph-docs-patch-200.json",
         {"method": "PATCH", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "ops": [{"op": "set_fields", "op_id": "c-1", "panel": "bottom-up",
                                                "tab_id": "tab-9", "base_rev": 1, "fields": {"title": "Renamed"}}]}},
         before=_put_then({})),
    Case("graph-docs", "patch-409", "graph-docs-patch-409.json",
         {"method": "PATCH", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "ops": [{"op": "set_fields", "op_id": "c-2", "panel": "bottom-up",
                                                "tab_id": "tab-9", "base_rev": 1, "fields": {"title": "Mine"}}]}},
         status=409, before=_patch_after_put),
    Case("graph-docs", "patch-400", "graph-docs-patch-400.json",
         {"method": "PATCH", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "ops": [
              {"op": "set_fields", "op_id": "c-3", "panel": "bottom-up", "tab_id": "tab-9", "base_rev": 1,
               "fields": {"title": "One"}},
              {"op": "set_fields", "op_id": "c-3", "panel": "bottom-up", "tab_id": "tab-9", "base_rev": 1,
               "fields": {"title": "Two"}}]}},
         status=400, before=_put_then({})),
    Case("graph-docs", "patch-503", "graph-docs-patch-503.json",
         {"method": "PATCH", "path": "/graph-docs",
          "body": {"thread_id": "t-g", "ops": [{"op": "set_fields", "op_id": "c-4", "panel": "bottom-up",
                                                "tab_id": "tab-9", "base_rev": 1, "fields": {"steps": []}}]}},
         status=503, before=_put_then({}), patch=_always_stale),
    Case("graph-docs", "put-400", "graph-docs-put-400.json",
         {"method": "PUT", "path": "/graph-docs",
          "body": {
              "thread_id": "t-g",
              "base_version": 0,
              "doc": {"schema_version": 3, "tabs": [{"tab_id": "t", "panel": "middle"}]},
          }},
         status=400),
    Case("dag-tab-runs", "list", "dag-tab-runs.json",
         {"method": "GET", "path": "/dag-tab-runs",
          "query": {"thread_id": "t-c", "tab_id": "tab-c", "panel": "bottom-up"}}, seed=_seed_tab_runs),
    Case("dag-tab-runs-steps", "one-step", "dag-tab-runs-steps.json",
         {"method": "GET", "path": "/dag-tab-runs/steps/convert[A]",
          "query": {"thread_id": "t-c", "tab_id": "tab-c", "panel": "bottom-up"}}, seed=_seed_tab_runs),
    Case("dag-tab-runs-steps", "shards-all", "dag-tab-runs-steps.json",
         {"method": "GET", "path": "/dag-tab-runs/steps/convert[A]",
          "query": {"thread_id": "t-c", "tab_id": "tab-c", "panel": "bottom-up",
                    "shards": "all", "limit": "1"}}, seed=_seed_tab_runs),
    Case("log-content", "tail", "log-content.json",
         {"method": "GET", "path": "/log-content", "query": {"output_dir": "<TMP>/run"}},
         before=_log_before),
    Case("log-content", "reset", "log-content.json",
         {"method": "GET", "path": "/log-content",
          "query": {"output_dir": "<TMP>/run", "offset": "9", "file_token": "stale-generation"}},
         before=_log_before),
    Case("log-content", "no-log", "log-content.json",
         {"method": "GET", "path": "/log-content", "query": {"output_dir": "<TMP>"}}),
    Case("node-output", "page", "node-output-ok.json",
         {"method": "GET", "path": "/node-output",
          "query": {"node_id": "n-o", "path": "<TMP>/n_out.tsv", "lines": "2"}}, before=_out_before),
    Case("node-output", "refused-403", "node-output-error.json",
         {"method": "GET", "path": "/node-output", "query": {"node_id": "n-o", "path": "/etc/passwd"}},
         status=403, before=_out_before),
    Case("api-tools", "list", "api-tools.json", {"method": "GET", "path": "/api/tools"}),
    Case("run-decision", "offered", "run-decision.json",
         {"method": "GET", "path": "/dag/runs/g-d/decision"}, seed=_seed_decision_offered),
    Case("run-decision", "idle", "run-decision.json",
         {"method": "GET", "path": "/dag/runs/g-i/decision"}, seed=_seed_decision_idle),
]


# ── normalisation: only what a run makes up (ids from the clock, temp dirs, the registry hash) ──

def normalise(case: Case, body: Any, tmp: Path) -> Any:
    t = str(tmp)

    def walk(v: Any, key: str | None = None) -> Any:
        if isinstance(v, dict):
            return {k: walk(x, key if key == "panel_updated_at" else k) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x, key) for x in v]
        if isinstance(v, str):
            if key == "file_token" and case.interface == "log-content":
                # Only device/inode are machine-specific; keep sampled hashes and cursor.
                return re.sub(r"^\d+:\d+:", "<DEV>:<INO>:", v)
            if key in ("rev", "registry_rev") and re.fullmatch(r"[0-9a-f]{16}", v):
                return REV
            if key == "epoch" and case.interface == "graph-docs":      # a tab's creation code: made up per run
                return "<EPOCH>"
            if key == "finished_at":        # run_summary / run list: the moment the run was closed
                return TS
            if key in ("at", "panel_updated_at") or (
                    key == "updated_at" and case.interface == "graph-docs" and v != V3_DOC["updated_at"]):
                return TS
            return v.replace(t, "<TMP>")
        return v

    out = walk(body)
    if case.interface == "api-tools":
        # the catalogue differs per machine: two rows that always exist, with what depends on the
        # machine (is the program there, which version) fixed; the row's key list stays real
        keep = sorted((r for r in out["tools"] if r.get("name") in ("msconvert", "toppic")),
                      key=lambda r: r["name"])
        out["tools"] = [{k: _MACHINE.get(k, v) for k, v in r.items()} for r in keep]
        for key in ("warnings", "config_warnings"):
            if key in out:
                out[key] = []
    return out


_MACHINE = {"available": True, "unavailable_reason": None, "version": None, "verified": True,
            "state": "ok", "source": None, "supply": None, "reason_code": None}


def _call(client: TestClient, req: dict, tmp: Path) -> Any:
    sub = lambda v: v.replace("<TMP>", str(tmp)) if isinstance(v, str) else v  # noqa: E731
    params = {k: sub(v) for k, v in (req.get("query") or {}).items()}
    return client.request(req["method"], req["path"], params=params, json=req.get("body"))


def _validator(schema_file: str) -> Draft202012Validator:
    return Draft202012Validator(json.loads((CONTRACTS / schema_file).read_text("utf-8")))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_response_matches_schema_and_golden(case: Case, api_client: TestClient, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    if case.patch:
        case.patch(monkeypatch)
    if case.before:
        case.before(api_client, tmp_path)
    if case.seed:
        api_client.portal.call(seed_thread, get_job_store(), "t-c")
        api_client.portal.call(case.seed)
    body = case.request.get("body")
    if body is not None and case.status != 400:       # the request side of the contract: what the front end may send
        verb = "patch" if "-patch-" in case.schema else "put"
        req_schema = case.schema.rsplit(f"-{verb}-", 1)[0] + f"-{verb}-request.json"
        errors = sorted(e.message for e in _validator(req_schema).iter_errors(body))
        assert not errors, f"{case.id} request breaks {req_schema}: {errors[:5]}"
    resp = _call(api_client, case.request, tmp_path)
    assert resp.status_code == case.status, resp.text
    errors = sorted(e.message for e in _validator(case.schema).iter_errors(resp.json()))
    assert not errors, f"{case.id} breaks {case.schema}: {errors[:5]}"
    got = {"interface": case.interface, "schema": case.schema, "request": case.request,
           "status": case.status, "response": normalise(case, resp.json(), tmp_path)}
    if UPDATE:
        case.path.parent.mkdir(parents=True, exist_ok=True)
        case.path.write_text(json.dumps(got, indent=2, ensure_ascii=False, sort_keys=True) + "\n", "utf-8")
        return
    assert case.path.is_file(), f"no golden for {case.id}: run scripts/update_contracts.py"
    assert got == json.loads(case.path.read_text("utf-8")), f"{case.id} differs from its golden"


def test_every_golden_has_a_case() -> None:
    """A fixture nothing produces any more is a contract nobody checks."""
    known = {c.path for c in CASES}
    on_disk = {p for p in (CONTRACTS / "fixtures").glob("*/*.json")}   # legacy/ is front-end-only
    assert on_disk == known, f"orphans: {sorted(map(str, on_disk - known))}; missing: {sorted(map(str, known - on_disk))}"


LEGACY = sorted((CONTRACTS / "fixtures").glob("*/legacy/*.json"))


@pytest.mark.parametrize("path", LEGACY, ids=lambda p: f"{p.parent.parent.name}/legacy/{p.name}")
def test_legacy_fixtures_match_their_own_schema(path: Path) -> None:
    fx = json.loads(path.read_text("utf-8"))
    errors = sorted(e.message for e in _validator(fx["schema"]).iter_errors(fx["response"]))
    assert not errors, errors[:5]


# ── the front end reads a synced copy: it must be the same files ─────────────

def dir_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((x for x in root.rglob("*") if x.is_file()), key=lambda x: x.relative_to(root).as_posix()):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def test_front_end_copy_is_the_backend_directory(generated_frontend_schemas: Path) -> None:
    sync_script = generated_frontend_schemas / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"
    generated_contracts = generated_frontend_schemas / "agent-chat-ui" / "src" / "generated" / "contracts"
    result = subprocess.run(["node", str(sync_script), "--check"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert dir_hash(generated_contracts) == dir_hash(CONTRACTS)


@pytest.mark.parametrize("field", list(_MACHINE) + ["warnings", "config_warnings"])
def test_tools_normalisation_never_invents_fields(field: str, tmp_path: Path) -> None:
    case = next(c for c in CASES if c.interface == "api-tools")
    body = json.loads(case.path.read_text("utf-8"))["response"]
    target = body if field in ("warnings", "config_warnings") else body["tools"][0]
    del target[field]
    got = normalise(case, body, tmp_path)
    target = got if field in ("warnings", "config_warnings") else got["tools"][0]
    assert field not in target, f"normalisation invented {field}"


def test_tools_schema_rejects_missing_verified() -> None:
    case = next(c for c in CASES if c.interface == "api-tools")
    body = json.loads(case.path.read_text("utf-8"))["response"]
    body["tools"][0]["future_field"] = True
    assert not list(_validator(case.schema).iter_errors(body))
    del body["tools"][0]["verified"]
    assert any("verified" in e.message for e in _validator(case.schema).iter_errors(body))


@pytest.mark.parametrize("field", ["size", "start", "has_more_before", "encoding", "reset", "busy", "partial_tail"])
def test_log_schema_requires_seek_fields(field: str, api_client: TestClient, tmp_path: Path) -> None:
    body = api_client.get("/log-content", params={"output_dir": str(tmp_path)}).json()
    assert not list(_validator("log-content.json").iter_errors(body))
    del body[field]
    assert any(field in e.message for e in _validator("log-content.json").iter_errors(body))


def test_dag_tab_status_schema_drops_detached_and_adds_interrupted() -> None:
    schema = json.loads((CONTRACTS / "dag-tab-status.json").read_text("utf-8"))
    step_states = schema["properties"]["steps"]["additionalProperties"]["properties"]["state"]["enum"]
    tab_states = schema["properties"]["tab_state"]["enum"]
    summary_statuses = schema["properties"]["run_summary"]["properties"]["status"]["enum"]
    assert "detached" not in step_states
    assert "detached" not in tab_states and "interrupted" in tab_states
    assert "interrupted" in summary_statuses


def test_put_request_schema_keeps_base_version_optional_for_428(api_client: TestClient) -> None:
    req_schema = json.loads((CONTRACTS / "graph-docs-put-request.json").read_text("utf-8"))
    assert "base_version" not in req_schema["required"]
    resp = api_client.put("/graph-docs", json={"thread_id": "t-428", "doc": V3_DOC})
    assert resp.status_code == 428, resp.text

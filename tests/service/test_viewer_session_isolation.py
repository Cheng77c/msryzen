"""Session isolation tests for dataset slugs, adaptation state dirs, and viewer-stage ledgers."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools import visualize as viz
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import viewer_client as vc
from topdown_agent.workspace import WorkspaceResolver, layout


async def _make_shared_workspace_tool(tmp_path: Path, ws: Path, *threads: str):
    store = await make_job_store(tmp_path)
    t_store = ThreadStore(store.database)
    for tid in threads:
        await seed_thread(store, tid, ws)
    resolver = WorkspaceResolver(t_store)
    adapter = MagicMock()
    adapter.workspace_root = str(ws)
    adapter.path_context = resolver.path_context
    adapter._jm = NS(_store=store)
    adapter.query_job = store.get_node
    (tool,) = viz.build_visualize_tools(adapter)
    return store, tool


def _cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def _seed_owned_datasets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ws: Path,
) -> tuple[object, object, dict[str, dict], tuple[str, ...]]:
    run1 = ws / layout.PRODUCT_RUNS_DIR / "run-t1" / "msconvert"
    run_ui = ws / layout.PRODUCT_RUNS_DIR / "run-ui" / "msconvert"
    ext = ws / "ext_spectra"
    for folder in (run1, run_ui, ext):
        folder.mkdir(parents=True)
        (folder / "s1.mzML").write_bytes(b"<mzML/>")
    store, tool = await _make_shared_workspace_tool(tmp_path, ws, "t1", "t2")
    await store.ensure_lineage_root("rt-t1", str(ws / "a.mzML"), thread_id="t1")
    for nid, out in (("n-prep", run1), ("n-ui", run_ui)):
        await store.insert_node(NodeFact(
            node_id=nid, root_id="rt-t1", parent_node_id=None, job_group_id=None,
            tool="msconvert", params={}, output_dir=str(out), status="COMPLETED", output_files=[],
        ))
    path_slug = vc.slug_for_path(str(ext.resolve()))
    datasets = {
        slug: {"slug": slug, "name": slug, "source_path": str(src), "analysis_mode": "TOP_DOWN",
               "cutoffs": [{"kind": "prsm", "prsm_count": 3}]}
        for slug, src in (("node-n-prep", run1), ("node-n-ui", run_ui), (path_slug, ext), ("adapted-s1", ws / "other"))
    }
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    monkeypatch.setattr(vc, "prepare", lambda *, candidates, slug, name, **kw: {
        "slug": slug, "url": f"https://viewer.example.org:443/datasets/{slug}", "views": [], "counts": {},
    })
    monkeypatch.setattr(vc, "start_format_adaptation", lambda **kw: {
        "case_id": "c-own", "status": "CREATED", "version": 1, "url": "https://viewer.example.org:443/agent-import-cases/c-own",
    })
    monkeypatch.setattr(vc, "adaptation_case_status", lambda cid: {
        "case_id": cid, "status": "SUCCESS", "settled": True, "url": "u",
        "dataset_slug": "adapted-s1", "dataset_url": "https://viewer.example.org:443/datasets/adapted-s1",
    })
    monkeypatch.setattr(vc, "list_datasets", lambda: list(datasets.values()))
    assert json.loads(await tool.ainvoke({"action": "prepare", "node_id": "n-prep"}, _cfg("t1")))["ok"]
    assert json.loads(await tool.ainvoke(
        {"action": "prepare", "path": "ext_spectra", "import_type": "MZML_ONLY"}, _cfg("t1"),
    ))["ok"]
    assert json.loads(await tool.ainvoke({"action": "adapt", "path": "ext_spectra"}, _cfg("t1")))["ok"]
    assert json.loads(await tool.ainvoke({"action": "status", "case_id": "c-own"}, _cfg("t1")))["ok"]
    return store, tool, datasets, ("node-n-prep", path_slug, "node-n-ui", "adapted-s1")


@pytest.mark.asyncio
async def test_status_and_open_enforce_session_slug_ownership_across_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    ws = tmp_path / "shared_ws"
    store, tool, datasets, owned = await _seed_owned_datasets(monkeypatch, tmp_path, ws)
    try:
        remote: list[tuple[str, str]] = []
        monkeypatch.setattr(vc, "get_dataset", lambda s: remote.append(("get", s)) or datasets.get(s))
        monkeypatch.setattr(vc, "capability_report", lambda s: remote.append(("cap", s)) or {"views": [
            {"view_id": "spectra", "title": "Spectra", "route": "/datasets/{slug}", "availability": "AVAILABLE"},
        ]})
        monkeypatch.setattr(vc, "check_entity", lambda s, v, e=None, sc=None: remote.append(("ent", s)) or {
            "entity_id": "1", "summary": {"prsm_id": 1, "scan": "10"},
        })
        monkeypatch.setattr(vc, "deep_link", lambda s, v=None, e=None, c=None: (
            remote.append(("link", s)) or f"https://viewer.example.org:443/datasets/{s}"
        ))

        for slug in owned:
            for tid in ("t2", ""):
                s_env = json.loads(await tool.ainvoke({"action": "status", "slug": slug}, _cfg(tid)))
                o_env = json.loads(await tool.ainvoke(
                    {"action": "open", "slug": slug, "view": "spectra", "entity_id": "1"}, _cfg(tid),
                ))
                assert not s_env["ok"] and s_env["error_code"] == "INVALID_ARGUMENT", (tid, slug, s_env)
                assert not o_env["ok"] and o_env["error_code"] == "INVALID_ARGUMENT", (tid, slug, o_env)
        ws_env = json.loads(await tool.ainvoke({"action": "status", "slug": "   "}, _cfg("t1")))
        assert not ws_env["ok"] and ws_env["error_code"] == "INVALID_ARGUMENT"
        assert remote == []

        for slug in owned:
            s_ok = json.loads(await tool.ainvoke({"action": "status", "slug": slug}, _cfg("t1")))
            o_ok = json.loads(await tool.ainvoke({"action": "open", "slug": slug}, _cfg("t1")))
            assert s_ok["ok"] and s_ok["data"]["imported"] is True, (slug, s_ok)
            assert o_ok["ok"] and o_ok["data"]["url"].endswith(f"/datasets/{slug}"), (slug, o_ok)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_adapt_tool_omits_cases_url_and_blocks_state_and_unisolated_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    ws = tmp_path / "shared_ws"
    t1_state = layout.thread_state_dir(ws, "t1")
    t1_state.mkdir(parents=True)
    (t1_state / "adaptation-cases.json").write_text('{"case_ids": ["c-secret"]}', encoding="utf-8")
    (ws / "data.tsv").write_text("a\n1\n", encoding="utf-8")
    staged_host = ws / "staged_host"
    (staged_host / ".viewer-stage" / "old" / ".run").mkdir(parents=True)
    (staged_host / ".viewer-stage" / "old" / ".run" / "staging-created.json").write_text("{}", encoding="utf-8")
    (staged_host / "table.tsv").write_text("b\n2\n", encoding="utf-8")
    (ws / "state_alias").symlink_to(t1_state, target_is_directory=True)

    store, tool = await _make_shared_workspace_tool(tmp_path, ws, "t1", "t2")
    try:
        sent: list[dict] = []
        monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
        monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")

        def fake_request(method: str, url: str, payload: dict | None = None, timeout: float = 30.0):
            sent.append({"method": method, "url": url, "payload": payload})
            return 201, {"case_id": "c-t2", "status": "CREATED", "version": 1}

        monkeypatch.setattr(vc, "_request", fake_request)

        for blocked in (".msryzen/state", ".msryzen/state/threads", ".msryzen/state/threads/t1", "state_alias"):
            env = json.loads(await tool.ainvoke({"action": "adapt", "path": blocked}, _cfg("t2")))
            assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT", (blocked, env)
        assert sent == []

        ws_env = json.loads(await tool.ainvoke({"action": "adapt", "path": str(ws)}, _cfg("t2")))
        host_env = json.loads(await tool.ainvoke({"action": "adapt", "path": "staged_host"}, _cfg("t2")))
        assert ws_env["ok"] and host_env["ok"]
        assert "cases_url" not in ws_env["data"] and "cases_url" not in host_env["data"]

        ws_src = Path(sent[0]["payload"]["source_path"])
        host_src = Path(sent[1]["payload"]["source_path"])
        assert ws_src != ws and (ws_src / "data.tsv").is_file()
        assert host_src != staged_host and (host_src / "table.tsv").is_file()
        for src in (ws_src, host_src):
            assert not any(
                p.name in ("adaptation-cases.json", ".run", ".viewer-stage", "staging-created.json")
                or layout.has_dir(p.relative_to(src).parts, layout.STATE_DIR)
                for p in src.rglob("*")
            )
    finally:
        await store.close()

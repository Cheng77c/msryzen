"""The `visualize` tool: four operations over a stubbed viewer.

The client itself is covered in ``tests/service/test_viewer_client.py``; what
is asserted here is the tool's half — which envelope the model gets back, that
a node that cannot be visualised is answered with words instead of a request,
and that a call still reaching the viewer does so off the event loop.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from pydantic import ValidationError

CJK = re.compile(r"[　-〿一-鿿＀-￯]")

from langchain_core.tools import BaseTool

from topdown_agent.agent import permissions
from topdown_agent.agent.tools import visualize as viz
from topdown_agent.service import viewer_client as vc
from topdown_agent.service import viewer_stage
from topdown_agent.workspace import layout

_REAL_PLAN_IMPORT = viewer_stage.plan_import


def _node(**kw):
    return SimpleNamespace(**{
        "node_id": "01a0-abc", "root_id": "root1", "tool": "toppic", "status": "COMPLETED",
        "output_dir": f"/ws/{layout.PRODUCT_RUNS_DIR}/20260915T1000-x-abc/td__99/toppic",
        "job_group_id": "99", "parent_node_id": "p", **kw})


#: The tool plus the node table its adapter reads, so a test can change what
#: the run looks like (a pydantic tool object refuses extra attributes).
class Built(NamedTuple):
    tool: BaseTool
    nodes: dict[str, object]


@pytest_asyncio.fixture
async def tool(monkeypatch, tmp_path, file_workspace):
    # These nodes point at paths that do not exist; what the run records say
    # about mzML is covered by the staging tests below and in tests/api.
    async def passthrough(store, node, base, scope):
        return base, None
    monkeypatch.setattr(viewer_stage, "plan_import", passthrough)
    adapter = MagicMock()
    adapter.workspace_root = str(tmp_path)
    await file_workspace(adapter, "t1", workspace=tmp_path)
    adapter._jm._store.get_root_thread = AsyncMock(return_value="t1")
    adapter._jm._store.list_nodes_by_job_group = AsyncMock(return_value=[])
    nodes: dict[str, object] = {"01a0-abc": _node()}

    async def query_job(node_id):
        return nodes.get(node_id)

    adapter.query_job = query_job
    built = viz.build_visualize_tools(adapter)
    assert len(built) == 1
    return Built(built[0], nodes)


@pytest.fixture
def fake_viewer(monkeypatch):
    """Records what the tool asked the viewer to do."""
    calls: list[tuple] = []

    def prepare(*, candidates, slug, name, **kw):
        calls.append(("prepare", tuple(candidates), slug, name))
        return {"slug": slug, "url": f"https://viewer.example.org:443/datasets/{slug}",
                "name": name, "analysis_mode": "TOP_DOWN", "cutoff": "prsm",
                "counts": {"prsms": 131},
                "views": [{"id": "td.prsms", "title": "Top-Down PrSMs",
                           "url": f"https://viewer.example.org:443/datasets/{slug}/prsm/prsms"}]}

    def get_dataset(slug):
        calls.append(("get_dataset", slug))
        return {"slug": slug, "name": "n", "analysis_mode": "TOP_DOWN",
                "cutoffs": [{"kind": "prsm", "prsm_count": 131}]} if slug == "known" else None

    def capability_report(slug):
        return {"views": [{"view_id": "td.prsms", "title": "Top-Down PrSMs",
                           "route": "/datasets/{slug}/{cutoff}/prsms",
                           "availability": "AVAILABLE"}]}

    def deep_link(slug, view=None, entity_id=None, cutoff=None):
        calls.append(("deep_link", slug, view, entity_id))
        return f"https://viewer.example.org:443/datasets/{slug}/prsm/prsms/{entity_id}"

    def check_entity(slug, view, entity_id=None, scan=None, cutoff=None):
        calls.append(("check_entity", slug, view, entity_id, scan))
        if scan == "4828" and entity_id in (None, "281"):
            return {"entity_id": "281", "summary": {**PRSM_279, "prsm_id": 281, "scan": "4828"}}
        return {"entity_id": entity_id, "summary": {**PRSM_279, "prsm_id": int(entity_id)}}

    def thread_datasets(thread_id, *, run_dirs=None):
        calls.append(("thread_datasets", thread_id, run_dirs))
        return [{"slug": "node-a", "name": "toppic 01a0",
                 "url": "https://viewer.example.org:443/datasets/node-a"}] if thread_id == "t1" else []

    monkeypatch.setattr(viz.vc, "prepare", prepare)
    monkeypatch.setattr(viz.vc, "get_dataset", get_dataset)
    monkeypatch.setattr(viz.vc, "capability_report", capability_report)
    monkeypatch.setattr(viz.vc, "deep_link", deep_link)
    monkeypatch.setattr(viz.vc, "check_entity", check_entity)
    monkeypatch.setattr(viz.vc, "thread_datasets", thread_datasets)
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    return calls


def _cfg(thread_id="t1"):
    return {"configurable": {"thread_id": thread_id}}


async def _call(built, **args) -> dict:
    thread = args.pop("_thread", "t1")
    return json.loads(await built.tool.ainvoke(args, _cfg(thread)))


# ── prepare ──────────────────────────────────────────────────────────────────

async def test_prepare_returns_a_link_the_reply_can_carry(tool, fake_viewer):
    env = await _call(tool, action="prepare", node_id="01a0-abc")
    assert env["ok"] and env["data"]["viewable"] is True
    assert env["data"]["url"] == "https://viewer.example.org:443/datasets/node-01a0-abc"
    assert env["data"]["views"][0]["title"] == "Top-Down PrSMs"
    assert "https://viewer.example.org:443/datasets/node-01a0-abc" in env["message"]


async def test_prepare_hands_the_viewer_the_run_directory_first(tool, fake_viewer):
    await _call(tool, action="prepare", node_id="01a0-abc")
    (_, candidates, slug, name), = [c for c in fake_viewer if c[0] == "prepare"]
    assert candidates[0][0].endswith("/td__99")
    assert slug == "node-01a0-abc" and name.startswith("toppic ")


async def test_a_step_with_no_viewer_is_answered_in_words_not_with_a_request(
        tool, fake_viewer):
    tool.nodes["01a0-abc"] = _node(tool="msfragger-closed")
    env = await _call(tool, action="prepare", node_id="01a0-abc")
    assert env["ok"] and env["data"]["viewable"] is False
    assert "暂无交互可视化" in env["message"]
    assert not [c for c in fake_viewer if c[0] == "prepare"]


async def test_a_step_that_has_not_finished_is_refused_with_its_status(tool, fake_viewer):
    tool.nodes["01a0-abc"] = _node(status="RUNNING")
    env = await _call(tool, action="prepare", node_id="01a0-abc")
    assert not env["ok"] and env["error_code"] == "NODE_NOT_COMPLETED"
    assert "RUNNING" in env["message"]


async def test_an_unknown_step_is_an_argument_error(tool, fake_viewer):
    env = await _call(tool, action="prepare", node_id="nope")
    assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"


async def test_a_bare_directory_needs_to_say_what_is_in_it(tool, fake_viewer, tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "ions.mzML").write_text("<mzML/>")
    env = await _call(tool, action="prepare", path="run1")
    assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"
    assert "import_type" in env["message"]
    env = await _call(tool, action="prepare", path="run1", import_type="MZML_ONLY")
    assert env["ok"]
    (_, candidates, _, _), = [c for c in fake_viewer if c[0] == "prepare"]
    # Exactly what was declared — no "let the viewer decide" fallback
    # (tests/service/test_viewer_client.py says why).
    assert candidates == ((str(run), "MZML_ONLY"),)


async def test_g4fix1_a_diann_directory_gets_the_same_refusal_as_a_diann_node(tool, fake_viewer, tmp_path):
    """DIA-NN 1.8 writes no all_report.parquet; the directory route must not reach the viewer."""
    (tmp_path / "run1").mkdir()
    with pytest.raises(ValidationError):
        await _call(tool, action="prepare", path="run1", import_type="BU_DIA_NN")
    env = json.loads(await tool.tool.coroutine(
        action="prepare", path="run1", import_type="BU_DIA_NN", config=_cfg("t1"),
    ))
    assert env["ok"] and env["data"]["viewable"] is False
    assert not [c for c in fake_viewer if c[0] == "prepare"]


def test_g4fix1_the_tool_text_does_not_recommend_bu_dia_nn() -> None:
    import inspect
    assert "BU_DIA_NN" not in inspect.getsource(viz)


async def test_prepare_needs_one_of_node_id_or_path(tool, fake_viewer):
    for args in ({}, {"node_id": "01a0-abc", "path": "/d"}):
        env = await _call(tool, action="prepare", **args)
        assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"


# ── status / list / open ─────────────────────────────────────────────────────

async def test_status_tells_an_unimported_dataset_apart_from_an_imported_one(tool, fake_viewer, monkeypatch):
    monkeypatch.setattr(viz.vc, "thread_datasets", lambda tid, **_kw: (
        [{"slug": "known"}, {"slug": "unimported"}] if tid == "t1" else []
    ))
    env = await _call(tool, action="status", slug="known")
    assert env["ok"] and env["data"]["imported"] is True and env["data"]["views"][0]["id"] == "td.prsms"
    env = await _call(tool, action="status", slug="unimported")
    assert env["ok"] and env["data"]["imported"] is False and "prepare" in env["message"]
    calls_before = len(fake_viewer)
    denied = await _call(tool, action="status", slug="unknown")
    assert not denied["ok"] and denied["error_code"] == "INVALID_ARGUMENT"
    assert [c for c in fake_viewer[calls_before:] if c[0] == "get_dataset"] == []


async def test_list_is_scoped_to_this_conversation(tool, fake_viewer):
    env = await _call(tool, action="list")
    assert [d["slug"] for d in env["data"]["datasets"]] == ["node-a"]
    env = await _call(tool, action="list", _thread="other")
    assert env["data"]["datasets"] == []
    assert "no viewable datasets" in env["message"]


async def test_list_isolates_threads_in_same_workspace_using_db_run_dirs(
    monkeypatch, tmp_path, file_workspace,
):
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.runtime.models import NodeFact

    store = await make_job_store(tmp_path)
    try:
        ws = tmp_path / "shared_ws"
        run_a = ws / layout.PRODUCT_RUNS_DIR / "run-a" / "toppic"
        run_b = ws / layout.PRODUCT_RUNS_DIR / "run-b" / "toppic"
        run_a.mkdir(parents=True)
        run_b.mkdir(parents=True)
        ext = tmp_path / "external_runs" / "ext-1"
        ext.mkdir(parents=True)
        await seed_thread(store, "t-a", ws)
        await seed_thread(store, "t-b", ws)
        await store.ensure_lineage_root("rt-a", str(ws / "a.mzML"), thread_id="t-a")
        await store.ensure_lineage_root("rt-b", str(ws / "b.mzML"), thread_id="t-b")
        await store.insert_node(NodeFact(
            node_id="nd-a", root_id="rt-a", parent_node_id=None, job_group_id="ga",
            tool="toppic", params={}, output_dir=str(run_a), status="COMPLETED", output_files=[],
        ))
        await store.insert_node(NodeFact(
            node_id="nd-ext", root_id="rt-a", parent_node_id=None, job_group_id="ge",
            tool="toppic", params={}, output_dir=str(ext), status="COMPLETED", output_files=[],
        ))
        await store.insert_node(NodeFact(
            node_id="nd-b", root_id="rt-b", parent_node_id=None, job_group_id="gb",
            tool="toppic", params={}, output_dir=str(run_b), status="COMPLETED", output_files=[],
        ))
        adapter = MagicMock()
        adapter.workspace_root = str(ws)
        await file_workspace(adapter, "t-a", workspace=ws)
        await file_workspace(adapter, "t-b", workspace=ws)
        adapter._jm = SimpleNamespace(_store=store)
        adapter.query_job = AsyncMock(return_value=None)
        (built,) = viz.build_visualize_tools(adapter)
        monkeypatch.setattr(vc, "list_datasets", lambda: [
            {"slug": "ds-a", "name": "A", "source_path": str(ws / layout.PRODUCT_RUNS_DIR / "run-a")},
            {"slug": "ds-ext", "name": "E", "source_path": str(ext)},
            {"slug": "ds-b", "name": "B", "source_path": str(run_b)},
        ])
        monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
        env = json.loads(await built.ainvoke(
            {"action": "list"}, {"configurable": {"thread_id": "t-a"}},
        ))
        assert str(ws) not in json.dumps(env)
        by_slug = {d["slug"]: d for d in env["data"]["datasets"]}
        assert list(by_slug) == ["ds-ext", "ds-a"]
        assert by_slug["ds-a"]["source_path"] == f"{layout.PRODUCT_RUNS_DIR}/run-a"
        assert by_slug["ds-ext"]["source_path"] == str(ext)
    finally:
        await store.close()


def _own_known(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(viz.vc, "thread_datasets", lambda tid, **_kw: [{"slug": "known"}] if tid == "t1" else [])


async def test_open_builds_the_deep_link_for_one_entity(tool, fake_viewer, monkeypatch):
    _own_known(monkeypatch)
    env = await _call(tool, action="open", slug="known", view="prsms", entity_id="91")
    assert env["ok"]
    assert env["data"]["url"].endswith("/datasets/known/prsm/prsms/91")
    assert ("deep_link", "known", "prsms", "91") in fake_viewer


#: What the viewer says PrSM 279 of the B29 dataset is (scan 4826, not 4828).
PRSM_279 = {"prsm_id": 279, "scan": "4826", "protein_accession": "sp|Q9CQ75|NDUA2_MOUSE_2_99",
            "proteoform_mass": 10933.8422, "e_value": 9.429e-10, "mass_shift_count": 1}


async def test_open_says_which_row_the_link_opens(tool, fake_viewer, monkeypatch):
    _own_known(monkeypatch)
    env = await _call(tool, action="open", slug="known", view="prsms", entity_id="279")
    assert env["ok"] and env["data"]["summary"]["scan"] == "4826"
    assert env["data"]["summary"]["mass_shift_count"] == 1
    assert "scan 4826" in env["message"] and "E=9.43e-10" in env["message"]


async def test_open_by_scan_links_the_id_the_viewer_uses(tool, fake_viewer, monkeypatch):
    _own_known(monkeypatch)
    env = await _call(tool, action="open", slug="known", view="prsms", scan=4828)
    assert env["ok"] and env["data"]["entity_id"] == "281"
    assert env["data"]["url"].endswith("/prsms/281")
    assert ("check_entity", "known", "prsms", None, "4828") in fake_viewer
    assert ("deep_link", "known", "prsms", "281") in fake_viewer


async def test_a_link_to_the_wrong_row_is_refused_with_the_right_id(tool, fake_viewer, monkeypatch):
    _own_known(monkeypatch)
    def mismatch(*a, **kw):
        raise vc.ViewerError("编号 279 打开的是 scan 4826 的那条，不是 scan 4828；"
                             "scan 4828 对应的编号是 281", code="SCAN_MISMATCH",
                             data={"summary": PRSM_279, "candidates": [{"prsm_id": 281}]})
    monkeypatch.setattr(viz.vc, "check_entity", mismatch)
    env = await _call(tool, action="open", slug="known", view="prsms",
                      entity_id="279", scan="4828")
    assert not env["ok"] and env["error_code"] == "SCAN_MISMATCH"
    assert "281" in env["message"] and "url" not in env["data"]
    assert env["data"]["candidates"] == [{"prsm_id": 281}]
    assert not [c for c in fake_viewer if c[0] == "deep_link"]


async def test_a_plain_view_link_is_not_checked(tool, fake_viewer, monkeypatch):
    _own_known(monkeypatch)
    env = await _call(tool, action="open", slug="known", view="prsms")
    assert env["ok"] and "summary" not in env["data"]
    assert not [c for c in fake_viewer if c[0] == "check_entity"]


async def test_a_viewer_error_keeps_its_code_and_its_retryability(tool, monkeypatch):
    _own_known(monkeypatch)
    def unreachable(*a, **kw):
        raise vc.ViewerError("连不上可视化服务", code="VIEWER_UNREACHABLE", retryable=True)
    monkeypatch.setattr(viz.vc, "deep_link", unreachable)
    env = await _call(tool, action="open", slug="known", view="prsms")
    assert not env["ok"] and env["error_code"] == "VIEWER_UNREACHABLE"
    assert "retryable" not in env                    # next_step says "do not retry"


async def test_a_viewer_server_error_is_not_marked_retryable(tool, monkeypatch):
    _own_known(monkeypatch)
    # The viewer client flags a 5xx or an unparseable answer as retryable; under L2 §4.1 only a
    # timeout, an upstream 429 or lock contention is.
    def broken(*a, **kw):
        raise vc.ViewerError("viewer returned HTTP 500", code="VIEWER_ERROR", retryable=True)
    monkeypatch.setattr(viz.vc, "deep_link", broken)
    env = await _call(tool, action="open", slug="known", view="prsms")
    assert env["error_code"] == "VIEWER_ERROR" and "retryable" not in env


async def test_prepare_reports_a_viewer_root_refusal_without_an_internal_path(tool, monkeypatch):
    from tests.service.test_viewer_client import FakeViewer

    viewer = FakeViewer()

    def outside_root(method, url, payload=None, timeout=30.0):
        status, body = viewer(method, url, payload, timeout)
        if method == "POST" and url.endswith("/imports"):
            viewer.jobs[body["job_id"]] = {
                "status": "failed",
                "error": r"'D:\work\jobs\.viewer-stage\n1' is not in the subpath of 'C:\project'",
            }
        return status, body

    monkeypatch.setattr(vc, "_request", outside_root)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://127.0.0.1:7004")
    env = await _call(tool, action="prepare", node_id="01a0-abc")
    assert env["error_code"] == "IMPORT_PATH_OUTSIDE_ROOT", env
    assert env["ok"] is False and "retryable" not in env
    assert "表格" in env["message"] and "url" not in env.get("data", {})
    assert "subpath" not in env["message"] and ".viewer-stage" not in env["message"]
    assert viewer.job_seq == 1


async def test_an_unknown_action_names_the_four_that_exist(tool, fake_viewer):
    with pytest.raises(ValidationError):
        await _call(tool, action="render")
    env = json.loads(await tool.tool.coroutine(action="render", config=_cfg("t1")))
    assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"
    for action in ("prepare", "status", "list", "open"):
        assert action in env["message"]


# ── the parallel gate's view of it ───────────────────────────────────────────

def test_the_three_query_ops_are_read_only_and_prepare_is_not():
    assert permissions.is_read_only("visualize", {"action": "status"}) is True
    assert permissions.is_read_only("visualize", {"action": "list"}) is True
    assert permissions.is_read_only("visualize", {"action": "open"}) is True
    assert permissions.is_read_only("visualize", {"action": "prepare"}) is False
    # No action → the tool-level fallback, which is the conservative one.
    assert permissions.is_read_only("visualize", {}) is False


def test_the_tool_says_everything_to_the_model_in_english() -> None:
    """B30: `open` came back with "可以在浏览器里打开：…" in an English session.

    Every string this module produces — the argument descriptions, the refusals,
    the tool description — is read by the model, and Chinese in an English
    conversation is exactly the pull that sent B20's replies off language. What
    is written for a person (docstrings, comments) is exempt: the model never
    sees it.
    """
    tree = ast.parse(Path(viz.__file__).read_text(encoding="utf-8"))
    docstrings = {
        id(n.body[0].value) for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.body and isinstance(n.body[0], ast.Expr)
        and isinstance(n.body[0].value, ast.Constant)
    }
    offenders = [
        f"{viz.__name__}:{n.lineno}  {n.value[:60]}" for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
        and id(n) not in docstrings and CJK.search(n.value)
    ]
    assert offenders == []


def test_visualize_never_interrupts_the_user_in_either_mode(tmp_path):
    """Nothing it does leaves the deployment: it writes one row into a display
    database that can be rebuilt from the node's output at any time."""
    for mode in ("auto", "interactive"):
        for action in ("prepare", "status", "list", "open"):
            decision = permissions.decide(
                "visualize", {"action": action}, {"approval_mode": mode},
                workspace_root=str(tmp_path))
            assert decision.behavior == "allow", (mode, action)


# ── AB-8：内部服务不可用时，agent 拿到的话不暴露内部组件 ───────────────────────

async def test_an_unreachable_viewer_gives_the_model_words_that_name_no_internal_service(
        tool, monkeypatch):
    _own_known(monkeypatch)
    def unreachable(*a, **kw):
        raise vc.ViewerError("连不上可视化服务（http://127.0.0.1:50021/api）：refused",
                             code="VIEWER_UNREACHABLE", retryable=True)
    monkeypatch.setattr(viz.vc, "deep_link", unreachable)
    env = await _call(tool, action="open", slug="known", view="prsms")
    assert env["error_code"] == "VIEWER_UNREACHABLE"
    assert "graphical results are not provided this time" in env["next_step"]
    for word in ("可视化服务", "50021", "viewer"):
        assert word not in env["message"].lower() and word not in env["next_step"].lower()


def test_the_visualization_card_does_not_tell_the_user_the_service_is_down():
    card = (Path(viz.__file__).parents[2] / "skills/visualization/SKILL.md").read_text("utf-8")
    assert "告诉用户可视化服务当前不可用" not in card
    assert "本次不提供图形化结果" in card


async def test_prepare_follows_an_alias_to_its_origin(tool, fake_viewer):
    tool.nodes["orig"] = _node(node_id="orig")
    tool.nodes["alias"] = _node(node_id="alias", output_dir=None,
                                metadata={"reused_from": "orig"})
    env = await _call(tool, action="prepare", node_id="alias")
    assert env["data"]["viewable"] is True and fake_viewer[0][2] == "node-orig", env


async def test_an_alias_whose_origin_is_gone_is_answered_in_words(tool, fake_viewer):
    tool.nodes["d"] = _node(node_id="d", output_dir=None, metadata={"reused_from": "gone"})
    env = await _call(tool, action="prepare", node_id="d")
    assert env["data"]["viewable"] is False and fake_viewer == []


async def test_prepare_for_toppic_without_a_recorded_mzml_answers_with_words(
        tool, fake_viewer, monkeypatch):
    monkeypatch.setattr(viewer_stage, "plan_import", _REAL_PLAN_IMPORT)
    tool.nodes["01a0-abc"] = _node(inputs=[])
    env = await _call(tool, action="prepare", node_id="01a0-abc")
    assert env["ok"] and env["data"]["viewable"] is False
    assert "mzML" in env["message"]
    assert not [c for c in fake_viewer if c[0] == "prepare"]


# ── adapt, saved recipes & AutoSearch trial staging ──────────────────────────

async def test_adapt_action_creates_case_for_finished_node_and_refuses_unfinished(
        tool, monkeypatch, tmp_path):
    out = tmp_path / layout.PRODUCT_RUNS_DIR / "r1" / "bu__1" / "diann"
    out.mkdir(parents=True)
    (out / "report.tsv").write_text("Protein.Group\nP1\n")
    tool.nodes["n-diann"] = _node(
        node_id="n-diann", tool="diann", status="COMPLETED",
        output_dir=str(out), output_files=[str(out / "report.tsv")], inputs=[],
    )
    tool.nodes["n-run"] = _node(node_id="n-run", tool="diann", status="RUNNING", output_dir=str(out))

    called: list[dict] = []
    monkeypatch.setattr(
        viz.vc,
        "start_format_adaptation",
        lambda **kw: called.append(kw) or {
            "case_id": "case-11",
            "status": "CREATED",
            "version": 1,
            "format_name": kw["format_name"],
            "data_type": kw["data_type"],
            "url": "https://viewer.example.org:443/agent-import-cases/case-11",
        },
    )

    bad = await _call(tool, action="adapt", node_id="n-run")
    assert not bad["ok"] and bad["error_code"] == "NODE_NOT_COMPLETED"

    ok = await _call(tool, action="adapt", node_id="n-diann")
    assert ok["ok"] is True
    assert ok["data"]["case_id"] == "case-11"
    assert "https://viewer.example.org:443/agent-import-cases/case-11" in ok["message"]
    assert called[0]["format_name"] == "diann" and called[0]["data_type"] == "BOTTOM_UP"


async def test_prepare_uses_saved_recipe_for_unbuilt_tool_node(tool, monkeypatch, tmp_path):
    out = tmp_path / layout.PRODUCT_RUNS_DIR / "r1" / "bu__2" / "msfragger"
    out.mkdir(parents=True)
    (out / "psm.tsv").write_text("Peptide\nPEPTIDER\n")
    tool.nodes["n-frag"] = _node(
        node_id="n-frag", tool="msfragger-closed", status="COMPLETED",
        output_dir=str(out), output_files=[str(out / "psm.tsv")], inputs=[],
    )
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    recipe = {"recipe_id": "fragpipe-psm", "name": "FragPipe PSM", "version": 2}
    monkeypatch.setattr(viz.vc, "probe_node_recipe_and_adapt", lambda _n: (recipe, False))
    monkeypatch.setattr(
        viz.vc,
        "prepare_with_recipe",
        lambda *, recipe, source_path, name, **kw: {
            "slug": "bu-frag",
            "url": "https://viewer.example.org:443/datasets/bu-frag",
            "name": name,
            "views": [{"id": "bu.matches", "title": "Matches", "url": "https://viewer.example.org:443/datasets/bu-frag/matches"}],
            "counts": {"matches": 99},
            "via_recipe": {"recipe_id": "fragpipe-psm", "name": "FragPipe PSM", "version": 2},
        },
    )
    env = await _call(tool, action="prepare", node_id="n-frag")
    assert env["ok"] and env["data"]["viewable"] is True
    assert env["data"]["via_recipe"]["recipe_id"] == "fragpipe-psm"
    assert "https://viewer.example.org:443/datasets/bu-frag" in env["message"]


async def test_prepare_stages_autosearch_final_trial_directory(tool, fake_viewer, tmp_path):
    spectra = tmp_path / "spectra" / "s1.mzML"
    spectra.parent.mkdir()
    spectra.write_bytes(b"<mzML/>")
    run_dir = tmp_path / "autosearch" / "run_1"
    (run_dir / "trials").mkdir(parents=True)
    trial = run_dir / "final" / "trial_001"
    trial.mkdir(parents=True)
    (trial / "s1_ms2_toppic_prsm.tsv").write_text("Prsm ID\n1\n")
    (run_dir / "config.json").write_text(json.dumps({"mzml_path": str(spectra)}), encoding="utf-8")

    env = await _call(tool, action="prepare", path=str(trial), import_type="TD_TOPPIC_NATIVE")
    assert env["ok"] and env["data"]["viewable"] is True
    (_, candidates, _, _), = [c for c in fake_viewer if c[0] == "prepare"]
    staged = Path(candidates[0][0])
    assert staged == run_dir / ".viewer-stage" / "trial_001"
    assert (staged / "msconvert" / "s1.mzML").is_file()


def test_adapt_is_not_read_only_and_is_allowed_in_both_modes(tmp_path):
    assert permissions.is_read_only("visualize", {"action": "adapt"}) is False
    for mode in ("auto", "interactive"):
        decision = permissions.decide(
            "visualize", {"action": "adapt"}, {"approval_mode": mode},
            workspace_root=str(tmp_path),
        )
        assert decision.behavior == "allow"


# ── prepare: a directory one level off the run root ─────────────────────────

def _layout_viewer(monkeypatch, supported: set[str]):
    """A viewer that reads only the directories in *supported* (as the real one refuses the rest)."""
    asked: list[str] = []

    def prepare(*, candidates, slug, name, **kw):
        asked.append(candidates[0][0])
        if not any(c[0] in supported for c in candidates):
            raise vc.ViewerError("viewer: layout not supported", code="UNSUPPORTED_LAYOUT")
        return {"slug": slug, "url": f"https://viewer.example.org:443/datasets/{slug}",
                "name": name, "views": []}

    monkeypatch.setattr(viz.vc, "prepare", prepare)
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    return asked


def _run_tree(tmp_path):
    run = tmp_path / "jobs" / "t1" / "history" / "best_run"
    for sub in ("topfd", "toppic", "msconvert"):
        (run / sub).mkdir(parents=True)
    return run


async def test_a_subdirectory_of_the_run_is_replaced_by_the_run_root(tool, monkeypatch, tmp_path):
    run = _run_tree(tmp_path)
    real_run = str(run.resolve())
    rel_run = str(run.relative_to(tmp_path))
    _layout_viewer(monkeypatch, {real_run})
    env = await _call(tool, action="prepare", path=str(run / "toppic"), import_type="TD_TOPPIC_NATIVE")
    assert env["ok"] and env["data"]["viewable"] is True
    assert env["data"]["used_path"] == rel_run
    assert rel_run in env["message"] and str(tmp_path) not in env["message"]


async def test_a_parent_of_the_run_is_replaced_by_its_only_subdirectory(tool, monkeypatch, tmp_path):
    run = _run_tree(tmp_path)
    parent = run.parent / "only_one"
    parent.mkdir()
    run.rename(parent / "run")
    real_run = str((parent / "run").resolve())
    rel_run = str((parent / "run").relative_to(tmp_path))
    _layout_viewer(monkeypatch, {real_run})
    env = await _call(tool, action="prepare", path=str(parent), import_type="TD_TOPPIC_NATIVE")
    assert env["ok"] and env["data"]["used_path"] == rel_run


async def test_several_subdirectories_are_listed_not_guessed(tool, monkeypatch, tmp_path):
    base = tmp_path / "jobs" / "t1" / "history"
    for name in ("run_a", "run_b"):
        (base / name).mkdir(parents=True)
    asked = _layout_viewer(monkeypatch, set())
    env = await _call(tool, action="prepare", path=str(base), import_type="TD_TOPPIC_NATIVE")
    assert not env["ok"] and env["error_code"] == "UNSUPPORTED_LAYOUT"
    assert "run_a" in env["message"] and "run_b" in env["message"]
    assert "format adaptation" in env["message"]
    assert str(base / "run_a") not in asked and str(base / "run_b") not in asked


async def test_a_parent_outside_the_session_workspace_is_never_tried(tool, monkeypatch, tmp_path):
    ws_run = tmp_path / "ws_run"
    ws_run.mkdir()
    (ws_run / "toppic").mkdir()
    # The workspace root is the session boundary: its parent and the root itself are out.
    asked = _layout_viewer(monkeypatch, {str(tmp_path.resolve()), str(tmp_path.parent.resolve())})
    env = await _call(tool, action="prepare", path=str(ws_run / "toppic"), import_type="TD_TOPPIC_NATIVE")
    assert not env["ok"] and env["error_code"] == "UNSUPPORTED_LAYOUT"
    assert str(tmp_path.resolve()) not in asked and str(tmp_path.parent.resolve()) not in asked


async def test_a_truly_unsupported_layout_still_fails_as_before(tool, monkeypatch, tmp_path):
    run = _run_tree(tmp_path)
    _layout_viewer(monkeypatch, set())
    env = await _call(tool, action="prepare", path=str(run / "toppic"), import_type="TD_TOPPIC_NATIVE")
    assert not env["ok"] and env["error_code"] == "UNSUPPORTED_LAYOUT"
    assert "retryable" not in env


# ── endlessIter F7/F8 ────────────────────────────────────────────────────────

async def test_adapt_by_path_sends_a_link_free_copy_to_the_viewer(tool, monkeypatch, tmp_path):
    run = tmp_path / layout.PRODUCT_RUNS_DIR / "r1"
    report = run / "g1" / "report"
    report.mkdir(parents=True)
    (report / "psm.tsv").write_text("psm\n")
    pep = run / "g1" / "search" / "a.pepXML"
    pep.parent.mkdir()
    pep.write_text("<pepXML/>")
    (report / "a.pepXML").symlink_to(pep)
    called: list[dict] = []
    monkeypatch.setattr(viz.vc, "start_format_adaptation", lambda **kw: called.append(kw) or {
        "case_id": "case-12", "url": "https://viewer.example.org:443/agent-import-cases/case-12"})
    env = await _call(tool, action="adapt", path=str(report), data_type="BOTTOM_UP")
    assert env["ok"] is True, env
    source = Path(called[0]["source_path"])
    assert source != report and not viewer_stage._has_symlink(source)
    assert (source / "a.pepXML").read_text() == "<pepXML/>"
    assert called[0]["format_name"] == "report"


async def test_an_unreachable_viewer_leaves_its_reason_in_the_backend_log(tool, monkeypatch, caplog):
    _own_known(monkeypatch)
    def unreachable(*a, **kw):
        raise vc.ViewerError("连不上可视化服务（http://127.0.0.1:50021/api）：refused",
                             code="VIEWER_UNREACHABLE", retryable=True)
    monkeypatch.setattr(viz.vc, "deep_link", unreachable)
    with caplog.at_level("WARNING", logger=viz.__name__):
        env = await _call(tool, action="open", slug="known", view="prsms")
    assert env["error_code"] == "VIEWER_UNREACHABLE" and "retryable" not in env
    assert any("50021" in r.getMessage() for r in caplog.records if r.name == viz.__name__)


async def test_prepare_by_path_registers_and_scans_an_external_root(tmp_path, fake_viewer, file_workspace):
    ws = tmp_path / "workspace"
    ws.mkdir()
    source = tmp_path / "external" / "spectra"
    source.mkdir(parents=True)
    (source / "ions.mzML").write_text("<mzML/>")
    adapter = SimpleNamespace(_workspace_root=ws)
    config = await file_workspace(adapter)
    (ws / "spectra").symlink_to(source, target_is_directory=True)
    viewer = viz.build_visualize_tools(adapter)[0]

    env = json.loads(await viewer.ainvoke(
        {"action": "prepare", "path": "spectra", "import_type": "MZML_ONLY"}, config))

    assert env["ok"] and env["data"]["viewable"], env
    (_, candidates, _, _), = fake_viewer
    assert Path(candidates[0][0]) == source
    ctx = await adapter.path_context(config["configurable"]["thread_id"])
    assert set(ctx.roots.values()) == {ws, source.parent}


async def test_prepare_returned_view_ids_can_all_be_opened_directly(
    tool, monkeypatch, tmp_path,
) -> None:
    from tests.service.test_viewer_client import FakeViewer

    viewer = FakeViewer()
    slug = "node-01a0-abc"
    viewer.reports[slug] = {
        "views": [
            {"view_id": "spectra", "title": "Spectra", "route": "/datasets/{slug}", "availability": "AVAILABLE"},
            {"view_id": "td.prsms", "title": "Top-Down PrSMs",
             "route": "/datasets/{slug}/{cutoff}/prsms", "availability": "AVAILABLE"},
            {"view_id": "td.proteoforms", "title": "Top-Down Proteoforms",
             "route": "/datasets/{slug}/{cutoff}/proteoforms", "availability": "AVAILABLE"},
            {"view_id": "bu.peptides", "title": "Bottom-Up Peptides",
             "route": "/datasets/{slug}/peptides", "availability": "AVAILABLE"},
            {"view_id": "fragment_annotation", "title": "Fragment Annotation",
             "route": "/datasets/{slug}/fragments", "availability": "AVAILABLE"},
            {"view_id": "custom.ion_mobility", "title": "Ion Mobility",
             "route": "/datasets/{slug}/im", "availability": "PARTIAL"},
            {"view_id": "td.proteins", "title": "Disabled Proteins",
             "route": "/datasets/{slug}/{cutoff}/proteins", "availability": "DISABLED"},
        ],
    }
    monkeypatch.setattr(vc, "_request", viewer)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")

    prep = await _call(tool, action="prepare", node_id="01a0-abc")
    assert prep["ok"] is True and prep["data"]["viewable"] is True, prep
    returned_ids = [item["id"] for item in prep["data"]["views"]]
    assert returned_ids == [
        "spectra",
        "td.prsms",
        "td.proteoforms",
        "bu.peptides",
        "fragment_annotation",
        "custom.ion_mobility",
    ]
    for item in prep["data"]["views"]:
        opened = await _call(tool, action="open", slug=prep["data"]["slug"], view=item["id"])
        assert opened["ok"] is True, (item, opened)
        assert opened["data"]["url"] == item["url"]

    alias_open = await _call(tool, action="open", slug=prep["data"]["slug"], view="PRSMS")
    assert alias_open["ok"] is True and alias_open["data"]["url"].endswith("/prsm/prsms")
    empty_open = await _call(tool, action="open", slug=prep["data"]["slug"], view="")
    assert empty_open["ok"] is True and empty_open["data"]["url"].endswith(f"/datasets/{slug}")


async def test_a_slow_viewer_lets_the_model_retry_once_and_names_no_internal_service(tool, monkeypatch):
    _own_known(monkeypatch)
    def slow(*a, **kw):
        raise vc.ViewerError(
            "可视化服务响应超时（http://127.0.0.1:50021/api）",
            code="VIEWER_TIMEOUT",
            retryable=True,
        )

    monkeypatch.setattr(viz.vc, "deep_link", slow)
    env = await _call(tool, action="open", slug="known", view="prsms")
    assert env["error_code"] == "VIEWER_TIMEOUT" and env["retryable"] is True
    assert "retry" in env["message"].lower() and "retry" in env["next_step"].lower()
    for word in ("可视化服务", "50021", "viewer"):
        assert word not in env["message"].lower() and word not in env["next_step"].lower()


async def test_node_id_with_import_type_ignores_import_type_and_notes_it(tool, fake_viewer):
    env = await _call(tool, action="prepare", node_id="01a0-abc", import_type="TD_TOPPIC_HTML")
    assert env["ok"] and env["data"]["viewable"] is True
    assert env["data"]["ignored_import_type"] == "TD_TOPPIC_HTML"


async def _register_case(
    built: Built, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, case_id: str = "c-1", thread_id: str = "t1",
) -> None:
    src = tmp_path / f"adapt_src_{thread_id}_{case_id}"
    src.mkdir(parents=True, exist_ok=True)
    (src / "result.tsv").write_text("col\n1\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(viz.vc, "start_format_adaptation", lambda **kw: {
            "case_id": case_id, "status": "CREATED", "version": 1,
            "format_name": kw["format_name"], "data_type": kw["data_type"],
            "url": f"https://viewer.example.org/agent-import-cases/{case_id}",
        })
        env = await _call(built, _thread=thread_id, action="adapt", path=src.name)
    assert env["ok"] is True, env


async def test_a_waiting_adaptation_case_asks_the_model_to_relay_its_question(tool, monkeypatch, tmp_path):
    await _register_case(tool, monkeypatch, tmp_path)
    monkeypatch.setattr(
        viz.vc,
        "adaptation_case_status",
        lambda cid: {
            "case_id": cid,
            "status": "NEEDS_USER",
            "settled": True,
            "url": "https://viewer.example.org/agent-import-cases/c-1",
            "question": "What unit does RT use?",
        },
    )
    env = await _call(tool, action="status", case_id="c-1")
    assert env["ok"] and env["data"]["status"] == "NEEDS_USER"
    assert "What unit does RT use?" in env["message"]
    assert 'action="reply"' in env["message"] and "do not answer it yourself" in env["message"]


async def test_a_finished_adaptation_case_gives_the_link(tool, monkeypatch, tmp_path):
    await _register_case(tool, monkeypatch, tmp_path)
    monkeypatch.setattr(
        viz.vc,
        "adaptation_case_status",
        lambda cid: {
            "case_id": cid,
            "status": "SUCCESS",
            "settled": True,
            "url": "https://viewer.example.org/agent-import-cases/c-1",
            "dataset_url": "https://v/datasets/s",
        },
    )
    env = await _call(tool, action="status", case_id="c-1")
    assert "https://v/datasets/s" in env["message"]


async def test_a_failed_and_running_adaptation_case_report_status(tool, monkeypatch, tmp_path):
    await _register_case(tool, monkeypatch, tmp_path)
    monkeypatch.setattr(
        viz.vc,
        "adaptation_case_status",
        lambda cid: {"case_id": cid, "status": "FAILED", "settled": True, "url": "u", "failure": "bad header"},
    )
    failed_env = await _call(tool, action="status", case_id="c-1")
    assert failed_env["ok"] and "bad header" in failed_env["message"]

    monkeypatch.setattr(
        viz.vc,
        "adaptation_case_status",
        lambda cid: {"case_id": cid, "status": "BUILDING", "settled": False, "url": "u"},
    )
    running_env = await _call(tool, action="status", case_id="c-1")
    assert running_env["ok"] and 'action="status"' in running_env["message"]


async def test_reply_passes_the_users_answer(tool, monkeypatch, tmp_path):
    await _register_case(tool, monkeypatch, tmp_path)
    sent = []
    monkeypatch.setattr(
        viz.vc,
        "reply_to_adaptation_case",
        lambda cid, text: sent.append((cid, text)) or {"case_id": cid, "status": "ANALYZING"},
    )
    env = await _call(tool, action="reply", case_id="c-1", message="minutes")
    assert env["ok"] and sent == [("c-1", "minutes")]


async def test_reply_without_an_answer_is_refused(tool):
    env = await _call(tool, action="reply", case_id="c-1")
    assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"


async def test_case_status_and_reply_refuse_other_and_missing_session_without_remote(
    tool, monkeypatch, tmp_path, file_workspace,
):
    await _register_case(tool, monkeypatch, tmp_path, case_id="c-own", thread_id="t1")
    remote: list[tuple[str, str]] = []
    def _fake_status(cid: str) -> dict:
        remote.append(("status", cid))
        return {"case_id": cid, "status": "BUILDING", "settled": False, "url": "u"}

    monkeypatch.setattr(viz.vc, "adaptation_case_status", _fake_status)
    monkeypatch.setattr(
        viz.vc, "reply_to_adaptation_case",
        lambda cid, text: remote.append(("reply", cid)) or {"case_id": cid, "status": "ANALYZING"},
    )

    for kwargs in (
        {"_thread": "t2", "action": "status", "case_id": "c-own"},
        {"_thread": "t2", "action": "reply", "case_id": "c-own", "message": "x"},
        {"_thread": "t1", "action": "status", "case_id": "c-unknown"},
        {"_thread": "t1", "action": "reply", "case_id": "c-unknown", "message": "x"},
        {"_thread": "", "action": "status", "case_id": "c-own"},
        {"_thread": "", "action": "reply", "case_id": "c-own", "message": "x"},
    ):
        env = await _call(tool, **kwargs)
        assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT", (kwargs, env)
    assert remote == []

    no_ws_tool = viz.build_visualize_tools(SimpleNamespace())[0]
    for args in ({"action": "status", "case_id": "c-own"}, {"action": "reply", "case_id": "c-own", "message": "x"}):
        env = json.loads(await no_ws_tool.ainvoke(args, _cfg("t1")))
        assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT"
    assert remote == []

    rebuilt_adapter = MagicMock()
    rebuilt_adapter.workspace_root = str(tmp_path)
    await file_workspace(rebuilt_adapter, "t1", workspace=tmp_path)
    rebuilt = viz.build_visualize_tools(rebuilt_adapter)[0]
    ok_status = json.loads(await rebuilt.ainvoke({"action": "status", "case_id": "c-own"}, _cfg("t1")))
    ok_reply = json.loads(await rebuilt.ainvoke({"action": "reply", "case_id": "c-own", "message": "ok"}, _cfg("t1")))
    assert ok_status["ok"] and ok_reply["ok"]
    assert remote == [("status", "c-own"), ("reply", "c-own")]


async def test_whitespace_case_id_is_rejected_without_remote(tool, monkeypatch, tmp_path):
    await _register_case(tool, monkeypatch, tmp_path, case_id="c-trim", thread_id="t1")
    remote: list[tuple[str, str]] = []
    def _fake_status(cid: str) -> dict:
        remote.append(("status", cid))
        return {"case_id": cid, "status": "BUILDING", "settled": False, "url": "u"}

    monkeypatch.setattr(viz.vc, "adaptation_case_status", _fake_status)
    monkeypatch.setattr(
        viz.vc, "reply_to_adaptation_case",
        lambda cid, text: remote.append(("reply", cid)) or {"case_id": cid, "status": "ANALYZING"},
    )
    monkeypatch.setattr(viz.vc, "get_dataset", lambda slug: remote.append(("dataset", slug)) or None)

    for args in (
        {"action": "status", "case_id": "   "},
        {"action": "status", "case_id": ""},
        {"action": "reply", "case_id": " \t\n ", "message": "ok"},
    ):
        env = await _call(tool, **args)
        assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT", (args, env)
    assert remote == []

    ok_s = await _call(tool, action="status", case_id="  c-trim ")
    ok_r = await _call(tool, action="reply", case_id=" c-trim  ", message="ok")
    assert ok_s["ok"] and ok_r["ok"]
    assert remote == [("status", "c-trim"), ("reply", "c-trim")]


async def test_adapt_refuses_dot_run_directory_and_subdirectory_without_remote(tool, monkeypatch, tmp_path):
    dot_run = tmp_path / layout.PRODUCT_RUNS_DIR / "r1" / "step" / ".run"
    sub = dot_run / "nested"
    sub.mkdir(parents=True)
    (dot_run / "env.json").write_text("{}", encoding="utf-8")
    alias = tmp_path / "run_alias"
    alias.symlink_to(dot_run, target_is_directory=True)
    started: list[dict] = []
    monkeypatch.setattr(
        viz.vc, "start_format_adaptation",
        lambda **kw: started.append(kw) or {"case_id": "x", "url": "u"},
    )

    for target in (str(dot_run), str(sub), "run_alias"):
        env = await _call(tool, action="adapt", path=target)
        assert not env["ok"] and env["error_code"] == "INVALID_ARGUMENT", (target, env)
    assert started == []


def test_reply_action_is_not_read_only_and_is_allowed_in_both_modes(tmp_path):
    assert permissions.is_read_only("visualize", {"action": "reply"}) is False
    for mode in ("auto", "interactive"):
        decision = permissions.decide(
            "visualize",
            {"action": "reply"},
            {"approval_mode": mode},
            workspace_root=str(tmp_path),
        )
        assert decision.behavior == "allow"


def test_the_visualization_card_covers_adaptation_case_followup():
    card = (Path(viz.__file__).parents[2] / "skills/visualization/SKILL.md").read_text("utf-8")
    assert "case_id" in card and "reply" in card

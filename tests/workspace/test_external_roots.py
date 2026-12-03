"""Reading outside the workspace and data directories (L9-W3; L9 §3.2, §5.1; L2 §7.1 tier 3)."""
from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from langchain_core.messages import HumanMessage

from tests.helpers.state import make_thread_store, seed_thread, state_env
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.prompts import build_prompt_messages
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from topdown_agent.runtime.thread_store import ThreadStore, locate, realpaths
from topdown_agent.workspace import (
    Workspace,
    WorkspaceError,
    WorkspacePathNotFoundError,
    WorkspaceResolver,
)
from topdown_agent.workspace.paths import resolve_user_path


async def _locate(tx, path: str) -> tuple[str, str]:
    """``locate`` for thread t1, its path resolved first (as a store write does)."""
    return await locate(tx, "t1", path, await realpaths([path]))


@pytest_asyncio.fixture
async def threads(tmp_path: Path) -> AsyncIterator[ThreadStore]:
    store = await make_thread_store(tmp_path)
    yield store
    await store.close()


def _adapter(tmp_path: Path, threads: ThreadStore) -> AgentAdapter:
    manager = MagicMock(get_lineage_tree=AsyncMock(return_value=MagicMock(root_id=None)))
    return AgentAdapter(job_manager=manager, tool_service=MagicMock(),
                        workspace_root=tmp_path / "default-ws", resolver=WorkspaceResolver(threads))


async def test_lineage_in_another_conversations_workspace_is_refused(
    threads: ThreadStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lineage inputs obey the same session isolation as the file tools."""
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path / "threads"))
    (tmp_path / "threads" / "a").mkdir(parents=True)
    ws_a = await seed_thread(threads, "A", tmp_path / "threads" / "a")
    await seed_thread(threads, "B", tmp_path / "threads" / "b")
    raw = ws_a / "a.raw"
    raw.write_text("x")
    adapter = _adapter(tmp_path, threads)
    await adapter.get_lineage(raw.name, thread_id="A")
    adapter._jm.get_lineage_tree.assert_awaited_once_with(str(raw.resolve()))
    with pytest.raises(WorkspaceError, match="another conversation"):
        await adapter.get_lineage(str(raw), thread_id="B")
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    await adapter.get_lineage(str(raw), thread_id="B")
    assert adapter._jm.get_lineage_tree.await_count == 2
    assert len((await adapter.path_context("B")).roots) == 1


async def test_lineage_input_at_a_credential_location_is_refused(
    threads: ThreadStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model secrets and config under <state> and key files outside are refused on every profile."""
    state = state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    await seed_thread(threads, "t1")
    keys = state / "secrets" / "models" / "anthropic-main"
    cfg = state / "config" / "models.yaml"
    pem = tmp_path / "keys" / "server.pem"
    for path in (keys, cfg, pem):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("secret")
    adapter = _adapter(tmp_path, threads)
    for path in (keys, keys.parent, cfg, pem):
        with pytest.raises(WorkspaceError, match="credential or secret"):
            await adapter.get_lineage(str(path), thread_id="t1")


async def test_read_outside_the_workspace_is_allowed(threads: ThreadStore, tmp_path: Path) -> None:
    await seed_thread(threads, "t1")
    outside = tmp_path / "data" / "a.raw"
    outside.parent.mkdir()
    outside.write_text("x")
    ctx = await WorkspaceResolver(threads).path_context("t1")
    assert (await resolve_user_path(str(outside), ctx, purpose="read")).host == outside.resolve()
    with pytest.raises(WorkspacePathNotFoundError):
        await resolve_user_path(str(tmp_path / "data" / "missing.raw"), ctx, purpose="read")


async def test_workflow_datasets_bind_external_root_once(threads: ThreadStore, tmp_path: Path) -> None:
    ws = await seed_thread(threads, "t1")
    data = tmp_path / "data"
    data.mkdir()
    raw = data / "input.raw"
    raw.write_bytes(b"fixture")
    (ws / "alias.raw").symlink_to(raw)
    adapter = _adapter(tmp_path, threads)
    adapter._svc.locate.return_value = ("/bin/true", None)
    for path in ("../data/input.raw", str(raw), "alias.raw"):
        result = await plan_run(adapter, RunRequest(
            thread_id="t1", steps=[{"step_id": "convert", "tool": "msconvert"}],
            raw_paths=[path], by_user=True,
        ), submitting=True)
        assert result.valid, result.errors
        assert result.graph.abs_raws == [str(raw)]
        assert set((await adapter.path_context("t1")).roots.values()) == {ws, data}


async def test_file_param_errors_name_each_step_and_keep_semantic_errors(threads: ThreadStore, tmp_path: Path) -> None:
    ws = await seed_thread(threads, "t1")
    (ws / "sample.mzML").write_text("<mzML></mzML>")
    adapter = _adapter(tmp_path, threads)
    adapter._svc.locate.return_value = ("/bin/true", None)
    result = await plan_run(adapter, RunRequest(
        thread_id="t1", raw_paths=["sample.mzML"], by_user=True,
        steps=[
            {"step_id": "first", "tool": "toppic", "params": {"variable_ptm_file_name": "missing-first.txt"}},
            {"step_id": "second", "tool": "toppic", "params": {"variable_ptm_file_name": "missing-second.txt"}},
            {"step_id": "deconvolve", "tool": "topfd", "params": {"max_charge": "not an integer"}},
        ],
    ), submitting=True)
    errors = {(error["code"], error["field"]) for error in result.errors}
    assert errors >= {
        ("INPUT_NOT_FOUND", "first.params.variable_ptm_file_name"),
        ("INPUT_NOT_FOUND", "second.params.variable_ptm_file_name"),
        ("INVALID_PARAM_VALUE", "steps.deconvolve.params.max_charge"),
    }


@pytest.mark.parametrize("source", ["run", "caller"])
async def test_file_param_resolution_follows_annotation_precedence(
    threads: ThreadStore, tmp_path: Path, source: str,
) -> None:
    ws = await seed_thread(threads, "t1")
    (ws / "channels.tsv").write_text("126 control\n127N treatment\n")
    (ws / "sample.mzML").write_text("<mzML></mzML>")
    adapter = _adapter(tmp_path, threads)
    adapter._svc.locate.return_value = ("/bin/true", None)
    override = {"quant": {"annotation_file": "missing-caller.tsv"}} if source == "caller" else None
    result = await plan_run(adapter, RunRequest(
        thread_id="t1", raw_paths=["sample.mzML"], by_user=True, annotation_path="channels.tsv", overrides=override,
        steps=[{"step_id": "quant", "tool": "ionquant", "params": {"annotation_file": "missing-step.tsv"}}],
    ), submitting=True)
    assert result.abs_annotation == str(ws / "channels.tsv")
    missing = [error["field"] for error in result.errors if error["code"] == "INPUT_NOT_FOUND"]
    assert missing == (["quant.params.annotation_file"] if source == "caller" else []), result.errors


async def test_selection_preview_resolves_inputs_without_registering_roots(threads: ThreadStore, tmp_path: Path):
    await seed_thread(threads, "t1")
    data = tmp_path / "data"
    data.mkdir()
    raw = data / "sample.mzML"
    raw.write_text("<mzML></mzML>")
    adapter = _adapter(tmp_path, threads)
    adapter._svc.locate.return_value = ("/bin/true", None)
    roots = (await adapter.path_context("t1")).roots
    plan = await plan_run(adapter, RunRequest(
        thread_id="t1", raw_paths=["../data/sample.mzML"],
        steps=[{"step_id": "convert", "tool": "msconvert",
                "inputs": {"spectra": {"from": "workflow.raw", "sample_keys": ["s1"]}}}],
    ), submitting=False)
    assert plan.graph is not None, plan.errors
    assert plan.graph.abs_raws == [str(raw)]
    assert (await adapter.path_context("t1")).roots == roots


@pytest.mark.parametrize("location", ["other-thread", "credentials"])
@pytest.mark.parametrize("entry", ["raw_paths", "file_param"])
async def test_plan_run_refuses_protected_input_paths(threads, tmp_path, monkeypatch, location, entry):
    state = state_env(monkeypatch, tmp_path)
    if location == "other-thread":
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
        monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path / "threads"))
        ws = await seed_thread(threads, "t1", tmp_path / "threads" / "own")
        protected = await seed_thread(threads, "t2", tmp_path / "threads" / "other")
        ws.mkdir(parents=True)
        protected.mkdir()
    else:
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
        ws = await seed_thread(threads, "t1")
        protected = state / "secrets" / "models"
        protected.mkdir(parents=True)
    (ws / "sample.mzML").write_text("<mzML></mzML>")
    adapter = _adapter(tmp_path, threads)
    adapter._svc.locate.return_value = ("/bin/true", None)
    roots = (await adapter.path_context("t1")).roots
    if entry == "raw_paths":
        path = protected / "protected.mzML"
        req = RunRequest(thread_id="t1", by_user=True, raw_paths=[str(path)],
                         steps=[{"step_id": "convert", "tool": "msconvert"}])
        field = "raw_paths"
    else:
        path = protected / "mods.txt"
        req = RunRequest(
            steps=[{"step_id": "search", "tool": "toppic", "params": {"variable_ptm_file_name": str(path)}}],
            thread_id="t1", by_user=True, raw_paths=["sample.mzML"],
        )
        field = "search.params.variable_ptm_file_name"
    path.write_text("fixture")
    plan = await plan_run(adapter, req, submitting=True)
    assert ("INPUT_REFUSED", field) in {(e["code"], e["field"]) for e in plan.errors}, plan.errors
    assert (await adapter.path_context("t1")).roots == roots


async def test_external_root_is_never_writable(threads: ThreadStore, tmp_path: Path) -> None:
    """A registered data directory is read-only: it never joins the write scope (L2 §7.1 tier 4)."""
    await seed_thread(threads, "t1")
    data = tmp_path / "data"
    data.mkdir()
    assert await threads.add_data_roots("t1", [str(data.resolve())]) == [str(data.resolve())]
    ctx = await WorkspaceResolver(threads).path_context("t1")
    assert (await resolve_user_path(str(data), ctx, purpose="read")).host == data.resolve()
    with pytest.raises(WorkspaceError, match="outside workspace"):
        await resolve_user_path(str(data / "out.txt"), ctx, purpose="write")


async def test_data_roots_lists_user_origin_only(threads: ThreadStore, tmp_path: Path) -> None:
    await seed_thread(threads, "t1")
    uploads, data = tmp_path / "uploads", tmp_path / "mydata"
    uploads.mkdir()
    data.mkdir()
    async with threads.database.write() as tx:
        await _locate(tx, str(uploads / "batch" / "a.raw"))
    assert await threads.data_roots("t1") == []
    assert await threads.add_data_roots("t1", [str(data.resolve())]) == [str(data.resolve())]
    assert await WorkspaceResolver(threads).data_roots("t1") == [str(data.resolve())]
    from topdown_agent.agent.turn_block import platform_context_text
    tail = platform_context_text(
        build_prompt_messages({}, [HumanMessage(content="hi")], workspace_root="/ws",
                              data_roots=await threads.data_roots("t1"))[-1]
    )
    assert "## Data directories" in tail and str(data.resolve()) in tail
    assert str(uploads) not in tail


async def test_user_root_upgrades_an_automatic_one(threads: ThreadStore, tmp_path: Path) -> None:
    await seed_thread(threads, "t1")
    data = tmp_path / "mydata"
    data.mkdir()
    async with threads.database.write() as tx:
        auto_id, _ = await _locate(tx, str(data / "a.raw"))
    await threads.add_data_roots("t1", [str(data.resolve())])
    sql = "SELECT root_id, origin FROM roots WHERE kind = 'external'"
    async with threads.database.read() as conn, conn.execute(sql) as cur:
        assert [tuple(r) for r in await cur.fetchall()] == [(auto_id, "user")]


async def test_data_roots_need_a_workspace(threads: ThreadStore, tmp_path: Path) -> None:
    from topdown_agent.workspace import WorkspaceNotSelectedError

    with pytest.raises(WorkspaceNotSelectedError):
        await threads.add_data_roots("no-ws", [str(tmp_path)])
    assert await threads.data_roots("no-ws") == []


def test_no_data_directories_block_without_data_roots() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    tail = platform_context_text(build_prompt_messages({}, [HumanMessage(content="hi")], workspace_root="/ws")[-1])
    assert "## Data directories" not in tail and "## Exposed files" not in tail
    assert "ask them to expose it" not in tail
    # out-of-bounds writes still answer PATH_OUT_OF_SCOPE: the model must not guess paths
    assert "On `PATH_OUT_OF_SCOPE`, do NOT guess the workspace path or retry path variations." in tail


def test_workspace_has_no_exposure_attributes(tmp_path: Path) -> None:
    workspace = Workspace(str(tmp_path / "ws"))
    assert not hasattr(workspace, "exposures") and not hasattr(workspace, "exposure_dirs")


async def test_deleting_a_keeps_an_upload_b_reaches_through_an_external_root(
    threads: ThreadStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import session_data
    from topdown_agent.runtime.store import JobStore

    uploads = tmp_path / "uploads"
    batch = uploads / "batch1"
    batch.mkdir(parents=True)
    (batch / "a.raw").write_text("x")
    (batch / "b.raw").write_text("y")
    monkeypatch.setenv("UPLOAD_DIR", str(uploads))
    store = JobStore(threads.database)
    await seed_thread(threads, "A", tmp_path / "ws-a")
    await seed_thread(threads, "B", tmp_path / "ws-b")
    await store.ensure_lineage_root("ra", str(batch / "a.raw"), thread_id="A")
    await threads.add_data_roots("B", [str(batch.resolve())])

    inv = await session_data.collect(store, "A", with_sizes=False)
    shared = {row["path"]: row for row in inv.shared_uploads}
    assert str(batch / "a.raw") in shared and shared[str(batch / "a.raw")]["referenced_by"] == ["B"]
    assert not any(it.path == str(batch / "a.raw") for it in inv.items)

    await threads.database.close()
    alone = await make_thread_store(tmp_path / "other")
    try:
        await seed_thread(alone, "A", tmp_path / "ws-a2")
        await JobStore(alone.database).ensure_lineage_root("ra", str(batch / "a.raw"), thread_id="A")
        inv = await session_data.collect(JobStore(alone.database), "A", with_sizes=False)
        assert any(it.path == str(batch / "a.raw") for it in inv.items)
    finally:
        await alone.close()

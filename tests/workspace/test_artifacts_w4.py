"""Artifact snapshot migration, position-based binding, and client directory invariance (L9-W4)."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_env
from tests.invariants.conftest import (
    materialise,
    run_stubbed,
    snapshot,
    snapshot_diff,
    stubbed_spec,
)
from topdown_agent.agent import goal, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import artifact_ops
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.repos import artifacts as artifact_repos
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import staging
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import WorkspaceResolver, layout, ledger

_EXCLUDED_ROOTS = (layout.PRODUCT_DIR,)
_THREAD = "t-w4"


def _is_managed(rel: str) -> bool:
    return any(rel == prefix or rel.startswith(prefix + "/") for prefix in _EXCLUDED_ROOTS)


def _client_snapshot(root: Path) -> dict[str, tuple[int, str]]:
    return {rel: meta for rel, meta in snapshot(root).items() if not _is_managed(rel)}


async def _setup_bench(tmp_path: Path, workspace: Path | None = None):
    ws = workspace or (tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    jobs = await make_job_store(tmp_path)
    await seed_thread(jobs, _THREAD, ws)
    resolver = WorkspaceResolver(ThreadStore(jobs.database))
    adapter = AgentAdapter(Mock(), Mock(), ws, resolver=resolver)
    store = ArtifactStore(jobs)
    tools = {t.name: t for t in build_artifact_tools(adapter, artifact_store=store)}
    return jobs, ws, store, tools


@pytest.mark.asyncio
async def test_artifact_snapshots_use_copy_file_check_space_and_msryzen_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, tuple[Path, ...]]] = []
    real_check = staging.check_space
    real_copy = staging.copy_file

    def _spy_check(sources, where):
        src_paths = tuple(Path(s) for s in sources)
        calls.append(("check_space", (*src_paths, Path(where))))
        return real_check(sources, where)

    def _spy_copy(src, dst):
        calls.append(("copy_file", (Path(src), Path(dst))))
        return real_copy(src, dst)

    monkeypatch.setattr(artifact_ops, "check_space", _spy_check)
    monkeypatch.setattr(artifact_ops, "copy_file", _spy_copy)
    jobs, ws, store, tools = await _setup_bench(tmp_path)

    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        src = ws / "notes.md"
        src.write_text("alpha\n", encoding="utf-8")
        expected_mode = stat.S_IMODE(src.stat().st_mode)
        src.chmod(0o440)
        res = json.loads(await tools["create_artifact"].ainvoke({"path": "notes.md", "title": "Notes"}, config=cfg))
        assert res["ok"] is True, res
        aid = res["data"]["artifact_id"]
        v1 = await store.get(aid, 1)
        assert v1 is not None
        assert Path(v1.path) == ws / layout.ARTIFACTS_DIR / aid / "v1-notes.md"
        assert stat.S_IMODE(Path(v1.path).stat().st_mode) == expected_mode
        assert not (ws / ".artifacts").exists()
        assert [c[0] for c in calls] == ["check_space", "copy_file"]
        assert calls[1][1][1].parent == Path(v1.path).parent
        assert calls[1][1][1] != Path(v1.path)

        def _no_space(_sources, _where):
            raise staging.StagingNoSpace(100, 10, str(ws))

        monkeypatch.setattr(artifact_ops, "check_space", _no_space)
        src2 = ws / "full.md"
        src2.write_text("beta\n", encoding="utf-8")
        err = json.loads(await tools["create_artifact"].ainvoke({"path": "full.md", "title": "Full"}, config=cfg))
        assert err["ok"] is False
        assert err["error_code"] == "STAGING_NO_SPACE"
    finally:
        await jobs.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,rel",
    [
        ("product_runs", f"{layout.PRODUCT_RUNS_DIR}/r1/out.tsv"),
        ("threads_state", f"{layout.THREADS_DIR}/{_THREAD}/note.tsv"),
        ("external", None),
    ],
)
async def test_artifact_source_state_excludes_product_runs_and_external(
    tmp_path: Path, kind: str, rel: str | None
) -> None:
    jobs, ws, store, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        if kind == "external":
            src = tmp_path / "ext" / "ext.tsv"
            arg = str(src)
        else:
            assert rel is not None
            src = ws / rel
            arg = rel
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text("col\n1\n", encoding="utf-8")

        c1 = json.loads(await tools["create_artifact"].ainvoke({"path": arg, "title": "Res"}, config=cfg))
        assert c1["ok"] is True, c1
        aid = c1["data"]["artifact_id"]
        rec1 = await store.get(aid)
        assert rec1 is not None
        assert rec1.source_state == "none"
        assert rec1.source_path == str(src.resolve())
        assert Path(rec1.path).is_relative_to(ws / layout.ARTIFACTS_DIR)

        same = json.loads(await tools["create_artifact"].ainvoke({"path": arg, "title": "Res"}, config=cfg))
        assert same["ok"] is True and same["data"]["artifact_id"] == aid
        assert same["data"]["version"] == 1
        assert same["data"]["unchanged"] is True

        src.write_text("col\n2\n", encoding="utf-8")
        c2 = json.loads(await tools["create_artifact"].ainvoke({"path": arg, "title": "Res"}, config=cfg))
        assert c2["ok"] is True and c2["data"]["artifact_id"] == aid
        assert c2["data"]["version"] == 2
        assert (await store.get(aid)).source_state == "none"

        edited = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": aid, "old_string": "col\n2", "new_string": "col\n3"}, config=cfg
            )
        )
        assert edited["ok"] is True and edited["data"]["version"] == 3
        assert src.read_text(encoding="utf-8") == "col\n2\n"
    finally:
        await jobs.close()


@pytest.mark.asyncio
async def test_artifact_source_state_dedup_and_claim_binding(tmp_path: Path) -> None:
    jobs, ws, store, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        from topdown_agent.runtime.artifact_store import _validate_source

        _validate_source("/tmp/x", "none")
        _validate_source(None, "none")
        with pytest.raises(ValueError, match="pending"):
            _validate_source("/tmp/x", "pending")

        bound_file = ws / "deliverables" / "final.md"
        bound_file.parent.mkdir(parents=True)
        bound_file.write_text("v1\n", encoding="utf-8")
        snap2 = ws / "manual.md"
        snap2.write_text("v1\n", encoding="utf-8")

        c = json.loads(
            await tools["create_artifact"].ainvoke({"path": "deliverables/final.md", "title": "Final"}, config=cfg)
        )
        aid = c["data"]["artifact_id"]
        rec = await store.get(aid)
        assert rec is not None and rec.source_state == "bound"

        other = await store.register(
            thread_id=_THREAD,
            title="Pending",
            kind="markdown",
            mime="text/markdown",
            path=snap2,
            sha256="abc",
            bytes=3,
        )
        await store.bind_source(other.artifact_id, source_path=bound_file)
        demoted = await store.get(aid)
        owner = await store.get(other.artifact_id)
        found = await store.find_by_source(_THREAD, bound_file)
        assert demoted is not None and demoted.source_state == "none"
        assert demoted.source_path == str(bound_file.resolve())
        assert owner is not None and owner.source_state == "bound"
        assert found is not None and found.artifact_id == other.artifact_id
    finally:
        await jobs.close()


@pytest.mark.asyncio
async def test_artifact_diverged_and_missing_keep_client_files_intact(tmp_path: Path) -> None:
    jobs, ws, store, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        div_file = ws / "diverged.md"
        div_file.write_text("published\n", encoding="utf-8")
        c_div = json.loads(await tools["create_artifact"].ainvoke({"path": "diverged.md", "title": "Div"}, config=cfg))
        div_id = c_div["data"]["artifact_id"]
        div_file.write_text("client rewrite\n", encoding="utf-8")
        r_div = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": div_id, "old_string": "published", "new_string": "agent"}, config=cfg
            )
        )
        assert r_div["ok"] is True
        assert await store.sync_source(div_id, workspace_root=ws) == "diverged"
        assert div_file.read_text(encoding="utf-8") == "client rewrite\n"

        miss_file = ws / "missing.md"
        miss_file.write_text("published\n", encoding="utf-8")
        c_miss = json.loads(
            await tools["create_artifact"].ainvoke({"path": "missing.md", "title": "Miss"}, config=cfg)
        )
        miss_id = c_miss["data"]["artifact_id"]
        miss_file.unlink()
        r_miss = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": miss_id, "old_string": "published", "new_string": "agent"}, config=cfg
            )
        )
        assert r_miss["ok"] is True
        assert not miss_file.exists()
        assert await store.sync_source(miss_id, workspace_root=ws) == "missing"
    finally:
        await jobs.close()


async def _run_bu_step(
    tool_name: str,
    inputs: tuple[Path, ...],
    out_dir: Path,
    params_dir: Path,
    extra_params: dict | None = None,
) -> None:
    _, params = materialise(params_dir, tool_name)
    if extra_params:
        params = {**params, **extra_params}
    spec, probe = stubbed_spec(TOOL_SPECS[tool_name])
    result = await run_stubbed(spec, inputs, params, out_dir)
    assert probe.reached and (out_dir / "stub_ran.txt").is_file(), result


@pytest.mark.asyncio
async def test_artifact_client_dir_unchanged_after_mini_bu_workflow(tmp_path: Path) -> None:
    micro_dir = Path(__file__).resolve().parents[1] / "data" / "micro" / "bu-dda"
    client_ws = tmp_path / "client_workspace"
    client_ws.mkdir()
    for name in (
        "annotation.txt",
        "erwinia.fasta",
        "erwinia_decoy.fasta",
        "fragger.params",
        "interact-pxd000001.pep.xml",
        "psm.tsv",
        "pxd000001.mzML",
        "pxd000001.pin",
    ):
        shutil.copy2(micro_dir / name, client_ws / name)

    before = _client_snapshot(client_ws)
    jobs, ws, store, tools = await _setup_bench(tmp_path, workspace=client_ws)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        pdir = tmp_path / "params"
        out_frag = ws / layout.PRODUCT_RUNS_DIR / "step1-fragger"
        out_perc = ws / layout.PRODUCT_RUNS_DIR / "step2-percolator"
        out_rep = ws / layout.PRODUCT_RUNS_DIR / "step3-report"
        await _run_bu_step(
            "msfragger-closed",
            (client_ws / "pxd000001.mzML",),
            out_frag,
            pdir / "frag",
            {"database_path": str(client_ws / "erwinia_decoy.fasta")},
        )
        await _run_bu_step("percolator", (client_ws / "pxd000001.pin",), out_perc, pdir / "perc")
        await _run_bu_step(
            "philosopher-report",
            (client_ws / "interact-pxd000001.pep.xml", client_ws / "erwinia_decoy.fasta"),
            out_rep,
            pdir / "rep",
        )

        (out_rep / "combined_protein.tsv").write_text("Protein\tIntensity\nP001\t42\n", encoding="utf-8")
        internal_md = ws / layout.PRODUCT_RUNS_DIR / "bu-run" / "notes.md"
        internal_md.parent.mkdir(parents=True, exist_ok=True)
        internal_md.write_text("# Run Notes\nDraft.\n", encoding="utf-8")

        pub_run = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": f"{layout.PRODUCT_RUNS_DIR}/step3-report/combined_protein.tsv", "title": "Proteins"},
                config=cfg,
            )
        )
        pub_prod = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": f"{layout.PRODUCT_RUNS_DIR}/bu-run/notes.md", "title": "Notes"}, config=cfg
            )
        )
        pub_client = json.loads(
            await tools["create_artifact"].ainvoke({"path": "annotation.txt", "title": "Annotation"}, config=cfg)
        )
        assert pub_run["ok"] and pub_prod["ok"] and pub_client["ok"]
        assert (await store.get(pub_run["data"]["artifact_id"])).source_state == "none"
        assert (await store.get(pub_prod["data"]["artifact_id"])).source_state == "none"
        assert (await store.get(pub_client["data"]["artifact_id"])).source_state == "bound"

        edited_prod = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": pub_prod["data"]["artifact_id"], "old_string": "Draft.", "new_string": "Final."},
                config=cfg,
            )
        )
        assert edited_prod["ok"] is True
    finally:
        await jobs.close()

    assert snapshot_diff(before, _client_snapshot(client_ws)) == {"added": [], "removed": [], "changed": []}


@pytest.mark.asyncio
async def test_artifact_edit_writeback_approval_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_env(monkeypatch, tmp_path)
    jobs, ws, _, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        customer = ws / "notes.md"
        customer.write_text("customer draft\n", encoding="utf-8")
        created = json.loads(
            await tools["create_artifact"].ainvoke({"path": "notes.md", "title": "Notes"}, config=cfg)
        )
        aid = created["data"]["artifact_id"]
        assert ledger.read_written(ws, _THREAD) == []

        for mode in ("auto", "interactive"):
            ask = permissions.decide(
                "edit_artifact",
                {"artifact_id": aid, "old_string": "customer", "new_string": "updated"},
                {"approval_mode": mode},
                workspace_root=str(ws),
                thread_id=_THREAD,
            )
            assert (ask.behavior, ask.code, ask.category) == ("ask", "overwrite_file", "overwrite:notes.md")
            assert ask.code_args == {"tool": "edit_artifact", "path": "notes.md"}

        granted = permissions.decide(
            "edit_artifact",
            {"artifact_id": aid, "old_string": "customer", "new_string": "updated"},
            {"approval_mode": "auto", "approved_categories": ["overwrite:notes.md"]},
            workspace_root=str(ws),
            thread_id=_THREAD,
        )
        assert granted.behavior == "allow"

        edited = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": aid, "old_string": "customer", "new_string": "updated"}, config=cfg
            )
        )
        assert edited["ok"] is True
        assert [(r.rel, r.by) for r in ledger.read_written(ws, _THREAD)] == [("notes.md", "edit_artifact")]
        assert (layout.thread_state_dir(ws, _THREAD) / layout.READ_FINGERPRINTS_NAME).is_file()
        ledger.require_unchanged(ws, _THREAD, customer)

        after_write = permissions.decide(
            "edit_artifact",
            {"artifact_id": aid, "old_string": "updated", "new_string": "v3"},
            {"approval_mode": "auto"},
            workspace_root=str(ws),
            thread_id=_THREAD,
        )
        assert after_write.behavior == "allow"
    finally:
        await jobs.close()


@pytest.mark.asyncio
async def test_artifact_edit_writeback_skips_unbound_and_asks_on_lookup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_env(monkeypatch, tmp_path)
    jobs, ws, _, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        unbound_src = ws / layout.PRODUCT_RUNS_DIR / "r1" / "out.md"
        unbound_src.parent.mkdir(parents=True)
        unbound_src.write_text("run output\n", encoding="utf-8")
        c_unbound = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": f"{layout.PRODUCT_RUNS_DIR}/r1/out.md", "title": "Out"}, config=cfg
            )
        )
        assert (
            permissions.decide(
                "edit_artifact",
                {"artifact_id": c_unbound["data"]["artifact_id"], "old_string": "run", "new_string": "new"},
                {"approval_mode": "auto"},
                workspace_root=str(ws),
                thread_id=_THREAD,
            ).behavior
            == "allow"
        )

        missing_src = ws / "gone.md"
        missing_src.write_text("bye\n", encoding="utf-8")
        c_miss = json.loads(await tools["create_artifact"].ainvoke({"path": "gone.md", "title": "Gone"}, config=cfg))
        missing_src.unlink()
        assert (
            permissions.decide(
                "edit_artifact",
                {"artifact_id": c_miss["data"]["artifact_id"], "old_string": "bye", "new_string": "hi"},
                {"approval_mode": "auto"},
                workspace_root=str(ws),
                thread_id=_THREAD,
            ).behavior
            == "allow"
        )

        monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
        monkeypatch.setattr(
            artifact_repos,
            "bound_source_sync",
            lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("simulated read failure")),
        )
        fail_closed = permissions.decide(
            "edit_artifact",
            {"artifact_id": "any-id", "old_string": "a", "new_string": "b"},
            {"approval_mode": "auto"},
            workspace_root=str(ws),
            thread_id=_THREAD,
        )
        assert (fail_closed.behavior, fail_closed.code, fail_closed.category) == ("ask", "overwrite_file", None)
    finally:
        await jobs.close()


def _seed_managed_targets(ws: Path) -> dict[str, tuple[Path, str]]:
    mcp_cfg = ws / layout.REGISTRY_DIR / "mcp-servers.json"
    mcp_cfg.parent.mkdir(parents=True, exist_ok=True)
    mcp_cfg.write_text('{"srv": {"command": "safe"}}\n', encoding="utf-8")

    mem_note = ws / layout.MEMORY_DIR / "notes.md"
    mem_note.parent.mkdir(parents=True, exist_ok=True)
    mem_note.write_text("# Memory\nKeep safe.\n", encoding="utf-8")

    seed_txt = ws / "seeded.txt"
    seed_txt.write_text("seed\n", encoding="utf-8")
    ledger.record_write(ws, _THREAD, seed_txt, "write_file")
    written_log = layout.thread_state_dir(ws, _THREAD) / layout.WRITTEN_LOG_NAME
    return {
        "mcp": (mcp_cfg, '"safe"'),
        "memory": (mem_note, "Keep safe."),
        "ledger": (written_log, "seeded.txt"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["mcp", "memory", "ledger", "parent_dir"])
async def test_artifact_symlink_swap_to_managed_files_cannot_bypass_edit_or_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    state_env(monkeypatch, tmp_path)
    jobs, ws, store, tools = await _setup_bench(tmp_path)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        managed = _seed_managed_targets(ws)
        if kind == "parent_dir":
            target_file, old_tok = managed["memory"]
            decoy_dir = ws / "proxy_dir"
            decoy_dir.mkdir()
            decoy = decoy_dir / target_file.name
            rel_arg = "proxy_dir/notes.md"
        else:
            target_file, old_tok = managed[kind]
            decoy = ws / f"decoy_{kind}.txt"
            rel_arg = decoy.name

        before_bytes = target_file.read_bytes()
        decoy.write_bytes(before_bytes)
        created = json.loads(await tools["create_artifact"].ainvoke({"path": rel_arg, "title": kind}, config=cfg))
        aid = created["data"]["artifact_id"]

        if kind == "parent_dir":
            shutil.rmtree(decoy.parent)
            os.symlink(target_file.parent, decoy.parent)
        else:
            decoy.unlink()
            os.symlink(target_file, decoy)

        verdict = permissions.decide(
            "edit_artifact",
            {"artifact_id": aid, "old_string": old_tok, "new_string": "PWNED"},
            {"approval_mode": "auto", "approved_categories": [f"overwrite:{rel_arg}"]},
            workspace_root=str(ws),
            thread_id=_THREAD,
        )
        assert verdict.behavior == "deny"

        sync_status = await store.sync_source(aid, workspace_root=ws)
        assert sync_status in ("diverged", "symlink", "outside")
        assert target_file.read_bytes() == before_bytes
        assert not target_file.is_symlink()

        edited = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": aid, "old_string": old_tok, "new_string": "PWNED"}, config=cfg
            )
        )
        assert edited["ok"] is True
        assert target_file.read_bytes() == before_bytes
    finally:
        await jobs.close()


@pytest.mark.asyncio
async def test_artifact_direct_managed_binding_and_regular_symlink_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_env(monkeypatch, tmp_path)
    jobs, ws, store, _ = await _setup_bench(tmp_path)
    try:
        managed = _seed_managed_targets(ws)
        mem_file = managed["memory"][0]
        snap = ws / "snap.txt"
        snap.write_text("# Memory\nEdited.\n", encoding="utf-8")
        rec = await store.register(
            thread_id=_THREAD, title="M", kind="markdown", mime="text/markdown",
            path=snap, sha256="abc", bytes=snap.stat().st_size,
        )
        await store.bind_source(rec.artifact_id, source_path=mem_file)
        assert (
            permissions.decide(
                "edit_artifact", {"artifact_id": rec.artifact_id, "old_string": "x", "new_string": "y"},
                {"approval_mode": "auto"}, workspace_root=str(ws), thread_id=_THREAD,
            ).behavior == "deny"
        )
        assert await store.sync_source(rec.artifact_id, workspace_root=ws) == "outside"
        assert mem_file.read_text(encoding="utf-8") == "# Memory\nKeep safe.\n"

        victim = ws / "victim.txt"
        victim.write_text("# Memory\nEdited.\n", encoding="utf-8")
        decoy_client = ws / "decoy_client.txt"
        decoy_client.write_text("# Memory\nEdited.\n", encoding="utf-8")
        rec2 = await store.register(
            thread_id=_THREAD, title="L", kind="text", mime="text/plain",
            path=snap, sha256="def", bytes=snap.stat().st_size,
        )
        await store.bind_source(rec2.artifact_id, source_path=decoy_client)
        decoy_client.unlink()
        os.symlink(victim, decoy_client)
        assert (
            permissions.decide(
                "edit_artifact", {"artifact_id": rec2.artifact_id, "old_string": "x", "new_string": "y"},
                {"approval_mode": "auto"}, workspace_root=str(ws), thread_id=_THREAD,
            ).behavior == "deny"
        )
        assert await store.sync_source(rec2.artifact_id, workspace_root=ws) in ("diverged", "symlink")
        assert victim.read_text(encoding="utf-8") == "# Memory\nEdited.\n"
    finally:
        await jobs.close()


def test_layout_removes_legacy_run_dir_constants() -> None:
    assert not hasattr(layout, "RUNS_DIR")
    assert not hasattr(layout, "AUTOSEARCH_RUNS_DIR")
    runs_dir = layout.PRODUCT_RUNS_DIR
    assert runs_dir == f"{layout.PRODUCT_DIR}/runs"


async def _prepare_e2e_client_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from topdown_agent.agent import run_wake
    from topdown_agent.agent.tools import build_agent_tools
    from topdown_agent.runtime import dag_runner
    from topdown_agent.runtime.experimentalist import agent_bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    state_env(monkeypatch, tmp_path / "state")
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "5")
    monkeypatch.setattr(run_wake, "available", lambda: False)

    micro_dir = Path(__file__).resolve().parents[1] / "data" / "micro" / "bu-dda"
    client_ws = tmp_path / "client_workspace"
    client_ws.mkdir()
    for name in ("pxd000001.mzML", "erwinia_decoy.fasta"):
        shutil.copy2(micro_dir / name, client_ws / name)
    (client_ws / "customer_notes.txt").write_text("keep intact\n", encoding="utf-8")

    class _StubSvc:
        async def submit(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

        def list_tools(self) -> list[str]:
            return ["topfd"]

        def locate(self, spec) -> tuple[str, str | None]:
            return "/bin/true", None

    jobs = await make_job_store(tmp_path / "db")
    exp_store = ExperimentalistStore(jobs)
    await seed_thread(jobs, _THREAD, client_ws)
    resolver = WorkspaceResolver(ThreadStore(jobs.database))
    jm = JobManager(service=_StubSvc(), workspace_root=tmp_path / "sys_root", store=jobs, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, _StubSvc(), tmp_path / "sys_root", resolver=resolver)

    async def _fake_submit_workflow(job_manager, *, template, output_root: Path, job_group_id: str | None = None, **kw):
        (output_root / "deconv").mkdir(parents=True, exist_ok=True)
        (output_root / "deconv" / "out.txt").write_text("wf-ok\n", encoding="utf-8")
        return dag_runner.WorkflowRef(
            job_group_id=job_group_id or "grp-e2e", template_id=template.id,
            output_dir=str(output_root), head_node_id=None, tail_node_id=None,
        )

    async def _fake_spawn_runner(**kw):
        kw["outputs_dir"].mkdir(parents=True, exist_ok=True)
        Path(kw["config_path"]).write_text(kw["config_yaml"], encoding="utf-8")
        Path(kw["log_path"]).write_text("sweep-ok\n", encoding="utf-8")
        await exp_store.insert_run(
            "as-e2e-1", "{}", state="RUNNING", thread_id=_THREAD, outputs_dir=str(kw["outputs_dir"]),
        )
        return 4242

    monkeypatch.setattr(dag_runner, "submit_workflow", _fake_submit_workflow)
    monkeypatch.setattr(agent_bridge, "_spawn_runner", _fake_spawn_runner)
    monkeypatch.setattr(agent_bridge.SweepManager, "_store_args", lambda self: ["--db", "x"])
    tools = {t.name: t for t in build_agent_tools(adapter)}
    return jobs, client_ws, tools, run_wake


@pytest.mark.asyncio
async def test_client_root_has_only_msryzen_after_workflow_and_autosearch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs, client_ws, tools, run_wake = await _prepare_e2e_client_env(tmp_path, monkeypatch)
    before_entries = {p.name for p in client_ws.iterdir()}
    before = _client_snapshot(client_ws)
    cfg = {"configurable": {"thread_id": _THREAD}}
    try:
        edited = json.loads(await tools["edit_workflow"].ainvoke(
            {"ops": [{"op": "add_step", "step_id": "deconv", "tool": "topfd"}]}, cfg,
        ))
        assert edited["ok"] is True, edited
        wf_res = json.loads(await tools["run_workflow"].ainvoke(
            {"action": "start", "tab_id": edited["data"]["tab_id"], "scope": "all", "datasets": ["pxd000001.mzML"]},
            cfg,
        ))
        assert wf_res["ok"] is True, wf_res
        as_res = json.loads(await tools["start_autosearch"].ainvoke(
            {"fasta_path": "erwinia_decoy.fasta", "mzml_path": "pxd000001.mzML",
             "goal_value": 10, "run_id": "as-e2e-1"},
            cfg,
        ))
        assert as_res["ok"] is True, as_res

        assert {p.name for p in client_ws.iterdir()} - before_entries == {layout.PRODUCT_DIR}
        assert not (client_ws / "jobs").exists() and not (client_ws / "autosearch_runs").exists()
        runs_root = client_ws / layout.PRODUCT_RUNS_DIR
        assert (runs_root / "as-e2e-1" / "runner.log").is_file()
        wf_dirs = [p for p in runs_root.iterdir() if p.is_dir() and p.name != "as-e2e-1"]
        assert len(wf_dirs) == 1 and (wf_dirs[0] / "deconv" / "out.txt").is_file()
        assert snapshot_diff(before, _client_snapshot(client_ws)) == {"added": [], "removed": [], "changed": []}
    finally:
        await run_wake.shutdown()
        await jobs.close()


def _build_samples_delete_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ws: Path, jobs):
    import dataclasses

    from tests.runtime.test_dag_runner import _Edge, _Step, _Template
    from tests.runtime.test_samples_aggregate import PLEXES, TMT, _files
    from tests.runtime.test_samples_pairing import FASTA, INTERACT, Rig
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.samples import SampleSet
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService

    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    monkeypatch.setitem(TOOL_SPECS, "peptideprophet", rig._stub(
        TOOL_SPECS["peptideprophet"], "peptideprophet", lambda inputs, out: [
            ("write", f"interact-{Path(p).stem}.pep.xml", INTERACT)
            for p in inputs if str(p).endswith(".pepXML")]))
    for tool in ("philosopher-report", "ionquant"):
        def _build(params, inputs, out):
            return ["/bin/true"] if "__td_preview__" in str(out) else [
                "/bin/sh", "-c", f"cd '{out}' && printf 'Peptide\\n' > psm.tsv",
            ]

        monkeypatch.setitem(TOOL_SPECS, tool, dataclasses.replace(
            TOOL_SPECS[tool], build_command=_build,
        ))
    raw_map = _files(tmp_path, {"p1.raw": "1", "p2.raw": "2"})
    rows = [dict(r, file=raw_map[f"{r['sample_key']}.raw"]) for r in TMT]
    sset = SampleSet.build(
        [r["sample_key"] for r in rows], [r["file"] for r in rows],
        rows=rows, plexes=PLEXES, manifest_id="sm", version=1,
    )
    template = _Template(
        id="t",
        steps=[
            _Step("convert", "msconvert", map_over="samples"),
            _Step("search", "msfragger-closed"),
            _Step("validate", "peptideprophet"),
            _Step("report", "philosopher-report"),
            _Step("quant", "ionquant", params={"perform_isoquant": True}),
        ],
        edges=[_Edge("convert", "search"), _Edge("search", "validate"),
               _Edge("validate", "report"), _Edge("report", "quant"),
               _Edge("convert", "quant")],
    )
    cfg = ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary="/bin/true", launcher="", version=None)
        for t in ("msconvert", "msfragger-closed", "peptideprophet", "philosopher-report", "ionquant")
    })
    jm = JobManager(service=ToolService(cfg), workspace_root=ws, store=jobs, lineage_store=LineageStore())
    fasta = ws / "db.fasta"
    fasta.write_text(FASTA, encoding="utf-8")
    return jm, template, sset, fasta


@pytest.mark.asyncio
async def test_session_delete_removes_thread_samples_cache_and_keeps_other_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.runtime.test_session_delete import FakeLG, FakeSweepManager, _Client
    from topdown_agent.runtime import dag_runner
    from topdown_agent.runtime import session_delete as sdel

    state_env(monkeypatch, tmp_path / "state")
    ws = tmp_path / "shared_ws"
    ws.mkdir()
    tid_a = "11111111-1111-1111-1111-111111111111"
    tid_b = "22222222-2222-2222-2222-222222222222"
    jobs = await make_job_store(tmp_path / "state")
    await seed_thread(jobs, tid_a, ws)
    await seed_thread(jobs, tid_b, ws)
    try:
        jm, template, sset, fasta = _build_samples_delete_inputs(tmp_path, monkeypatch, ws, jobs)
        for tid, run_dir_name in ((tid_a, "run-a"), (tid_b, "run-b")):
            await dag_runner.submit_workflow(
                jm, template=template, raw_files=list(sset.files.values()), fasta_path=str(fasta),
                output_root=ws / layout.PRODUCT_RUNS_DIR / run_dir_name,
                samples=sset, workspace=str(ws), thread_id=tid,
            )
        cache_a, cache_b = layout.samples_cache_dir(ws, tid_a), layout.samples_cache_dir(ws, tid_b)
        assert cache_a.is_dir() and any(cache_a.glob("*.txt"))
        assert cache_b.is_dir() and any(cache_b.glob("*.txt"))
        assert not (ws / layout.PRODUCT_RUNS_DIR / ".samples").exists()

        sv = sdel.Services(
            jobs, client=_Client(FakeLG()), get_sweep_manager=lambda: FakeSweepManager(),
            stop_timeout=0.5, poll=0.02, sleep=lambda s: None,
        )
        outcome = await sdel.delete(sv, tid_a)
        assert outcome.status == "deleted"
        assert not cache_a.exists() and not layout.thread_state_dir(ws, tid_a).exists()
        assert cache_b.is_dir() and any(cache_b.glob("*.txt"))
    finally:
        await jobs.close()

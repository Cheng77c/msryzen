"""Confinement and symlink attack tests for runtime run directories (L2b-F12a)."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime._p4b1_world import PANEL, THREAD, make_world
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime import (
    auto_resume,
    compare,
    compare_io,
    dag_runner,
    facts_batch,
    identity,
    integrity_marks,
    run_io,
    run_records,
    run_table,
    sample_derive,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.run_naming import group_dirname
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import beneath_io, runner, toolsandbox
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.models import ToolResult, ToolServiceConfig
from topdown_agent.service.registry import RegistryView
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from topdown_agent.templates.loader import validate
from topdown_agent.workspace import WorkspaceResolver

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _make_world_dirs(tmp_path: Path, *, symlink_ws: bool = False) -> dict[str, Path]:
    host_dir = tmp_path / "host_victim"
    host_dir.mkdir(parents=True, exist_ok=True)
    host_secret = host_dir / "secret.txt"
    host_secret.write_text("HOST_SECRET_DATA\n", encoding="utf-8")
    host_hmac = host_dir / "hmac.key"
    host_hmac.write_text("SECRET_HMAC_KEY\n", encoding="utf-8")
    host_json = host_dir / "leak.json"
    host_json.write_text(json.dumps({"secret": "LEAKED", "steps": [], "schema": 1}), encoding="utf-8")
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir(parents=True, exist_ok=True)
    if symlink_ws:
        link_parent = tmp_path / "w"
        link_parent.mkdir(parents=True, exist_ok=True)
        ws = link_parent / "ws2"
        ws.symlink_to(real_ws)
    else:
        ws = real_ws
    runs = ws / ".msryzen" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    return {
        "host_dir": host_dir, "host_secret": host_secret, "host_hmac": host_hmac,
        "host_json": host_json, "ws": ws, "real_ws": real_ws, "runs": runs,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _psm_tsv_text(spectrum: str = "s.1.1.2", peptide: str = "PEPTIDEK") -> str:
    return f"Spectrum\tPeptide\n{spectrum}\t{peptide}\n"


def _proteoform_tsv_text(acc: str = "P1", mass: str = "1000.5") -> str:
    return f"Data file name\tProtein accession\tProteoform mass\nraw.msalign\t{acc}\t{mass}\n"


def _protein_tsv_text() -> str:
    return "Protein\tTotal Intensity\nHOST_PROT\t999.0\n"


def test_run_io_primitives_cover_four_categories_and_refuse_symlinks(tmp_path: Path) -> None:
    env = _make_world_dirs(tmp_path)
    ws, host_secret, host_dir = env["ws"], env["host_secret"], env["host_dir"]
    mtime_before = host_secret.stat().st_mtime_ns

    # 1. Append write
    run_io.append_text(ws, "logs/run.log", "line1\n", mkdir_parents=True)
    fd = run_io.open_append(ws, "logs/run.log")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("line2\n")
    assert (ws / "logs" / "run.log").read_text(encoding="utf-8") == "line1\nline2\n"
    (ws / "logs" / "evil_append.log").symlink_to(host_secret)
    with pytest.raises(beneath_io.BeneathPathError):
        run_io.append_text(ws, "logs/evil_append.log", "PWNED\n")
    assert host_secret.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"
    assert host_secret.stat().st_mtime_ns == mtime_before

    # 2. Read text and stream (intra-root symlink allowed, escaping symlink refused)
    (ws / "logs" / "inner_alias.log").symlink_to("run.log")
    assert "line2" in run_io.read_text_beneath(ws, "logs/inner_alias.log")
    assert b"line1" in run_io.read_bytes_beneath(ws, "logs/inner_alias.log")
    with run_io.open_read_stream(ws, "logs/inner_alias.log") as fh:
        assert fh.readline() == "line1\n"
    (ws / "logs" / "escape.log").symlink_to(host_secret)
    with pytest.raises(beneath_io.BeneathPathError):
        run_io.read_text_beneath(ws, "logs/escape.log")
    with pytest.raises(beneath_io.BeneathPathError):
        run_io.open_read_stream(ws, "logs/escape.log")

    # 3. Directory rename and 4. Tree deletion
    (ws / "s1" / "locked").mkdir(parents=True)
    (ws / "s1" / "locked" / "part.txt").write_text("ok", encoding="utf-8")
    (ws / "s1" / "inner_link").symlink_to(host_dir)
    (ws / "s1" / "locked").chmod(0o555)
    run_io.rename_dir(ws, "s1", ws, "s1.attempt-1")
    assert (ws / "s1.attempt-1" / "locked" / "part.txt").exists()
    (ws / "evil_dir").symlink_to(host_dir)
    with pytest.raises(beneath_io.BeneathPathError):
        run_io.rename_dir(ws, "evil_dir", ws, "evil_dir.attempt-1")
    with pytest.raises(beneath_io.BeneathPathError):
        run_io.rmtree_beneath(ws, "evil_dir")
    run_io.rmtree_beneath(ws, "s1.attempt-1")
    assert not (ws / "s1.attempt-1").exists()
    assert (host_dir / "secret.txt").exists()
    assert "folder is empty" in run_io.fanout_saw([], ws / "evil_dir")


def test_compare_and_compare_io_refuse_symlink_attacks(tmp_path: Path) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs, host_dir = env["ws"], env["runs"], env["host_dir"]
    host_secret, host_json = env["host_secret"], env["host_json"]
    group = runs / "g_cmp"
    group.mkdir()
    doc = {
        "schema": 1, "compare_id": "cmp1", "thread_id": "t-sec", "baseline": "a",
        "members": [{"tab_id": "a", "title": "A"}],
        "dataset_check": {"detail": "ok"}, "metrics": [], "steps": [], "overlap": [], "warnings": [],
    }
    (group / ".run").symlink_to(host_dir)
    with beneath_io.anchor_scope(ws), pytest.raises((OSError, beneath_io.BeneathPathError)):
        compare.write_files(doc, group)
    assert not (host_dir / "compare").exists()

    ws2 = tmp_path / "ws_cmp2"
    ws2.mkdir()
    (ws2 / ".msryzen").symlink_to(host_dir)
    (host_dir / "runs" / "g_cmp2").mkdir(parents=True)
    with beneath_io.anchor_scope(ws2), pytest.raises(beneath_io.BeneathPathError):
        compare.write_files(doc, ws2 / ".msryzen" / "runs" / "g_cmp2")
    assert not (host_dir / "runs" / "g_cmp2" / ".run").exists()

    step_dir = group / "step1"
    step_dir.mkdir()
    (step_dir / ".run").mkdir()
    (step_dir / ".run" / "facts.json").symlink_to(host_json)
    (step_dir / "evil_src.tsv").symlink_to(host_secret)
    (step_dir / "evil_psm.tsv").symlink_to(host_secret)
    (step_dir / "evil_pf.tsv").symlink_to(host_secret)
    with beneath_io.anchor_scope(ws):
        facts, _ = compare._disk_facts_and_stale(str(step_dir), None)
        assert facts is None
        stale = compare._stale_reasons({"p": {"source": {"files": [{
            "path": str(step_dir / "evil_src.tsv"), "size": host_secret.stat().st_size,
        }]}}})
        assert stale == ["p:missing:evil_src.tsv"]
        with pytest.raises(beneath_io.BeneathPathError):
            compare_io.read_psm_keys([str(step_dir / "evil_psm.tsv")])
        with pytest.raises(beneath_io.BeneathPathError):
            compare_io.read_proteoforms([str(step_dir / "evil_pf.tsv")])
        manifest_rel = ".run/m.json"
        run_records.write_json_atomic(step_dir / manifest_rel, {
            "outputs": [{"path": str(step_dir / "evil_psm.tsv"), "sha256": _sha256_file(host_secret), "size": 17}],
        }, workspace_root=ws)
        assert compare._manifest_stale(str(step_dir), manifest_rel) == ["manifest:changed"]


def test_auto_resume_refuses_symlinks_and_handles_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs, host_dir, host_json = env["ws"], env["runs"], env["host_dir"], env["host_json"]
    group = runs / "o1__g_ar"
    group.mkdir()
    step_link = group / "s_evil"
    step_link.symlink_to(host_dir)
    with beneath_io.anchor_scope(ws), pytest.raises(beneath_io.BeneathPathError):
        auto_resume.prepare_resume_step_dir(step_link)
    assert (host_dir / "secret.txt").exists() and not (group / "s_evil.attempt-1").exists()

    (group / ".run").mkdir()
    (group / ".run" / "run.json").symlink_to(host_json)
    with beneath_io.anchor_scope(ws):
        assert auto_resume.read_run_manifest(str(runs), "o1", "g_ar") is None

    step_real = group / "s_ok"
    step_real.mkdir()
    (step_real / "partial.txt").write_text("x", encoding="utf-8")
    (group / "s_ok.attempt-1").symlink_to(host_dir)
    with beneath_io.anchor_scope(ws):
        auto_resume.prepare_resume_step_dir(step_real)
    assert (group / "s_ok.attempt-2" / "partial.txt").exists()
    assert (host_dir / "secret.txt").exists()

    step_collide = group / "s_col"
    step_collide.mkdir()
    (step_collide / "p.txt").write_text("y", encoding="utf-8")
    orig_rename, seen = os.rename, 0

    def _racy_rename(src: Any, dst: Any, **kw: Any) -> None:
        nonlocal seen
        if seen == 0:
            seen += 1
            raise OSError(errno.ENOTEMPTY, "not empty")
        orig_rename(src, dst, **kw)

    monkeypatch.setattr(os, "rename", _racy_rename)
    with beneath_io.anchor_scope(ws):
        auto_resume.prepare_resume_step_dir(step_collide)
    assert (group / "s_col.attempt-2" / "p.txt").exists()


async def _async_true(*_a: Any) -> bool:
    return True


@pytest.mark.asyncio
async def test_node_products_trusted_and_adapter_manifest_refuse_symlinks(tmp_path: Path) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs, host_secret, host_json = env["ws"], env["runs"], env["host_secret"], env["host_json"]
    group = runs / "o2__g_ad"
    (group / ".run").mkdir(parents=True)
    (group / ".run" / "run.json").symlink_to(host_json)
    with beneath_io.anchor_scope(ws):
        assert AgentAdapter._read_run_manifest(str(runs), "o2", "g_ad") is None

    out_link = group / "step" / "out.tsv"
    out_link.parent.mkdir(parents=True)
    out_link.symlink_to(host_secret)
    fake_store = SimpleNamespace(get_node=lambda _nid: None)
    fake_jm = SimpleNamespace(_store=fake_store, _workspace_root=str(ws))
    fact = SimpleNamespace(
        node_id="n1", output_dir=str(out_link.parent), output_files=[str(out_link)], metadata={},
    )
    ok = await auto_resume.node_products_trusted(
        fake_jm, fact, intact_fn=_async_true, check_exists=True,
    )
    assert ok is False


def test_sample_derive_write_files_refuses_symlinks_and_preserves_mode(tmp_path: Path) -> None:
    env = _make_world_dirs(tmp_path)
    ws, host_dir, host_secret = env["ws"], env["host_dir"], env["host_secret"]
    mtime_before = host_secret.stat().st_mtime_ns
    samples_dir = ws / ".msryzen" / ".samples"
    samples_dir.parent.mkdir(parents=True, exist_ok=True)
    samples_dir.symlink_to(host_dir)
    evil_target = samples_dir / "annotations" / "escape.txt"
    with beneath_io.anchor_scope(ws), pytest.raises(beneath_io.BeneathPathError):
        sample_derive.write_files({evil_target: "PWNED\n"})
    assert not (host_dir / "annotations").exists()

    samples_dir.unlink()
    ann = samples_dir / "annotations"
    ann.mkdir(parents=True)
    (ann / "leaf.txt").symlink_to(host_secret)
    with beneath_io.anchor_scope(ws), pytest.raises(beneath_io.BeneathPathError):
        sample_derive.write_files({ann / "leaf.txt": "PWNED\n"})
    assert host_secret.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"
    assert host_secret.stat().st_mtime_ns == mtime_before

    good = ann / "good.txt"
    ref = tmp_path / "umask_ref"
    ref.write_text("x", encoding="utf-8")
    with beneath_io.anchor_scope(ws):
        sample_derive.write_files({good: "sample\ta\n"})
    assert stat.S_IMODE(good.stat().st_mode) == stat.S_IMODE(ref.stat().st_mode)


@pytest.mark.asyncio
async def test_facts_batch_refuses_symlinks_and_guards_protein_reports(tmp_path: Path, store: Any) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs, host_dir, host_json = env["ws"], env["runs"], env["host_dir"], env["host_json"]
    await seed_thread(store, THREAD, ws)
    base = runs / "o3__g_fb"
    node_dir = base / "quant[s1]"
    (base / ".run").mkdir(parents=True)
    (node_dir / ".run").mkdir(parents=True)
    (base / ".run" / "run.json").symlink_to(host_json)
    (node_dir / ".run" / "facts.json").symlink_to(host_json)

    host_prot = host_dir / "protein.tsv"
    host_prot.write_text(_protein_tsv_text(), encoding="utf-8")
    evil_tsv = node_dir / "protein.tsv"
    evil_tsv.symlink_to(host_prot)
    node = NodeFact(
        node_id="fb1", root_id="r", parent_node_id=None, job_group_id="g_fb",
        tool="philosopher-report", status="COMPLETED", output_dir=str(node_dir),
        output_files=[str(evil_tsv)], metadata={
            "workflow_step_id": "quant[s1]",
            "execution": {"facts": {"proteins": {
                "count": 3, "file": str(evil_tsv),
                "per_file": {str(evil_tsv): {"count": 3, "table_level": "sample", "column": "Total Intensity"}},
            }}},
        },
    )
    await store.ensure_lineage_root("r", "/data/a.mzML", thread_id=THREAD)
    await store.insert_node(node)
    await store.create_run(run_id="run-fb", thread_id=THREAD, panel=PANEL, tab_id="t1", job_group_id="g_fb", plan={})
    with beneath_io.anchor_scope(ws):
        assert facts_batch._read_disk_facts(str(node_dir)) is None
        assert facts_batch._read_manifest(base) == {}
        doc = await facts_batch.build_facts_batch(store, "g_fb", base)
        step_facts = doc["steps"][0]["facts"]["proteins"]
        assert "in_all_reports" not in step_facts

    (base / ".run" / "facts_batch.json").symlink_to(env["host_secret"])
    with beneath_io.anchor_scope(ws):
        await facts_batch.write_facts_batch(store, "g_fb", base)
        assert await facts_batch.batch_path_for_nodes([node], str(runs), "g_fb") is None
    assert env["host_secret"].read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"


@pytest.mark.asyncio
async def test_identity_and_integrity_marks_refuse_escaping_symlinks(tmp_path: Path, store: Any) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs, host_secret = env["ws"], env["runs"], env["host_secret"]
    await seed_thread(store, THREAD, ws)
    step_dir = runs / "g_id" / "s1"
    (step_dir / "nested").mkdir(parents=True)
    evil_file = step_dir / "out.tsv"
    evil_file.symlink_to(host_secret)
    (step_dir / "nested" / "sub.tsv").symlink_to(host_secret)
    sha = _sha256_file(host_secret)
    manifest_file = {"outputs": [{"path": str(evil_file), "sha256": sha, "size": host_secret.stat().st_size}]}
    assert identity.outputs_match_manifest(manifest_file) is False

    dir_sha = hashlib.sha256(f"sub.tsv\0{sha}\0".encode()).hexdigest()
    manifest_dir = {"outputs": [{"path": str(step_dir / "nested"), "sha256": dir_sha, "size": 17}]}
    assert identity.outputs_match_manifest(manifest_dir) is False

    run_records.write_json_atomic(step_dir / ".run" / "m.json", manifest_file, workspace_root=ws)
    node = NodeFact(
        node_id="n-int", root_id="r2", parent_node_id=None, job_group_id="g_id",
        tool="toppic", status="COMPLETED", output_dir=str(step_dir), output_files=[str(evil_file)],
        metadata={
            "stale_reasons": [{"code": integrity_marks.UNCONFIRMED, "run_id": "r-int", "message": "u"}],
            "execution": {"manifest": ".run/m.json"},
        },
    )
    await store.ensure_lineage_root("r2", "/data/a.mzML", thread_id=THREAD)
    await store.insert_node(node)
    await store.create_run(run_id="r-int", thread_id=THREAD, panel=PANEL, tab_id="t1", job_group_id="g_id", plan={})
    refusal = await integrity_marks.reuse_refusal(store, node)
    assert refusal is not None


@pytest.mark.asyncio
async def test_dag_runner_still_valid_and_submit_refuse_symlinks(tmp_path: Path, store: Any) -> None:
    env = _make_world_dirs(tmp_path)
    ws, host_dir, host_secret = env["ws"], env["host_dir"], env["host_secret"]
    await seed_thread(store, THREAD, ws)
    step_dir = env["runs"] / "g_dag" / "s1"
    step_dir.mkdir(parents=True)
    evil_out = step_dir / "res.tsv"
    evil_out.symlink_to(host_secret)
    node = NodeFact(
        node_id="nd1", root_id="r3", parent_node_id=None, job_group_id="g_dag", tool="toppic",
        status="COMPLETED", output_dir=str(step_dir), output_files=[str(evil_out)],
        started_at="2020-01-01T00:00:00+00:00", finished_at="2099-01-01T00:00:00+00:00",
        metadata={"tool_version": "1.0"},
    )
    spec = SimpleNamespace(version="1.0")
    with beneath_io.anchor_scope(ws):
        assert dag_runner._still_valid(node, [], spec) is False

    evil_runs_ws = tmp_path / "ws_evil"
    evil_runs_ws.mkdir()
    (evil_runs_ws / ".msryzen").symlink_to(host_dir)
    template = validate({
        "id": "t", "label": "t", "description": "t", "schema_version": 1,
        "steps": [{"step_id": "s1", "tool": "msconvert", "params": {}}], "edges": [],
    }, origin="user")
    jm = JobManager(service=SimpleNamespace(), workspace_root=evil_runs_ws, store=store, lineage_store=LineageStore())
    with pytest.raises(beneath_io.BeneathPathError):
        await dag_runner.submit_workflow(
            jm, template=template, raw_files=[], fasta_path="/db.fasta",
            output_root=evil_runs_ws / ".msryzen" / "runs", workspace=str(evil_runs_ws), thread_id=THREAD,
        )
    assert not (host_dir / "runs").exists()


@pytest.mark.asyncio
async def test_normal_paths_work_under_symlinked_workspace_and_db_realpath(tmp_path: Path, store: Any) -> None:
    env = _make_world_dirs(tmp_path, symlink_ws=True)
    ws, real_ws, host_dir = env["ws"], env["real_ws"], env["host_dir"]
    w = await make_world(store, tmp_path, batches=True)
    await seed_thread(store, THREAD, real_ws)
    cmp_doc = await compare.compare(store, THREAD, tab_ids=["tab_a", "tab_b"], write=True)
    assert cmp_doc["files"] is not None

    ann_file = ws / ".msryzen" / ".samples" / THREAD / "annotations" / "ok.txt"
    with beneath_io.anchor_scope(ws):
        sample_derive.write_files({ann_file: "a\tb\n"})
        assert ann_file.read_text(encoding="utf-8") == "a\tb\n"
    step_dir = real_ws / ".msryzen" / "runs" / "o__g" / "s1"
    step_dir.mkdir(parents=True)
    real_out = step_dir / "psm.tsv"
    real_out.write_text(_psm_tsv_text(), encoding="utf-8")
    pf_out = step_dir / "proteoform.tsv"
    pf_out.write_text(_proteoform_tsv_text(), encoding="utf-8")
    link_out = step_dir / "alias.tsv"
    link_out.symlink_to("psm.tsv")
    with beneath_io.anchor_scope(real_ws):
        assert compare_io.read_psm_keys([str(link_out)])[1] == 1
        assert len(compare_io.read_proteoforms([str(pf_out)])) == 1
        assert identity.outputs_match_manifest({
            "outputs": [{"path": str(link_out), "sha256": _sha256_file(real_out), "size": real_out.stat().st_size}],
        }) is True
        run_records.write_run_manifest(real_ws / ".msryzen" / "runs" / "o__g", {"schema": 1}, workspace_root=ws)
        assert auto_resume.read_run_manifest(str(real_ws / ".msryzen" / "runs"), "o", "g") == {"schema": 1}
        assert w is not None and not (host_dir / "compare").exists()


@needs_bwrap
@pytest.mark.asyncio
async def test_bwrap_sandbox_preplanted_runs_dir_symlinks_refused_by_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    env = _make_world_dirs(tmp_path)
    host_dir, host_secret, host_hmac = env["host_dir"], env["host_secret"], env["host_hmac"]
    sessions = tmp_path / "sessions"
    ws = sessions / "mine"
    runs = ws / ".msryzen" / "runs"
    runs.mkdir(parents=True)
    await seed_thread(store, THREAD, ws)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
    sec_mtime, hmac_mtime = host_secret.stat().st_mtime_ns, host_hmac.stat().st_mtime_ns

    group = runs / "o_bw__g_bw"
    out_step = group / "s1"
    (group / ".run").mkdir(parents=True)
    out_step.mkdir(parents=True)
    host_res = host_dir / "sweep_results.json"
    host_res.write_text(json.dumps({"stop_reason": "HOST_SWEEP_LEAK"}), encoding="utf-8")
    sh_cmd = (
        f'ln -s "{host_hmac}" ../evil_hmac.tsv; '
        f'ln -s "{host_secret}" ../evil_sec.tsv; '
        f'ln -s "{env["host_json"]}" ../.run/run.json; '
        f'ln -s "{host_hmac}" ../.run/facts_batch.json; '
        f'ln -s "{host_res}" ../results.json; '
        f'ln -s "{host_dir}" ../.samples_bad; '
        "echo done > ok.txt"
    )
    spec = ToolSpec(
        name="msconvert", default_binary="/bin/sh", version="1", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=lambda _p, _i, _o: ["/bin/sh", "-c", sh_cmd],
        hooks={"parse_progress": lambda *_a: None, "validate_inputs": lambda *_a: None},
    )
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec, (), out_step, {"binary_path": "/bin/sh", "run_id": "bw-r", "_workspace_root": str(ws)}, cfg,
    )
    assert res.status == "completed", res.error_message
    with beneath_io.anchor_scope(ws):
        assert identity.outputs_match_manifest({
            "outputs": [{"path": str(group / "evil_hmac.tsv"), "sha256": _sha256_file(host_hmac),
                         "size": host_hmac.stat().st_size}],
        }) is False
        assert auto_resume.read_run_manifest(str(runs), "o_bw", "g_bw", workspace_root=ws) is None
        assert facts_batch._read_manifest(group) == {}
        jm: Any = SimpleNamespace(_store=store)
        svc: Any = SimpleNamespace()
        assert AgentAdapter(jm, svc, ws)._sweep_stop_reason("bw-sr", str(group)) == ""
        with pytest.raises(beneath_io.BeneathPathError):
            sample_derive.write_files({group / ".samples_bad" / "annotations" / "a.txt": "X\n"})
        with pytest.raises(beneath_io.BeneathPathError):
            compare_io.read_psm_keys([str(group / "evil_sec.tsv")])
    assert host_secret.read_text(encoding="utf-8") == "HOST_SECRET_DATA\n"
    assert host_hmac.read_text(encoding="utf-8") == "SECRET_HMAC_KEY\n"
    assert host_secret.stat().st_mtime_ns == sec_mtime and host_hmac.stat().st_mtime_ns == hmac_mtime


def test_adapter_sweep_stop_reason_refuses_symlinks_and_reads_valid(tmp_path: Path) -> None:
    env = _make_world_dirs(tmp_path, symlink_ws=True)
    ws, host_dir, host_hmac = env["ws"], env["host_dir"], env["host_hmac"]
    (host_dir / "results.json").write_text(json.dumps({"stop_reason": "HOST_LEAK"}), encoding="utf-8")
    host_res_json = host_dir / "leak_res.json"
    host_res_json.write_text(json.dumps({"stop_reason": "JSON_LEAK"}), encoding="utf-8")

    jm: Any = SimpleNamespace(_store=SimpleNamespace(), _workspace_root=ws)
    svc: Any = SimpleNamespace()
    adapter = AgentAdapter(jm, svc, ws)

    evil_dir = env["runs"] / "sw_evil"
    evil_dir.symlink_to(host_dir)
    assert adapter._sweep_stop_reason("sw_evil", str(evil_dir)) == ""

    real_dir = env["runs"] / "sw_real"
    real_dir.mkdir()
    (real_dir / "results.json").symlink_to(host_res_json)
    assert adapter._sweep_stop_reason("sw_real_json", str(real_dir)) == ""
    (real_dir / "results.json").unlink()
    (real_dir / "results.json").symlink_to(host_hmac)
    assert adapter._sweep_stop_reason("sw_real_hmac", str(real_dir)) == ""

    ok_dir = env["runs"] / "sw_ok"
    ok_dir.mkdir()
    (ok_dir / "results.json").write_text(json.dumps({"stop_reason": "no_gain"}), encoding="utf-8")
    assert adapter._sweep_stop_reason("sw_ok", str(ok_dir)) == "no_gain"
    assert adapter._sweep_stop_reason_cache["sw_ok"] == "no_gain"


@pytest.mark.asyncio
async def test_facts_batch_forged_disk_facts_refuses_host_and_cross_session_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    sessions = tmp_path / "sessions"
    ws, theirs = sessions / "mine", sessions / "theirs"
    host_dir = tmp_path / "host_victim"
    (ws / ".msryzen" / "runs").mkdir(parents=True)
    theirs.mkdir(parents=True)
    (host_dir / "a").mkdir(parents=True)
    (host_dir / "b").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    await seed_thread(store, THREAD, ws)
    await store.ensure_lineage_root("r_forge", "/data/a.mzML", thread_id=THREAD)

    host_a, host_b = host_dir / "a" / "protein.tsv", host_dir / "b" / "protein.tsv"
    other_prot = theirs / "protein.tsv"
    host_a.write_text("Protein\tTotal Intensity\nHOST_P1\t10.0\nHOST_P2\t20.0\n", encoding="utf-8")
    host_b.write_text("Protein\tTotal Intensity\nHOST_P2\t5.0\nHOST_P3\t8.0\n", encoding="utf-8")
    other_prot.write_text("Protein\tTotal Intensity\nOTHER_P1\t9.0\n", encoding="utf-8")

    for grp, targets in (("g_forge_host", (host_a, host_b)), ("g_forge_cross", (other_prot,))):
        await store.create_run(
            run_id=f"run-{grp}", thread_id=THREAD, panel=PANEL, tab_id=f"tab-{grp}", job_group_id=grp, plan={},
        )
        base = ws / ".msryzen" / "runs" / f"o__{grp}"
        for idx, target in enumerate(targets, 1):
            nd = base / f"quant[s{idx}]"
            (nd / ".run").mkdir(parents=True)
            forged = {"proteins": {
                "count": 2, "file": str(target),
                "per_file": {str(target): {"count": 2, "table_level": "sample", "column": "Total Intensity"}},
            }}
            (nd / ".run" / "facts.json").write_text(json.dumps(forged), encoding="utf-8")
            await store.insert_node(NodeFact(
                node_id=f"{grp}-nf{idx}", root_id="r_forge", parent_node_id=None, job_group_id=grp,
                tool="ionquant", status="COMPLETED", output_dir=str(nd), output_files=[],
                metadata={"workflow_step_id": f"quant[s{idx}]"},
            ))
        doc = await facts_batch.build_facts_batch(store, grp, base)
        prot_facts = doc["steps"][0]["facts"]["proteins"]
        assert "distinct_proteins" not in prot_facts and "in_all_reports" not in prot_facts
        assert prot_facts.get("reports_refused")


async def _seed_symlink_ws_facts(
    store: Any, ws2: Path, group: str, rows_by_sample: dict[str, str],
    *, disk_only: bool, root_id: str = "r_ws2",
) -> Path:
    base = ws2 / ".msryzen" / "runs" / f"o__{group}"
    for key, body in rows_by_sample.items():
        nd = base / f"quant[{key}]"
        nd.mkdir(parents=True, exist_ok=True)
        tsv = nd / "protein.tsv"
        tsv.write_text("Protein\tProtein ID\tTotal Intensity\n" + body, encoding="utf-8")
        facts = compute_facts(
            TOOL_SPECS["ionquant"], output_files=(str(tsv),), input_paths=(),
            params={"_workspace_root": str(ws2)},
        )
        run_records.write_facts(nd, facts, workspace_root=ws2)
        meta: dict[str, Any] = {"workflow_step_id": f"quant[{key}]"}
        if not disk_only:
            meta["execution"] = {"facts": facts}
        await store.insert_node(NodeFact(
            node_id=f"{group}-{key}", root_id=root_id, parent_node_id=None, job_group_id=group,
            tool="ionquant", status="COMPLETED", output_dir=str(nd), output_files=[str(tsv)], metadata=meta,
        ))
    return base


class _SawService:
    def __init__(self, plain_file_name: str) -> None:
        self._plain = plain_file_name

    def build_view(self, *_a: Any, **_kw: Any) -> RegistryView:
        return RegistryView(tools={"msconvert": TOOL_SPECS["msconvert"], "percolator": TOOL_SPECS["percolator"]},
                            invalid={})

    def locate(self, _spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None

    async def submit(
        self, tool: str, _inputs: list[Any], output_dir: Path, params: dict[str, Any] | None = None, **_kw: Any,
    ) -> Any:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if out_dir.name == "s1":
            (out_dir / self._plain).write_text("x", encoding="utf-8")
        res = ToolResult(
            tool=tool, run_id=f"r-{out_dir.name}", status="completed", output_dir=str(out_dir),
            output_files=(), params_used=params or {}, exit_code=0,
            started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z", duration_seconds=0.01,
        )
        fut: Any = SimpleNamespace(
            _done=True,
            wait=lambda: None,
            cancel=lambda: None,
            result=res,
        )
        return fut


async def _setup_symlink_ws2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
    *, db_literal: bool = True, ws_name: str = "ws2", thread_id: str = "t-ws2", root_id: str = "r_ws2",
) -> tuple[Path, Path]:
    ws1 = tmp_path / "ws1"
    real_ws2 = tmp_path / "real_ws" / ws_name
    ws1.mkdir(parents=True, exist_ok=True)
    real_ws2.mkdir(parents=True, exist_ok=True)
    if not (tmp_path / "w").exists():
        (tmp_path / "w").symlink_to(tmp_path / "real_ws")
    ws2 = tmp_path / "w" / ws_name
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws1))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    await seed_thread(store, thread_id, ws2)
    if db_literal:
        async with store.transaction() as tx:
            await tx.execute(
                "UPDATE roots SET abs_path = ? WHERE root_id = "
                "(SELECT workspace_root_id FROM threads WHERE thread_id = ?)",
                (str(ws2), thread_id),
            )
    await store.ensure_lineage_root(root_id, "/data/a.mzML", thread_id=thread_id)
    return ws1, (ws2 if db_literal else real_ws2)


@pytest.mark.asyncio
async def test_symlinked_ws2_facts_batch_reads_protein_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    sample_rows = {"a": "P1\ti1\t8\nP2\ti2\t3\n", "b": "P2\ti2\t6\nP3\ti3\t2\n"}
    for literal, grp, disk_only in (
        (True, "g_ws2_db", False), (True, "g_ws2_disk", True), (False, "g_real2_disk", True),
    ):
        _ws1, ws2 = await _setup_symlink_ws2(
            tmp_path, monkeypatch, store, db_literal=literal,
            ws_name=f"ws_{grp}", thread_id=f"t-{grp}", root_id=f"r-{grp}",
        )
        await store.create_run(
            run_id=f"run-{grp}", thread_id=f"t-{grp}", panel=PANEL, tab_id=f"tab-{grp}", job_group_id=grp, plan={},
        )
        base = await _seed_symlink_ws_facts(
            store, ws2, grp, sample_rows, disk_only=disk_only, root_id=f"r-{grp}",
        )
        doc = await facts_batch.build_facts_batch(store, grp, base)
        prot = doc["steps"][0]["facts"]["proteins"]
        assert (prot["distinct_proteins"], prot["in_all_reports"]) == (3, 1)


@pytest.mark.asyncio
async def test_symlinked_ws2_auto_resume_trust_and_launch_prefer_thread_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    ws1, ws2 = await _setup_symlink_ws2(tmp_path, monkeypatch, store)
    jm = JobManager(service=SimpleNamespace(), workspace_root=ws1, store=store, lineage_store=LineageStore())
    ar_base = ws2 / ".msryzen" / "runs" / group_dirname("o_ar", "g_ar_ws2")
    s1_dir = ar_base / "s1"
    s1_dir.mkdir(parents=True)
    (s1_dir / "out.tsv").write_text("ok\n", encoding="utf-8")
    (ar_base / "s2").mkdir(parents=True)
    (ar_base / "s2" / "partial.tmp").write_text("half", encoding="utf-8")
    n_ok = NodeFact(
        node_id="n-ws2-ok", root_id="r_ws2", parent_node_id=None, job_group_id="g_ar_ws2",
        tool="msconvert", status="COMPLETED", output_dir=str(s1_dir), output_files=[str(s1_dir / "out.tsv")],
        metadata={"workflow_step_id": "s1"},
    )
    await store.insert_node(n_ok)
    await store.insert_node(NodeFact(
        node_id="n-ws2-inc", root_id="r_ws2", parent_node_id=None, job_group_id="g_ar_ws2",
        tool="topfd", status="FAILED", output_dir=str(ar_base / "s2"), output_files=[],
        metadata={"workflow_step_id": "s2"},
    ))
    assert await auto_resume.node_products_trusted(jm, n_ok, intact_fn=_async_true, check_exists=True) is True

    ar_plan = {"steps": [{"step_id": "s1", "tool": "msconvert", "params": {}},
                         {"step_id": "s2", "tool": "topfd", "params": {}}],
               "edges": [{"from": "s1", "to": "s2"}], "abs_raws": ["/data/a.mzML"]}
    await store.create_run(
        run_id="run-ar-ws2", thread_id="t-ws2", panel=PANEL, tab_id="t1", job_group_id="g_ar_ws2",
        plan=ar_plan, metadata={"output_dir": str(ws2 / ".msryzen" / "runs"), "oneshot_id": "o_ar"},
    )
    await store.transition_run(run_id="run-ar-ws2", to=run_table.RUNNING)
    await store.transition_run(
        run_id="run-ar-ws2", to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN,
    )
    run_row = await store.get_run(run_id="run-ar-ws2")
    seen_prep: list[Any] = []
    monkeypatch.setattr(auto_resume, "_spawn_runtime_pass", lambda _j, _s, _u, prep: seen_prep.append(prep))
    assert await auto_resume._launch_runtime_resume(jm, run_row) is True
    assert seen_prep and seen_prep[0].ws_root == ws2
    assert (ar_base / "s2.attempt-1" / "partial.tmp").exists()


@pytest.mark.asyncio
async def test_symlinked_ws2_adapter_decide_run_and_aborted_sweeps_pass_thread_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    ws1, ws2 = await _setup_symlink_ws2(tmp_path, monkeypatch, store)
    jm = JobManager(service=SimpleNamespace(), workspace_root=ws1, store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, SimpleNamespace(), ws1, resolver=WorkspaceResolver(ThreadStore(store.database)))
    dec_base = ws2 / ".msryzen" / "runs" / group_dirname("o_dec", "g_dec_ws2")
    run_records.write_run_manifest(
        dec_base, {"job_group_id": "g_dec_ws2", "steps": [{"step_id": "s1[A]", "tool": "s1", "status": "COMPLETED"}]},
        workspace_root=ws2,
    )
    await store.create_run(
        run_id="run-dec-ws2", thread_id="t-ws2", panel=PANEL, tab_id="t1", job_group_id="g_dec_ws2",
        plan={"steps": [], "edges": [], "abs_raws": [], "samples": {"enabled": ["A", "B"]}},
        metadata={"output_dir": str(ws2 / ".msryzen" / "runs"), "oneshot_id": "o_dec"},
    )
    await store.transition_run(run_id="run-dec-ws2", to=run_table.RUNNING)
    await store.enter_decision("run-dec-ws2", {
        "failed": [{"step_id": "s1", "sample_key": "B", "shard": "B", "label": "s1[B]"}],
        "skipped_steps": [],
        "options": ["retry_failed", "exclude_and_continue"],
    })
    seen_manifests: list[Any] = []
    from topdown_agent.runtime import decision_seed
    orig_load_seed = decision_seed.load_seed

    async def _capturing_seed(*a: Any, **kw: Any) -> Any:
        seen_manifests.append(kw.get("manifest"))
        return await orig_load_seed(*a, **kw)

    monkeypatch.setattr("topdown_agent.runtime.decision_seed.load_seed", _capturing_seed)

    async def _fake_graph(_r: Any, _p: Any, _m: Any) -> Any:
        return SimpleNamespace(template=SimpleNamespace(), abs_raws=[], abs_fasta=None,
                               view=SimpleNamespace(tools={}), ws_root=ws2, reused={}, samples=None)

    monkeypatch.setattr(adapter, "_graph_from_snapshot", _fake_graph)
    monkeypatch.setattr(adapter, "_launch_second_pass", lambda *_a, **_kw: None)
    await adapter.decide_run("g_dec_ws2", "exclude_and_continue", exclude=["B"], expect_pass=1)
    assert seen_manifests and isinstance(seen_manifests[0], dict)
    assert seen_manifests[0]["job_group_id"] == "g_dec_ws2"

    sw_dir = ws2 / ".msryzen" / "runs" / "sw_ws2"
    sw_dir.mkdir(parents=True)
    (sw_dir / "results.json").write_text(json.dumps({"stop_reason": "converged_ws2"}), encoding="utf-8")
    await ExperimentalistStore(store).insert_run(
        "sw_ws2", "{}", state="ABORTED", thread_id="t-ws2", outputs_dir=str(sw_dir),
    )
    sw_lines = await adapter._aborted_sweep_lines("t-ws2")
    assert sw_lines and "converged_ws2" in sw_lines[0]


@pytest.mark.asyncio
async def test_symlinked_ws2_dag_runner_fanout_saw_uses_ws_anc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any,
) -> None:
    ws1, ws2 = await _setup_symlink_ws2(tmp_path, monkeypatch, store)
    saw_jm = JobManager(
        service=_SawService("plain_artifact.txt"), workspace_root=ws1, store=store, lineage_store=LineageStore(),
    )
    step_results: dict[str, Any] = {}

    async def _submit_step_direct(**kw: Any) -> Any:
        await kw["admit"]()
        handle = await saw_jm._service.submit(
            kw["tool"], kw["input_specs"], Path(kw["output_dir"]), kw["params"],
        )
        nid = f"nid-{Path(kw['output_dir']).name}"
        step_results[nid] = handle.result
        return SimpleNamespace(node_id=nid)

    async def _await_node_direct(nid: str) -> Any:
        res = step_results[nid]
        return NodeFact(
            node_id=nid, root_id="r_ws2", parent_node_id=None, job_group_id="g_saw",
            tool=res.tool, status="COMPLETED", output_dir=res.output_dir, output_files=list(res.output_files),
        )

    monkeypatch.setattr(saw_jm, "submit_step", _submit_step_direct)
    monkeypatch.setattr(saw_jm, "_await_node", _await_node_direct)
    tpl = _Template(
        id="t_saw",
        steps=[_Step("s1", "msconvert"), _Step("s2", "percolator", map_over="s1")],
        edges=[_Edge("s1", "s2")],
    )
    wf_ref = await dag_runner.submit_workflow(
        saw_jm, template=tpl, raw_files=[], fasta_path=None,
        output_root=ws2 / ".msryzen" / "runs", workspace=str(ws2), thread_id="t-ws2",
    )
    s2_step = next(s for s in wf_ref.steps if s.step_id == "s2")
    assert "plain_artifact.txt" in (s2_step.error or "")


def test_next_attempt_dir_thousand_dirs_reuses_single_open_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world_dirs(tmp_path)
    ws, runs = env["ws"], env["runs"]
    group = runs / "o_perf__g_perf"
    group.mkdir()
    for i in range(1, 1001):
        (group / f"s.attempt-{i}").mkdir()
    calls = 0
    orig_open_root = beneath_io.open_root

    def _counting_open_root(*a: Any, **kw: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_open_root(*a, **kw)

    monkeypatch.setattr(beneath_io, "open_root", _counting_open_root)
    t0 = time.perf_counter()
    with beneath_io.anchor_scope(ws):
        got = auto_resume.next_attempt_dir(group / "s")
    elapsed = time.perf_counter() - t0
    assert got.name == "s.attempt-1001"
    assert calls == 1
    assert elapsed < 0.25


def test_rmtree_beneath_repairs_000_and_111_leaf_dirs_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_world_dirs(tmp_path)
    ws = env["ws"]
    orig_open = os.open
    o_path = getattr(os, "O_PATH", 0o10000000)

    def _enforce_dir_read(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        dfd = kwargs.get("dir_fd")
        if dfd is not None and os.fspath(path) in ("d000", "d111", "d_locked", "sub") and not (flags & o_path):
            st = os.stat(path, dir_fd=dfd, follow_symlinks=False)
            if not (st.st_mode & stat.S_IRUSR):
                raise PermissionError(errno.EACCES, "Permission denied")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _enforce_dir_read)

    d000 = ws / "d000"
    (d000 / "sub").mkdir(parents=True)
    (d000 / "sub" / "f.txt").write_text("x", encoding="utf-8")
    (d000 / "sub").chmod(0o000)
    d000.chmod(0o000)
    with beneath_io.anchor_scope(ws):
        run_io.rmtree_beneath(ws, "d000")
    assert not d000.exists()

    d111 = ws / "d111"
    d111.mkdir(parents=True)
    (d111 / "f.txt").write_text("y", encoding="utf-8")
    d111.chmod(0o111)
    with beneath_io.anchor_scope(ws):
        run_io.rmtree_beneath(ws, "d111")
    assert not d111.exists()

    d_locked = ws / "d_locked"
    d_locked.mkdir(parents=True)
    (d_locked / "f.txt").write_text("z", encoding="utf-8")
    d_locked.chmod(0o000)
    try:
        with beneath_io.anchor_scope(ws), pytest.raises(PermissionError):
            run_io.rmtree_beneath(ws, "d_locked", repair_dir_perms=False)
        assert d_locked.exists()
    finally:
        d_locked.chmod(0o700)

    d_unrep = ws / "d_unrep"
    d_unrep.mkdir(parents=True)
    (d_unrep / "sub").mkdir()
    (d_unrep / "sub" / "f.txt").write_text("u", encoding="utf-8")
    monkeypatch.setattr(beneath_io, "_repair_dir_fd", lambda *_a, **_k: False)
    (d_unrep / "sub").chmod(0o000)
    try:
        with beneath_io.anchor_scope(ws), pytest.raises(PermissionError):
            run_io.rmtree_beneath(ws, "d_unrep")
        assert d_unrep.exists()
    finally:
        (d_unrep / "sub").chmod(0o700)

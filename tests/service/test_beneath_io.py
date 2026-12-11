"""Unit and integration security tests for beneath-root host I/O confinement."""
from __future__ import annotations

import errno
import importlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import state_env
from topdown_agent.platform_layer import supervisor
from topdown_agent.runtime import provenance, run_records, verify_step
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service import (
    beneath_io,
    failure_words,
    observation,
    runner,
    specs,
    stepplan,
    toolsandbox,
    toolsandbox_host,
    user_packs,
)
from topdown_agent.service.execution import engine, launch, staging_io
from topdown_agent.service.executors import script_support
from topdown_agent.service.executors.script import dry_run as wrapper_dry_run
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.models import ExecutionError, InputError, ToolResult, ToolServiceConfig
from topdown_agent.service.specs import OutputDecl
from topdown_agent.service.toolsandbox_mounts import ProgramLocationRefused
from topdown_agent.templates.models import TemplateStep

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")


def _bio():
    return importlib.import_module("topdown_agent.service.beneath_io")


@pytest.mark.parametrize("force_fallback", [False, True])
def test_beneath_io_refuses_symlinks_dotdot_and_abs_on_all_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_fallback: bool,
) -> None:
    bio = _bio()
    monkeypatch.setattr(bio, "_FORCE_FALLBACK", force_fallback)
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    (outside / "secret.txt").write_text("SECRET", encoding="utf-8")
    (root / "sub" / "ok.txt").write_text("OK", encoding="utf-8")
    (root / "dir_esc").symlink_to(outside, target_is_directory=True)
    (root / "sub" / "file_esc").symlink_to(outside / "secret.txt")
    (root / "dangling").symlink_to(outside / "missing.txt")
    (link_root := tmp_path / "link_root").symlink_to(root, target_is_directory=True)
    assert bio.read_text(root, "sub/ok.txt") == "OK"
    bio.write_text_atomic(root, "sub/new.txt", "CREATED")
    assert bio.read_text(root, "sub/new.txt") == "CREATED"
    assert sorted(e.name for e in bio.listdir(root, "sub")) == ["file_esc", "new.txt", "ok.txt"]
    for bad_root, rel in [
        (link_root, "sub/ok.txt"), (root, "dir_esc/secret.txt"), (root, "sub/file_esc"), (root, "dangling"),
        (root, "../outside/secret.txt"), (root, "sub/../sub/ok.txt"), (root, "sub/./ok.txt"),
        (root, "/etc/passwd"), (root, str(outside / "secret.txt")), (root, "sub\x00.txt"),
    ]:
        with pytest.raises(bio.BeneathPathError):
            bio.open_read(bad_root, rel)
        with pytest.raises(bio.BeneathPathError):
            bio.open_write(bad_root, rel)
    for bad_mkdir in ("dir_esc/nested", "sub/../evil", "/tmp/evil"):
        with pytest.raises(bio.BeneathPathError):
            bio.mkdir_p(root, bad_mkdir)
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "SECRET"


def test_beneath_io_atomic_write_and_copy_refuse_symlink_targets(tmp_path: Path) -> None:
    bio = _bio()
    (root := tmp_path / "out").mkdir()
    (outside := tmp_path / "outside").mkdir()
    (victim := outside / "victim.txt").write_text("INTACT", encoding="utf-8")
    (src := outside / "source.txt").write_text("DATA", encoding="utf-8")
    (root / "target.txt").symlink_to(victim)
    (root / "src_link.txt").symlink_to(src)
    for writer in (
        lambda: bio.write_bytes_atomic(root, "target.txt", b"PWN"),
        lambda: bio.write_text_atomic(root, "target.txt", "PWN"),
        lambda: bio.write_json_atomic(root, "target.txt", {"pwn": 1}),
        lambda: bio.copy_into_beneath(src, root, "target.txt"),
    ):
        with pytest.raises(bio.BeneathPathError):
            writer()
    with pytest.raises(bio.BeneathPathError):
        bio.copy_into_beneath(root / "src_link.txt", root, "copied.txt", follow_src=False)
    assert victim.read_text(encoding="utf-8") == "INTACT" and not (root / "copied.txt").exists()


def test_beneath_io_walk_fd_repairs_111_and_000_dirs_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bio = _bio()
    root = tmp_path / "walk_root"
    d111 = root / "d111"
    d000 = root / "d000"
    d_fail = root / "dfail"
    for d in (d111, d000, d_fail):
        d.mkdir(parents=True)
    (d111 / "hidden.lnk").symlink_to("/etc/passwd")
    (d000 / "deep.txt").write_text("deep", encoding="utf-8")
    os.chmod(d111, 0o111)
    os.chmod(d000, 0o000)
    try:
        seen = []
        for _dfd, rel, entries in bio.walk_fd(root, repair_dir_perms=True):
            seen.append((rel, sorted(e.name for e in entries)))
        assert ("d111", ["hidden.lnk"]) in seen
        assert ("d000", ["deep.txt"]) in seen
        assert stat.S_IMODE(d111.stat().st_mode) & (stat.S_IRUSR | stat.S_IXUSR)
        assert stat.S_IMODE(d000.stat().st_mode) & (stat.S_IRUSR | stat.S_IXUSR)

        os.chmod(d_fail, 0o000)
        unreadable: list[str] = []
        orig_open = os.open

        def _deny_dfail(path, flags, *args, **kwargs):
            if os.fspath(path) == "dfail" and kwargs.get("dir_fd") is not None:
                raise PermissionError(13, "Permission denied")
            return orig_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _deny_dfail)
        monkeypatch.setattr(bio, "_repair_dir_fd", lambda *_a, **_k: False)
        list(bio.walk_fd(root, repair_dir_perms=True, on_unreadable=lambda r, _e: unreadable.append(r)))
        assert unreadable == ["dfail"]
    finally:
        for d in (d111, d000, d_fail):
            os.chmod(d, 0o755)


def test_builtin_hooks_refuse_planted_symlinks_in_output_dir(tmp_path: Path) -> None:
    bio = _bio()
    (in_d := tmp_path / "inputs").mkdir()
    (outside := tmp_path / "outside").mkdir()
    (victim := outside / "target.txt").write_text("SAFE", encoding="utf-8")
    (mzml := in_d / "a.mzML").write_text("<mzML/>", encoding="utf-8")
    (pep := in_d / "interact.pep.xml").write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    (psm := in_d / "psm.tsv").write_text("Spectrum\tPeptide\ns1\tABC\n", encoding="utf-8")
    (fa := in_d / "db.fasta").write_text(">sp|P1|A\nMAAAA\n", encoding="utf-8")
    (fp := in_d / "fragger.params").write_text("database_name = db.fasta\n", encoding="utf-8")
    (pin := in_d / "a.pin").write_text("SpecId\tLabel\n", encoding="utf-8")
    (annot := in_d / "annotation.txt").write_text("126\ts1\n", encoding="utf-8")
    bp = "/bin/true"
    dp = {"binary_path": bp, "fasta_path": str(fa), "fasta_search": True, "temp_dir": "td/sub"}
    for idx, (tool, link_name, params, inputs) in enumerate((
        ("diann", "td", dp, (mzml,)),
        ("msbooster", "msbooster_params.txt", {"binary_path": bp}, (fp, pin, mzml)),
    )):
        (out := tmp_path / f"out_{idx}_{tool}").mkdir()
        target = outside if link_name in ("td", "spectra") else victim
        (out / link_name).symlink_to(target, target_is_directory=(target is outside))
        with pytest.raises((bio.BeneathPathError, ProgramLocationRefused, InputError)):
            specs.TOOL_SPECS[tool].build_command(params, inputs, out)
    msf_p = {"binary_path": bp, "database_path": str(fa), "_workspace_root": str(tmp_path)}
    for tool, fname, params, ins in (
        ("ionquant", "psm.tsv", {"binary_path": bp}, (psm, mzml)),
        ("maxquant", "mqpar.xml", {"binary_path": bp, "fasta_path": str(fa)}, (mzml,)),
        ("msfragger-closed", "fragger.params", msf_p, (mzml,)),
        ("tmtintegrator", "tmt-i_config.yml", {"binary_path": bp, "annotation_file": str(annot)}, (psm,)),
    ):
        (out_w := tmp_path / f"out_{tool}").mkdir()
        (out_w / fname).symlink_to(victim)
        with pytest.raises(ExecutionError, match="symlink"):
            wrapper_dry_run(specs.TOOL_SPECS[tool], params, ins, out_w)
    assert victim.read_text(encoding="utf-8") == "SAFE"
    cc = specs.TOOL_SPECS["crystalc"]
    (out_cc_link := tmp_path / "out_cc_link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProgramLocationRefused):
        wrapper_dry_run(cc, {"binary_path": "/bin/true"}, (pep, mzml, fa), out_cc_link)
    (out_cc := tmp_path / "out_crystalc").mkdir()
    (out_cc / "crystalc.params").symlink_to(victim)
    cc_payload = {"all_inputs": [str(pep), str(mzml), str(fa)], "output_dir": str(out_cc), "launcher": "/bin/true"}
    (ctx := tmp_path / "cc_ctx.json").write_text(json.dumps(cc_payload))
    assert cc.pack and subprocess.run([sys.executable, str(cc.pack.tool_dir / "scripts/run.py"), "--context", str(ctx)],
                                      env=script_support.wrapper_script_env(os.environ), check=False).returncode == 0
    assert not (out_cc / "crystalc.params").is_symlink() and victim.read_text(encoding="utf-8") == "SAFE"
    assert not (outside / "sub").exists()


def test_stepplan_staging_and_supervisor_refuse_symlinks(tmp_path: Path) -> None:
    bio = _bio()
    outside = tmp_path / "outside"
    src_up = tmp_path / "upstream"
    outside.mkdir()
    (src_up / ".meta").mkdir(parents=True)
    (src_up / ".meta" / "meta.tsv").write_text("META", encoding="utf-8")
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")

    out_seed = tmp_path / "out_seed"
    (out_seed / ".meta").mkdir(parents=True)
    (out_seed / ".meta" / "meta.tsv").symlink_to(victim)
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        stepplan.do_seed_meta(stepplan.SeedMeta(str(src_up), str(out_seed)))
    assert victim.read_text(encoding="utf-8") == "SAFE"

    out_mk = tmp_path / "out_mk"
    out_mk.mkdir()
    (out_mk / "dir_sym").symlink_to(outside, target_is_directory=True)
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        stepplan.do_mkdir(stepplan.MakeDir(str(out_mk / "dir_sym" / "child")))
    assert not (outside / "child").exists()

    out_stg = tmp_path / "out_stg"
    (out_stg / ".run").mkdir(parents=True)
    (out_stg / ".run" / "staged-r1.json").symlink_to(victim)
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        staging_io._staged_copies_changed(out_stg, "r1")

    out_sup_real = tmp_path / "out_sup_real"
    (out_sup_real / ".run").mkdir(parents=True)
    out_sup_link = tmp_path / "out_sup_link"
    out_sup_link.symlink_to(out_sup_real, target_is_directory=True)
    with pytest.raises(OSError):
        supervisor._write_result_file(str(out_sup_link / ".run" / "proc-1-0.json"), {"ok": True})


@pytest.mark.asyncio
async def test_provenance_job_manager_and_user_packs_refuse_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bio = _bio()
    (outside := tmp_path / "outside").mkdir()
    (victim := outside / "victim.json").write_text("SAFE", encoding="utf-8")
    ((out_prov := tmp_path / "out_prov") / ".run").mkdir(parents=True)
    (out_prov / ".run" / "status.json").write_text('{"status":"COMPLETED","tool":"crystalc"}', encoding="utf-8")
    (out_prov / provenance.CRATE_NAME).symlink_to(victim)
    assert provenance.write_node_crate(out_prov) is None and victim.read_text(encoding="utf-8") == "SAFE"
    (out_jm := tmp_path / "out_jm").mkdir()
    (out_jm / ".node_fact.json").symlink_to(victim)
    node = NodeFact(node_id="n1", root_id="g1", parent_node_id=None, job_group_id="g1", tool="crystalc",
                    status="COMPLETED", params={}, inputs=[], output_dir=str(out_jm))
    mgr = object.__new__(JobManager)
    mgr._workspace_root = tmp_path
    mgr._store = SimpleNamespace(get_node=lambda _nid: asyncio_res(node))
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        await mgr.export_node_fact_json("n1")
    ((out_fin := tmp_path / "out_fin") / ".run").mkdir(parents=True)
    (out_fin / ".run" / "status.json").symlink_to(victim)
    node_fin = NodeFact(node_id="n2", root_id="g1", parent_node_id=None, job_group_id="g1", tool="crystalc",
                        status="COMPLETED", params={}, inputs=[], output_dir=str(out_fin))
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        await mgr._write_final_records(node_fin)
    smoke, rec = tmp_path / "smoke", tmp_path / "rec"
    (smoke / ".run").mkdir(parents=True)
    (smoke / ".run" / "execution.json").symlink_to(victim)
    with pytest.raises((bio.BeneathPathError, ProgramLocationRefused)):
        user_packs._write_smoke_run_records(
            smoke, rec, SimpleNamespace(name="p", version="1", origin="user", output_patterns=()),
            SimpleNamespace(ok=True, exit_code=0, facts={}, reasons=()), run_id="r1", receipt_token=None)
    assert victim.read_text(encoding="utf-8") == "SAFE"


@pytest.mark.asyncio
async def test_launch_and_gather_spectra_dir_refuse_symlinks(tmp_path: Path) -> None:
    bio = _bio()
    (outside := tmp_path / "outside").mkdir()
    (out_link := tmp_path / "out_link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(bio.BeneathPathError):
        await launch._step_result_path(out_link, "r1", 0)
    assert not (outside / ".run").exists()
    (out_run_link := tmp_path / "out_run_link").mkdir()
    (out_run_link / ".run").symlink_to(outside, target_is_directory=True)
    with pytest.raises(bio.BeneathPathError):
        await launch._step_result_path(out_run_link, "r1", 0)
    (d0 := tmp_path / "d0").mkdir()
    (d1 := tmp_path / "d1").mkdir()
    for p in (m0 := d0 / "a.mzML", m1 := d1 / "b.mzML"):
        p.write_text("<mzML/>", encoding="utf-8")
    with pytest.raises(bio.BeneathPathError):
        specs._gather_spectra_dir([m0, m1], out_link, "msbooster")
    assert not (outside / "spectra").exists()
    (out_sp := tmp_path / "out_sp").mkdir()
    (out_sp / "spectra").symlink_to(outside, target_is_directory=True)
    with pytest.raises(bio.BeneathPathError):
        specs._gather_spectra_dir([m0, m1], out_sp, "msbooster")
    assert list(outside.iterdir()) == []


def test_run_records_refuses_symlinks_and_parent_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.json"
    victim.write_text(json.dumps({"schema": 1, "run_id": "r1", "result": {
        "status": "completed", "tool": "t", "output_dir": str(tmp_path),
        "started_at": "s", "finished_at": "f",
    }}), encoding="utf-8")
    victim_bytes = victim.read_bytes()

    node = tmp_path / "node"
    (node / ".run").mkdir(parents=True)
    for name in ("execution.json", "status.json", "result-r1.json", "manifest-r1.json"):
        (node / ".run" / name).symlink_to(victim)

    run_records.write_execution(node, {"pwn": 1})
    run_records.write_status(node, {"status": "FAILED"})
    assert (node / ".run" / "execution.json").is_symlink()
    assert (node / ".run" / "status.json").is_symlink()
    assert run_records.write_result_record(node, "r1", {"status": "completed"}) is False
    assert victim.read_bytes() == victim_bytes
    assert run_records.read_result_record(node, "r1")[0] == "corrupt"
    assert run_records.read_manifest(node, ".run/manifest-r1.json") is None
    assert run_records.read_manifest(node, "../outside/victim.json") is None

    group = tmp_path / "group"
    (group / ".run").mkdir(parents=True)
    (group / ".run" / "run.json").symlink_to(victim)
    assert run_records.reused_steps(group) == {}
    run_records.settle_manifest_step(group, "g1", {"step_id": "s1", "node_id": "n1"})
    assert victim.read_bytes() == victim_bytes

    node_dir_link = tmp_path / "node_dir_link"
    node_dir_link.mkdir()
    (node_dir_link / ".run").symlink_to(outside, target_is_directory=True)
    keep = outside / "result-old.json"
    keep.write_text("KEEP", encoding="utf-8")
    run_records.write_execution(node_dir_link, {"pwn": 1})
    assert not (outside / "execution.json").exists()
    run_records.clear_stale_results(node_dir_link, "keep")
    assert keep.read_text(encoding="utf-8") == "KEEP"
    assert run_records.write_result_record(node_dir_link, "r2", {"status": "completed"}) is False
    assert not (outside / "result-r2.json").exists()

    out_symlink = tmp_path / "out_symlink"
    out_symlink.symlink_to(outside, target_is_directory=True)
    run_records.write_final_records(out_symlink, {"pwn": 1}, {"status": "FAILED"})
    assert not (outside / ".run").exists()


def test_ptmprophet_ionquant_and_do_mkdir_confine_root_and_parent(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")

    in_d = tmp_path / "inputs"
    in_d.mkdir()
    pep = in_d / "interact.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    mzml = in_d / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    psm = in_d / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\ns1\tABC\n", encoding="utf-8")
    fa = in_d / "db.fasta"
    fa.write_text(">sp|P1|A\nMAAAA\n", encoding="utf-8")

    ptm = specs.TOOL_SPECS["ptmprophet"]
    (out_link := tmp_path / "out_ptm_link").symlink_to(outside, target_is_directory=True)
    (ctx := tmp_path / "c").write_text(json.dumps({"all_inputs": [str(pep), str(mzml)], "output_dir": str(out_link)}))
    assert ptm.pack and subprocess.run(
        [sys.executable, str(ptm.pack.tool_dir / "run.py"), "--context", str(ctx)], check=False,
    ).returncode != 0
    assert not (outside / "interact.pep.xml").exists() and not (outside / "a.mzML").exists()
    (out_file := tmp_path / "out_ptm_file").mkdir()
    (out_file / "interact.pep.xml").symlink_to(victim)
    wrapper_dry_run(ptm, {"binary_path": "/bin/true"}, (pep, mzml), out_file)
    assert victim.read_text(encoding="utf-8") == "SAFE" and not (out_file / "interact.pep.xml").is_symlink()

    out_diann = tmp_path / "out_diann"
    out_diann.mkdir()
    with pytest.raises(InputError, match="extra_cmdline"):
        specs.TOOL_SPECS["diann"].build_command(
            {"binary_path": "/bin/true", "fasta_path": str(fa), "fasta_search": True,
             "temp_dir": "diann_temp", "extra_cmdline": "--temp /tmp/evil"},
            (mzml,), out_diann,
        )
    assert not (out_diann / "diann_temp").exists()

    out_iq_link = tmp_path / "out_iq_link"
    out_iq_link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProgramLocationRefused):
        wrapper_dry_run(specs.TOOL_SPECS["ionquant"], {"binary_path": "/bin/true"}, (psm, mzml), out_iq_link)

    missing_parent = tmp_path / "missing_parent"
    with pytest.raises(FileNotFoundError):
        stepplan.do_mkdir(stepplan.MakeDir(str(missing_parent / "child")))
    assert not missing_parent.exists()


_NEEDS_BWRAP = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")


def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    state = state_env(monkeypatch, tmp_path)
    sessions = tmp_path / "sessions"
    mine = sessions / "mine"
    home = tmp_path / "home"
    for d in (state / "secrets" / "models", mine / ".msryzen" / "runs", home):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sessions))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(mine))
    return {"state": state, "sessions": sessions, "mine": mine, "home": home}


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def test_anchor_confinement_blocks_ancestor_symlink_in_ensure_open_root_and_run_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    env = _isolated_env(monkeypatch, tmp_path)
    ws = env["mine"]
    outside = tmp_path / "outside"
    outside.mkdir()
    (ws / "link").symlink_to(outside)

    for force_fb in (False, True):
        monkeypatch.setattr(beneath_io, "_FORCE_FALLBACK", force_fb)
        with pytest.raises(beneath_io.BeneathPathError):
            beneath_io.ensure_root_dir(ws / "link" / f"node_{int(force_fb)}")
        assert not (outside / f"node_{int(force_fb)}").exists()

        caplog.clear()
        run_records.write_execution(ws / "link" / f"exec_{int(force_fb)}", {"ok": True})
        assert not (outside / f"exec_{int(force_fb)}").exists()
        assert "run record not written" in caplog.text

        existing = outside / "existing"
        existing.mkdir(exist_ok=True)
        with pytest.raises(beneath_io.BeneathPathError), beneath_io.open_root(ws / "link" / "existing"):
            pass

    real_ws = tmp_path / "real_mounted_ws"
    real_ws.mkdir()
    mount_alias = tmp_path / "mount_alias"
    mount_alias.symlink_to(real_ws)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(mount_alias))
    beneath_io.ensure_root_dir(mount_alias / "legit_node")
    assert (real_ws / "legit_node").is_dir()
    (mount_alias / "sub_link").symlink_to(outside)
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.ensure_root_dir(mount_alias / "sub_link" / "escaped")
    assert not (outside / "escaped").exists()


@_NEEDS_BWRAP
@pytest.mark.asyncio
async def test_forged_platform_ledger_under_bwrap_unlinks_and_blocks_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _isolated_env(monkeypatch, tmp_path)
    ws, home = env["mine"], env["home"]
    hist = home / ".bash_history"
    hist.write_text("label\tspectrum_q\n1\t0.001\n-1\t0.002\n", encoding="utf-8")

    out = ws / ".msryzen" / "runs" / "forged-bwrap"
    (out / ".run").mkdir(parents=True)
    (out / "results.sage.tsv").symlink_to(hist)
    (out / ".run" / "platform-symlinks.json").write_text(
        json.dumps({"version": 1, "links": {"results.sage.tsv": str(hist)}}), encoding="utf-8",
    )
    sage_facts = specs.TOOL_SPECS["sage"].facts
    spec = specs.ToolSpec(
        name="msconvert", default_binary=sys.executable, version="1", supported_input_extensions=(), param_defs={},
        expected_output_patterns=("results.sage.tsv",),
        outputs=(OutputDecl(type="psm_tsv.sage", pattern="results.sage.tsv", required=False),),
        facts=sage_facts, build_command=lambda _p, _i, _o: [sys.executable, "-c", "print('tool ran')"],
    )
    res = await runner.run_tool_process(
        spec, (), out, {"binary_path": sys.executable, "run_id": "forged-r1", "_workspace_root": str(ws)}, _cfg(),
    )
    assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
    assert not os.path.lexists(out / "results.sage.tsv")
    exec_meta = res.metadata.get("execution", {})
    assert "forged" in str(exec_meta.get("output_symlink_refused", "")).lower()
    assert "psm" not in exec_meta.get("facts", {})


def test_forged_hmac_replay_and_valid_hmac_revalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _isolated_env(monkeypatch, tmp_path)
    ws, state, sessions = env["mine"], env["state"], env["sessions"]
    (uploads := sessions / "uploads").mkdir()
    (allowed_file := uploads / "sample.fa").write_text(">P1\nM\n", encoding="utf-8")
    (out1 := ws / ".msryzen" / "runs" / "r1").mkdir(parents=True)
    (link1 := out1 / "in.fa").symlink_to(allowed_file)
    toolsandbox_host.record_host_symlinks(out1, (link1,), workspace_root=ws, run_id="run-1")
    key_files = list((state / "secrets" / "models").iterdir())
    assert len(key_files) == 1 and stat.S_IMODE(key_files[0].stat().st_mode) == 0o600
    ((out2 := ws / ".msryzen" / "runs" / "r2") / ".run").mkdir(parents=True)
    (link2 := out2 / "in.fa").symlink_to(allowed_file)
    (out2 / ".run" / "platform-symlinks.json").write_text(
        (out1 / ".run" / "platform-symlinks.json").read_text(encoding="utf-8"), encoding="utf-8")
    rm1, _ = engine._sanitize_output_tree(
        out2, workspace_root=ws, allowed_links={}, forbidden_symlinks=frozenset(), run_id="run-2")
    assert rm1 >= 1 and not os.path.lexists(link2)
    (out2 / "real.txt").write_text("ok", encoding="utf-8")
    (out2 / "spoof.txt").symlink_to("real.txt")
    (out2 / ".run" / "platform-symlinks.json").write_text(json.dumps(
        {"version": 2, "run_id": "run-2", "links": {"spoof.txt": "real.txt"}, "macs": {"spoof.txt": "0" * 64}}))
    rm2, _ = engine._sanitize_output_tree(
        out2, workspace_root=ws, allowed_links={}, forbidden_symlinks=frozenset(), run_id="run-2")
    assert rm2 >= 1 and not os.path.lexists(out2 / "spoof.txt")
    allowed_file.unlink()
    rm3, _ = engine._sanitize_output_tree(
        out1, workspace_root=ws, allowed_links={}, forbidden_symlinks=frozenset(), run_id="run-1")
    assert rm3 >= 1 and not os.path.lexists(link1)


def test_provenance_read_json_refuses_symlinked_execution_and_status(tmp_path: Path) -> None:
    (outside := tmp_path / "outside").mkdir()
    (secret_exec := outside / "secret_exec.json").write_text(
        json.dumps({"binary": "/bin/x", "inputs": [], "argv": ["SECRET_CREDENTIAL"]}), encoding="utf-8")
    ((node_dir := tmp_path / "wf" / "s1") / ".run").mkdir(parents=True)
    (node_dir / ".run" / "status.json").write_text(
        json.dumps({"status": "COMPLETED", "tool": "alpha", "node_id": "n1"}), encoding="utf-8")
    (node_dir / ".run" / "execution.json").symlink_to(secret_exec)
    with pytest.raises(beneath_io.BeneathPathError):
        provenance.build_node_crate(node_dir)
    assert provenance.write_node_crate(node_dir) is None and not (node_dir / provenance.CRATE_NAME).exists()


def test_facts_refuses_escaping_symlinks_in_psm_and_fallback_readers(tmp_path: Path) -> None:
    (outside := tmp_path / "outside").mkdir()
    (secret_psm := outside / "secret_psm.tsv").write_text("label\tspectrum_q\n1\t0.001\n-1\t0.002\n", encoding="utf-8")
    (out := tmp_path / "out").mkdir()
    (evil_psm := out / "results.sage.tsv").symlink_to(secret_psm)
    res_psm = compute_facts(specs.TOOL_SPECS["sage"], output_files=(str(evil_psm),), input_paths=(), params={})
    assert "psm" not in res_psm and str(res_psm.get("facts_status", "")).startswith("error:")
    (secret_tbl := outside / "secret_tbl.tsv").write_text("col1\tcol2\n1\t2\n3\t4\n", encoding="utf-8")
    (evil_tbl := out / "leak.tsv").symlink_to(secret_tbl)
    dummy_spec = SimpleNamespace(
        name="dummy_fallback", facts={}, inputs=(), hook=lambda _n: None,
        outputs=(OutputDecl(type="tsv", pattern="*.tsv", required=True, allow_empty=False),))
    fb = compute_facts(dummy_spec, output_files=(str(evil_tbl),), input_paths=(), params={})
    files = fb.get("output_summary", {}).get("files", [])
    assert files and files[0]["counted"] is False and files[0]["records"] is None


@_NEEDS_BWRAP
@pytest.mark.asyncio
async def test_sandbox_mode_reads_legitimate_intra_root_symlinks_obs_manifest_failure_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _isolated_env(monkeypatch, tmp_path)
    ws, home = env["mine"], env["home"]
    (home / ".bash_history").write_text("SECRET_HIST\n", encoding="utf-8")
    out = ws / ".msryzen" / "runs" / "intra-root"
    script = ("from pathlib import Path\nimport os\nout = Path.cwd(); sub = out / 'sub'; sub.mkdir(exist_ok=True)\n"
              "(sub / 'real.tsv').write_text('a\\tb\\n1\\t2\\n', encoding='utf-8')\n"
              "(sub / 'real.error.txt').write_text('FATAL_ENGINE_BOOM\\n', encoding='utf-8')\n"
              "pairs = (('sub/real.tsv','rel.tsv'), (str(sub/'real.tsv'),'abs.tsv'),\n"
              "         ('sub','dir_link'), ('sub/real.error.txt','err.error.txt'))\n"
              "for src, dst in pairs: os.symlink(src, out / dst)\nprint('wrote intra links')\n")
    spec = specs.ToolSpec(
        name="msconvert", default_binary=sys.executable, version="1", supported_input_extensions=(), param_defs={},
        expected_output_patterns=("rel.tsv", "abs.tsv", "dir_link/real.tsv"),
        outputs=(OutputDecl(type="tsv", pattern="rel.tsv", required=True),
                 OutputDecl(type="tsv", pattern="abs.tsv", required=True),
                 OutputDecl(type="tsv", pattern="dir_link/real.tsv", required=False)),
        failure_sources=("*.error.txt",), build_command=lambda _p, _i, _o: [sys.executable, "-c", script],
    )
    pm = {"binary_path": sys.executable, "run_id": "intra-r1", "_workspace_root": str(ws)}
    res = await runner.run_tool_process(spec, (), out, pm, _cfg())
    assert res.status == "completed"
    obs_by = {o["path"]: o for o in res.metadata["execution"]["observation"]["outputs"]}
    assert all(obs_by[str(out / n)]["exists"] and obs_by[str(out / n)]["checksum"] for n in ("rel.tsv", "abs.tsv"))
    m_doc = json.loads((out / ".run" / "manifest-intra-r1.json").read_text(encoding="utf-8"))
    m_paths = {o["path"] for o in m_doc["outputs"] if o.get("sha256")}
    assert str(out / "rel.tsv") in m_paths and str(out / "abs.tsv") in m_paths
    for force_fb in (False, True):
        monkeypatch.setattr(beneath_io, "_FORCE_FALLBACK", force_fb)
        direct_obs = observation.collect(
            tool="intra_probe", status="completed", exit_code=0, elapsed_seconds=0.1,
            output_files=(str(out / "rel.tsv"), str(out / "abs.tsv"), str(out / "dir_link" / "real.tsv")),
            output_root=out, log_file=out / "intra_probe_stdout.log", runtime_params={"_workspace_root": str(ws)})
        assert len(direct_obs["outputs"]) == 3 and all(item["exists"] is True for item in direct_obs["outputs"])
        fwords = failure_words.from_sources(("*.error.txt",), out, workspace_root=ws)
        assert any("FATAL_ENGINE_BOOM" in w for w in fwords)
        (esc := out / f"esc_{int(force_fb)}.tsv").symlink_to(home / ".bash_history")
        with pytest.raises(toolsandbox_host.ProgramLocationRefused):
            toolsandbox_host.validate_host_output_read(esc, output_root=out, workspace_root=ws)
        esc.unlink()


def test_validate_smoke_run_dir_does_not_leak_file_descriptors(tmp_path: Path) -> None:
    smoke, record = tmp_path / "smoke", tmp_path / "record"
    (smoke / ".run").mkdir(parents=True)
    (record / ".run").mkdir(parents=True)
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(10):
        user_packs._validate_smoke_run_dir(smoke, record)
    assert len(os.listdir("/proc/self/fd")) == before


@pytest.mark.asyncio
async def test_multistep_unreadable_output_aborts_second_step_and_blocks_runner_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _isolated_env(monkeypatch, tmp_path)
    ws, home = env["mine"], env["home"]
    (secret := home / ".bash_history").write_text("SECRET_TARGET\n", encoding="utf-8")
    out = ws / ".msryzen" / "runs" / "multistep-111"
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    step0_code = (f"from pathlib import Path; import os\nd = Path('locked_sub'); d.mkdir(exist_ok=True)\n"
                  f"os.symlink({str(secret)!r}, d / 'leak.txt'); os.chmod(d, 0o111); print('step0 done')\n")
    step1_code = "from pathlib import Path; Path('step1_ran.txt').write_text('RAN', encoding='utf-8')"
    from topdown_agent.service import facts as facts_mod
    from topdown_agent.service import modification_contract as mod_contract

    mod_calls, fact_calls = [], []
    monkeypatch.setattr(mod_contract, "observe_modifications",
                        lambda rec, lf, spec=None: mod_calls.append(lf) or rec)
    monkeypatch.setattr(facts_mod, "compute_facts",
                        lambda *a, **kw: fact_calls.append(kw.get("log_file")) or {})
    spec = specs.ToolSpec(
        name="msconvert", default_binary=sys.executable, version="1", supported_input_extensions=(), param_defs={},
        expected_output_patterns=(),
        build_command=lambda _p, _i, _o: stepplan.StepPlan(steps=(
            stepplan.Run(argv=(sys.executable, "-c", step0_code)),
            stepplan.Run(argv=(sys.executable, "-c", step1_code)))))
    real_open = os.open

    def _deny_locked(path, flags, mode=0o777, *, dir_fd=None):
        if os.fspath(path) == "locked_sub" and dir_fd is not None:
            raise PermissionError("simulated chmod 111 locked_sub")
        return real_open(path, flags, mode) if dir_fd is None else real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", _deny_locked)
    monkeypatch.setattr(beneath_io, "_repair_dir_fd", lambda *_a, **_k: False)
    try:
        pm = {"binary_path": sys.executable, "run_id": "ms-111", "_workspace_root": str(ws)}
        res: ToolResult = await runner.run_tool_process(spec, (), out, pm, _cfg())
        assert res.status == "failed" and res.error_code == "TOOL_LOCATION_REFUSED"
        assert not (out / "step1_ran.txt").exists() and mod_calls == [] and fact_calls == []
    finally:
        if (out / "locked_sub").exists():
            os.chmod(out / "locked_sub", 0o755)


@pytest.mark.asyncio
async def test_verify_step_uses_beneath_io_for_step_out_verify_json_and_intra_root_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    ws, outside = tmp_path / "ws", tmp_path / "outside"
    ws.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    (stolen := outside / "stolen.json").write_text("SENTINEL", encoding="utf-8")
    (ws / "link").symlink_to(outside)
    vstep = TemplateStep(step_id="v1", tool="verify", params={}, inputs=(), kind="verify", checks=(), severity="block")
    with pytest.raises(beneath_io.BeneathPathError):
        ctx = {"step": vstep, "step_out": ws / "link" / "verify_out", "parent_ids": [], "input_specs": ()}
        await verify_step.execute_verify_step(SimpleNamespace(_store=None), ctx)
    assert not (outside / "verify_out").exists()
    (step_out := ws / "step_verify").mkdir()
    (step_out / "verify.json").symlink_to(stolen)
    with pytest.raises(beneath_io.BeneathPathError):
        verify_step._write_verify_json(step_out / "verify.json", {"passed": True})
    assert stolen.read_text(encoding="utf-8") == "SENTINEL"
    (sub := step_out / "sub").mkdir()
    (sub / "real.tsv").write_text("col_a\tcol_b\n1\t2\n", encoding="utf-8")
    (step_out / "link.tsv").symlink_to("sub/real.tsv")
    outcome = await verify_step.run_checks(
        [{"id": "s1", "type": "schema", "of": "search.tsv", "required_columns": ["col_a"]}],
        step_outputs={"search": [str(step_out / "link.tsv")]}, allowed_roots=[step_out])
    assert outcome["passed"] is True


def test_openat2_syscall_handles_mock_attr_and_os_errors_logging_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path,
) -> None:
    from types import SimpleNamespace as _NS

    (tmp_path / "f.txt").write_text("ok", encoding="utf-8")
    cdlls = (lambda *a, **kw: _NS(renameat2=lambda *a: 0), lambda *a, **kw: (_ for _ in ()).throw(OSError("no libc")))
    for mock_cdll in cdlls:
        for attr, val in (("_LIBC_SYSCALL", None), ("_OPENAT2_DISABLED", False), ("_OPENAT2_WARNED", False)):
            monkeypatch.setattr(beneath_io, attr, val, raising=False)
        with monkeypatch.context() as mp:
            mp.setattr("ctypes.CDLL", mock_cdll)
            caplog.clear()
            with caplog.at_level("WARNING", logger=beneath_io.__name__):
                assert beneath_io._get_openat2_syscall() is None and beneath_io._get_openat2_syscall() is None
                assert beneath_io.read_text(tmp_path, "f.txt", encoding="utf-8") == "ok"
            assert sum("openat2" in rec.getMessage() for rec in caplog.records) == 1
    assert beneath_io._get_openat2_syscall() is not None


def _init_roots_db(state_dir: Path, rows: list[tuple[str, str, str, str | None, str | None]]) -> Path:
    import sqlite3

    from topdown_agent.db import bootstrap

    (db_path := state_dir / f"db-v{bootstrap.SCHEMA_VERSION}" / "jobs.db").parent.mkdir(parents=True, exist_ok=True)
    sql = "INSERT INTO roots(root_id, kind, abs_path, workspace_id, origin, created_at) VALUES (?,?,?,?,?,'2026')"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(bootstrap.SCHEMA_PATH.read_text(encoding="utf-8"))
        for row in rows:
            conn.execute(sql, row)
    return db_path


def test_desktop_profile_facts_allows_registered_external_sibling_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service import facts

    ws, state, ext = tmp_path / "ws", tmp_path / "state", tmp_path / "ext_sibling"
    for d in (ws, state, ext):
        d.mkdir(parents=True, exist_ok=True)
    env_d = {"STUDIO_WORKSPACE": str(ws), "STUDIO_STATE_DIR": str(state), "STUDIO_SANDBOX_PROFILE": "desktop"}
    for k, v in env_d.items():
        monkeypatch.setenv(k, v)
    for k in ("STUDIO_THREAD_WORKSPACE_ROOT", "STUDIO_DB_PATH"):
        monkeypatch.delenv(k, raising=False)
    _init_roots_db(state, [("w_1", "workspace", str(ws), None, None), ("x_1", "external", str(ext), "w_1", "user")])
    (sib := ext / "sibling.tsv").write_text("protein\tintensity\nP1\t10\n", encoding="utf-8")
    (out := ws / ".msryzen" / "runs" / "r1").mkdir(parents=True)
    (linked := out / "combined_protein.tsv").symlink_to(sib)
    (unreg := tmp_path / "unreg.tsv").write_text("protein\nBAD\n", encoding="utf-8")
    (out / "bad_link.tsv").symlink_to(unreg)
    obs = observation.collect(tool="abacus", status="ok", exit_code=0, elapsed_seconds=0.1,
                              output_files=(str(linked),), output_root=out, log_file=None, runtime_params={})
    assert obs["outputs"][0]["checksum"]
    with toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws):
        got = facts.compute_facts(specs.TOOL_SPECS["abacus"], output_files=(str(linked),), input_paths=(), params={})
        assert got["proteins"]["count"] == 1
        with pytest.raises(ProgramLocationRefused):
            toolsandbox_host.open_host_fact_file(out / "bad_link.tsv")


def test_deployment_multi_workspace_symlinked_roots_and_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(beneath_io, "_db_roots") and not hasattr(beneath_io, "_DB_ROOTS_CACHE")
    ws1, real_parent, real_t1 = tmp_path / "ws1", tmp_path / "real_ws", tmp_path / "real_t1"
    real_ws2, real_sess, real_state = real_parent / "ws2", tmp_path / "real_sessions", tmp_path / "real_state"
    for d in (ws1, real_ws2, real_t1, real_sess, real_state):
        d.mkdir(parents=True, exist_ok=True)
    (tmp_path / "w").symlink_to(real_parent)
    ws2 = tmp_path / "w" / "ws2"
    (sess_link := tmp_path / "sessions").symlink_to(real_sess)
    (t1_ws := sess_link / "t1").symlink_to(real_t1)
    (state_link := tmp_path / "state_link").symlink_to(real_state)
    for k, v in (("STUDIO_WORKSPACE", str(ws1)), ("STUDIO_STATE_DIR", str(state_link)),
                 ("STUDIO_THREAD_WORKSPACE_ROOT", str(sess_link))):
        monkeypatch.setenv(k, v)
    for k in ("STUDIO_DB_PATH", "STUDIO_SANDBOX_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    out2, out2_real = ws2 / ".msryzen" / "runs" / "r1", real_ws2 / ".msryzen" / "runs" / "r1"
    beneath_io.ensure_root_dir(out2, anchor=ws2)
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.ensure_root_dir(ws2 / ".msryzen" / "runs" / "sym_rej", anchor=real_ws2)
    with beneath_io.anchor_scope(ws2):
        beneath_io.write_text_atomic(out2, "data.tsv", "protein\nP1\n")
        (out2 / "alias.tsv").symlink_to("data.tsv")
        assert beneath_io.read_text(out2, "data.tsv") == "protein\nP1\n"
        assert beneath_io.read_text(out2_real, "data.tsv") == "protein\nP1\n"
    assert toolsandbox_host.validate_host_output_dir(out2_real, workspace_root=real_ws2) == str(out2_real)
    assert toolsandbox_host.validate_host_output_dir(out2, workspace_root=ws2) == str(out2_real)
    obs = observation.collect(tool="t", status="ok", exit_code=0, elapsed_seconds=0.1,
                              output_files=(str(out2 / "alias.tsv"),), output_root=out2, log_file=None,
                              runtime_params={"_workspace_root": str(ws2)})
    assert obs["outputs"][0]["checksum"]
    with toolsandbox_host.host_read_scope(output_root=out2, workspace_root=ws2):
        for cand in (out2 / "alias.tsv", out2_real / "alias.tsv"):
            with toolsandbox_host.open_host_fact_file(cand) as fh:
                assert "P1" in fh.read()
    (outside := tmp_path / "outside").mkdir()
    (ws2 / "evil").symlink_to(outside)
    with pytest.raises(beneath_io.BeneathPathError):
        beneath_io.ensure_root_dir(ws2 / "evil" / "out", anchor=ws2)
    with pytest.raises(ProgramLocationRefused):
        toolsandbox_host.validate_host_output_dir(ws2 / "evil" / "out", workspace_root=ws2)
    beneath_io.ensure_root_dir(out_t1 := t1_ws / ".msryzen" / "runs" / "rt1", anchor=t1_ws)
    (real_t1 / "sib.txt").write_text("hi", encoding="utf-8")
    (out_t1 / "ok.txt").symlink_to(real_t1 / "sib.txt")
    rec = toolsandbox_host.record_host_symlinks(out_t1, (out_t1 / "ok.txt",), workspace_root=t1_ws, run_id="rt1")
    valid, forged, _ = toolsandbox_host.inspect_host_symlink_ledger(out_t1, run_id="rt1", workspace_root=t1_ws)
    assert not forged and rec == valid and valid["ok.txt"] == str(real_t1 / "sib.txt")


def test_fact_read_scope_and_observation_reuses_root_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (ws := tmp_path / "ws").mkdir()
    (state := tmp_path / "state").mkdir()
    for k, v in (("STUDIO_WORKSPACE", str(ws)), ("STUDIO_STATE_DIR", str(state))):
        monkeypatch.setenv(k, v)
    for k in ("STUDIO_THREAD_WORKSPACE_ROOT", "STUDIO_SANDBOX_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    (out := ws / ".msryzen" / "runs" / "r1").mkdir(parents=True)
    files = [str(f) for i in range(120) if (f := out / f"f{i}.tsv").write_text(f"col\n{i}\n", encoding="utf-8") >= 0]
    orig, calls = beneath_io._open_anchor_fd, [0]
    monkeypatch.setattr(beneath_io, "_open_anchor_fd",
                        lambda *a, **k: (calls.__setitem__(0, calls[0] + 1), orig(*a, **k))[1])
    with toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws):
        for p in files:
            assert toolsandbox_host.stat_host_fact_file(p).st_size > 0
            assert toolsandbox_host.open_host_fact_file(p).read().startswith("col")
    assert calls[0] <= 2
    calls[0] = 0
    obs = observation.collect(tool="t", status="ok", exit_code=0, elapsed_seconds=0.1, output_files=tuple(files),
                              output_root=out, log_file=None, runtime_params={"_workspace_root": str(ws)})
    assert len(obs["outputs"]) == 120 and calls[0] <= 4


def test_openat2_fd_enosys_and_eperm_logs_warning_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path,
) -> None:
    import ctypes

    (r := tmp_path / "r").mkdir()
    (r / "a.txt").write_text("hi", encoding="utf-8")
    for err_code in (errno.ENOSYS, errno.EPERM):
        for attr, val in (("_LIBC_SYSCALL", None), ("_OPENAT2_DISABLED", False), ("_OPENAT2_WARNED", False)):
            monkeypatch.setattr(beneath_io, attr, val, raising=False)
        fn = lambda *_args, _err=err_code: (ctypes.set_errno(_err) or -1)
        monkeypatch.setattr("ctypes.CDLL", lambda *_a, _f=fn, **_kw: SimpleNamespace(syscall=_f))
        caplog.clear()
        with caplog.at_level("WARNING", logger=beneath_io.__name__):
            for _ in range(2):
                os.close(beneath_io.open_read_beneath(r, "a.txt"))
        assert sum("openat2" in rec.getMessage() for rec in caplog.records) == 1


def test_desktop_output_read_refuses_dot_run_symlink_keeps_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, state, ext = tmp_path / "ws", tmp_path / "state", tmp_path / "ext"
    for d in (ws, state, ext):
        d.mkdir(parents=True, exist_ok=True)
    env_d = {"STUDIO_WORKSPACE": str(ws), "STUDIO_STATE_DIR": str(state), "STUDIO_SANDBOX_PROFILE": "desktop"}
    for k, v in env_d.items():
        monkeypatch.setenv(k, v)
    for k in ("STUDIO_THREAD_WORKSPACE_ROOT", "STUDIO_DB_PATH"):
        monkeypatch.delenv(k, raising=False)
    _init_roots_db(state, [("w_1", "workspace", str(ws), None, None), ("x_1", "external", str(ext), "w_1", "user")])
    (out := ws / ".msryzen" / "runs" / "r1").joinpath(".run").mkdir(parents=True)
    (out / ".run" / "execution.json").write_text('{"secret":1}', encoding="utf-8")
    (ext / "sib.tsv").write_text("ok\n", encoding="utf-8")
    for n, t in (("leak_run.json", out / ".run" / "execution.json"), ("dot_run", out / ".run"),
                 ("ok_sib.tsv", ext / "sib.tsv")):
        (out / n).symlink_to(t)
    for fn in (toolsandbox_host.validate_host_output_read, toolsandbox_host.open_host_output_read):
        for p in (out / "leak_run.json", out / "dot_run" / "execution.json"):
            with pytest.raises(ProgramLocationRefused):
                fn(p, output_root=out, workspace_root=ws)
    got_sib = toolsandbox_host.validate_host_output_read(out / "ok_sib.tsv", output_root=out, workspace_root=ws)
    assert got_sib == str((ext / "sib.tsv").resolve())


@pytest.mark.asyncio
async def test_db_realpath_anchors_work_with_symlinked_ws_and_thread_across_five_chains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import provenance, run_records
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
    from topdown_agent.service import facts, observation, runner, toolsandbox_host
    from topdown_agent.service.execution import launch, staging_io
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.specs import InputRole, OutputDecl, ToolSpec

    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state := tmp_path / "state_real"))
    state.mkdir()
    (real_ws2 := tmp_path / "real_ws" / "ws2").mkdir(parents=True)
    (tmp_path / "w").symlink_to(real_ws2.parent)
    ws2 = tmp_path / "w" / "ws2"
    (real_sess := tmp_path / "real_sess").mkdir()
    (real_t1 := tmp_path / "real_t1").mkdir()
    (sess2 := tmp_path / "s2").symlink_to(real_sess)
    (t1_ws := sess2 / "t1").symlink_to(real_t1)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws1"))
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(sess2))
    out2, grp_t1 = real_ws2 / ".msryzen" / "runs" / "c1", real_t1 / ".msryzen" / "runs" / "g1"
    out_t1 = grp_t1 / "n1"
    beneath_io.ensure_root_dir(out2, anchor=real_ws2)
    beneath_io.ensure_root_dir(out_t1, anchor=real_t1)
    (src := real_ws2 / "raw.mzML").write_text("MZDATA", encoding="utf-8")
    (src_meta := real_ws2 / "up_meta" / ".meta").mkdir(parents=True)
    (src_meta / "m.txt").write_text("M", encoding="utf-8")
    stg_spec = ToolSpec(
        name="stg", default_binary=sys.executable, version="0", supported_input_extensions=(".mzML",), param_defs={},
        expected_output_patterns=("out.tsv",), outputs=(OutputDecl(pattern="out.tsv", type="tsv"),),
        staged_input_indexes=(0,), copy_reason="rw",
        inputs=(InputRole(role="raw", extensions=(".mzML",), place="copy", copy_reason="rw"),),
        build_command=lambda _p, _i, _o: [sys.executable, "-c", "open('out.tsv','w').write('col\\nP1\\n')"],
    )
    ispec = (InputSpec(path=str(src), input_type=InputType.PRIMARY, name="raw.mzML"),)
    prep, _ = staging_io._prepare_inputs(stg_spec, ispec, out2, run_id="r_st", workspace_root=real_ws2)
    assert len(prep) == 1 and not staging_io._staged_copies_changed(out2, "r_st", workspace_root=real_ws2)
    stepplan.do_local(stepplan.MakeDir(str(out2 / "sub")), output_root=out2, workspace_root=real_ws2)
    stepplan.do_local(stepplan.SeedMeta(str(src_meta.parent), str(out2)), workspace_root=real_ws2)
    stepplan.do_local(stepplan.Link(str(src), str(out2 / "lnk.mzML")), output_root=out2, workspace_root=real_ws2)
    obs = observation.collect(tool="stg", status="ok", exit_code=0, elapsed_seconds=0.1, output_files=(),
                              output_root=out2, log_file=None, runtime_params={"_workspace_root": str(ws2)})
    assert obs["status"] == "ok"
    m_doc = {"job_group_id": "g1", "steps": [{"step_id": "s1", "tool": "t", "status": "PENDING"}]}
    run_records.write_run_manifest(grp_t1, m_doc, workspace_root=real_t1)
    step_e = {"step_id": "s1", "tool": "t", "status": "COMPLETED", "node_id": "n1", "output_dir": str(out_t1)}
    run_records.settle_manifest_step(grp_t1, "g1", step_e, workspace_root=real_t1)
    assert (await launch._step_result_path(out_t1, "rn1", 0, workspace_root=real_t1)).name == "proc-rn1-0.json"
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    pm_t1 = {"binary_path": sys.executable, "run_id": "rn1", "_workspace_root": str(t1_ws)}
    res = await runner.run_tool_process(stg_spec, (), out_t1, pm_t1, cfg)
    assert res.status == "completed" and res.metadata["execution"]["facts"] is not None
    with toolsandbox_host.host_read_scope(output_root=out_t1, workspace_root=t1_ws):
        res_f = facts.compute_facts(stg_spec, output_files=(str(out_t1 / "out.tsv"),), input_paths=(), params={})
        assert res_f["facts_status"] == "ok" and res_f["output_summary"]["files"][0]["records"] == 1
    mgr = object.__new__(JobManager)
    mgr._workspace_root = t1_ws
    out_t1_sym = t1_ws / ".msryzen" / "runs" / "g1" / "n1"
    meta = {"workflow_step_id": "s1", "execution": res.metadata["execution"]}
    node = NodeFact(node_id="n1", root_id="rt", parent_node_id=None, job_group_id="g1", tool="stg",
                    status="COMPLETED", params={}, inputs=[], output_dir=str(out_t1_sym), metadata=meta)
    class _Tx:
        async def __aenter__(self): return self
        async def __aexit__(self, *_a): return False
    mgr._store = SimpleNamespace(
        get_node=lambda _id: asyncio_res(node), get_root_thread=lambda _id: asyncio_res("rt"), read=lambda: _Tx())
    monkeypatch.setattr("topdown_agent.repos.threads.get_thread",
                        lambda *_a: asyncio_res(SimpleNamespace(workspace_root=str(real_t1))))
    assert Path(await mgr._trusted_anchor("rt", out_t1_sym)) == t1_ws
    assert await mgr.export_node_fact_json("n1") is not None and await mgr._book_files(node, settle=True) is None
    assert provenance.write_crate(grp_t1, workspace_root=t1_ws) is not None


async def asyncio_res(val):
    return val


def test_best_anchor_match_literal_only_no_target_realpath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, ws, real_parent = tmp_path / "state", tmp_path / "ws", tmp_path / "real_ws"
    (real_ws2 := real_parent / "ws2").mkdir(parents=True)
    state.mkdir()
    ws.mkdir()
    (tmp_path / "w").symlink_to(real_parent)
    ws2 = tmp_path / "w" / "ws2"
    (ws / "jump").symlink_to(state, target_is_directory=True)
    assert beneath_io._best_anchor_match(str(ws / "jump" / "config" / "models.yaml"), (state, ws)) == (
        str(ws.resolve()), ("jump", "config", "models.yaml"))
    assert beneath_io._best_anchor_match(str(ws / "jump" / "sub"), (state,)) is None
    assert beneath_io._best_anchor_match(str(ws2 / "a"), (ws2,)) == (str(real_ws2), ("a",))
    assert beneath_io._best_anchor_match(str(real_ws2 / "a"), (ws2,)) == (str(real_ws2), ("a",))
    assert beneath_io._best_anchor_match(str(ws2 / "a"), (real_ws2,)) is None
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    assert beneath_io.strip_link_ancestors(ws / "jump" / "a" / "b", os.path.islink) == ws.resolve()


def test_compute_facts_direct_on_symlinked_workspace_enters_anchor_scope_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (real_parent := tmp_path / "real_ws").mkdir()
    (real_ws2 := real_parent / "ws2").mkdir()
    (tmp_path / "w").symlink_to(real_parent)
    ws2 = tmp_path / "w" / "ws2"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws1"))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    out2 = ws2 / ".msryzen" / "runs" / "r_direct"
    beneath_io.ensure_root_dir(out2, anchor=ws2)
    (real_ws2 / ".msryzen" / "runs" / "r_direct" / "out.tsv").write_text("col\n1\n", encoding="utf-8")
    seen_anchors: list[tuple[Path, ...]] = []
    orig_infer = toolsandbox_host.infer_output_root
    monkeypatch.setattr(
        toolsandbox_host, "infer_output_root",
        lambda *a, **kw: (seen_anchors.append(beneath_io._ACTIVE_ANCHOR.get()), orig_infer(*a, **kw))[1])
    spec = SimpleNamespace(name="dummy", facts={}, inputs=(), expected_output_patterns=("out.tsv",),
                           outputs=(OutputDecl(type="tsv", pattern="out.tsv", required=True),), hook=lambda _n: None)
    res = compute_facts(
        spec, output_files=(str(out2 / "out.tsv"),), input_paths=(), params={"_workspace_root": str(ws2)})
    assert res["facts_status"] == "ok" and res["output_summary"]["files"][0]["records"] == 1
    assert any(str(ws2) in map(str, a) for a in seen_anchors)


def test_write_host_run_json_reuses_single_anchor_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (real_parent := tmp_path / "real_ws").mkdir()
    (real_ws2 := real_parent / "ws2").mkdir()
    (tmp_path / "w").symlink_to(real_parent)
    ws2 = tmp_path / "w" / "ws2"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws1"))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    out2 = ws2 / ".msryzen" / "runs" / "r_json"
    beneath_io.ensure_root_dir(out2, anchor=ws2)
    calls, seen_write_anchors = [0], []
    orig_scope, orig_write = beneath_io.anchor_scope, beneath_io.write_text_atomic
    monkeypatch.setattr(beneath_io, "anchor_scope", lambda a: (calls.__setitem__(0, calls[0] + 1), orig_scope(a))[1])
    monkeypatch.setattr(
        beneath_io, "write_text_atomic",
        lambda *a, **kw: (seen_write_anchors.append(beneath_io._ACTIVE_ANCHOR.get()), orig_write(*a, **kw))[1])
    toolsandbox_host.write_host_run_json(out2, "status.json", {"ok": True}, workspace_root=ws2)
    assert calls[0] == 1 and any(str(ws2) in map(str, a) for a in seen_write_anchors)
    assert json.loads((real_ws2 / ".msryzen" / "runs" / "r_json" / ".run" / "status.json").read_text()) == {"ok": True}

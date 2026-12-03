"""Security regression tests for viewer_stage (rvVizb P0-1 / P1-1, rvViz P2-4 / P2-6)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from topdown_agent.agent import sensitive_paths
from topdown_agent.runtime import state_db
from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout


def _autosearch_layout(ws: Path, name: str = "r1") -> tuple[Path, Path]:
    run_dir = ws / "autosearch" / name
    (run_dir / "trials").mkdir(parents=True, exist_ok=True)
    trial = run_dir / "final" / "t1"
    trial.mkdir(parents=True, exist_ok=True)
    (trial / "sample_ms2_toppic_prsm.xml").write_text("<prsms/>", encoding="utf-8")
    (trial / "sample_ms2_toppic_prsm.tsv").write_text("Prsm ID\tScan(s)\n1\t10\n", encoding="utf-8")
    return run_dir, trial


def test_session_scope_check_blocks_product_secrets_and_env_files(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

    jobs_db = Path(state_db.studio_db_path())       # the state database: <state>/db-vN/jobs.db
    jobs_db.parent.mkdir(parents=True, exist_ok=True)
    jobs_db.write_bytes(b"SYNTHETIC_JOBS_DB_ALL_THREAD_IDS")
    providers = ws / "secrets" / "models" / "anthropic-main"
    providers.parent.mkdir(parents=True)
    providers.write_text('sk-synthetic-secret', encoding="utf-8")

    run_dir, trial = _autosearch_layout(ws)
    env_file = trial / ".env.synthetic"
    env_file.write_text("SECRET_TOKEN=1\n", encoding="utf-8")
    link_secret = trial / "link_to_db.mzML"
    link_secret.symlink_to(jobs_db)

    scope = vs.SessionScope("t1", str(ws))

    with pytest.raises(PermissionError):
        scope.check(jobs_db)
    with pytest.raises(PermissionError):
        scope.check(providers)
    with pytest.raises(PermissionError):
        scope.check(env_file)
    with pytest.raises(PermissionError):
        scope.check(link_secret)
    with pytest.raises(PermissionError):
        scope.check(trial, tree=True)
    with pytest.raises(PermissionError):
        vs.validate_source_directory(str(trial), scope)


def test_autosearch_config_cannot_stage_product_secrets_or_non_ms_files(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

    jobs_db = Path(state_db.studio_db_path())       # the state database: <state>/db-vN/jobs.db
    jobs_db.parent.mkdir(parents=True, exist_ok=True)
    jobs_db.write_bytes(b"SYNTHETIC_JOBS_DB_ALL_THREAD_IDS")
    providers = ws / "secrets" / "models" / "anthropic-main"
    providers.parent.mkdir(parents=True)
    providers.write_text('sk-synthetic-secret', encoding="utf-8")
    dot_env = ws / ".env.synthetic"
    dot_env.write_text("KEY=SECRET\n", encoding="utf-8")

    # 1) Manifest pointing to host product secrets
    run1, trial1 = _autosearch_layout(ws, "r-secret")
    (run1 / "config.yaml").write_text(
        yaml.safe_dump({"mzml_path": str(jobs_db), "feature_path": str(providers)}),
        encoding="utf-8",
    )
    scope = vs.SessionScope("t1", str(ws))
    base1 = [(str(trial1), "TD_TOPPIC_NATIVE")]

    with pytest.raises(PermissionError):
        vs._decide_path(str(trial1), base1, scope)
    cands, reason = asyncio.run(vs.plan_path_import(str(trial1), "TD_TOPPIC_NATIVE", base1, scope))
    assert cands == [] and reason
    assert not (run1 / ".viewer-stage" / "t1" / "msconvert" / jobs_db.name).exists()
    assert not (run1 / ".viewer-stage" / "t1" / "topfd" / "anthropic-main").exists()

    # 2) Manifest pointing to workspace .env file
    run2, trial2 = _autosearch_layout(ws, "r-env")
    (run2 / "config.yaml").write_text(yaml.safe_dump({"mzml_path": str(dot_env)}), encoding="utf-8")
    base2 = [(str(trial2), "TD_TOPPIC_NATIVE")]
    with pytest.raises(PermissionError):
        vs._decide_path(str(trial2), base2, scope)
    cands2, reason2 = asyncio.run(vs.plan_path_import(str(trial2), "TD_TOPPIC_NATIVE", base2, scope))
    assert cands2 == [] and reason2
    assert not (run2 / ".viewer-stage" / "t1" / "msconvert" / ".env.synthetic").exists()

    # 3) Manifest pointing to benign non-MS files in workspace
    notes = ws / "notes.txt"
    notes.write_text("not a spectrum", encoding="utf-8")
    run3, trial3 = _autosearch_layout(ws, "r-nonms")
    (run3 / "config.yaml").write_text(
        yaml.safe_dump({"mzml_path": str(notes), "feature_path": str(notes)}),
        encoding="utf-8",
    )
    base3 = [(str(trial3), "TD_TOPPIC_NATIVE")]
    with pytest.raises(PermissionError):
        vs._decide_path(str(trial3), base3, scope)
    cands3, reason3 = asyncio.run(vs.plan_path_import(str(trial3), "TD_TOPPIC_NATIVE", base3, scope))
    assert cands3 == [] and reason3
    assert not (run3 / ".viewer-stage" / "t1" / "msconvert" / "notes.txt").exists()

    # 4) Invalid dataset_path extension also rejected even if _companion_mzml_for_msalign not matched
    run4, trial4 = _autosearch_layout(ws, "r-bad-ds")
    (run4 / "config.yaml").write_text(yaml.safe_dump({"dataset_path": str(notes)}), encoding="utf-8")
    base4 = [(str(trial4), "TD_TOPPIC_NATIVE")]
    with pytest.raises(PermissionError):
        vs._decide_path(str(trial4), base4, scope)

    # 5) Symlink named .mzML pointing to jobs.db is blocked by scope.check
    alias_mzml = ws / "alias.mzML"
    alias_mzml.symlink_to(jobs_db)
    run5, trial5 = _autosearch_layout(ws, "r-alias")
    (run5 / "config.yaml").write_text(yaml.safe_dump({"mzml_path": str(alias_mzml)}), encoding="utf-8")
    with pytest.raises(PermissionError):
        vs._decide_path(str(trial5), [(str(trial5), "TD_TOPPIC_NATIVE")], scope)
    assert sensitive_paths.sensitive_reference(str(jobs_db), workspace_root=str(ws)) is not None


def test_symlinked_node_output_alias_cannot_escape_stage_root_into_sibling_node(tmp_path):
    """rvVizb P1-1: resolved is_within vs lexical os.path.relpath must not escape node stage root."""
    from types import SimpleNamespace as NS

    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-1"
    own = run / "a" / "b"
    own.mkdir(parents=True)
    victim_dir = run / ".viewer-stage" / "victim_node"
    victim_dir.mkdir(parents=True)

    prsm1 = own / "s1_ms2_toppic_prsm.xml"
    prsm1.write_text("<prsms>1</prsms>", encoding="utf-8")
    prsm = own / "s2_ms2_toppic_prsm.xml"
    prsm.write_text("<prsms>2</prsms>", encoding="utf-8")
    mzml = ws / "spectra" / "s2.mzML"
    mzml.parent.mkdir()
    mzml.write_bytes(b"<mzML/>")

    # Directory symlink inside the same run pointing to own:
    # child file is regular (not a symlink), is_within(own, aliased) is True,
    # yet lexical relpath(aliased, own) was "../../victim_node/s2_ms2_toppic_prsm.xml".
    (run / "victim_node").symlink_to(own, target_is_directory=True)
    aliased_prsm = run / "victim_node" / "s2_ms2_toppic_prsm.xml"

    node = NS(
        node_id="attacker_node",
        root_id="r1",
        job_group_id=None,
        output_dir=str(own),
        output_files=[str(prsm1), str(aliased_prsm)],
        tool="toppic",
    )
    scope = vs.SessionScope("t1", str(ws))
    cands, reason = vs._decide(node, [str(mzml)], [(str(own), "TD_TOPPIC_NATIVE")], scope)

    assert reason is None
    assert not (victim_dir / "s2_ms2_toppic_prsm.xml").exists()
    staged_prsm = run / ".viewer-stage" / "attacker_node" / "toppic" / "s2_ms2_toppic_prsm.xml"
    assert staged_prsm.is_file()
    assert cands and Path(cands[0][0]) == run / ".viewer-stage" / "attacker_node"

    # Direct _place call with a parent-escaping dst must also raise PermissionError.
    with pytest.raises(PermissionError):
        vs._place(
            prsm,
            run / ".viewer-stage" / "attacker_node" / "toppic" / ".." / ".." / "victim_node" / "x.xml",
            run / ".viewer-stage" / "attacker_node",
            [prsm],
            scope,
        )


def test_place_blocks_parent_dir_symlink_swap_toctou(tmp_path, monkeypatch):
    """rvViz P2-4: swapping dst.parent for an external symlink mid-_place must not write outside stage."""
    import shutil

    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-1"
    own = run / "toppic"
    own.mkdir(parents=True)
    src = own / "s1_ms2_toppic_prsm.xml"
    src.write_text("<prsms/>", encoding="utf-8")

    stage = run / ".viewer-stage" / "n1"
    toppic_stage = stage / "toppic"
    dst = toppic_stage / "s1_ms2_toppic_prsm.xml"
    outside_victim = tmp_path / "outside-victim"
    outside_victim.mkdir()

    scope = vs.SessionScope("t1", str(ws))
    vs._stage_dir(run, toppic_stage, stage=stage)

    orig_copy = vs._copy_file_to_dir_fd
    swapped = False

    def swap_on_copy(s, fd):
        nonlocal swapped
        if not swapped:
            swapped = True
            shutil.rmtree(toppic_stage)
            toppic_stage.symlink_to(outside_victim, target_is_directory=True)
        return orig_copy(s, fd)

    monkeypatch.setattr(vs, "_copy_file_to_dir_fd", swap_on_copy)

    with vs.staging.run_scope(stage, [src], None, {}):
        with pytest.raises(PermissionError):
            vs._place(src, dst, stage, [src], scope)

    assert swapped is True
    assert list(outside_victim.iterdir()) == []


def test_place_blocks_parent_dir_symlink_swap_right_before_rename(tmp_path, monkeypatch):
    """rvViz P2-4: swapping dst.parent right before rename_noreplace must also leave outside empty."""
    import os

    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-2"
    own = run / "toppic"
    own.mkdir(parents=True)
    src = own / "s1_ms2_toppic_prsm.xml"
    src.write_text("<prsms/>", encoding="utf-8")

    stage = run / ".viewer-stage" / "n1"
    toppic_stage = stage / "toppic"
    dst = toppic_stage / "s1_ms2_toppic_prsm.xml"
    outside_victim = tmp_path / "outside-victim"
    outside_victim.mkdir()

    scope = vs.SessionScope("t1", str(ws))
    vs._stage_dir(run, toppic_stage, stage=stage)
    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)

    orig_rename = vs.fs.rename_noreplace
    swapped = False

    def swap_before_rename(*args, **kwargs):
        nonlocal swapped
        if not swapped:
            swapped = True
            os.rename(toppic_stage, stage / "toppic.swapped")
            toppic_stage.symlink_to(outside_victim, target_is_directory=True)
        return orig_rename(*args, **kwargs)

    monkeypatch.setattr(vs.fs, "rename_noreplace", swap_before_rename)

    with vs.staging.run_scope(stage, [src], None, {}):
        with pytest.raises(PermissionError):
            vs._place(src, dst, stage, [src], scope)

    assert swapped is True
    assert list(outside_victim.iterdir()) == []


def test_has_symlink_detects_windows_junctions(tmp_path, monkeypatch):
    """rvViz P2-6: _has_symlink and adaptation stage must detect junctions via is_link_or_junction."""
    from types import SimpleNamespace as NS

    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "r1"
    own = run / "diann"
    junction_dir = own / "sub_junction"
    junction_dir.mkdir(parents=True)
    report = own / "report.tsv"
    report.write_text("Protein.Group\nP1\n", encoding="utf-8")

    orig_is_link = vs.path_bounds.is_link_or_junction
    monkeypatch.setattr(
        vs.path_bounds,
        "is_link_or_junction",
        lambda p: Path(p) == junction_dir or orig_is_link(p),
    )

    assert vs._has_symlink(own) is True

    node = NS(
        node_id="n-junc",
        root_id="r1",
        job_group_id=None,
        output_dir=str(own),
        output_files=[str(report)],
        tool="diann",
    )
    scope = vs.SessionScope("t1", str(ws))
    staged = vs._build_adaptation_stage(node, [], scope)
    assert Path(staged) == run / ".viewer-stage" / "n-junc-adapt" / "source"
    assert (Path(staged) / "outputs" / "report.tsv").is_file()


def test_outside_workspace_blocks_short_names_globs_and_backslash_credentials_consistently(tmp_path, monkeypatch):
    """rvViz2b P0-1: outside-workspace scans and check_many must match scope.check/sensitive_reference."""
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock

    studio_ws = tmp_path / "studio"
    ws = tmp_path / "project_ws"
    studio_ws.mkdir()
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio_ws))

    run = studio_ws / layout.PRODUCT_RUNS_DIR / "run-1"
    toppic = run / "toppic"
    toppic.mkdir(parents=True)
    prsm = toppic / "s1_ms2_toppic_prsm.tsv"
    prsm.write_text("Prsm\t1\n", encoding="utf-8")
    mzml = studio_ws / "raw" / "s1.mzML"
    mzml.parent.mkdir(parents=True)
    mzml.write_bytes(b"<mzML/>")

    # 8.3 short-name credential entry outside project workspace (reported exact P0-1 reproducer).
    short_env = toppic / "ENV~1"
    short_env.write_text("SECRET=1\n", encoding="utf-8")
    glob_ssh = toppic / ".s?h"
    glob_ssh.mkdir()
    (glob_ssh / "id_rsa_note.txt").write_text("k\n", encoding="utf-8")

    # Sanity check: authoritative scope.check rejects both.
    scope = vs.SessionScope("t1", str(ws))
    node = NS(
        node_id="n-p01",
        root_id="r1",
        job_group_id=None,
        output_dir=str(toppic),
        output_files=[str(prsm), str(short_env)],
        tool="toppic",
        inputs=[NS(path=str(mzml), source_node_id=None)],
    )
    store = NS(get_root_thread=AsyncMock(return_value="t1"), get_node=AsyncMock(return_value=None))
    asyncio.run(scope.include_node(store, node))

    with pytest.raises(PermissionError):
        scope.check(short_env)
    with pytest.raises(PermissionError):
        scope.check_many([short_env])
    with pytest.raises(PermissionError):
        vs.validate_source_directory(str(toppic), scope)

    # plan_import must also refuse rather than staging ENV~1 into .viewer-stage.
    cands, reason = asyncio.run(vs.plan_import(store, node, [(str(toppic), "TD_TOPPIC_NATIVE")], scope))
    assert cands == [] and reason
    assert not (run / ".viewer-stage" / "n-p01" / "toppic" / "ENV~1").exists()


_NAME_VARIANTS = (
    # 8.3 short names, globs, escapes, colon forms of credential names
    "ENV~1", "SSH~1", "AWS~1", "PGPASS~1", "NETRC~1", "GIT-CR~1", ".s?h", ".[s]sh", ".{ssh,x}",
    ".s\\sh", "dir:.ssh", "$HOME", "%USERPROFILE%",
    # backslash spellings of credential locations
    ".ssh\\id_rsa", ".aws\\credentials", "x\\.kube\\config", ".SSH\\ID_RSA",
    # literal credential names, any case
    ".env", ".ENV", ".Env.local", "id_rsa", "ID_RSA.pub", "id_ed25519", ".pgpass", ".netrc", "_netrc",
    ".git-credentials", "credentials", "config", "authorized_keys", "known_hosts",
    # key/certificate extensions
    "cert.pem", "KEY.PEM", "a.key", "a.p12", "a.pfx", "a.ppk", "a.kdbx",
    # ordinary proteomics names that must stay usable
    "prsm0.js", "sample.mzML", "key_peptides.mzML", "token_run_ms2.msalign", "secretome.tsv",
    "report.html", "env_summary.txt", "ssh_notes.txt",
)


def _variant_env(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    studio = tmp_path / "studio"
    run = studio / layout.PRODUCT_RUNS_DIR / "run-1"
    run.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    scope = vs.SessionScope("t1", str(ws))
    scope.roots.append(run.resolve())
    return ws, run, scope


def _refused(call) -> bool:
    try:
        call()
    except PermissionError:
        return True
    return False


def test_every_staging_judgement_agrees_with_the_formal_sensitive_rule(tmp_path, monkeypatch):
    """rvViz2b P0-1: the entry verdict, check_many, a tree scan and scope.check must all
    refuse exactly what sensitive_paths.sensitive_reference refuses, for every spelling."""
    from topdown_agent.agent import sensitive_paths

    ws, run, scope = _variant_env(tmp_path, monkeypatch)
    refused_any = accepted_any = 0
    for idx, name in enumerate(_NAME_VARIANTS):
        for base in (run / f"v{idx}", ws / f"v{idx}"):
            base.mkdir()
            try:
                target = base / name
                if ":" in name or "\\" in name or "~" in name or "?" in name or "[" in name:
                    target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x", encoding="utf-8")
            except OSError:
                continue
            formal = bool(sensitive_paths.sensitive_reference(str(target), workspace_root=str(ws)))
            assert vs._entry_is_sensitive(target, workspace_root=str(ws)) == formal, (name, base)
            assert _refused(lambda: scope.check(target)) == formal, (name, base)
            assert _refused(lambda: scope.check_many([target])) == formal, (name, base)
            # A tree scan of the containing directory refuses iff the entry itself is refused
            # (the directory path itself is benign in this fixture).
            assert not sensitive_paths.sensitive_reference(str(base), workspace_root=str(ws))
            assert _refused(lambda: scope._scan_dir_tree(base, collect_regular=True)) == formal, (name, base)
            refused_any += formal
            accepted_any += not formal
    assert refused_any >= 40 and accepted_any >= 6   # the property is not vacuous


def test_entry_verdict_matches_formal_rule_for_pure_string_spellings(tmp_path):
    """Windows-style and mixed-separator spellings cannot be created as files on POSIX, so
    compare the verdict function against the formal rule on the strings themselves."""
    from topdown_agent.agent import sensitive_paths

    ws = str(tmp_path / "ws")
    spellings = [
        r"D:\studio\.msryzen\runs\run1\.aws\credentials",
        r"D:\studio\.msryzen\runs\run1\.ssh\authorized_keys",
        r"D:\studio\.msryzen\runs\run1\.kube\config",
        r"d:\STUDIO\.msryzen\runs\run1\.SSH\ID_RSA",
        r"C:\Users\x\AppData\Local\Topdown\g1\state\secrets\pg-password",
        r"C:\Users\x\AppData\Local\TOPDOW~1\g1\state\SECRET~1\PG-PAS~1",
        r"C:\ws\proj\.ssh\config", r"C:\ws\proj\secret.key", r"C:\ws\proj\sample.mzML",
        "//host/share/run1/.aws/credentials", "C:/Users/x/.ssh/id_rsa", "~/.ssh/id_rsa",
        "/srv/run/.s?h/id_rsa", "/srv/run/ENV~1", "/srv/run/../../etc/shadow",
        "/srv/run//.ssh///id_rsa", "/srv/run/prsms/prsm0.js", "/srv/run/key_peptides/x.mzML",
        str(tmp_path / "ws" / ".env.local"), str(tmp_path / "ws" / "spectra" / "a.mzML.gz"),
    ]
    for spelling in spellings:
        formal = bool(sensitive_paths.sensitive_reference(spelling, workspace_root=ws))
        assert vs._entry_is_sensitive(Path(spelling), workspace_root=ws) == formal, spelling


def _fake_ficlone(monkeypatch):
    """Make FICLONE 'work' (as on XFS/btrfs) on any test volume: copy the bytes by fd."""
    import fcntl
    import os

    real = fcntl.ioctl
    calls = []

    def ioctl(out_fd, request, in_fd, *a):
        if request != vs.fs._FICLONE:
            return real(out_fd, request, in_fd, *a)
        calls.append(out_fd)
        while chunk := os.read(in_fd, 1 << 16):
            os.write(out_fd, chunk)
        return 0

    monkeypatch.setattr(fcntl, "ioctl", ioctl)
    return calls


def test_clone_is_made_through_the_pinned_handle_not_a_swappable_path(tmp_path, monkeypatch):
    """rvViz2b P0-2: swapping the stage parent for a symlink (with a same-named .copy-* link
    inside the redirect) between the pin check and the clone must not create or clone a file
    outside the stage root, on a volume where FICLONE succeeds."""
    import os

    _fake_ficlone(monkeypatch)
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-3"
    own = run / "toppic"
    own.mkdir(parents=True)
    src = own / "s1_ms2_toppic_prsm.xml"
    src.write_text("<prsms/>", encoding="utf-8")
    stage = run / ".viewer-stage" / "n1"
    toppic_stage = stage / "toppic"
    dst = toppic_stage / "s1_ms2_toppic_prsm.xml"
    outside_target = tmp_path / "outside-target"
    outside_target.mkdir()
    redirect = tmp_path / "redirect"
    redirect.mkdir()

    scope = vs.SessionScope("t1", str(ws))
    vs._stage_dir(run, toppic_stage, stage=stage)

    orig_assert = vs._assert_pinned_dir
    state = {"swapped": False}

    def assert_then_swap(directory, dir_fd):
        orig_assert(directory, dir_fd)
        if directory != toppic_stage or state["swapped"]:
            return
        holds = [n for n in os.listdir(toppic_stage) if n.startswith(".copy-")]
        if not holds:
            return
        state["swapped"] = True
        os.rename(toppic_stage, stage / "toppic.swapped")
        toppic_stage.symlink_to(redirect, target_is_directory=True)
        (redirect / holds[0]).symlink_to(outside_target, target_is_directory=True)

    monkeypatch.setattr(vs, "_assert_pinned_dir", assert_then_swap)

    with vs.staging.run_scope(stage, [src], None, {}):
        with pytest.raises(PermissionError):
            vs._place(src, dst, stage, [src], scope)

    assert state["swapped"] is True
    assert list(outside_target.iterdir()) == []


def test_pinned_clone_still_reports_cow_and_keeps_content_and_mtime(tmp_path, monkeypatch):
    """Untouched behaviour: on a cloning volume the staged copy is a 'cow' copy with the
    source's bytes and mtime, writable by the owner, and no .copy-* hold is left."""
    import os

    calls = _fake_ficlone(monkeypatch)
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-4"
    own = run / "toppic"
    own.mkdir(parents=True)
    src = own / "s1_ms2_toppic_prsm.xml"
    src.write_text("<prsms/>", encoding="utf-8")
    os.utime(src, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    src.chmod(0o444)
    stage = run / ".viewer-stage" / "n1"
    dst = stage / "toppic" / "s1_ms2_toppic_prsm.xml"
    scope = vs.SessionScope("t1", str(ws))
    with vs.staging.run_scope(stage, [src], None, {}):
        vs._place(src, dst, stage, [src], scope)
    assert calls and dst.read_text(encoding="utf-8") == "<prsms/>"
    assert dst.stat().st_mtime_ns == src.stat().st_mtime_ns
    assert dst.stat().st_mode & 0o200
    assert [n for n in os.listdir(dst.parent) if n.startswith(".copy-")] == []


def test_other_spectrum_format_in_config_is_unsupported_not_a_permission_error(tmp_path, monkeypatch):
    """rvViz2b P1-1: a legal non-mzML spectrum path (mzXML, raw) in the run config is the
    documented 'unsupported format' case: fall back to the companion mzML next to the
    msalign, else NO_MZML_REASON. It must not be reported as a restricted path."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    scope = vs.SessionScope("t1", str(ws))

    # (a) no companion mzML anywhere -> words, not PermissionError / STAGE_FAILED
    run1, trial1 = _autosearch_layout(ws, "r-xml")
    xml = ws / "data" / "s1.mzXML"
    xml.parent.mkdir()
    xml.write_text("<mzXML/>", encoding="utf-8")
    (run1 / "config.yaml").write_text(yaml.safe_dump({"mzml_path": str(xml)}), encoding="utf-8")
    base1 = [(str(trial1), "TD_TOPPIC_NATIVE")]
    assert vs._decide_path(str(trial1), base1, scope) == ([], vs.NO_MZML_REASON)
    cands, reason = asyncio.run(vs.plan_path_import(str(trial1), "TD_TOPPIC_NATIVE", base1, scope))
    assert cands == [] and reason == vs.NO_MZML_REASON

    # (b) mzXML configured but a companion mzML sits beside the msalign -> that one is staged
    run2, trial2 = _autosearch_layout(ws, "r-xml2")
    ds = ws / "data2" / "s2_ms2.msalign"
    ds.parent.mkdir()
    ds.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    comp = ds.parent / "s2.mzML"
    comp.write_bytes(b"<mzML/>")
    (run2 / "config.yaml").write_text(
        yaml.safe_dump({"mzml_path": str(ws / "data2" / "s2.mzXML"), "dataset_path": str(ds)}), encoding="utf-8"
    )
    (ws / "data2" / "s2.mzXML").write_text("<mzXML/>", encoding="utf-8")
    cands2, reason2 = asyncio.run(
        vs.plan_path_import(str(trial2), "TD_TOPPIC_NATIVE", [(str(trial2), "TD_TOPPIC_NATIVE")], scope)
    )
    assert reason2 is None and cands2
    staged = list((run2 / ".viewer-stage").rglob("s2.mzML"))
    assert staged and staged[0].read_bytes() == b"<mzML/>"
    assert not list((run2 / ".viewer-stage").rglob("*.mzXML"))


def test_windows_fallback_copy_keeps_mtime_when_utime_rejects_descriptors(tmp_path, monkeypatch):
    """rvViz2b P1-1 (Windows): os.utime(fd) is unsupported there and raises NotImplementedError.
    The non-dir-fd fallback must neither crash nor lose the source mtime (freshness check)."""
    import os

    real_utime = os.utime

    def utime_no_fd(target, *a, **k):
        if isinstance(target, int):
            raise NotImplementedError("utime: fd not supported on this platform")
        return real_utime(target, *a, **k)

    monkeypatch.setattr(vs.os, "utime", utime_no_fd)
    src = tmp_path / "a.xml"
    src.write_text("<a/>", encoding="utf-8")
    real_utime(src, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    src.chmod(0o444)
    dst = tmp_path / "out.xml"
    vs._copy_file_chunked_path(src, dst)
    assert dst.read_text(encoding="utf-8") == "<a/>"
    assert dst.stat().st_mtime_ns == src.stat().st_mtime_ns
    assert dst.stat().st_mode & 0o200


# ---- source side: the file read must be the one the check approved (rvViz3 existing P0) ----------


def _source_race_layout(tmp_path):
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-1"
    sub = run / "toppic" / "sub"
    sub.mkdir(parents=True)
    src = sub / "a.tsv"
    src.write_text("INSIDE", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.tsv").write_text("OUTSIDE-SECRET", encoding="utf-8")
    (outside / "outside_secret.txt").write_text("OUTSIDE-SECRET", encoding="utf-8")
    stage = run / ".viewer-stage" / "n1"
    dst = stage / "toppic" / "a.tsv"
    return ws, run, src, outside, stage, dst


def _swap_final_to_symlink(src, outside):
    src.unlink()
    src.symlink_to(outside / "outside_secret.txt")


def _swap_parent_to_symlink(src, outside):
    import os

    os.rename(src.parent, src.parent.parent / "sub.orig")
    src.parent.symlink_to(outside, target_is_directory=True)


def _swap_to_fifo(src, outside):
    import os

    src.unlink()
    os.mkfifo(src)


def _swap_to_directory(src, outside):
    src.unlink()
    src.mkdir()


# A path-based open() of a FIFO blocks forever, so without the fix the FIFO case would hang
# rather than fail; the explicit timeout makes that a prompt red.
# The directory case does NOT discriminate: the unfixed code also raises IsADirectoryError, so
# it only pins existing behaviour (a directory is never staged), not the pinned-handle fix.
_SOURCE_SWAPS = [
    _swap_final_to_symlink,
    _swap_parent_to_symlink,
    pytest.param(_swap_to_fifo, marks=pytest.mark.timeout(5)),
    _swap_to_directory,
]
_SWAP_IDS = ["_swap_final_to_symlink", "_swap_parent_to_symlink", "_swap_to_fifo", "_swap_to_directory"]


def _no_outside_content_staged(stage):
    return not any(
        p.is_file() and b"OUTSIDE-SECRET" in p.read_bytes() for p in stage.rglob("*") if not p.is_symlink()
    )


@pytest.mark.parametrize("swap", _SOURCE_SWAPS, ids=_SWAP_IDS)
def test_place_refuses_a_source_swapped_after_the_check(tmp_path, monkeypatch, swap):
    ws, run, src, outside, stage, dst = _source_race_layout(tmp_path)
    scope = vs.SessionScope("t1", str(ws))
    vs._stage_dir(run, dst.parent, stage=stage)
    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)
    real_check = vs.staging.check_space
    done = []

    def swap_after_check(sources, where):
        if not done:
            done.append(1)
            swap(src, outside)
        return real_check(sources, where)

    monkeypatch.setattr(vs.staging, "check_space", swap_after_check)
    with vs.staging.run_scope(stage, [src], None, {}):
        with pytest.raises((PermissionError, OSError)):
            vs._place(src, dst, stage, [src], scope)
    assert done
    assert not dst.exists()
    assert _no_outside_content_staged(stage)


@pytest.mark.parametrize("swap", _SOURCE_SWAPS, ids=_SWAP_IDS)
def test_place_batch_refuses_a_source_swapped_after_the_check(tmp_path, monkeypatch, swap):
    ws, run, src, outside, stage, dst = _source_race_layout(tmp_path)
    scope = vs.SessionScope("t1", str(ws))
    real_check = vs.staging.check_space
    done = []

    def swap_after_check(sources, where):
        if not done:
            done.append(1)
            swap(src, outside)
        return real_check(sources, where)

    monkeypatch.setattr(vs.staging, "check_space", swap_after_check)
    with vs.staging.run_scope(stage, [src], None, {}):
        with pytest.raises((PermissionError, OSError)):
            vs._place_batch([(src, dst)], stage, [src], scope)
    assert done
    assert not dst.exists()
    assert _no_outside_content_staged(stage)


def test_normal_source_is_staged_byte_for_byte_with_mode_and_mtime(tmp_path):
    import os

    ws, run, src, outside, stage, dst = _source_race_layout(tmp_path)
    src.write_bytes(b"line1\nline2\n" * 1000)
    os.utime(src, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    src.chmod(0o444)
    scope = vs.SessionScope("t1", str(ws))
    with vs.staging.run_scope(stage, [src], None, {}):
        vs._place(src, dst, stage, [src], scope)
    assert dst.read_bytes() == src.read_bytes()
    assert dst.stat().st_mtime_ns == src.stat().st_mtime_ns
    assert dst.stat().st_mode & 0o200
    assert not dst.is_symlink()


def test_a_link_inside_the_session_to_a_file_inside_still_stages_the_target(tmp_path):
    ws, run, src, outside, stage, dst = _source_race_layout(tmp_path)
    link = src.parent / "link.tsv"
    link.symlink_to(src)
    link_dst = stage / "toppic" / "link.tsv"
    scope = vs.SessionScope("t1", str(ws))
    with vs.staging.run_scope(stage, [link], None, {}):
        vs._place_batch([(link, link_dst)], stage, [link], scope)
    assert link_dst.read_text(encoding="utf-8") == "INSIDE"
    assert not link_dst.is_symlink()

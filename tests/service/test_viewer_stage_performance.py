"""Regression tests for Item (2a): O(1) batched ledger writes, no quadratic walks, equivalence."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from topdown_agent.runtime import run_records
from topdown_agent.service import bounded_walk, viewer_stage as vs
from topdown_agent.workspace import layout


def _count_calls(monkeypatch, obj, attr: str) -> list[tuple]:
    calls: list[tuple] = []
    orig = getattr(obj, attr)

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return orig(*args, **kwargs)

    monkeypatch.setattr(obj, attr, wrapper)
    return calls


def test_thousand_small_files_stage_writes_ledger_once_and_avoids_quadratic_walks(
    tmp_path, monkeypatch
):
    ws = tmp_path / "ws"
    spectra = ws / "inputs"
    spectra.mkdir(parents=True)
    mzml = spectra / "sample.mzML"
    mzml.write_bytes(b"<mzML>data</mzML>")
    msalign = spectra / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")

    run_dir = ws / "autosearch" / "r1"
    (run_dir / "trials").mkdir(parents=True)
    trial = run_dir / "final" / "t1"
    data_js = trial / "sample_html" / "toppic_prsm_cutoff" / "data_js" / "prsms"
    data_js.mkdir(parents=True)

    # 1,048 trial files + mzML + msalign = 1,050 staged files total.
    (trial / "sample_ms2_toppic_prsm.tsv").write_text("Prsm ID\t1\n", encoding="utf-8")
    for idx in range(1047):
        (data_js / f"prsm{idx}.js").write_text(f"prsm={idx};", encoding="utf-8")

    (run_dir / "config.json").write_text(
        json.dumps({"mzml_path": str(mzml), "dataset_path": str(msalign)}),
        encoding="utf-8",
    )

    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)
    monkeypatch.setattr(vs.staging.fs, "clone_file", lambda _s, _d: False)

    write_calls = _count_calls(monkeypatch, run_records, "write_json_atomic")
    walk_calls = _count_calls(monkeypatch, bounded_walk, "walk")
    os_walk_calls = _count_calls(monkeypatch, os, "walk")
    space_calls = _count_calls(monkeypatch, vs.staging, "check_space")
    subproc_popen = _count_calls(monkeypatch, subprocess, "Popen")
    subproc_run = _count_calls(monkeypatch, subprocess, "run")

    scope = vs.SessionScope("t1", str(ws))
    base = [(str(trial), "TD_TOPPIC_HTML")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_HTML", base, scope))

    assert reason is None
    stage = Path(cands[0][0])
    staged_files = [
        p
        for p in stage.rglob("*")
        if p.is_file() and ".run" not in p.parts
    ]
    assert len(staged_files) == 1050
    assert (stage / "msconvert" / "sample.mzML").read_bytes() == b"<mzML>data</mzML>"
    assert (
        stage
        / "toppic"
        / "sample_html"
        / "toppic_prsm_cutoff"
        / "data_js"
        / "prsms"
        / "prsm1046.js"
    ).read_text(encoding="utf-8") == "prsm=1046;"

    # Exact call-count invariants (strictly O(1) / linear, never O(N^2)):
    assert len(write_calls) == 1, f"expected 1 batched ledger write, got {len(write_calls)}"
    assert len(walk_calls) == 0, f"expected 0 bounded_walk calls on scratch, got {len(walk_calls)}"
    assert len(space_calls) == 1, f"expected 1 batch disk check, got {len(space_calls)}"
    assert len(os_walk_calls) <= 4, f"unexpected repeated tree walks: {len(os_walk_calls)}"
    assert len(subproc_popen) == 0 and len(subproc_run) == 0

    ledger = vs.staging._read_created(stage / ".run" / "staging-created.json")
    assert len(ledger) == 1050

    # Re-running on an already-fresh tree must perform 0 writes, 0 space checks, and 0 copies.
    write_calls.clear()
    walk_calls.clear()
    space_calls.clear()
    cands2, reason2 = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_HTML", base, scope))
    assert reason2 is None and cands2 == cands
    assert len(write_calls) == 0
    assert len(walk_calls) == 0
    assert len(space_calls) == 0


def test_workflow_plan_import_and_adaptation_stage_also_batch_ledger_writes(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "run1"
    own = run / "toppic"
    sub = own / "nested"
    sub.mkdir(parents=True)
    files = []
    for i in range(25):
        f = (own if i % 2 == 0 else sub) / f"out_{i}.tsv"
        f.write_text(f"row={i}\n", encoding="utf-8")
        files.append(f)

    ext = tmp_path / "ws" / "inputs"
    ext.mkdir()
    mzml = ext / "raw.mzML"
    mzml.write_bytes(b"<mzML/>")
    msalign = ext / "raw_ms2.msalign"
    msalign.write_text("msalign\n", encoding="utf-8")
    fasta = ext / "ref.fasta"
    fasta.write_text(">p\nAAAA\n", encoding="utf-8")

    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)
    monkeypatch.setattr(vs.staging.fs, "clone_file", lambda _s, _d: False)
    write_calls = _count_calls(monkeypatch, run_records, "write_json_atomic")
    walk_calls = _count_calls(monkeypatch, bounded_walk, "walk")

    node_td = NS(
        node_id="n-td",
        root_id="r1",
        job_group_id=None,
        output_dir=str(own),
        output_files=[str(f) for f in files],
        tool="toppic",
        inputs=[
            NS(path=str(mzml), source_node_id=None),
            NS(path=str(msalign), source_node_id=None),
            NS(path=str(fasta), source_node_id=None),
        ],
    )
    store = NS(get_root_thread=AsyncMock(return_value="t1"), get_node=AsyncMock(return_value=None))
    scope = vs.SessionScope("t1", str(ws))

    cands, reason = asyncio.run(vs.plan_import(store, node_td, [(str(own), None)], scope))
    assert reason is None
    assert len(write_calls) == 1
    assert len(walk_calls) == 0
    assert (Path(cands[0][0]) / "toppic" / "nested" / "out_1.tsv").read_text(encoding="utf-8") == "row=1\n"

    write_calls.clear()
    walk_calls.clear()
    staged_adapt, reason2 = asyncio.run(vs.stage_for_adaptation(store, node_td, scope))
    assert reason2 is None and staged_adapt is not None
    assert len(write_calls) == 1
    assert len(walk_calls) == 0
    assert (Path(staged_adapt) / "outputs" / "nested" / "out_1.tsv").read_text(encoding="utf-8") == "row=1\n"


def test_non_cow_staging_byte_for_byte_equivalent_to_baseline_tree(tmp_path, monkeypatch):
    """Normal-scale staging must produce exact baseline layout, bytes, mtimes, and independent files."""
    ws = tmp_path / "ws"
    ext = ws / "raw"
    ext.mkdir(parents=True)
    mzml = ext / "sample1.mzML"
    mzml.write_bytes(b"\x00<mzML>spectrum-bytes</mzML>\xff")
    msalign = ext / "sample1_ms2.msalign"
    msalign.write_bytes(b"ID=0\nMASS=1234.5\n")
    feature = ext / "sample1_ms2.feature"
    feature.write_bytes(b"FEATURE=1\n")

    run_dir = ws / "autosearch" / "sweep_01"
    (run_dir / "trials").mkdir(parents=True)
    trial = run_dir / "final" / "trial_001"
    html_sub = trial / "sample1_html" / "toppic_prsm_cutoff" / "data_js"
    html_sub.mkdir(parents=True)
    prsm_tsv = trial / "sample1_ms2_toppic_prsm.tsv"
    prsm_tsv.write_bytes(b"Prsm ID\tScan(s)\n1\t42\n")
    proteins_js = html_sub / "proteins.js"
    proteins_js.write_bytes(b"const prsm_data = {};")
    log_file = trial / "toppic.log"
    log_file.write_bytes(b"baseline copies whole trial dir\n")

    # Set non-default mtime and read-only source mode to verify stat parity & writable copy.
    os.utime(mzml, (1_700_000_000, 1_700_000_000))
    os.chmod(mzml, 0o444)

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "mzml_path": str(mzml),
                "dataset_path": str(msalign),
                "feature_path": str(feature),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)
    monkeypatch.setattr(vs.staging.fs, "clone_file", lambda _s, _d: False)

    scope = vs.SessionScope("t1", str(ws))
    base = [(str(trial), "TD_TOPPIC_NATIVE"), (str(trial), "TD_TOPPIC_HTML")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", base, scope))
    assert reason is None
    stage = Path(cands[0][0])

    expected = {
        Path("msconvert/sample1.mzML"): mzml,
        Path("topfd/sample1_ms2.msalign"): msalign,
        Path("topfd/sample1_ms2.feature"): feature,
        Path("toppic/sample1_ms2_toppic_prsm.tsv"): prsm_tsv,
        Path("toppic/sample1_html/toppic_prsm_cutoff/data_js/proteins.js"): proteins_js,
        Path("toppic/toppic.log"): log_file,
    }
    actual_rel = {
        p.relative_to(stage)
        for p in stage.rglob("*")
        if p.is_file() and ".run" not in p.parts
    }
    assert actual_rel == set(expected)

    for rel, src in expected.items():
        dst = stage / rel
        assert not vs.path_bounds.is_link_or_junction(dst)
        assert dst.lstat().st_nlink == 1
        assert not os.path.samefile(src, dst)
        assert dst.read_bytes() == src.read_bytes()
        assert (dst.lstat().st_size, dst.lstat().st_mtime_ns) == (
            src.stat().st_size,
            src.stat().st_mtime_ns,
        )
        assert dst.stat().st_mode & 0o200


def test_restage_after_source_change_does_not_scan_every_source_per_removed_file(tmp_path, monkeypatch):
    """rvViz2b P1-2: replacing K stale staged copies used to cost K x N source comparisons
    (samefile/realpath per source per removed file). The protection index makes it O(N + K)."""
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-9"
    own = run / "toppic"
    own.mkdir(parents=True)
    n = 120
    srcs = []
    for i in range(n):
        f = own / f"prsm{i}.js"
        f.write_text(f"v1-{i}", encoding="utf-8")
        srcs.append(f)
    stage = run / ".viewer-stage" / "n1"
    items = [(f, stage / "toppic" / f.name) for f in srcs]
    scope = vs.SessionScope("t1", str(ws))
    scope.roots.append(run.resolve())
    monkeypatch.setattr(vs.staging, "try_clone", lambda _s, _d: False)
    monkeypatch.setattr(vs.staging.fs, "clone_file", lambda _s, _d: False)

    with vs.staging.run_scope(stage, srcs, None, {}):
        vs._place_batch(items, stage, srcs, scope)
    for i, f in enumerate(srcs):            # every source changes -> every staged copy is stale
        f.write_text(f"v2-longer-{i}", encoding="utf-8")

    same = _count_calls(monkeypatch, vs.staging.os.path, "samefile")
    real = _count_calls(monkeypatch, vs.staging.os.path, "realpath")
    with vs.staging.run_scope(stage, srcs, None, {}):
        vs._place_batch(items, stage, srcs, scope)

    for i, (_f, dst) in enumerate(items):
        assert dst.read_text(encoding="utf-8") == f"v2-longer-{i}"
    assert len(same) < 10 * n and len(real) < 40 * n, (len(same), len(real))


def test_protect_index_gives_the_same_verdicts_as_the_per_source_path(tmp_path):
    """Equivalence: for a source itself, a hard-link alias, a symlink-resolved alias, a missing
    source (falls back) and an unrelated file, _protect agrees with and without the index."""
    from topdown_agent.service import staging

    d = tmp_path / "d"
    d.mkdir()
    s1 = d / "s1.txt"
    s1.write_text("a")
    s2 = d / "s2.txt"
    s2.write_text("b")
    hard = tmp_path / "hard.txt"
    os.link(s1, hard)
    other = tmp_path / "other.txt"
    other.write_text("c")
    ghost = d / "ghost.txt"                      # a source that does not exist
    cases = [s1, hard, other, s2]

    def verdict(p, sources, indexed):
        def run():
            try:
                staging._protect(p, sources, "copy", aliases=[])
                return "ok"
            except staging.RemovalRefused:
                return "refused"
            except OSError as exc:
                return type(exc).__name__
        if not indexed:
            return run()
        with staging.protect_index():
            return run()

    for sources in ([s1, s2], [s1, s2, ghost]):
        for p in cases:
            assert verdict(p, sources, True) == verdict(p, sources, False), (p, sources)
    assert verdict(s1, [s1, s2], True) == "refused"
    assert verdict(hard, [s1, s2], True) == "refused"
    assert verdict(other, [s1, s2], True) == "ok"


def test_place_batch_without_dir_fd_verifies_stage_dir_once_per_directory(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "job-10"
    own = run / "toppic"
    own.mkdir(parents=True)
    srcs = []
    for i in range(12):
        f = own / f"prsm{i}.js"
        f.write_text(f"data-{i}", encoding="utf-8")
        srcs.append(f)
    stage = run / ".viewer-stage" / "n1"
    items = [(f, stage / "toppic" / f.name) for f in srcs]
    scope = vs.SessionScope("t1", str(ws))
    scope.roots.append(run.resolve())
    stage_dir_calls = _count_calls(monkeypatch, vs, "_stage_dir")
    orig_stage_dir = vs._stage_dir
    monkeypatch.setattr(vs, "_open_stage_dir_fd", lambda r, d, stage=None: (orig_stage_dir(r, d, stage=stage), None)[1])

    with vs.staging.run_scope(stage, srcs, None, {}):
        vs._place_batch(items, stage, srcs, scope)

    assert len(stage_dir_calls) == 2

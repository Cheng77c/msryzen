"""viewer_stage: the staging tree handed to the viewer (DEC-127: user data is copied, never linked;
the tree lives in the run directory so deleting the conversation removes it)."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import AsyncMock

import pytest

from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout

TYPES = [("TD_TOPPIC_NATIVE", None)]


def _scope(tmp_path):
    return vs.SessionScope("t1", str(tmp_path))


def _layout(tmp_path: Path, grouped: bool):
    """(node, run dir, raw mzML outside the run). Grouped: <run>/td__7/toppic; else <run>/toppic."""
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    base = run / "td__7" if grouped else run
    out = base / "toppic"
    out.mkdir(parents=True)
    prsm = out / "a_prsm.tsv"
    prsm.write_text("x")
    raw = tmp_path / "data" / "raw.mzML"
    raw.parent.mkdir()
    raw.write_bytes(b"<mzML/>")
    node = NS(node_id="n1", root_id="r1", job_group_id="7" if grouped else None, output_dir=str(out),
              output_files=[str(prsm)], tool="toppic")
    return node, run, raw


@pytest.mark.parametrize("grouped", [True, False])
def test_the_stage_lives_inside_the_run_directory(tmp_path, grouped):
    node, run, raw = _layout(tmp_path, grouped)
    cands, reason = vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    assert reason is None
    stage = Path(cands[0][0])
    assert (stage / "msconvert" / "raw.mzML").is_file()
    # the unit the conversation delete removes is the run directory
    assert layout.product_run_under(str(stage))[1] == str(run)


@pytest.mark.parametrize("grouped", [True, False])
def test_the_staged_mzml_is_a_copy_of_user_data_not_a_link(tmp_path, grouped):
    node, run, raw = _layout(tmp_path, grouped)
    cands, _ = vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    staged = Path(cands[0][0]) / "msconvert" / "raw.mzML"
    assert not os.path.samefile(raw, staged)
    assert raw.stat().st_nlink == 1
    staged.write_bytes(b"CHANGED")
    assert raw.read_bytes() == b"<mzML/>"


def test_a_changed_source_rebuilds_the_staged_copy(tmp_path):
    node, run, raw = _layout(tmp_path, True)
    cands, _ = vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    staged = Path(cands[0][0]) / "msconvert" / "raw.mzML"
    assert staged.read_bytes() == b"<mzML/>"
    raw.write_bytes(b"<mzML>newer and longer</mzML>")
    os.utime(raw, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    assert staged.read_bytes() == b"<mzML>newer and longer</mzML>"


def test_an_unchanged_source_is_not_copied_again(tmp_path):
    node, run, raw = _layout(tmp_path, True)
    cands, _ = vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    staged = Path(cands[0][0]) / "msconvert" / "raw.mzML"
    ino = staged.stat().st_ino
    vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    assert staged.stat().st_ino == ino


def test_two_callers_building_the_same_stage_do_not_raise(tmp_path):
    node, run, raw = _layout(tmp_path, True)
    errors, results = [], []
    gate = threading.Barrier(4)

    def go():
        try:
            gate.wait()
            results.append(vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path)))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    assert len({r[0][0][0] for r in results}) == 1
    assert (Path(results[0][0][0][0]) / "msconvert" / "raw.mzML").read_bytes() == b"<mzML/>"


def test_a_single_step_stage_is_a_hidden_directory_not_mixed_into_the_step_products(tmp_path):
    # REVIEW-A P2-1: a single-step TopPIC's output_dir IS the run directory
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    run.mkdir(parents=True)
    prsm = run / "a_prsm.tsv"
    prsm.write_text("x")
    raw = tmp_path / "data" / "raw.mzML"
    raw.parent.mkdir()
    raw.write_bytes(b"<mzML/>")
    node = NS(node_id="n1", root_id="r1", job_group_id=None, output_dir=str(run),
              output_files=[str(prsm)], tool="toppic")
    cands, reason = vs._decide(node, [str(raw)], [(str(run), None)], _scope(tmp_path))
    assert reason is None
    stage = Path(cands[0][0])
    assert layout.product_run_under(str(stage))[1] == str(run)
    assert stage.relative_to(run).parts[0].startswith(".")   # hidden from browsing and export


@pytest.mark.parametrize("exc", [vs.staging.StagingNoSpace("磁盘空间用尽"),
                                 vs.staging.RemovalRefused("not recorded"), OSError("EIO")])
def test_a_failed_staging_is_a_written_reason_not_an_exception(tmp_path, monkeypatch, exc):
    # REVIEW-A P2-2 / REVIEW-B P2-1: both entries (API and agent tool) go through plan_import
    import asyncio
    node, run, raw = _layout(tmp_path, False)
    node.inputs = [NS(path=str(raw), source_node_id=None)]

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(vs, "_build", boom)
    store = NS(get_root_thread=AsyncMock(return_value="t1"))
    cands, reason = asyncio.run(vs.plan_import(store, node, [(str(run), None)], _scope(tmp_path)))
    assert cands == [] and reason


def test_plan_import_rejects_run_owned_by_another_thread(tmp_path):
    import asyncio
    node, run, raw = _layout(tmp_path, True)
    node.inputs = [NS(path=str(raw), source_node_id=None)]
    other_store = NS(get_root_thread=AsyncMock(return_value="t-other"))
    with pytest.raises(PermissionError):
        asyncio.run(_scope(tmp_path).include_node(other_store, node))
    cands, reason = asyncio.run(vs.plan_import(other_store, node, [(str(run), None)], _scope(tmp_path)))
    assert cands == [] and reason and "不属于" in reason
    own_store = NS(get_root_thread=AsyncMock(return_value="t1"))
    cands_own, reason_own = asyncio.run(vs.plan_import(own_store, node, [(str(run), None)], _scope(tmp_path)))
    assert reason_own is None and cands_own


# ── AutoSearch final/<trial_id> staging & symlink-free adaptation staging ────

def test_plan_path_import_stages_autosearch_final_trial_with_recorded_mzml(tmp_path):
    import asyncio
    import json

    spectra_dir = tmp_path / "inputs"
    spectra_dir.mkdir()
    mzml = spectra_dir / "sample1.mzML"
    mzml.write_bytes(b"<mzML/>")
    msalign = spectra_dir / "sample1_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    feature = spectra_dir / "sample1_ms2.feature"
    feature.write_text("feat\n")

    run_dir = tmp_path / "ws" / "autosearch" / "sweep_01"
    (run_dir / "trials").mkdir(parents=True)
    trial_dir = run_dir / "final" / "trial_007"
    trial_dir.mkdir(parents=True)
    prsm = trial_dir / "sample1_ms2_toppic_prsm.tsv"
    prsm.write_text("Prsm ID\tScan(s)\n1\t100\n")
    (run_dir / "config.json").write_text(
        json.dumps({
            "mzml_path": str(mzml),
            "dataset_path": str(msalign),
            "feature_path": str(feature),
        }),
        encoding="utf-8",
    )

    base = [(str(trial_dir), "TD_TOPPIC_NATIVE"), (str(trial_dir), "TD_TOPPIC_HTML")]
    cands, reason = asyncio.run(vs.plan_path_import(str(trial_dir), "TD_TOPPIC_NATIVE", base, _scope(tmp_path)))
    assert reason is None
    staged = Path(cands[0][0])
    assert staged == run_dir / ".viewer-stage" / "trial_007"
    assert (staged / "msconvert" / "sample1.mzML").is_file()
    assert (staged / "topfd" / "sample1_ms2.msalign").is_file()
    assert (staged / "topfd" / "sample1_ms2.feature").is_file()
    assert (staged / "toppic" / "sample1_ms2_toppic_prsm.tsv").is_file()
    assert not vs._has_symlink(staged)


def test_stage_for_adaptation_builds_symlink_free_tree_with_upstream_spectra_and_fasta(tmp_path):
    import asyncio

    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    own = run / "bu__1" / "diann"
    own.mkdir(parents=True)
    report = own / "report.tsv"
    report.write_text("Protein.Group\tPrecursor.Id\nP1\tPEPTIDE2\n")
    secret_target = tmp_path / "outside.txt"
    secret_target.write_text("do-not-follow")
    (own / "dangling_or_link.tsv").symlink_to(secret_target)

    ext = tmp_path / "data"
    ext.mkdir()
    mzml = ext / "runA.mzML"
    mzml.write_bytes(b"<mzML/>")
    fasta = ext / "uniprot.fasta"
    fasta.write_text(">sp|P1|TEST\nPEPTIDEK\n")

    node = NS(
        node_id="n-diann",
        root_id="r1",
        job_group_id="1",
        output_dir=str(own),
        output_files=[str(report)],
        tool="diann",
        inputs=[
            NS(path=str(mzml), source_node_id=None),
            NS(path=str(fasta), source_node_id=None),
        ],
    )
    store = NS(get_node=lambda _nid: asyncio.sleep(0, result=None), get_root_thread=AsyncMock(return_value="t1"))
    staged_raw, reason = asyncio.run(vs.stage_for_adaptation(store, node, _scope(tmp_path)))
    assert reason is None and staged_raw is not None
    staged = Path(staged_raw)
    assert staged == run / ".viewer-stage" / "n-diann-adapt" / "source"
    assert (staged / "outputs" / "report.tsv").is_file()
    assert not (staged / "outputs" / "dangling_or_link.tsv").exists()
    assert (staged / "spectra" / "runA.mzML").is_file()
    assert (staged / "fasta" / "uniprot.fasta").is_file()
    assert not vs._has_symlink(staged)
    assert not os.path.samefile(mzml, staged / "spectra" / "runA.mzML")


# ── Layout-based staging & TopFD product whitelist ──────────────────────────


def _build_pipeline_tree(
    tmp_path: Path,
    *,
    step_names: tuple[str, str, str],
    grouped: bool,
    symlink_deconv: bool = False,
    raw_in_deconv: bool = False,
) -> tuple[Any, Path, list[str], list[tuple[str, str | None]]]:
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    parent = run / "td__1" if grouped else run
    conv_name, deconv_name, search_name = step_names
    conv_dir = parent / conv_name
    conv_dir.mkdir(parents=True)
    mzml = conv_dir / "st_1.mzML"
    mzml.write_bytes(b"<mzML/>")

    if symlink_deconv:
        real_deconv = tmp_path / "ws" / "shared_deconv"
        real_deconv.mkdir(parents=True)
        deconv_dir = parent / deconv_name
        deconv_dir.symlink_to(real_deconv)
    else:
        deconv_dir = parent / deconv_name
        deconv_dir.mkdir(parents=True)

    msalign = deconv_dir / "st_1_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    feature = deconv_dir / "st_1_ms2.feature"
    feature.write_text("feat\n")
    feat_xml = deconv_dir / "st_1_feature.xml"
    feat_xml.write_text("<features/>\n")
    if raw_in_deconv:
        (deconv_dir / "st_1.raw").write_bytes(b"RAW")

    search_dir = parent / search_name
    search_dir.mkdir(parents=True)
    prsm = search_dir / "st_1_ms2_toppic_prsm.xml"
    prsm.write_text("<prsms/>\n")

    node = NS(
        node_id="n-toppic",
        root_id="r1",
        job_group_id="1" if grouped else None,
        output_dir=str(search_dir),
        output_files=[str(prsm)],
        tool="toppic",
    )
    inputs = [str(msalign), str(feature), str(feat_xml), str(mzml)]
    base = [(str(parent), "TD_TOPPIC_NATIVE"), (str(parent), "TD_TOPPIC_HTML")]
    return node, run, inputs, base


@pytest.mark.parametrize(
    ("step_names", "grouped", "symlink_deconv", "raw_in_deconv", "expect_stage"),
    [
        (("convert", "deconv", "search"), True, False, False, True),
        (("msconvert", "topfd", "toppic"), True, False, False, False),
        (("msconvert", "topfd", "toppic"), True, False, True, True),
        (("msconvert", "topfd", "toppic"), True, True, False, True),
        (("msconvert", "topfd", "toppic"), False, False, False, True),
    ],
)
def test_decide_stages_unless_parent_has_clean_viewer_layout(
    tmp_path: Path,
    step_names: tuple[str, str, str],
    grouped: bool,
    symlink_deconv: bool,
    raw_in_deconv: bool,
    expect_stage: bool,
):
    node, run, inputs, base = _build_pipeline_tree(
        tmp_path,
        step_names=step_names,
        grouped=grouped,
        symlink_deconv=symlink_deconv,
        raw_in_deconv=raw_in_deconv,
    )
    cands, reason = vs._decide(node, inputs, base, _scope(tmp_path))
    assert reason is None
    if not expect_stage:
        assert cands == base
        return
    stage = Path(cands[0][0])
    assert stage == run / ".viewer-stage" / "n-toppic"
    assert (stage / "msconvert" / "st_1.mzML").is_file()
    assert (stage / "topfd" / "st_1_ms2.msalign").is_file()
    assert (stage / "topfd" / "st_1_ms2.feature").is_file()
    assert (stage / "topfd" / "st_1_feature.xml").is_file()
    assert (stage / "toppic" / "st_1_ms2_toppic_prsm.xml").is_file()
    assert not (stage / "topfd" / "st_1.raw").exists()
    assert not vs._has_symlink(stage)


@pytest.mark.parametrize("extra_kind", ["raw", "wiff", "bruker_d"])
def test_decide_reused_upstream_excludes_vendor_raw_inputs(tmp_path: Path, extra_kind: str):
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    prev = run / "td__0"
    (prev / "convert").mkdir(parents=True)
    (prev / "deconv").mkdir(parents=True)
    mzml = prev / "convert" / "st_1.mzML"
    mzml.write_bytes(b"<mzML/>")
    msalign = prev / "deconv" / "st_1_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    feature = prev / "deconv" / "st_1_ms2.feature"
    feature.write_text("feat\n")
    feat_xml = prev / "deconv" / "st_1_feature.xml"
    feat_xml.write_text("<features/>\n")

    raw_dir = tmp_path / "data"
    raw_dir.mkdir()
    fasta = raw_dir / "db.fasta"
    fasta.write_text(">sp|P1|TEST\nMAAA\n")
    if extra_kind == "raw":
        extra = raw_dir / "st_1.raw"
        extra.write_bytes(b"RAW")
    elif extra_kind == "wiff":
        extra = raw_dir / "st_1.wiff"
        extra.write_bytes(b"WIFF")
    else:
        extra = raw_dir / "st_1.d"
        extra.mkdir()
        (extra / "analysis.tdf").write_bytes(b"TDF")

    search_dir = run / "td__1" / "search"
    search_dir.mkdir(parents=True)
    prsm = search_dir / "st_1_ms2_toppic_prsm.xml"
    prsm.write_text("<prsms/>\n")
    node = NS(
        node_id="n-reuse",
        root_id="r1",
        job_group_id="1",
        output_dir=str(search_dir),
        output_files=[str(prsm)],
        tool="toppic",
    )
    inputs = [str(msalign), str(feature), str(feat_xml), str(fasta), str(mzml), str(extra)]
    base = [(str(search_dir.parent), "TD_TOPPIC_NATIVE")]

    cands, reason = vs._decide(node, inputs, base, _scope(tmp_path))
    assert reason is None
    stage = Path(cands[0][0])
    assert (stage / "msconvert" / "st_1.mzML").is_file()
    assert (stage / "topfd" / "st_1_ms2.msalign").is_file()
    assert (stage / "topfd" / "st_1_ms2.feature").is_file()
    assert (stage / "topfd" / "st_1_feature.xml").is_file()
    assert not (stage / "topfd" / extra.name).exists()
    assert not (stage / "topfd" / "db.fasta").exists()


def test_decide_outside_run_root_returns_reason_when_staging_needed(tmp_path: Path):
    ext = tmp_path / "custom_out" / "grp"
    (ext / "convert").mkdir(parents=True)
    (ext / "deconv").mkdir(parents=True)
    (ext / "search").mkdir(parents=True)
    mzml = ext / "convert" / "st_1.mzML"
    mzml.write_bytes(b"<mzML/>")
    msalign = ext / "deconv" / "st_1_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    prsm = ext / "search" / "st_1_ms2_toppic_prsm.xml"
    prsm.write_text("<prsms/>\n")
    node = NS(
        node_id="n-ext",
        root_id="r1",
        job_group_id="1",
        output_dir=str(ext / "search"),
        output_files=[str(prsm)],
        tool="toppic",
    )
    cands, reason = vs._decide(node, [str(msalign), str(mzml)], [(str(ext), "TD_TOPPIC_NATIVE")], _scope(tmp_path))
    assert cands == [] and reason == vs.NO_RUN_DIR_REASON


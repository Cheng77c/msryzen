"""Viewer staging: two sources mapped to one staged path, the wording of a failed
staging, and the link-free copy made for format adaptation by path."""
from __future__ import annotations

import asyncio
import errno
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout


def _scope(tmp_path):
    return vs.SessionScope("t1", str(tmp_path))


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    run.mkdir(parents=True)
    return run


def test_a_raw_mzml_and_its_conversion_with_the_same_name_stage_the_conversion(tmp_path):
    # The chain records the converted mzML (input of the deconvolution step) and the raw
    # mzML (input of the conversion step) under one file name: one staged target.
    run = _run(tmp_path)
    out = run / "toppic"
    out.mkdir()
    prsm = out / "a_prsm.tsv"
    prsm.write_text("x")
    converted = run / "msconvert" / "sample.mzML"
    converted.parent.mkdir()
    converted.write_bytes(b"<mzML>converted</mzML>")
    raw = tmp_path / "data" / "sample.mzML"
    raw.parent.mkdir()
    raw.write_bytes(b"<mzML>raw</mzML>")
    node = NS(node_id="n1", root_id="r1", job_group_id=None, output_dir=str(out),
              output_files=[str(prsm)], tool="toppic")
    nearest_first = [str(converted), str(raw)]
    cands, reason = vs._decide(node, nearest_first, [(str(run), None)], _scope(tmp_path))
    assert reason is None
    staged = Path(cands[0][0]) / "msconvert" / "sample.mzML"
    assert staged.read_bytes() == b"<mzML>converted</mzML>"
    # building it again is a no-op, not a refused removal
    cands2, reason2 = vs._decide(node, nearest_first, [(str(run), None)], _scope(tmp_path))
    assert reason2 is None and cands2 == cands
    assert staged.read_bytes() == b"<mzML>converted</mzML>"


def test_same_name_spectra_for_adaptation_stage_the_nearest_one(tmp_path):
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    own = run / "grp" / "search"
    own.mkdir(parents=True)
    (own / "psm.tsv").write_text("x\n")
    converted = run / "grp" / "convert" / "s.mzML"
    converted.parent.mkdir()
    converted.write_bytes(b"converted")
    raw = tmp_path / "data" / "s.mzML"
    raw.parent.mkdir()
    raw.write_bytes(b"raw")
    node = NS(node_id="n-s", root_id="r1", job_group_id="1", output_dir=str(own),
              output_files=[str(own / "psm.tsv")], tool="search")
    staged = Path(vs._build_adaptation_stage(node, [str(converted), str(raw)], _scope(tmp_path)))
    assert (staged / "spectra" / "s.mzML").read_bytes() == b"converted"


@pytest.mark.parametrize("exc, full", [
    (vs.staging.StagingNoSpace("磁盘空间用尽"), True),
    (OSError(errno.ENOSPC, "No space left on device"), True),
    (OSError(getattr(errno, "EDQUOT", errno.ENOSPC), "Disk quota exceeded"), True),
    (vs.staging.RemovalRefused("x is not recorded as built by this system; not removed"), False),
    (OSError(errno.EIO, "I/O error"), False),
])
def test_only_a_full_disk_asks_to_free_space(tmp_path, monkeypatch, exc, full):
    run = _run(tmp_path)
    node = NS(node_id="n1", root_id="r1", job_group_id=None, output_dir=str(run / "toppic"),
              output_files=[], tool="toppic", inputs=[])

    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(vs, "_decide", boom)
    monkeypatch.setattr(vs, "_chain_inputs", AsyncMock(return_value=[]))
    store = NS(get_root_thread=AsyncMock(return_value="t1"))
    cands, reason = asyncio.run(vs.plan_import(store, node, [(str(run), None)], _scope(tmp_path)))
    assert cands == [] and reason
    assert ("释放磁盘空间" in reason) is full


def test_adaptation_by_path_gets_a_link_free_copy(tmp_path):
    run = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1"
    report = run / "grp" / "report"
    search = run / "grp" / "search"
    report.mkdir(parents=True)
    search.mkdir(parents=True)
    (report / "psm.tsv").write_text("psm\n")
    (report / "per_file").mkdir()
    (report / "per_file" / "ion.tsv").write_text("ion\n")
    pep = search / "a.pepXML"
    pep.write_text("<pepXML/>")
    (report / "a.pepXML").symlink_to(pep)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("not this session")
    (report / "outside.txt").symlink_to(outside)
    (report / "dangling.tsv").symlink_to(report / "missing.tsv")
    (report / "loop1").symlink_to(report / "loop2")
    (report / "loop2").symlink_to(report / "loop1")

    staged_raw, reason = asyncio.run(vs.stage_path_for_adaptation(str(report), _scope(tmp_path)))
    assert reason is None and staged_raw
    staged = Path(staged_raw)
    assert staged != report and vs._has_symlink(staged) is False
    assert vs.path_bounds.is_within(run / ".viewer-stage", staged)
    assert (staged / "psm.tsv").read_text() == "psm\n"
    assert (staged / "a.pepXML").read_text() == "<pepXML/>"
    assert (staged / "per_file" / "ion.tsv").read_text() == "ion\n"
    assert not (staged / "outside.txt").exists()
    assert not (staged / "dangling.tsv").exists() and not (staged / "loop1").exists()


def test_adaptation_by_path_without_links_keeps_the_directory(tmp_path):
    run = _run(tmp_path)
    (run / "r.tsv").write_text("x")
    staged, reason = asyncio.run(vs.stage_path_for_adaptation(str(run), _scope(tmp_path)))
    assert reason is None and staged == str(run.resolve())
    assert not (run / ".viewer-stage").exists()

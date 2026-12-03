"""labelquant on an mzML whose spectrum ``index`` is not ``scan - 1`` (R1-AGENT5).

philosopher finds a PSM's spectrum by index == scan - 1. A slice renumbered
from 0 breaks that: measured on tpl-tmt-v2 (A100, philosopher 5.1.0), labelquant
printed "no reporter ions were detected", exited 0, and wrote 16 all-zero
channels; the same file with index = scan - 1 gave non-zero channels. The
staged spectra must therefore carry index = scan - 1 whenever the id has scan=N.
"""
from __future__ import annotations

import base64
import os
import re
import zlib
from pathlib import Path

import pytest

from tests.service._plans import carry_out
from topdown_agent.service import mzml_rewrite, stepplan
from topdown_agent.service.specs import TOOL_SPECS


def _array(values: bytes, zlibbed: bool) -> str:
    raw = zlib.compress(values) if zlibbed else values
    enc = base64.b64encode(raw).decode()
    comp = "MS:1000574" if zlibbed else "MS:1000576"
    return (f'<binaryDataArray encodedLength="{len(enc)}"><cvParam cvRef="MS" accession="{comp}" '
            f'name="x" value=""/><binary>{enc}</binary></binaryDataArray>')


def _spectrum(tag: str, i: int, ident: str, order: str) -> str:
    attrs = (f'index="{i}" id="{ident}"' if order == "index-first" else f'id="{ident}" index="{i}"')
    return (f'<{tag} {attrs} defaultArrayLength="2">\n<binaryDataArrayList count="1">'
            f'{_array(b"ABCDEFGH" * (i + 1), True)}</binaryDataArrayList>\n</{tag}>\n')


def _mzml(path: Path, scans, *, first_index=0, order="index-first", ident="controllerType=0 controllerNumber=1 scan={}") -> Path:
    body = "".join(_spectrum("spectrum", first_index + k, ident.format(s), order) for k, s in enumerate(scans))
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n<mzML>\n<run id="r">\n'
        f'<spectrumList count="{len(scans)}">\n{body}</spectrumList>\n'
        '<chromatogramList count="0">\n</chromatogramList>\n</run>\n</mzML>\n'
        '<indexList count="1"></indexList>\n<indexListOffset>0</indexListOffset>\n</indexedmzML>\n',
        encoding="utf-8")
    return path


def _indices(path: Path) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r'<spectrum\b[^>]*\bindex="(\d+)"', path.read_text())]


def _inputs(tmp_path: Path, mzml: Path) -> tuple[Path, ...]:
    rep = tmp_path / "report"
    (rep / ".meta").mkdir(parents=True)
    for b in ("meta.bin", "psm.bin", "pep.bin", "ion.bin"):
        (rep / ".meta" / b).write_bytes(b"\x00" + b.encode())
    (rep / "psm.tsv").write_text("h\n")
    return (rep / "psm.tsv", mzml)


def _stage(tmp_path: Path, mzml: Path, monkeypatch, tool: str = "labelquant") -> Path:
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    out = tmp_path / "out"
    out.mkdir()
    carry_out(TOOL_SPECS[tool].build_command({"brand": "tmt", "plex": "16"}, _inputs(tmp_path, mzml), out), out)
    return out / mzml.name


SCANS = [25000 + k for k in range(5)]


@pytest.mark.parametrize("order", ["index-first", "id-first"])
def test_renumbered_slice_is_staged_with_index_scan_minus_1(tmp_path, monkeypatch, order):
    src = _mzml(tmp_path / "s.mzML", SCANS, order=order)           # index 0..4, scan 25000..25004
    staged = _stage(tmp_path, src, monkeypatch)
    assert not staged.is_symlink()
    assert _indices(staged) == [s - 1 for s in SCANS]
    assert _indices(src) == [0, 1, 2, 3, 4], "the user's file is not touched"


def test_arrays_are_copied_as_they_are_and_the_new_index_points_at_the_spectra(tmp_path, monkeypatch):
    src = _mzml(tmp_path / "s.mzML", SCANS)
    staged = _stage(tmp_path, src, monkeypatch)
    arrays = lambda p: re.findall(r"<binaryDataArray.*?</binaryDataArray>", p.read_text(), re.S)
    assert arrays(staged) == arrays(src), "zlib arrays stay zlib: only the attribute changes"
    raw = staged.read_bytes()
    offs = [int(m.group(1)) for m in re.finditer(rb"<offset idRef=\"[^\"]*\">(\d+)</offset>", raw)]
    assert len(offs) == len(SCANS)
    assert all(raw[o:].startswith(b"<spectrum ") for o in offs)
    assert int(re.search(rb"<indexListOffset>(\d+)", raw).group(1)) == raw.index(b"<indexList ")


def test_file_that_already_follows_the_rule_is_only_linked(tmp_path, monkeypatch):
    src = _mzml(tmp_path / "s.mzML", SCANS, first_index=24999)
    staged = _stage(tmp_path, src, monkeypatch)
    assert staged.is_symlink() and os.readlink(staged) == str(src)


def test_id_without_scan_is_left_alone(tmp_path, monkeypatch):
    src = _mzml(tmp_path / "s.mzML", SCANS, ident="frame={}")
    staged = _stage(tmp_path, src, monkeypatch)
    assert staged.is_symlink()


def test_a_shift_after_the_first_spectrum_is_still_found(tmp_path):
    p = tmp_path / "s.mzML"
    _mzml(p, [1, 2, 3, 4, 50, 51, 52, 53])        # index 0..7: right for scans 1..4, wrong after
    assert mzml_rewrite.has_shifted_scan_index(p)


def test_freequant_is_not_changed(tmp_path, monkeypatch):
    """Only labelquant was measured to need the corrected copy."""
    src = _mzml(tmp_path / "s.mzML", SCANS)
    staged = _stage(tmp_path, src, monkeypatch, tool="freequant")
    assert staged.is_symlink()


def test_the_record_says_which_link_is_corrected():
    assert stepplan.StepPlan((stepplan.Link("a.mzML", "b.mzML", True), stepplan.run(["x"]))).record()[0] == {
        "link": "b.mzML", "to": "a.mzML", "scan_index": True}

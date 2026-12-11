"""MaxQuant staging leaves out MS2 spectra that come before the first MS1.

MaxQuant 2.8.1 fails with an index error on such a file; a file cut by
retention time often starts that way. Only MaxQuant's staged copy changes.
"""
import base64
import json
import re
import struct
import zlib
from pathlib import Path

import pytest

from topdown_agent.service import facts, mzml_rewrite, specs
from topdown_agent.service.executors import script as wrapper_exec


def _array(values, compressed):
    raw = struct.pack(f"<{len(values)}d", *values)
    data = zlib.compress(raw) if compressed else raw
    comp = ('<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>' if compressed
            else '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>')
    enc = base64.b64encode(data).decode()
    return (f'<binaryDataArray encodedLength="{len(enc)}"><cvParam cvRef="MS" accession="MS:1000523" '
            f'name="64-bit float" value=""/>{comp}<cvParam cvRef="MS" accession="MS:1000514" '
            f'name="m/z array" value=""/><binary>{enc}</binary></binaryDataArray>')


def _spectrum(i, level, compressed):
    return (f'<spectrum index="{i}" id="controllerType=0 controllerNumber=1 scan={i + 10}" defaultArrayLength="2">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{level}"/>'
            f'<binaryDataArrayList count="1">{_array([100.0 + i, 200.5], compressed)}</binaryDataArrayList>'
            f'</spectrum>')


def _mzml(path: Path, levels, compressed=False) -> Path:
    body = "".join(_spectrum(i, lv, compressed) for i, lv in enumerate(levels))
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">\n'
        '<cvList count="1"><cv id="MS" fullName="PSI-MS" version="4.1.0" URI="x"/></cvList>\n'
        f'<run id="r"><spectrumList count="{len(levels)}" defaultDataProcessingRef="dp">{body}</spectrumList>'
        '</run>\n</mzML>\n', encoding="utf-8")
    return path


def _stage(src: Path, out: Path) -> Path:
    out.mkdir(exist_ok=True)
    params = {"fasta_path": "/db/p.fasta", "binary_path": "/opt/mq/MaxQuantCmd.dll"}
    wrapper_exec.dry_run(specs.TOOL_SPECS["maxquant"], params, (src,), out)
    return out / src.name


def _receipt_facts(out):
    """The run's facts, as the runner computes them (the staging fact comes from the advisory L4 check)."""
    log = out / "maxquant_stdout.log"
    log.write_text("", encoding="utf-8")
    return facts.compute_facts(specs.TOOL_SPECS["maxquant"], output_files=(), input_paths=(), params={},
                               log_file=log)


def _spectra(path):
    text = path.read_text(encoding="utf-8")
    return re.findall(r'<spectrum index="(\d+)" id="[^"]*scan=(\d+)".*?ms level" value="(\d+)"', text)


@pytest.mark.parametrize("compressed", [False, True])
def test_leading_ms2_are_dropped_from_the_staged_copy(tmp_path, compressed):
    src = _mzml(tmp_path / "s.mzML", [2, 2, 2, 1, 2, 2, 1, 2], compressed)
    original = src.read_bytes()
    dst = _stage(src, tmp_path / "out")
    got = _spectra(dst)
    assert [lv for _, _, lv in got] == ["1", "2", "2", "1", "2"]         # starts at the first MS1
    assert [i for i, _, _ in got] == ["0", "1", "2", "3", "4"]            # index stays contiguous
    assert [sc for _, sc, _ in got] == ["13", "14", "15", "16", "17"]     # native ids unchanged
    text = dst.read_text(encoding="utf-8")
    assert '<spectrumList count="5"' in text
    assert text.count("<offset ") == 5 and "<indexListOffset>" in text
    assert "zlib" not in text
    assert src.read_bytes() == original                                   # the user's file is untouched
    assert not dst.samefile(src)


def test_receipt_states_the_dropped_count_and_scan_offset(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [2, 2, 2, 1, 2])
    out = tmp_path / "out"
    _stage(src, out)
    facts = _receipt_facts(out)
    assert facts["maxquant_staging"]["dropped_leading_ms2"] == {"s.mzML": 3}
    msg = facts["maxquant_staging"]["message"]
    assert "3 MS2 spectra" in msg and "scan number" in msg and "minus the dropped count" in msg


def test_file_without_leading_ms2_is_staged_without_rewrite(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [1, 2, 2, 1, 2])
    out = tmp_path / "out"
    dst = _stage(src, out)
    assert not dst.is_symlink() and not dst.samefile(src)
    assert dst.read_bytes() == src.read_bytes()
    assert not (out / "maxquant_staging_notes.json").exists()
    assert "maxquant_staging" not in _receipt_facts(out)


def test_compressed_file_without_leading_ms2_rewrites_byte_identically_to_the_old_path(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [1, 2, 2, 1, 2], compressed=True)
    old = tmp_path / "old.mzML"
    mzml_rewrite.decompress_indexed_copy(src, old)          # what staging did before this change
    dst = _stage(src, tmp_path / "out")
    assert dst.read_bytes() == old.read_bytes()


def test_file_without_any_ms1_is_not_emptied(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [2, 2, 2])
    assert mzml_rewrite.leading_orphan_count(src) == 0
    dst = _stage(src, tmp_path / "out")
    assert not dst.is_symlink() and dst.read_bytes() == src.read_bytes() and len(_spectra(dst)) == 3


def test_probe_reads_only_up_to_the_first_ms1(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [2, 2, 1] + [1] * 400)
    seen = []
    real = mzml_rewrite._elements

    def spy(path, chunk=1 << 20):
        for item in real(path, chunk=512):
            seen.append(item[0])
            yield item

    mzml_rewrite._elements, restore = spy, real
    try:
        assert mzml_rewrite.leading_orphan_count(src) == 2
    finally:
        mzml_rewrite._elements = restore
    assert seen.count("spectrum") == 3


def test_restaging_after_the_file_changed_clears_the_note(tmp_path):
    out = tmp_path / "out"
    src = _mzml(tmp_path / "s.mzML", [2, 1, 2])
    _stage(src, out)
    assert json.loads((out / "maxquant_staging_notes.json").read_text()) == {"s.mzML": 1}
    _mzml(src, [1, 2])
    _stage(src, out)
    assert not (out / "maxquant_staging_notes.json").exists()


def test_other_tools_input_is_not_rewritten(tmp_path):
    src = _mzml(tmp_path / "s.mzML", [2, 2, 1, 2], compressed=True)
    plain = tmp_path / "plain.mzML"
    mzml_rewrite.decompress_indexed_copy(src, plain)        # the shared rewrite keeps every spectrum
    assert [lv for _, _, lv in _spectra(plain)] == ["2", "2", "1", "2"]
    assert not hasattr(specs.TOOL_SPECS["msconvert"], "hooks")

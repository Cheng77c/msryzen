"""R1-AGENT5 fix round 1: the corrected mzML copy, read by strict indexed readers.

Review CX-1 on 54b5c732: only the first 4 MiB / 20 spectra were checked for a shifted
``index``; the rewriter cut at line ends, so a one-line mzML got wrong offsets and
only its first spectrum corrected; ``indexListOffset`` pointed before the ``<``;
a stale copy was kept and a failed write left a ``.part``. Readers here are the
strict ones: OpenMS's on-disc (indexed) reader and pyteomics' pre-indexed reader.
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import struct
import zlib
from pathlib import Path

import pytest

from topdown_agent.service import mzml_rewrite, stepplan

HEAD = ('<?xml version="1.0" encoding="utf-8"?>{nl}<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">{nl}'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">{nl}'
        '<cvList count="1"><cv id="MS" fullName="x" URI="x"/></cvList>{pad}{nl}'
        '<fileDescription><fileContent><cvParam cvRef="MS" accession="MS:1000579" name="MS1 spectrum" value=""/></fileContent></fileDescription>{nl}'
        '<softwareList count="1"><software id="s" version="1"><cvParam cvRef="MS" accession="MS:1000799" name="custom unreleased software tool" value="x"/></software></softwareList>{nl}'
        '<instrumentConfigurationList count="1"><instrumentConfiguration id="IC"><cvParam cvRef="MS" accession="MS:1000031" name="instrument model" value=""/></instrumentConfiguration></instrumentConfigurationList>{nl}'
        '<dataProcessingList count="1"><dataProcessing id="d"><processingMethod order="0" softwareRef="s"><cvParam cvRef="MS" accession="MS:1000544" name="Conversion to mzML" value=""/></processingMethod></dataProcessing></dataProcessingList>{nl}'
        '<run id="r" defaultInstrumentConfigurationRef="IC">{nl}')


def _array(vals, acc, name):
    enc = base64.b64encode(zlib.compress(struct.pack(f"<{len(vals)}d", *vals))).decode()
    return (f'<binaryDataArray encodedLength="{len(enc)}"><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>'
            f'<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
            f'<cvParam cvRef="MS" accession="{acc}" name="{name}" value=""/><binary>{enc}</binary></binaryDataArray>')


def _spec(index: int, scan: int) -> str:
    return (f'<spectrum index="{index}" id="controllerType=0 controllerNumber=1 scan={scan}" defaultArrayLength="2">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>'
            f'<binaryDataArrayList count="2">{_array([100.5 + scan, 200.5 + scan], "MS:1000514", "m/z array")}'
            f'{_array([10.0 + scan, 20.0 + scan], "MS:1000515", "intensity array")}</binaryDataArrayList></spectrum>')


def make(path: Path, scans, *, first_index=0, oneline=False, shift_from=None, pad=0) -> Path:
    """An mzML whose k-th spectrum has index first_index+k (from `shift_from`: k itself),
    on one line or one element per line, ``pad`` bytes of comment ahead of the run."""
    nl = "" if oneline else "\n"
    pad_s = f"<!--{'x' * pad}-->" if pad else ""
    specs = []
    for k, s in enumerate(scans):
        specs.append(_spec(first_index + k if shift_from is None or k < shift_from else k, s))
    body = nl.join(specs)
    path.write_text(HEAD.format(nl=nl, pad=pad_s) + f'<spectrumList count="{len(scans)}" defaultDataProcessingRef="d">{nl}'
                    + body + f'{nl}</spectrumList>{nl}</run>{nl}</mzML>{nl}'
                    f'<indexList count="0"></indexList>{nl}<indexListOffset>0</indexListOffset>{nl}</indexedmzML>{nl}',
                    encoding="utf-8")
    return path


SCANS = [25000 + k for k in range(5)]


def _check_with_strict_readers(path: Path, scans) -> None:
    raw = path.read_bytes()
    # the index: every offset is the start of its spectrum, indexListOffset the start of <indexList
    offs = re.findall(rb'<offset idRef="([^"]*)">(\d+)</offset>', raw)
    assert [i.decode().rsplit("scan=", 1)[1] for i, _ in offs] == [str(s) for s in scans]
    for ident, at in offs:
        assert raw[int(at):].startswith(b'<spectrum index="%d" id="%s"' % (int(ident.rsplit(b"scan=", 1)[1]) - 1, ident))
    assert raw[int(re.search(rb"<indexListOffset>(\d+)", raw).group(1)):].startswith(b"<indexList ")
    # checksum: SHA-1 of the file up to and including the <fileChecksum> tag
    cut = raw.index(b"<fileChecksum>") + len(b"<fileChecksum>")
    assert re.search(rb"<fileChecksum>(\w+)</fileChecksum>", raw).group(1).decode() == hashlib.sha1(raw[:cut]).hexdigest()
    # OpenMS indexed reader: every spectrum, id and peaks
    import pyopenms
    od = pyopenms.OnDiscMSExperiment()
    assert od.openFile(str(path))
    assert od.getNrSpectra() == len(scans)
    for k, s in enumerate(scans):
        spec = od.getSpectrum(k)
        assert spec.getNativeID().endswith(f"scan={s}")
        assert list(spec.get_peaks()[0]) == [100.5 + s, 200.5 + s]
    # pyteomics pre-indexed reader, by id through the file's own index
    from pyteomics import mzml
    with mzml.PreIndexedMzML(str(path)) as rd:
        for s in scans:
            got = rd.get_by_id(f"controllerType=0 controllerNumber=1 scan={s}")
            assert got["index"] == s - 1 and list(got["intensity array"]) == [10.0 + s, 20.0 + s]


@pytest.mark.parametrize("oneline", [False, True], ids=["one-element-per-line", "one-line-file"])
def test_the_corrected_copy_reads_in_strict_indexed_readers(tmp_path, oneline):
    src = make(tmp_path / "s.mzML", SCANS, oneline=oneline)            # index 0..4 for scans 25000..25004
    dst = tmp_path / "d.mzML"
    mzml_rewrite.scan_indexed_copy(src, dst)
    _check_with_strict_readers(dst, SCANS)
    assert not list(tmp_path.glob("*.part"))


def test_zlib_arrays_stay_zlib_and_other_bytes_are_untouched(tmp_path):
    src = make(tmp_path / "s.mzML", SCANS, oneline=True)
    dst = tmp_path / "d.mzML"
    mzml_rewrite.scan_indexed_copy(src, dst)
    arrays = lambda p: re.findall(rb"<binaryDataArray.*?</binaryDataArray>", p.read_bytes(), re.S)
    assert arrays(dst) == arrays(src)
    assert b'<cvList count="1">' in dst.read_bytes() and b"<indexListOffset>0<" not in dst.read_bytes()


# ── the shift is looked for in every spectrum ────────────────────────────────

def test_a_shift_at_the_21st_spectrum_is_found(tmp_path):
    p = make(tmp_path / "s.mzML", list(range(1, 31)), first_index=0)      # index = scan - 1 throughout
    assert not mzml_rewrite.has_shifted_scan_index(p)
    text = p.read_text().replace('index="20" id="controllerType=0 controllerNumber=1 scan=21"',
                                 'index="2000" id="controllerType=0 controllerNumber=1 scan=21"')
    p.write_text(text)
    assert mzml_rewrite.has_shifted_scan_index(p)


def test_a_shift_beyond_the_first_4_mib_is_found(tmp_path):
    p = make(tmp_path / "s.mzML", [1, 2, 3], first_index=0)          # right for the first 3
    text = p.read_text()
    big = _spec(4, 5) + "\n" + "<!--" + "y" * (5 << 20) + "-->\n" + _spec(7, 3000)   # then one wrong index after 5 MiB
    p.write_text(text.replace("</spectrumList>", big + "</spectrumList>"))
    assert p.stat().st_size > (4 << 20)
    assert mzml_rewrite.has_shifted_scan_index(p)


def test_a_tag_split_across_read_chunks_is_still_judged(tmp_path):
    p = make(tmp_path / "s.mzML", [1, 2, 3, 4], first_index=0)                  # scan 4 has index 3: fine
    p2 = make(tmp_path / "s2.mzML", [1, 2, 3, 5], first_index=0)                # scan 5, index 3: shifted
    for chunk in (7, 64, 1000):
        assert not mzml_rewrite.has_shifted_scan_index(p, chunk=chunk)
        assert mzml_rewrite.has_shifted_scan_index(p2, chunk=chunk)


# ── the staged copy follows its source; a failed write leaves nothing ────────

def _link(src: Path, dst: Path) -> None:
    stepplan.do_link(stepplan.Link(str(src), str(dst), True))


def test_a_changed_source_gives_a_new_copy(tmp_path):
    src = make(tmp_path / "s.mzML", SCANS)
    dst = tmp_path / "node" / "s.mzML"
    dst.parent.mkdir()
    _link(src, dst)
    assert b"scan=25004" in dst.read_bytes()
    make(src, [30000 + k for k in range(3)])                         # the source is replaced
    _link(src, dst)
    raw = dst.read_bytes()
    assert b"scan=30002" in raw and b"scan=25004" not in raw
    assert not dst.is_symlink() and src.read_bytes().count(b'index="0"') == 1, "the source is not touched"


def test_a_source_that_turned_compliant_replaces_the_old_copy_by_a_link(tmp_path):
    src = make(tmp_path / "s.mzML", SCANS)
    dst = tmp_path / "node" / "s.mzML"
    dst.parent.mkdir()
    _link(src, dst)
    make(src, SCANS, first_index=24999)
    _link(src, dst)
    assert dst.is_symlink() and os.readlink(dst) == str(src)


def test_a_failed_write_leaves_no_part_and_no_copy(tmp_path):
    src = make(tmp_path / "s.mzML", SCANS)
    src.write_bytes(src.read_bytes()[:src.stat().st_size // 2])      # cut inside the run
    dst = tmp_path / "d.mzML"
    with pytest.raises(ValueError):
        mzml_rewrite.scan_indexed_copy(src, dst)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.mzML"]

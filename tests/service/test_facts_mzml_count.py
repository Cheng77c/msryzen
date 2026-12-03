"""mzML spectrum facts count what is in the file, not what the header declares (P4).

msconvert writes `spectrumList count=` before the first spectrum, so its
truncated output of a corrupt file still reported 57,041 spectra.
"""
from __future__ import annotations


from pathlib import Path

from topdown_agent.service.facts import compute_facts
from topdown_agent.service.hookkit import count_mz_spectra
from topdown_agent.service.specs import TOOL_SPECS

from .test_facts import v1_of

_SPECTRUM = '<spectrum index="{i}" id="scan={i}"><binaryDataArrayList/></spectrum>\n'


def _indexed(declared: int, written: int, *, indexed: int | None = None,
             bad_offset: bool = False) -> bytes:
    """A small indexedmzML with a real <indexListOffset>."""
    body = ('<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n<mzML>\n<run>\n'
            f'<spectrumList count="{declared}">\n'
            + "".join(_SPECTRUM.format(i=i) for i in range(written))
            + "</spectrumList>\n</run>\n</mzML>\n").encode()
    offsets = "".join(f'<offset idRef="scan={i}">{i}</offset>\n'
                      for i in range(written if indexed is None else indexed))
    index = (f'<indexList count="2">\n<index name="spectrum">\n{offsets}</index>\n'
             '<index name="chromatogram">\n</index>\n</indexList>\n').encode()
    offset = 7 if bad_offset else len(body)
    return body + index + f"<indexListOffset>{offset}</indexListOffset>\n</indexedmzML>\n".encode()


def _facts(path: Path) -> dict:
    return compute_facts(TOOL_SPECS["msconvert"], output_files=(str(path),),
                         input_paths=(), params={})


def test_a_closed_indexed_file_is_counted_from_its_index(tmp_path: Path) -> None:
    # Header and index disagree on purpose: the index is the one written last.
    f = tmp_path / "a.mzML"
    f.write_bytes(_indexed(declared=9, written=3, indexed=3))
    assert count_mz_spectra(f) == (3, True)
    fact = _facts(f)["spectra"]
    assert v1_of(fact) == {"files": {str(f): 3}, "count": 3}


def test_an_index_that_cannot_be_read_falls_back_to_streaming(tmp_path: Path) -> None:
    f = tmp_path / "a.mzML"
    f.write_bytes(_indexed(declared=9, written=4, bad_offset=True))
    assert count_mz_spectra(f) == (4, True)


def test_a_truncated_file_reports_complete_spectra_and_what_it_declared(tmp_path: Path) -> None:
    f = tmp_path / "day30c.mzML"
    whole = _indexed(declared=57041, written=5)
    cut = whole.index(b'<spectrum index="3"') + 40     # stops inside spectrum 3
    f.write_bytes(whole[:cut])
    assert count_mz_spectra(f) == (3, False)
    fact = _facts(f)["spectra"]
    assert fact["count"] == 3
    assert fact["truncated"] == {str(f): {"declared": 57041, "complete": 3}}


def test_a_non_indexed_closed_mzml_is_streamed(tmp_path: Path) -> None:
    f = tmp_path / "a.mzML"
    f.write_text('<?xml version="1.0"?>\n<mzML>\n<spectrumList count="2">\n'
                 + _SPECTRUM.format(i=0) + _SPECTRUM.format(i=1)
                 + "</spectrumList>\n</mzML>\n")
    assert count_mz_spectra(f) == (2, True)
    assert "truncated" not in _facts(f)["spectra"]


def test_streaming_does_not_double_count_a_tag_split_across_chunks(tmp_path: Path) -> None:
    from topdown_agent.service.hookkit import _count_tag
    f = tmp_path / "a.mzML"
    f.write_bytes(b"x" * 5 + b"</spectrum>" + b"y" * 3 + b"</spectrum>")
    for chunk in range(1, 30):
        assert _count_tag(f, b"</spectrum>", chunk=chunk) == 2


def test_mzxml_counts_closed_scans(tmp_path: Path) -> None:
    f = tmp_path / "a.mzXML"
    f.write_text('<?xml version="1.0"?>\n<mzXML>\n<msRun scanCount="3">\n'
                 '<scan num="1"><peaks/></scan>\n<scan num="2"><peaks/></scan>\n'
                 "</msRun>\n</mzXML>\n")
    assert count_mz_spectra(f) == (2, True)

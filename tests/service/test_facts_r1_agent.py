"""R1-AGENT 事实层：给模型用户所问口径的数，而不是让它从别的数里猜或抄写。

依据 R1 第 1 轮：it-add-sample r3 把 percolator 的 target_psms.tsv 行数（91，全是靶标、
q 值都大于 0.01）说成「通过 1% 筛选」；tmt-v2 r1/r3 把逐通道有值数抄错、映射错；
wrongfasta-v2 只有「159 个命中」，没有分母，也看不到库头。
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

_PERC_HEAD = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"


_ABUNDANCE = (
    "Index\tNumberPSM\tReferenceIntensity\tsample_01\tsample_02\tsample_03\n"
    "P1\t1\t10.0\t11.0\tNA\t12.0\n"
    "P2\t1\t10.0\t11.5\tNA\t\n"
    "P3\t1\t10.0\t11.5\t13.0\tnull\n")


# --- fix round 1 -----------------------------------------------------------


_MZML = ('<mzML><run><spectrumList count="{n}">{body}</spectrumList></run></mzML>')


def _spec(level: int, order: str = "a") -> str:
    if order == "a":
        cv = f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{level}"/>'
    else:
        cv = f'<cvParam value="{level}" name="ms level" accession="MS:1000511" cvRef="MS"/>'
    return f'<spectrum index="0"><cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>{cv}</spectrum>'


def _searched(mz: Path) -> dict:
    return compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(),
                         input_paths=(str(mz),), params={})["input_spectra"]


def test_input_spectra_counts_only_ms2_in_mzml(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzML"
    body = _spec(1) + _spec(2) + _spec(2, "b") + _spec(1, "b") + _spec(3)
    mz.write_text(_MZML.format(n=5, body=body))
    got = _searched(mz)
    assert got["count"] == 2 and got["ms_level"] == 2 and got["files"] == {str(mz): 2}


def test_input_spectra_counts_only_ms2_in_mzxml(tmp_path: Path) -> None:
    mz = tmp_path / "s.mzXML"
    mz.write_text('<msRun scanCount="3"><scan num="1" msLevel="1"></scan>'
                  '<scan num="2" msLevel="2"><scan num="3" msLevel="2"></scan></scan></msRun>')
    assert _searched(mz)["count"] == 2


def test_input_spectra_ms_level_scan_survives_chunk_boundaries(tmp_path: Path, monkeypatch) -> None:
    from topdown_agent.service import facts

    monkeypatch.setattr(facts, "_MS_SCAN_CHUNK", 37)
    mz = tmp_path / "s.mzML"
    mz.write_text(_MZML.format(n=40, body="".join(_spec(1 + i % 2) for i in range(40))))
    assert _searched(mz)["count"] == 20


def test_input_spectra_reads_xml_attributes_in_any_legal_spelling(tmp_path: Path) -> None:
    mzml = tmp_path / "q.mzML"
    mzml.write_text(_MZML.format(n=4, body=(
        "<spectrum><cvParam accession='MS:1000511' name='ms level' value='2'/></spectrum>"
        '<spectrum><cvParam cvRef="MS" name = "ms level" value = "2" /></spectrum>'
        "<spectrum><cvParam accession = 'MS:1000511' value\n=\n'1'/></spectrum>"
        "<spectrum><cvParam name='ms level' value='2'/></spectrum>")))
    assert _searched(mzml)["count"] == 3
    mzx = tmp_path / "q.mzXML"
    mzx.write_text("<msRun><scan num='1' msLevel='2'></scan><scan num='2' msLevel = \"2\"></scan>"
                   "<scan num='3' msLevel = '1'></scan><scan\nnum='4'\nmsLevel\n=\n'2'></scan></msRun>")
    assert _searched(mzx)["count"] == 3

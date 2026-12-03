"""What a step quietly did to its input is a fact the reader is told (G5 FIX-P3).

philosopher-database rewrote 3 header lines of the user's library (r0-single-database), and
FlashDeconv wrote 125 deconvoluted MS2 spectra for 342 input scans (b4-compare-deconv): both ran
COMPLETED with nothing saying so. The tools behave as before; the run's facts and its end
notice now carry the numbers.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

_MS2 = ('<spectrum index="{i}"><cvParam cvRef="MS" accession="MS:1000511" name="ms level" '
        'value="2"/></spectrum>\n')


def _mzml(path: Path, ms2: int) -> Path:
    path.write_text("<mzML><run><spectrumList>\n"
                    + "".join(_MS2.format(i=i) for i in range(ms2))
                    + "</spectrumList></run></mzML>\n")
    return path


def _database_facts(tmp_path: Path, src: str, out: str) -> dict:
    lib = tmp_path / "lib.fasta"
    lib.write_text(src)
    prod = tmp_path / "out"
    prod.mkdir()
    (prod / "lib-decoys-contam.fas").write_text(out)
    return compute_facts(TOOL_SPECS["philosopher-database"],
                         output_files=claim_outputs(TOOL_SPECS["philosopher-database"], prod),
                         input_paths=(str(lib),), params={})


def test_rewritten_library_headers_are_counted(tmp_path: Path) -> None:
    f = _database_facts(
        tmp_path,
        ">sp|P1|A_HUMAN Alpha\nPEP\n>sp|P02769|ALBU_BOVIN Serum albumin\nSEQ\n>sp|P3|C_HUMAN Gamma\nTIDE\n",
        ">sp|P1|A_HUMAN Alpha\nPEP\n>sp|P02769|ALBU_BOVIN Albumin\nSEQ\n>sp|P3|C_HUMAN Gamma\nTIDE\n"
        ">rev_sp|P1|A_HUMAN Alpha\nPEP\n")
    h = f["fasta"]["input_headers"]
    assert (h["input_records"], h["verbatim"], h["rewritten"]) == (3, 2, 1)
    assert h["examples"] == [{"before": "sp|P02769|ALBU_BOVIN Serum albumin",
                              "after": "sp|P02769|ALBU_BOVIN Albumin"}]


def test_untouched_library_reports_no_rewrite(tmp_path: Path) -> None:
    fa = ">sp|P1|A_HUMAN Alpha\nPEP\n"
    h = _database_facts(tmp_path, fa, fa + ">rev_sp|P1|A_HUMAN Alpha\nPEP\n")["fasta"]["input_headers"]
    assert (h["verbatim"], h["rewritten"]) == (1, 0)


@pytest.mark.parametrize("tool", ["flashdeconv", "topfd"])
def test_deconvolution_that_dropped_spectra_says_how_many(tmp_path: Path, tool: str) -> None:
    mz = _mzml(tmp_path / "s.mzML", 342)
    out = tmp_path / "o"
    out.mkdir()
    (out / "s_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 125)
    f = compute_facts(TOOL_SPECS[tool], output_files=claim_outputs(TOOL_SPECS[tool], out),
                      input_paths=(str(mz),), params={})
    assert f["spectra"]["count"] == 125
    assert f["spectra"]["of_input_ms2"] == {"input": 342, "output": 125, "without_output": 217,
                                            "basis": f["spectra"]["of_input_ms2"]["basis"]}
    # the denominator of the identification rate is still the search's own input
    assert "input_spectra" not in f


def test_deconvolution_that_kept_every_spectrum_adds_nothing_alarming(tmp_path: Path) -> None:
    mz = _mzml(tmp_path / "s.mzML", 3)
    out = tmp_path / "o"
    out.mkdir()
    (out / "s_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 3)
    f = compute_facts(TOOL_SPECS["flashdeconv"], output_files=claim_outputs(TOOL_SPECS["flashdeconv"], out),
                      input_paths=(str(mz),), params={})
    assert f["spectra"]["of_input_ms2"]["without_output"] == 0


def _node(tmp: Path, facts: dict) -> SimpleNamespace:
    from topdown_agent.runtime.run_records import run_dir
    import json

    d = tmp / "node"
    rd = run_dir(d)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id="n1", output_dir=str(d), tool="x", status="COMPLETED")


def test_the_end_notice_names_what_was_rewritten_and_what_was_dropped(tmp_path: Path) -> None:
    from topdown_agent.agent.tools._shared import input_changes_note

    node = _node(tmp_path, {
        "fasta": {"input_headers": {"input_records": 4499, "verbatim": 4496, "rewritten": 3,
                                    "examples": []}},
        "spectra": {"count": 125, "of_input_ms2": {"input": 342, "output": 125, "without_output": 217}}})
    note = asyncio.run(input_changes_note([node], None))
    assert "3 of the 4499" in note and "217 of the 342" in note
    clean = _node(tmp_path / "c", {"fasta": {"input_headers": {"input_records": 5, "verbatim": 5,
                                                              "rewritten": 0}}})
    assert asyncio.run(input_changes_note([clean], None)) == ""

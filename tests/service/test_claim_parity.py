"""每个 in-tree 工具的健康输出目录，都必须被声明的 outputs 模式认领并判为成功。

原本这里还要对照 validate_output 回调（B1b Task 2 的平价检查）。B1c 删掉回调后
只剩框架自己这一侧：CASES 仍是各工具当初喂给回调的那份健康目录，现在用来钉住
"按声明认领得到的产物非空，且判定为 completed"。

空目录一侧的判定由 tests/service/test_judgement_baseline.py 逐工具钉住。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from topdown_agent.service.claiming import claim_outputs, judge
from topdown_agent.service.specs import TOOL_SPECS


def _w(path: Path, text: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text)


def _blocks(n: int) -> str:
    return "BEGIN IONS\nID=0\nEND IONS\n" * n


def _mzml(spectra: int) -> str:
    # Real spectrum elements, not just a declared count: the spectra fact counts
    # what the file holds (P4), and a header alone is what a truncated file has.
    return ('<?xml version="1.0"?><indexedmzML><mzML><run>'
            f'<spectrumList count="{spectra}" defaultDataProcessingRef="dp">'
            + '<spectrum index="0"></spectrum>' * spectra
            + "</spectrumList></run></mzML></indexedmzML>")


_PEPXML = "<msms_pipeline_analysis>\n<spectrum_query/><spectrum_query/>\n</msms_pipeline_analysis>\n"
_TOPPIC_HEADER = "Data file name\tPrsm ID\tProtein accession\tE-value\n"

# tool -> (write a healthy output dir, then return (params-or-None, inputs)).
# params None means "every declared default", as the tools' own tests use.
Case = Callable[[Path, Path], tuple[dict | None, tuple[Path, ...]]]


def _maxquant(out: Path, tmp: Path):
    _w(out / "combined/txt/proteinGroups.txt", "Protein IDs\tPeptides\n" + "P1\t3\n" * 5)
    _w(out / "combined/txt/evidence.txt", "Sequence\tType\n" + "PEPTIDE\tMULTI\n" * 7)
    return {}, ()


def _msconvert(out: Path, tmp: Path):
    _w(out / "sample.mzML", _mzml(123))
    return None, ()


def _topfd(out: Path, tmp: Path):
    _w(out / "s_ms1.msalign", _blocks(2))
    _w(out / "s_ms2.msalign", _blocks(2))
    _w(out / "s_ms1.feature", "feat1\n")
    _w(out / "s_ms2.feature", "feat2\n")
    return None, (tmp / "s.mzML",)


def _toppic(out: Path, tmp: Path):
    _w(out / "s_toppic_prsm.tsv", _TOPPIC_HEADER + "s.msalign\t0\tP1\t0.001\ns.msalign\t1\tP2\t0.002\n")
    _w(out / "s_toppic_proteoform.tsv", _TOPPIC_HEADER + "s.msalign\t0\tP1\t0.001\n")
    _w(out / "s_toppic_proteoform_single.tsv", _TOPPIC_HEADER + "s.msalign\t0\tP1\t0.001\n")
    return None, (tmp / "s.msalign", tmp / "db.fasta")


def _flashdeconv(out: Path, tmp: Path):
    _w(out / "s.tsv", "FeatureIndex\theader\n1\trow\n")
    _w(out / "s_ms1.msalign", _blocks(1))
    _w(out / "s_ms2.msalign", _blocks(2))
    _w(out / "s_ms1.feature", "f\n")
    _w(out / "s_ms2.feature", "f\n")
    return {}, (tmp / "s.mzML",)


def _pbfgen(out: Path, tmp: Path):
    _w(out / "s.pbf", b"PBF\x00data")
    return None, (tmp / "s.mzML",)


def _promex(out: Path, tmp: Path):
    _w(out / "s.ms1ft", "FeatureID\tMonoMass\n1\t1000\n2\t2000\n3\t3000\n")
    return None, (tmp / "s.pbf",)


def _mspathfindert(out: Path, tmp: Path):
    _w(out / "s_IcTarget.tsv", "Scan\tProteinName\n1\tP1\n2\tP2\n3\tP3\n")
    _w(out / "s_IcDecoy.tsv", "Scan\tProteinName\n1\tXXX_P1\n")
    _w(out / "s_IcTda.tsv", "Scan\tProteinName\n1\tP1\n2\tP2\n")
    _w(out / "s.mzid", "<MzIdentML/>")
    return None, (tmp / "s.pbf",)


def _msfragger_closed(out: Path, tmp: Path):
    _w(out / "s.mzML", "")
    _w(out / "s.pepXML", "<msms_pipeline_analysis></msms_pipeline_analysis>")
    return None, (out / "s.mzML",)


def _crystalc(out: Path, tmp: Path):
    _w(out / "s_c.pepXML", "<x>\n<spectrum_query/>\n<spectrum_query/>\n</x>\n")
    return None, (tmp / "s.pepXML",)


def _percolator(out: Path, tmp: Path):
    _w(out / "target_psms.tsv", "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
       "x\t1.0\t0.001\t0.01\tK.A.R\tP1\ny\t0.5\t0.002\t0.02\tK.B.R\tP2\n")
    _w(out / "decoy_psms.tsv", "PSMId\tscore\nz\t0.1\n")
    return None, (tmp / "in.pin",)


def _percolator_to_pepxml(out: Path, tmp: Path):
    _w(out / "interact-s.pep.xml", _PEPXML)
    return None, (tmp / "s.pepXML",)


def _philosopher_database(out: Path, tmp: Path):
    _w(out / "2026-05-12-decoys-mydb.fas", ">x\nM\n>rev_x\nM\n")
    return None, (tmp / "in.fasta",)


def _peptideprophet(out: Path, tmp: Path):
    _w(out / "interact-PXD.pep.xml", _PEPXML)
    return None, (out / "search.pepXML",)


def _ptmprophet(out: Path, tmp: Path):
    _w(out / "interact-S.mod.pep.xml", "<x>\n<spectrum_query/>\n<spectrum_query/>\n</x>\n")
    return None, (tmp / "interact-S.pep.xml",)


def _philosopher_report(out: Path, tmp: Path):
    for name in ("psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv"):
        _w(out / name, "header\nrow1\nrow2\n")
    return None, (tmp / "interact-PXD.pep.xml",)


def _freequant(out: Path, tmp: Path):
    _w(out / "psm.tsv", "Spectrum\tPeptide\tIntensity\ns0\tPEPTIDE\t1000.0\ns1\tPEPTIDE\t0\n"
                        "s2\tPEPTIDE\t2500.5\n")
    _w(out / "peptide.tsv", "Peptide\n")
    return {}, ()


def _labelquant(out: Path, tmp: Path):
    _w(out / "psm.tsv", "Spectrum\tPeptide\t126\t127N\ns1\tPEPTIDE\t10\t20\n")
    return {}, ()


def _abacus(out: Path, tmp: Path):
    _w(out / "combined_protein.tsv", "Protein\nA\nB\n")
    return None, ()


def _ionquant(out: Path, tmp: Path):
    for name in ("combined_ion.tsv", "combined_peptide.tsv", "combined_protein.tsv",
                 "combined_modified_peptide.tsv"):
        _w(out / name, "header\nrow\nrow\n")
    return None, (tmp / "in.mzML",)


def _ptmshepherd(out: Path, tmp: Path):
    for name in ("global.modsummary.tsv", "global.peakpicking.tsv", "global.profile.tsv"):
        _w(out / name, "PeakApex\tPSMs\n79.9663\t120\n")
    return None, ()


def _diann(out: Path, tmp: Path):
    _w(out / "report.tsv", "h\nrow1\nrow2\nrow3\n")
    for name in ("report.pg_matrix.tsv", "report.pr_matrix.tsv", "report.stats.tsv"):
        _w(out / name, "h\n")
    return None, ()


def _diaumpire(out: Path, tmp: Path):
    for tier, n in (("Q1", 900), ("Q2", 400), ("Q3", 120)):
        _w(out / f"s_{tier}.mzML", _mzml(n))
    return None, (tmp / "s.mzML",)


def _diatracer(out: Path, tmp: Path):
    _w(out / "s_diatracer.mzML", _mzml(1200))
    return None, (tmp / "s.d",)


def _tmtintegrator(out: Path, tmp: Path):
    for name in ("abundance_protein_None.tsv", "ratio_protein_None.tsv", "abundance_gene_MC.tsv"):
        _w(out / name, "Index\t126\t127N\nP62988\t1.0\t0.9\n")
    return None, ()


def _opair(out: Path, tmp: Path):
    _w(out / "psm.tsv", "PSMId\n")
    return None, ()


def _easypqp(out: Path, tmp: Path):
    _w(out / "library.tsv", "ModifiedPeptideSequence\tPrecursorMz\tProductMz\tLibraryIntensity\t"
                            "FragmentType\tFragmentCharge\tFragmentSeriesNumber\n"
                            "PEPTIDER\t500.1\t245.2\t1000\ty\t1\t2\n")
    return None, ()


def _msbooster(out: Path, tmp: Path):
    _w(out / "s_edited.pin", "SpecId\tLabel\tunweighted_spectral_entropy\n")
    return None, (tmp / "s.pin", tmp / "s.mzML", tmp / "fragger.params")


def _iprophet(out: Path, tmp: Path):
    _w(out / "interact.iproph.pep.xml", _PEPXML)
    return None, (tmp / "interact-a.pep.xml", tmp / "interact-b.pep.xml")


def _proteinprophet(out: Path, tmp: Path):
    _w(out / "combined.prot.xml",
       '<protein_summary>\n<protein name="X"/>\n<protein name="Y"/>\n</protein_summary>\n')
    return None, (tmp / "interact.pep.xml",)


CASES: dict[str, Case] = {
    "maxquant": _maxquant, "msconvert": _msconvert, "topfd": _topfd, "toppic": _toppic,
    "flashdeconv": _flashdeconv, "pbfgen": _pbfgen, "promex": _promex,
    "mspathfindert": _mspathfindert, "msfragger-closed": _msfragger_closed,
    "crystalc": _crystalc, "percolator": _percolator,
    "percolator-to-pepxml": _percolator_to_pepxml,
    "philosopher-database": _philosopher_database, "peptideprophet": _peptideprophet,
    "ptmprophet": _ptmprophet, "philosopher-report": _philosopher_report,
    "freequant": _freequant, "labelquant": _labelquant, "abacus": _abacus,
    "ionquant": _ionquant, "ptmshepherd": _ptmshepherd, "diann": _diann,
    "diaumpire": _diaumpire, "diatracer": _diatracer, "tmtintegrator": _tmtintegrator,
    "opair": _opair, "easypqp": _easypqp, "msbooster": _msbooster, "iprophet": _iprophet,
    "proteinprophet": _proteinprophet,
}

def test_every_in_tree_tool_has_a_case() -> None:
    assert set(CASES) == {n for n, s in TOOL_SPECS.items() if s.origin == "builtin" and not s.invocation}


@pytest.mark.parametrize("tool", sorted(CASES))
def test_healthy_output_is_claimed_and_judged_completed(tool: str, tmp_path: Path) -> None:
    spec = TOOL_SPECS[tool]
    out = tmp_path / "out"
    out.mkdir()
    CASES[tool](out, tmp_path)
    claimed = claim_outputs(spec, out)
    assert claimed, f"{tool}：健康输出目录没有任何产物被声明的模式认领"
    assert judge(spec, 0, claimed, out).status == "completed"


def test_peptideprophet_combine_true_claims_interact_pep_xml(tmp_path: Path) -> None:
    """Default combine=true with output_prefix='interact' writes interact.pep.xml."""
    spec = TOOL_SPECS["peptideprophet"]
    out = tmp_path / "out"
    out.mkdir()
    _w(out / "interact.pep.xml", _PEPXML)
    claimed = claim_outputs(spec, out)
    assert [Path(p).name for p in claimed] == ["interact.pep.xml"]
    assert judge(spec, 0, claimed, out).status == "completed"


def test_peptideprophet_combine_false_claims_per_run_interact_pep_xml(tmp_path: Path) -> None:
    """combine=false writes one interact-<run>.pep.xml per input run."""
    spec = TOOL_SPECS["peptideprophet"]
    out = tmp_path / "out"
    out.mkdir()
    _w(out / "interact-run1.pep.xml", _PEPXML)
    _w(out / "interact-run2.pep.xml", _PEPXML)
    claimed = claim_outputs(spec, out)
    assert sorted(Path(p).name for p in claimed) == ["interact-run1.pep.xml", "interact-run2.pep.xml"]
    assert judge(spec, 0, claimed, out).status == "completed"

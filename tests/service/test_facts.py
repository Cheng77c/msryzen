"""Result facts are numbers computed mechanically, never a verdict (design §10.2, C11)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]

#: Keys facts v2 adds to a fact; the v1 keys beside them are pinned exactly as they were.
V2_KEYS = ("coverage", "basis", "source")


def v1_of(fact: dict) -> dict:
    return {k: v for k, v in fact.items() if k not in V2_KEYS}


def _outputs(tool: str, out: Path) -> tuple[str, ...]:
    from topdown_agent.service.claiming import claim_outputs
    return claim_outputs(TOOL_SPECS[tool], out)


_BLOCK = "BEGIN IONS\nID=0\nEND IONS\n"


def test_deconvolution_spectra_and_features(tmp_path: Path) -> None:
    for tool in ("topfd", "flashdeconv"):
        out = tmp_path / tool
        out.mkdir()
        (out / "s_ms1.msalign").write_text(_BLOCK * 5)
        (out / "s_ms2.msalign").write_text(_BLOCK * 3)
        (out / "s_ms1.feature").write_text("ID\tMass\n1\t1000\n2\t2000\n")
        (out / "s_ms2.feature").write_text("Spec_ID\tFeature\n1\t1\n2\t1\n3\t2\n4\t2\n")
        f = compute_facts(TOOL_SPECS[tool], output_files=_outputs(tool, out), input_paths=(), params={})
        assert f["facts_status"] == "ok", tool
        assert f["spectra"]["count"] == 3 and f["spectra"]["file"].endswith("s_ms2.msalign"), tool
        assert f["features"]["count"] == 2 and f["features"]["file"].endswith("s_ms1.feature"), tool


# ── 25 个工具的结果事实（轨道 debt-facts，交付说明 §4.2 的缺口） ──────────
#
# 样例用 test_claim_parity 的 CASES：那正是每个工具当初喂给 validate_output 回调
# 的健康输出目录，所以这里钉住的数字就是回调自己算出来的那些数字（C11）。
# 形如 `{事实名: (count, 计入的文件数)}`；FASTA 与非计数字段各自单测。

from .test_claim_parity import CASES  # noqa: E402


def _case_facts(tool: str, tmp_path: Path, params: dict | None = None) -> dict:
    out = tmp_path / "out"
    out.mkdir()
    CASES[tool](out, tmp_path)
    spec = TOOL_SPECS[tool]
    return compute_facts(spec, output_files=_outputs(tool, out), input_paths=(),
                         params=params or {})


def _counted(facts: dict) -> dict[str, tuple[int, int]]:
    return {k: (v["count"], len(v["files"])) for k, v in facts.items()
            if isinstance(v, dict) and "files" in v}


_PEPXML_CASE_FACTS: dict[str, dict[str, tuple[int, int]]] = {
    # msfragger 的健康目录写的是一个空 <msms_pipeline_analysis>：0 也是事实。
    "msfragger-closed": {"psm": (0, 1)},
    "crystalc": {"psm": (2, 1)},
    "peptideprophet": {"psm": (2, 1)},
    "iprophet": {"psm": (2, 1)},
    "percolator-to-pepxml": {"psm": (2, 1)},
    "ptmprophet": {"psm": (2, 1)},
}


@pytest.mark.parametrize("tool", sorted(_PEPXML_CASE_FACTS))
def test_pepxml_family_counts_spectrum_queries(tool: str, tmp_path: Path) -> None:
    facts = _case_facts(tool, tmp_path)
    assert facts["facts_status"] == "ok", tool
    assert _counted(facts) == _PEPXML_CASE_FACTS[tool], tool


_REPORT_CASE_FACTS: dict[str, dict[str, tuple[int, int]]] = {
    "proteinprophet": {"proteins": (2, 1)},
    "philosopher-report": {"psm": (2, 1), "peptides": (2, 1), "proteins": (2, 1)},
    # 健康目录只写了 combined_protein.tsv：没有的表不报数，事实项直接缺席。
    "abacus": {"proteins": (2, 1)},
}


@pytest.mark.parametrize("tool", sorted(_REPORT_CASE_FACTS))
def test_protein_and_report_family_counts(tool: str, tmp_path: Path) -> None:
    facts = _case_facts(tool, tmp_path)
    assert facts["facts_status"] == "ok", tool
    assert _counted(facts) == _REPORT_CASE_FACTS[tool], tool


_QUANT_CASE_FACTS: dict[str, dict[str, tuple[int, int]]] = {
    "ionquant": {"ions": (2, 1)},
    "freequant": {"psm": (3, 1)},
    "labelquant": {"psm": (1, 1)},
    # ratio_*.tsv 不是丰度表（类型 tsv），只有两张 abundance_* 计入。
    "tmtintegrator": {"abundance": (2, 2)},
    "ptmshepherd": {"reports": (3, 3)},
}


@pytest.mark.parametrize("tool", sorted(_QUANT_CASE_FACTS))
def test_quantification_family_counts(tool: str, tmp_path: Path) -> None:
    facts = _case_facts(tool, tmp_path)
    assert facts["facts_status"] == "ok", tool
    assert _counted(facts) == _QUANT_CASE_FACTS[tool], tool


_DIA_CASE_FACTS: dict[str, dict[str, tuple[int, int]]] = {
    # 健康目录的 report.pg_matrix.tsv 只有表头：0 个蛋白组也是事实。
    "diann": {"precursors": (3, 1), "protein_groups": (0, 1)},
    "diatracer": {"spectra": (1200, 1)},
    "diaumpire": {"spectra": (1420, 3)},
    "easypqp": {"transitions": (1, 1)},
    # 健康目录的 *_edited.pin 只有表头：0 也是事实。
    "msbooster": {"psm": (0, 1)},
}


@pytest.mark.parametrize("tool", sorted(_DIA_CASE_FACTS))
def test_dia_and_library_family_counts(tool: str, tmp_path: Path) -> None:
    facts = _case_facts(tool, tmp_path)
    assert facts["facts_status"] == "ok", tool
    assert _counted(facts) == _DIA_CASE_FACTS[tool], tool


_OTHER_CASE_FACTS: dict[str, dict[str, tuple[int, int]]] = {
    "msconvert": {"spectra": (123, 1)},
    "maxquant": {"protein_groups": (5, 1), "peptides": (7, 1)},
    # 健康目录的 psm.tsv 只有表头：定位到 0 条 O-糖 PSM 是合法结果。
    "opair": {"psm": (0, 1)},
    "percolator": {"psm": (2, 1)},
}


@pytest.mark.parametrize("tool", sorted(_OTHER_CASE_FACTS))
def test_conversion_and_remaining_tools_count(tool: str, tmp_path: Path) -> None:
    facts = _case_facts(tool, tmp_path, {"only_psms": True} if tool == "percolator" else None)
    assert facts["facts_status"] == "ok", tool
    assert _counted(facts) == _OTHER_CASE_FACTS[tool], tool


# ── 事实带口径（AG-2 / A-ERR-1 I2）：计数是在什么筛选下数的 ──────────────────

def test_pepxml_counts_declare_they_are_all_hits(tmp_path: Path) -> None:
    for tool in ("msfragger-closed", "peptideprophet", "crystalc", "iprophet",
                 "percolator-to-pepxml", "ptmprophet"):
        d = tmp_path / tool
        d.mkdir()
        facts = _case_facts(tool, d)
        assert facts["psm"]["scope"] == "all_hits", tool
        assert "fdr" not in facts["psm"], tool

"""Result facts are numbers computed mechanically, never a verdict (design §10.2, C11)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]

#: Keys facts v2 adds to a fact; the v1 keys beside them are pinned exactly as they were.
V2_KEYS = ("coverage", "basis", "source")


def v1_of(fact: dict) -> dict:
    return {k: v for k, v in fact.items() if k not in V2_KEYS}


def test_sage_example_psm_counts() -> None:
    # The example is a stratified sample of the real run: all 331 decoys + the first 300 targets.
    out = REPO / "topdown_agent/service/tooldefs/sage/example/results.sage.tsv"
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(out),), input_paths=(), params={})
    assert f["facts_status"] == "ok"
    assert (f["psm"]["rows"], f["psm"]["target"], f["psm"]["decoy"], f["psm"]["target_at_q"]) == (631, 300, 331, 300)
    assert f["psm"]["q_in_range"] is True


def test_toppic_counts_its_own_prsm_table(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    prsm = tmp_path / "x_toppic_prsm.tsv"
    shutil.copy(src, prsm)
    f = compute_facts(TOOL_SPECS["toppic"], output_files=(str(prsm),), input_paths=(), params={})
    assert f["identifications"]["count"] == 14 and f["identifications"]["proteins"] == 4


def test_database_decoy_fact(tmp_path: Path) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text(">sp|P1|A\nPEPTIDE\n>rev_sp|P1|A\nEDITPEP\n")
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(fa),),
                      params={"decoy_prefix": "rev_"})
    assert f["database"]["has_decoys"] is True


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


def test_zero_spectra_is_a_fact_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "s_ms2.msalign").write_text("")
    f = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["spectra"]["count"] == 0


def test_promex_features_are_ms1ft_rows(tmp_path: Path) -> None:
    (tmp_path / "s.ms1ft").write_text("FeatureID\tMonoMass\n1\t1000\n2\t2000\n3\t3000\n")
    f = compute_facts(TOOL_SPECS["promex"], output_files=_outputs("promex", tmp_path), input_paths=(), params={})
    assert f["features"]["count"] == 3


def test_toppic_proteoforms_counted_from_the_proteoform_table(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform.tsv").write_text(
        header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\nx\t3\tP3\nx\t4\tP3\n")
    (tmp_path / "x_toppic_proteoform_single.tsv").write_text(header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\n")
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path), input_paths=(), params={})
    assert f["identifications"]["count"] == 14 and f["identifications"]["proteins"] == 4
    assert f["identifications"]["file"].endswith("x_toppic_prsm.tsv")
    assert "_toppic_prsm.tsv" in f["identifications"]["basis"]
    assert f["proteoforms"]["count"] == 3 and f["proteoforms"]["proteins"] == 2
    assert f["proteoforms"]["file"].endswith("x_toppic_proteoform_single.tsv")
    assert "_toppic_proteoform_single.tsv" in f["proteoforms"]["basis"]
    assert "蛋白形式" in f["proteoforms"]["basis"]


def test_toppic_legacy_without_single_omits_proteoforms(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform.tsv").write_text(header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\n")
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["identifications"]["count"] == 14
    assert "proteoforms" not in f


def test_mspathfindert_identifications_come_from_the_target_table(tmp_path: Path) -> None:
    # _IcDecoy.tsv sorts first and shares the ic_tsv type: the count must still be the target's.
    (tmp_path / "s_IcDecoy.tsv").write_text("Scan\tProteinName\n1\tXXX_P1\n")
    (tmp_path / "s_IcTarget.tsv").write_text("Scan\tProteinName\n1\tP1\n2\tP1\n3\tP2\n")
    (tmp_path / "s_IcTda.tsv").write_text("Scan\tProteinName\n1\tP1\n")
    f = compute_facts(TOOL_SPECS["mspathfindert"], output_files=_outputs("mspathfindert", tmp_path),
                      input_paths=(), params={})
    assert f["identifications"]["file"].endswith("s_IcTarget.tsv")
    assert "_IcTarget.tsv" in f["identifications"]["basis"]
    assert (f["identifications"]["count"], f["identifications"]["proteins"]) == (3, 2)


def test_identifications_basis_comes_from_tool_yaml_with_generic_fallback(tmp_path: Path) -> None:
    from dataclasses import replace
    from topdown_agent.service.declarative import contract_facts

    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform_single.tsv").write_text(header + "x\t0\tP1\n")
    out = _outputs("toppic", tmp_path)
    default_pf = compute_facts(TOOL_SPECS["toppic"], output_files=out, input_paths=(), params={})["proteoforms"]
    assert default_pf["basis"] == TOOL_SPECS["toppic"].facts["proteoforms"]["basis"]
    custom = replace(TOOL_SPECS["toppic"], facts={
        **TOOL_SPECS["toppic"].facts,
        "proteoforms": {**TOOL_SPECS["toppic"].facts["proteoforms"], "basis": "custom yaml basis"},
    })
    got_custom = compute_facts(custom, output_files=out, input_paths=(), params={})
    assert got_custom["proteoforms"]["basis"] == "custom yaml basis"
    no_basis_conf = {k: v for k, v in TOOL_SPECS["toppic"].facts["proteoforms"].items() if k != "basis"}
    no_basis = replace(TOOL_SPECS["toppic"], facts={**TOOL_SPECS["toppic"].facts, "proteoforms": no_basis_conf})
    got = compute_facts(no_basis, output_files=out, input_paths=(), params={})
    assert got["proteoforms"]["basis"].startswith("各匹配表的数据行数（不含表头与空行）")
    declared = contract_facts({"contract": {"facts": {
        "identifications": {"output_type": "ic_tsv", "parser": "ic_tsv",
                            "pattern": "*_IcTarget.tsv", "basis": "custom"}
    }}})
    assert declared["identifications"]["basis"] == "custom"


def test_database_passed_as_a_param_is_a_fact_too(tmp_path: Path) -> None:
    # msfragger takes its FASTA through database_path, never through input_paths.
    fa = tmp_path / "db.fas"
    fa.write_text(">sp|P1|A\nPEPTIDE\n>rev_sp|P1|A\nEDITPEP\n")
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(),
                      params={"database_path": str(fa), "decoy_prefix": "rev_"})
    assert v1_of(f["database"]) == {"file": str(fa), "has_decoys": True, "decoy_prefix": "rev_",
                             "records": 2, "header_examples": ["sp|P1|A", "rev_sp|P1|A"]}


def test_decoy_database_fasta_fact_counts_records_targets_and_decoys() -> None:
    """契约检查退役后，decoy-database 的数字改由 fasta 事实给出（C11）。

    示例库是该 toolpack 自带的冒烟输出：8 条 target + 8 条 DECOY_ 前缀的 decoy。
    """
    out = REPO / "topdown_agent/service/tooldefs/decoy-database/example/input_target_decoy.fasta"
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "DECOY_", "decoy_string_position": "prefix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (16, 8, 8)
    assert f["fasta"]["decoy_tag"] == "DECOY_"
    assert f["fasta"]["decoy_position"] == "prefix"


def test_a_target_only_database_is_a_fact_not_an_error(tmp_path: Path) -> None:
    """纯 target 库：decoy 数为 0。这是一个数字，不报错、更不判失败——
    `fasta.decoys_present` 从前在这里硬失败，C11 把判断交给大模型。"""
    out = tmp_path / "db_target_decoy.fasta"
    out.write_text(">P1\nPEPTIDE\n>P2\nMSEQ\n")
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "DECOY_", "decoy_string_position": "prefix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (2, 2, 0)


def test_suffix_tagged_decoys_are_counted_too(tmp_path: Path) -> None:
    """decoy_string_position=suffix：前缀式与后缀式两种写法都要认。"""
    out = tmp_path / "db_target_decoy.fasta"
    out.write_text(">P1\nPEPTIDE\n>P1_rev\nEDITPEP\n>P2\nMSEQ\n>P2_rev\nQESM\n")
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "_rev", "decoy_string_position": "suffix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (4, 2, 2)
    assert f["fasta"]["decoy_position"] == "suffix"


def test_facts_never_raise(tmp_path: Path) -> None:
    junk = tmp_path / "results.sage.tsv"
    junk.write_bytes(b"\x00\x01not a table")
    f = compute_facts(TOOL_SPECS["sage"], output_files=(str(junk),), input_paths=(), params={})
    # Junk bytes carry no q-value column: the psm item fails, is recorded, and is omitted.
    assert f["facts_status"].startswith("error:")
    assert "psm" not in f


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


def test_a_dia_search_sums_every_rank_pepxml(tmp_path: Path) -> None:
    """DIA 把各 rank 写成独立 pepXML；原回调把它们加总，事实层也必须加总，
    只数第一个会把 ranks 2..N 的 PSM 丢掉。"""
    one = "<x>\n" + "<spectrum_query/>\n" * 3 + "</x>\n"
    (tmp_path / "interact-s_rank1.pep.xml").write_text(one)
    (tmp_path / "interact-s_rank2.pep.xml").write_text("<x>\n<spectrum_query/>\n</x>\n")
    facts = compute_facts(TOOL_SPECS["percolator-to-pepxml"],
                          output_files=_outputs("percolator-to-pepxml", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 4 and len(facts["psm"]["files"]) == 2


def test_msfragger_counts_only_its_pepxml_not_the_pin(tmp_path: Path) -> None:
    (tmp_path / "s.pepXML").write_text("<x>\n<spectrum_query/>\n<spectrum_query/>\n</x>\n")
    (tmp_path / "s.pin").write_text("SpecId\tLabel\na\t1\n")
    (tmp_path / "fragger.params").write_text("database_name = db.fas\n")
    facts = compute_facts(TOOL_SPECS["msfragger-closed"],
                          output_files=_outputs("msfragger-closed", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 2
    assert [Path(f).name for f in facts["psm"]["files"]] == ["s.pepXML"]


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


def test_protxml_count_excludes_the_summary_and_group_elements(tmp_path: Path) -> None:
    (tmp_path / "combined.prot.xml").write_text(
        '<protein_summary>\n<protein_group group_number="1">\n'
        '<protein name="A" probability="1"/>\n<protein name="B" probability="0.9"/>\n'
        "</protein_group>\n</protein_summary>\n")
    facts = compute_facts(TOOL_SPECS["proteinprophet"],
                          output_files=_outputs("proteinprophet", tmp_path),
                          input_paths=(), params={})
    assert facts["proteins"]["count"] == 2


def test_philosopher_database_fasta_fact_uses_the_decoy_prefix_param(tmp_path: Path) -> None:
    (tmp_path / "2026-05-12-decoys-mydb.fas").write_text(
        ">sp|P1|A\nPEPTIDE\n>sp|P2|B\nMSEQ\n>rev_sp|P1|A\nEDITPEP\n>rev_sp|P2|B\nQESM\n")
    facts = compute_facts(TOOL_SPECS["philosopher-database"],
                          output_files=_outputs("philosopher-database", tmp_path),
                          input_paths=(), params={"decoy_prefix": "rev_"})
    assert facts["facts_status"] == "ok"
    assert (facts["fasta"]["records"], facts["fasta"]["target"], facts["fasta"]["decoy"]) == (4, 2, 2)
    assert facts["fasta"]["decoy_tag"] == "rev_"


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


def test_freequant_reports_how_many_psms_got_an_intensity(tmp_path: Path) -> None:
    """原回调的 quantified_psms：Intensity 列大于 0 的行。三行里有一行是 0。"""
    facts = _case_facts("freequant", tmp_path)
    assert (facts["psm"]["count"], facts["psm"]["nonzero"]) == (3, 2)


def test_labelquant_reports_how_many_reporter_channels_landed(tmp_path: Path) -> None:
    """原回调的 channel_count：psm.tsv 表头里认得出的报告离子通道列数。"""
    facts = _case_facts("labelquant", tmp_path)
    assert facts["psm"]["columns"] == 2


def test_ionquant_counts_ion_tables_in_both_layouts(tmp_path: Path) -> None:
    """单实验写 output_dir/ion.tsv，多实验另写 <exp>/ion.tsv 与 combined_ion.tsv；
    别的 combined_* 表不算。多实验时 ions.count 取合并表的行数（P3，DEC-100）：合并表与各实验表
    描述同一批离子，原回调把它们加总是重复计数；两种角色各自见 by_role。"""
    (tmp_path / "combined_ion.tsv").write_text("Ion\n" + "x\n" * 4)
    (tmp_path / "combined_protein.tsv").write_text("Protein\n" + "p\n" * 9)
    (tmp_path / "ion.tsv").write_text("Ion\n" + "y\n" * 3)
    (tmp_path / "exp1").mkdir()
    (tmp_path / "exp1" / "ion.tsv").write_text("Ion\n" + "z\n" * 2)
    facts = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                          input_paths=(), params={})
    assert facts["ions"]["count"] == 4 and len(facts["ions"]["files"]) == 3
    assert facts["ions"]["by_role"] == {"combined_ion.tsv": 4, "ion.tsv": 5}


def test_ionquant_single_experiment_ion_count_is_unchanged(tmp_path: Path) -> None:
    """P3 只改多实验：只有 ion.tsv（单实验）或只有 combined_ion.tsv 时 count 取值与以前相同。"""
    (tmp_path / "ion.tsv").write_text("Ion\n" + "y\n" * 3)
    f = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                      input_paths=(), params={})
    assert f["ions"]["count"] == 3 and f["ions"]["by_role"] == {"ion.tsv": 3}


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


def test_diaumpire_reports_each_tier_so_an_empty_one_is_visible(tmp_path: Path) -> None:
    """某一层 0 谱图是隔离窗对不上数据的信号，只给总数会把它盖掉。"""
    facts = _case_facts("diaumpire", tmp_path)
    assert {Path(f).name: n for f, n in facts["spectra"]["files"].items()} == {
        "s_Q1.mzML": 900, "s_Q2.mzML": 400, "s_Q3.mzML": 120}


def test_msbooster_counts_the_rescored_pin_rows(tmp_path: Path) -> None:
    (tmp_path / "s_edited.pin").write_text(
        "SpecId\tLabel\tScanNr\na\t1\t1\nb\t-1\t2\nc\t1\t3\n")
    facts = compute_facts(TOOL_SPECS["msbooster"], output_files=_outputs("msbooster", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 3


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


def test_msconvert_counts_the_scans_an_mzxml_holds(tmp_path: Path) -> None:
    # The header says 77; the file holds 5. The count is what the file holds (P4).
    (tmp_path / "s.mzXML").write_text(
        '<?xml version="1.0"?><mzXML><msRun scanCount="77" startTime="PT0S">'
        + '<scan num="1"><peaks/></scan>' * 5 + "</msRun></mzXML>")
    facts = compute_facts(TOOL_SPECS["msconvert"], output_files=_outputs("msconvert", tmp_path),
                          input_paths=(), params={})
    assert facts["spectra"]["count"] == 5
    assert "truncated" not in facts["spectra"]


def test_percolator_counts_targets_not_decoys(tmp_path: Path) -> None:
    """四张结果表同属 percolator_tsv，decoy_psms.tsv 还排在前面——
    没有 pattern 就会把 decoy 当成结果数字报出去。"""
    (tmp_path / "target_psms.tsv").write_text("PSMId\tq-value\n" + "t\t0.001\n" * 5)
    (tmp_path / "decoy_psms.tsv").write_text("PSMId\tq-value\n" + "d\t0.5\n" * 40)
    facts = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                          input_paths=(), params={"only_psms": True})
    assert facts["psm"]["count"] == 5
    assert [Path(f).name for f in facts["psm"]["files"]] == ["target_psms.tsv"]


def test_pbfgen_has_no_result_fact(tmp_path: Path) -> None:
    """pbfgen 唯一的数字是 .pbf 字节数，已由 observation.collect 采进执行记录
    （架构 §2.6），事实层不重复——所以这里除状态外应当什么都没有。"""
    facts = _case_facts("pbfgen", tmp_path)
    assert facts == {"schema": 2, "facts_status": "ok"}


# ── 事实带口径（AG-2 / A-ERR-1 I2）：计数是在什么筛选下数的 ──────────────────

def test_pepxml_counts_declare_they_are_all_hits(tmp_path: Path) -> None:
    for tool in ("msfragger-closed", "peptideprophet", "crystalc", "iprophet",
                 "percolator-to-pepxml", "ptmprophet"):
        d = tmp_path / tool
        d.mkdir()
        facts = _case_facts(tool, d)
        assert facts["psm"]["scope"] == "all_hits", tool
        assert "fdr" not in facts["psm"], tool


def test_fdr_filtered_counts_carry_scope_and_the_threshold(tmp_path: Path) -> None:
    (tmp_path / "psm.tsv").write_text("Spectrum\n" + "a\n" * 3)
    (tmp_path / "peptide.tsv").write_text("Peptide\n" + "a\n" * 2)
    (tmp_path / "protein.tsv").write_text("Protein\n" + "a\n")
    facts = compute_facts(TOOL_SPECS["philosopher-report"],
                          output_files=_outputs("philosopher-report", tmp_path),
                          input_paths=(), params={"psm_fdr": 0.05})
    assert facts["psm"]["scope"] == "fdr_filtered" and facts["psm"]["fdr"] == 0.05
    # not set by the run -> the param default is the cut-off in force
    assert facts["peptides"]["fdr"] == 0.01 and facts["proteins"]["scope"] == "fdr_filtered"


def test_percolator_count_is_all_hits_not_cut_at_test_fdr(tmp_path: Path) -> None:
    """target_psms.tsv lists every scored PSM with its q-value; --testFDR does not cut it."""
    (tmp_path / "target_psms.tsv").write_text("PSMId\tq-value\n" + "t\t0.5\n" * 5)
    facts = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                          input_paths=(), params={"test_fdr": 0.02, "only_psms": True})
    assert facts["psm"]["count"] == 5
    assert facts["psm"]["scope"] == "all_hits" and "fdr" not in facts["psm"]


def test_peptideprophet_description_says_no_fdr_cutoff() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    summary = TOOL_SPECS["peptideprophet"].summary
    assert "no FDR cut-off" in summary and "FDR filtering is a separate" in summary


def test_diann_protein_groups_equal_the_pg_matrix_rows(tmp_path: Path) -> None:
    (tmp_path / "report.tsv").write_text("Run\tPrecursor\n" + "r\tp\n" * 7)
    (tmp_path / "report.pg_matrix.tsv").write_text("Protein.Group\tx.mzML\n" + "P\t1\n" * 4)
    (tmp_path / "report.pr_matrix.tsv").write_text("Precursor\tx\n" + "p\t1\n" * 9)
    facts = compute_facts(TOOL_SPECS["diann"], output_files=_outputs("diann", tmp_path),
                          input_paths=(), params={})
    assert facts["facts_status"] == "ok"
    assert facts["protein_groups"]["count"] == 4
    assert [Path(f).name for f in facts["protein_groups"]["files"]] == ["report.pg_matrix.tsv"]
    assert facts["precursors"]["count"] == 7


def test_diann_pg_matrix_is_optional_for_the_run_verdict() -> None:
    decl = {o.pattern: o for o in TOOL_SPECS["diann"].outputs}
    assert decl["report.pg_matrix.tsv"].required is False
    assert decl["report.tsv"].required is True


def test_protein_fdr_is_not_claimed_when_inference_is_off(tmp_path: Path) -> None:
    """inference=False -> `philosopher filter` runs without --prot, so the
    protein table has no protein-level cut and must not carry fdr=protein_fdr."""
    (tmp_path / "protein.tsv").write_text("Protein\n" + "a\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\n" + "a\n")
    out = _outputs("philosopher-report", tmp_path)
    off = compute_facts(TOOL_SPECS["philosopher-report"], output_files=out, input_paths=(),
                        params={"inference": False})
    assert off["proteins"]["scope"] == "psm_peptide_fdr_only" and "fdr" not in off["proteins"]
    assert off["peptides"]["scope"] == "fdr_filtered" and off["peptides"]["fdr"] == 0.01
    on = compute_facts(TOOL_SPECS["philosopher-report"], output_files=out, input_paths=(),
                       params={})
    assert on["proteins"]["scope"] == "fdr_filtered" and on["proteins"]["fdr"] == 0.01

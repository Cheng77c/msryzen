"""Tests for truncation/MIScore diagnostics and SAV hints in context & LLM prompts."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import context as C
from topdown_agent.runtime.experimentalist import ptm_evidence
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.stages import execute_io
from topdown_agent.runtime.experimentalist.stages.llm import prompts as P


def _sample_state(*, with_diagnostics: bool = True, shift_masses: list[float] | None = None) -> RunState:
    st = RunState(run_id="r1", cycle_id=1)
    led = T.Ledger(st.trials)
    diag = (
        {
            "proteoform_type_complete_count": 3.0,
            "proteoform_type_prefix_count": 1.0,
            "proteoform_type_suffix_count": 2.0,
            "proteoform_type_internal_count": 0.0,
            "nterm_form_none_count": 3.0,
            "nterm_form_nme_count": 2.0,
            "nterm_form_nme_acetylation_count": 1.0,
            "nterm_form_m_acetylation_count": 0.0,
            "modified_proteoform_count": 4.0,
            "miscore_localized_proteoform_count": 2.0,
        }
        if with_diagnostics
        else {}
    )
    led.add(T.Trial(trial_id="t0", cycle_id=0, config={"toppic": {}}, split="A", pfm=6.0, diagnostics=diag))
    st.baseline_id = "t0"
    st.incumbent_id = "t0"
    if shift_masses:
        st.metric_history["_shift_masses"] = list(shift_masses)
    return st


def test_parse_all_metrics_path_propagates_truncation_and_miscore(tmp_path: Path) -> None:
    cols = "\t".join([
        "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
        "Retention time", "#peaks", "Charge", "Precursor mass", "Adjusted precursor mass",
        "Proteoform ID", "Feature intensity", "Feature score", "Feature apex time",
        "#Protein hits", "Protein accession", "Protein description",
        "First residue", "Last residue", "Special amino acids",
        "Proteoform", "Proteoform mass", "Protein N-terminal form",
        "Previous amino acid", "Next amino acid",
        "# Unexpected modifications", "Unexpected modifications", "# Variable PTMs", "MIScore",
        "#matched peaks", "#matched fragment ions",
        "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
    ])
    r1 = "\t".join([
        "/d", "1", "1", "HCD", "1", "1.0", "20", "5", "5000", "5000", "1", "1e6",
        "40", "1", "1", "P1", "P1", "1", "40", "", "MPEPTIDE", "5000", "NONE",
        "-", "-", "0", "-", "0", "-", "10", "10", "1e-10", "0.0", "0.0",
    ])
    r2 = "\t".join([
        "/d", "2", "2", "HCD", "2", "2.0", "20", "5", "5000", "5000", "2", "1e6",
        "40", "2", "1", "P2", "P2", "1", "20", "", "M[Oxidation]PE", "5000",
        "M_ACETYLATION", "-", "R", "0", "-", "1", "Oxidation:[M2:82.0%]",
        "10", "10", "1e-10", "0.0", "0.0",
    ])
    r3 = "\t".join([
        "/d", "3", "3", "HCD", "3", "3.0", "20", "5", "5000", "5000", "3", "1e6",
        "40", "3", "1", "P3", "P3", "1", "20", "", "M[Acetyl](K)[+30.0106]PE", "5000",
        "NONE", "K", "R", "1", "+30.0106:[2]", "1", "Acetyl:[K1:95.0%]",
        "10", "10", "1e-10", "0.0", "0.0",
    ])
    body = "\n".join([
        "**** Parameters ****",
        "Localization with MIScore: YES",
        "MIScore threshold: 0.15",
        "Proteoform-level cutoff type: FDR",
        "Proteoform-level cutoff value: 0.01",
        "**** Parameters ****",
        "",
        cols,
        r1,
        r2,
        r3,
    ])
    tsv = tmp_path / "pf.tsv"
    tsv.write_text(body + "\n", encoding="utf-8")
    diag = execute_io.parse_all_metrics_path(str(tsv))
    assert diag["proteoform_type_complete_count"] == 1.0
    assert diag["proteoform_type_prefix_count"] == 1.0
    assert diag["proteoform_type_suffix_count"] == 0.0
    assert diag["proteoform_type_internal_count"] == 1.0
    assert diag["nterm_form_none_count"] == 2.0
    assert diag["nterm_form_m_acetylation_count"] == 1.0
    assert diag["modified_proteoform_count"] == 2.0
    assert diag["miscore_localized_proteoform_count"] == 1.0


def test_context_shows_diagnostics_and_sav_only_with_unexplained_shifts(tmp_path: Path) -> None:
    st_with = _sample_state(shift_masses=[30.0106, 30.0105, 30.0107, 30.0106])
    ev_with = C.evidence_block(st_with, "A")
    assert "COMPLETE" in ev_with and "PREFIX" in ev_with and "SUFFIX" in ev_with
    assert "NME" in ev_with and "MIScore" in ev_with
    assert "候选 SAV" in ev_with and "未经验证" in ev_with
    assert "无位置信息" in ev_with
    assert "G→S" in ev_with

    # Shifts without matching SAVs (e.g. phosphorylation +79.9663) or sub-threshold emit no SAV markers
    for non_sav_masses in ([79.9663, 79.9663, 79.9663, 79.9663], [0.01, -0.02, 0.01, 0.0], [30.0106, 30.0106]):
        st_no_sav = _sample_state(shift_masses=non_sav_masses)
        ev_clean = C.evidence_block(st_no_sav, "A")
        assert "COMPLETE" in ev_clean and "MIScore" in ev_clean
        assert "候选 SAV" not in ev_clean
        assert "未经验证" not in ev_clean
        assert "SAV" not in ev_clean

    # Allowed numbers check stays consistent with newly surfaced numbers
    allowed = C.allowed_numbers(ev_with)
    assert C.unverifiable_numbers("COMPLETE 3, PREFIX 1, MIScore 2, 30.0106", allowed) == []


def test_context_uses_tsv_interval_residues_when_available(tmp_path: Path) -> None:
    tsv = tmp_path / "pf.tsv"
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession",
        "Database protein sequence", "Proteoform",
        "Unexpected modifications", "Proteoform-level Q-value",
    ])
    tsv.write_text(
        cols + "\n" + "f\t1\tP1\tMKGGGG\tM.K(GGGG)[+30.0106]\t+30.0106:[3-6]\t0.0\n",
        encoding="utf-8",
    )
    st = _sample_state(with_diagnostics=False, shift_masses=[30.0106, 30.0106, 30.0106])
    st.trials[0]["result_tsv"] = str(tsv)
    ev = C.evidence_block(st, "A")
    assert "G→S" in ev
    # Interval contains only G so A->T should be excluded
    assert "A→T" not in ev
    assert "未经验证" in ev


def test_prompts_show_sav_and_ambiguity_with_unexplained_shifts_and_omit_when_absent() -> None:
    st_text_only = _sample_state(shift_masses=None)
    st_text_only.metric_history["_shift_evidence"] = (
        "累计搜索报告 4 个未知质量偏移。反复出现但无法解释的质量：+14.0157×4。"
    )
    ev_14 = C.evidence_block(st_text_only, "A")
    assert "Methylation" in ev_14 and "G→A" in ev_14 and "D→E" in ev_14 and "未经验证" in ev_14

    gap_u = P.render_gap_user(cycle_id=1, evidence=ev_14)
    design_u = P.render_design_user(cycle_id=1, best_pfm=6.0, hypotheses=[], budget_remaining=5, evidence=ev_14)
    reflect_u = P.render_reflect_user(cycle_id=1, hypothesis=None, rows=[], evidence=ev_14)
    for rendered in (gap_u, design_u, reflect_u):
        assert "候选 SAV" in rendered
        assert "未经验证" in rendered
        assert "不可当作确诊" in rendered

    gap_from_shift_arg = P.render_gap_user(
        cycle_id=1,
        shift_evidence="累计搜索报告 4 个未知质量偏移。反复出现但无法解释的质量：+30.0106×4。",
    )
    assert "G→S" in gap_from_shift_arg
    assert "无位置信息" in gap_from_shift_arg
    assert "未经验证" in gap_from_shift_arg
    assert "不可当作确诊" in gap_from_shift_arg

    # Absence case across both system and user prompts
    st_clean = _sample_state(shift_masses=None)
    ev_none = C.evidence_block(st_clean, "A")
    clean_renders = [
        P.render_gap_system(state=st_clean),
        P.render_design_system(state=st_clean),
        P.render_gap_user(cycle_id=1, evidence=ev_none),
        P.render_design_user(cycle_id=1, best_pfm=6.0, hypotheses=[], budget_remaining=5, evidence=ev_none),
        P.render_reflect_user(cycle_id=1, hypothesis=None, rows=[], evidence=ev_none),
    ]
    for rendered in clean_renders:
        assert "候选 SAV" not in rendered
        assert "未经验证" not in rendered
        assert "SAV" not in rendered


def test_ptm_overlapping_shifts_show_ambiguity_in_context_and_prompts() -> None:
    masses = [14.0157, 14.0157, 14.0157, 14.0157, 15.9949, 15.9950, 15.9948, 15.9949]
    shift_block = ptm_evidence.summarize(masses).as_prompt_block()
    st_masses = _sample_state(shift_masses=masses)
    st_masses.metric_history["_shift_evidence"] = shift_block

    st_text_only = _sample_state(shift_masses=None)
    st_text_only.metric_history["_shift_evidence"] = shift_block

    for st in (st_masses, st_text_only):
        ev = C.evidence_block(st, "A")
        renders = [
            ev,
            P.render_gap_user(cycle_id=1, evidence=ev),
            P.render_design_user(cycle_id=1, best_pfm=6.0, hypotheses=[], budget_remaining=5, evidence=ev),
            P.render_reflect_user(cycle_id=1, hypothesis=None, rows=[], evidence=ev),
        ]
        for text in renders:
            assert "Methylation" in text and "G→A" in text and "D→E" in text
            assert "Oxidation" in text and "F→Y" in text and "A→S" in text
            assert "同质量歧义" in text
            assert "无位置信息" in text
            assert "未经验证" in text

    gap_direct = P.render_gap_user(cycle_id=1, shift_evidence=shift_block)
    assert "Methylation" in gap_direct and "G→A" in gap_direct
    assert "Oxidation" in gap_direct and "F→Y" in gap_direct
    assert "同质量歧义" in gap_direct and "无位置信息" in gap_direct


def test_all_k_interval_suppresses_sav_across_context_and_all_prompts(tmp_path: Path) -> None:
    tsv = tmp_path / "all_k.tsv"
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession",
        "Database protein sequence", "Proteoform",
        "Unexpected modifications", "Proteoform-level Q-value",
    ])
    tsv.write_text(
        cols + "\n" + "f\t1\tP1\tMKKKKA\tM.(K[Acetyl]KKK)[+30.0106]A.R\t+30.0106:[2-5]\t0.0\n",
        encoding="utf-8",
    )
    shift_text = "累计搜索报告 4 个未知质量偏移。反复出现但无法解释的质量：+30.0106×4。"
    st = _sample_state(with_diagnostics=False, shift_masses=[30.0106, 30.0106, 30.0106, 30.0106])
    st.metric_history["_shift_evidence"] = shift_text
    st.trials[0]["result_tsv"] = str(tsv)

    ev = C.evidence_block(st, "A")
    assert "+30.0106×4" in ev
    assert P._append_sav_guidance(shift_text, observations=[(30.0106, frozenset({"K"}))]) == shift_text
    renders = [
        ev,
        P.render_gap_user(cycle_id=1, evidence=ev),
        P.render_gap_user(cycle_id=1, evidence=ev, shift_evidence=shift_text),
        P.render_design_user(cycle_id=1, best_pfm=6.0, hypotheses=[], budget_remaining=5, evidence=ev),
        P.render_reflect_user(cycle_id=1, hypothesis=None, rows=[], evidence=ev),
    ]
    for rendered in renders:
        assert "候选 SAV" not in rendered
        assert "未经验证" not in rendered
        for false_sav in ("T→M", "A→T", "G→S"):
            assert false_sav not in rendered


def test_context_reports_nterm_form_without_truncation_columns(tmp_path: Path) -> None:
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession", "Protein N-terminal form",
        "# Unexpected modifications", "# Variable PTMs", "MIScore", "Proteoform-level Q-value",
    ])
    body = "\n".join([
        "**** Parameters ****",
        "Proteoform-level cutoff type: FDR",
        "Proteoform-level cutoff value: 0.01",
        "**** Parameters ****",
        "",
        cols,
        "d\t1\tP1\tNONE\t0\t0\t-\t0.0",
        "d\t2\tP2\tNME\t0\t0\t-\t0.0",
    ])
    tsv = tmp_path / "nterm_only.tsv"
    tsv.write_text(body + "\n", encoding="utf-8")
    diag = execute_io.parse_all_metrics_path(str(tsv))
    st = RunState(run_id="r-nterm", cycle_id=1)
    T.Ledger(st.trials).add(T.Trial(trial_id="t0", cycle_id=0, config={"toppic": {}}, split="A", pfm=2.0,
                                    diagnostics=diag))
    st.baseline_id = st.incumbent_id = "t0"
    ev = C.evidence_block(st, "A")
    assert "截断分布" not in ev
    assert "N-端形态" in ev
    assert "NONE 1" in ev and "NME 1" in ev

"""Tests for RunConfig.ptm_min_occurrences plumbing and resume consistency."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.cli import run as cli_run
from topdown_agent.runtime.experimentalist import context as exp_context
from topdown_agent.runtime.experimentalist import ptm_evidence, sav_table
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.config import RunConfig, verify_resume_config_json
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicResult
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

_BASE_CFG = {
    "dataset_path": "/data/sample_ms2.msalign",
    "fasta_path": "/data/db.fasta",
    "goal": {"threshold": {"metric": "pfm", "op": ">=", "value": 100}},
    "budget": {"max_cpu_hours": 1, "max_wall_clock_hours": 1, "max_disk_gb": 1},
}

_TSV_HEADER = (
    "# proteoform_cutoff_type\tFDR\n"
    "# proteoform_cutoff_value\t0.01\n"
    "Data file name\tPrSM ID\tSpectrum ID\tFragmentation\tScans\t"
    "Retention time\t#peaks\tCharge\tPrecursor mass\tAdjusted precursor mass\t"
    "Proteoform ID\tFeature intensity\tFeature score\tFeature apex time\t"
    "#Protein hits\tProtein accession\tProtein description\tFirst residue\t"
    "Last residue\tSpecial amino acids\tDatabase protein sequence\tProteoform\t"
    "Proteoform mass\t#unexpected modifications\tUnexpected modifications\tMIScore\t"
    "#variable PTMs\t#matched peaks\t#matched fragment ions\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_shift_tsv(path: Path, shifts: list[str]) -> None:
    rows = []
    for i, sh in enumerate(shifts):
        rows.append(
            f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t1000.0\tp{i}\t\t\t\t1\tACC{i}\tx\t1\t10\t"
            f"\tMKGGGG\tM.K(GGGG)[{sh}]\t{1000 + i}\t1\t{sh}\t0.9\t0\t10\t10\t0.001\t0.005\t0.005\n"
        )
    path.write_text(_TSV_HEADER + "".join(rows), encoding="utf-8")


def test_run_config_ptm_min_occurrences_parsing_and_validation() -> None:
    cfg_default = RunConfig.from_dict(dict(_BASE_CFG))
    assert cfg_default.ptm_min_occurrences is None
    assert cfg_default.effective_ptm_min_occurrences == ptm_evidence.MIN_OCCURRENCES == 3
    assert cfg_default.to_serializable_dict()["ptm_min_occurrences"] is None

    cfg_two = RunConfig.from_dict({**_BASE_CFG, "ptm_min_occurrences": 2})
    assert cfg_two.ptm_min_occurrences == 2
    assert cfg_two.effective_ptm_min_occurrences == 2
    assert cfg_two.to_serializable_dict()["ptm_min_occurrences"] == 2

    for bad_val in (0, -1, True, "bad", 1.5):
        with pytest.raises(ValueError, match="ptm_min_occurrences"):
            RunConfig.from_dict({**_BASE_CFG, "ptm_min_occurrences": bad_val})


def test_ptm_evidence_and_sav_table_respect_min_occurrences() -> None:
    ev_def = ptm_evidence.summarize([42.010565] * 2 + [-263.318] * 2)
    assert ptm_evidence.recommend(ev_def) == []
    assert ev_def.unexplained_top == ()
    assert "3 次" in ev_def.as_prompt_block()

    ev_two = ptm_evidence.summarize([42.010565] * 2 + [-263.318] * 2, min_occurrences=2)
    assert ptm_evidence.recommend(ev_two) == ["acetyl", "trimethyl"]
    assert len(ev_two.unexplained_top) == 1
    assert "≥2 次" in ev_two.as_prompt_block()

    st = SimpleNamespace(metric_history={"_shift_masses": [30.0106, 30.0106]})
    assert sav_table.unexplained_clusters(st) == ()
    assert len(sav_table.unexplained_clusters(st, min_occurrences=2)) == 1

    text = "累计搜索报告 2 个未知质量偏移。其中可由词典修饰解释的：methyl×2。"
    assert sav_table.extract_recurring_shifts_from_text(text) == ()
    assert len(sav_table.extract_recurring_shifts_from_text(text, min_occurrences=2)) == 1


def test_cli_factory_execute_and_context_wire_ptm_min_occurrences(tmp_path: Path) -> None:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMKGGGG\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")

    cfg = RunConfig.from_dict({
        **_BASE_CFG,
        "dataset_path": str(msalign),
        "fasta_path": str(fasta),
        "ptm_min_occurrences": 2,
    })
    stages_cli = cli_run._make_stages(cfg, tmp_path / "cli_out")
    assert stages_cli[4].ptm_min_occurrences == 2

    stages_fac = make_stages(
        fasta_path=fasta,
        msalign_path=msalign,
        work_root=tmp_path / "fac_out",
        scratch=ScratchPad(tmp_path / "fac_out", "r-fac"),
        ptm_min_occurrences=2,
    )
    assert stages_fac[4].ptm_min_occurrences == 2

    work = tmp_path / "exec_work"
    tsv = work / "cycle_00001" / "p1" / "sample_ms2_toppic_proteoform.tsv"
    tsv.parent.mkdir(parents=True)
    _write_shift_tsv(tsv, ["+42.0106:[3]", "+42.0106:[3]", "+30.0106:[3-6]", "+30.0106:[3-6]"])

    stage_default = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work, validation="none")
    st_default = RunState(run_id="r-def", cycle_id=1)
    with stage_default._exec_scope():
        stage_default._read_shift_evidence(
            st_default,
            [ToppicResult("p1", 1, 0, "", 4, tsv.parent, trial_id="t1", result_tsv=str(tsv))],
        )
    assert st_default.metric_history.get("_shift_ptm_candidates") == []
    assert "候选 SAV" not in exp_context.evidence_block(st_default, "A")

    stage_two = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work, validation="none", ptm_min_occurrences=2,
    )
    st_two = RunState(run_id="r-two", cycle_id=1)
    with stage_two._exec_scope():
        stage_two._read_shift_evidence(
            st_two,
            [ToppicResult("p1", 1, 0, "", 4, tsv.parent, trial_id="t1", result_tsv=str(tsv))],
        )
    assert st_two.metric_history.get("_shift_ptm_candidates") == ["acetyl", "trimethyl"]
    ev_block = exp_context.evidence_block(st_two, "A")
    assert "候选 SAV" in ev_block and "G→S" in ev_block


@pytest.mark.parametrize(
    ("stored_val", "cfg_val", "should_pass"),
    [
        (None, None, True),
        (None, 3, True),
        (3, None, True),
        (2, 2, True),
        (None, 2, False),
        (2, None, False),
        (2, 3, False),
    ],
)
def test_resume_config_verification_and_identity_reject_ptm_min_occurrences_mismatch(
    tmp_path: Path, stored_val: int | None, cfg_val: int | None, should_pass: bool,
) -> None:
    cfg = RunConfig.from_dict({
        **_BASE_CFG,
        "run_id": "r-res-ptm",
        **({"ptm_min_occurrences": cfg_val} if cfg_val is not None else {}),
    })
    stored = json.dumps({**_BASE_CFG, "run_id": "r-res-ptm", "mode": "toppic", "ptm_min_occurrences": stored_val})
    if should_pass:
        verify_resume_config_json(cfg, stored)
    else:
        with pytest.raises(ValueError, match="ptm_min_occurrences"):
            verify_resume_config_json(cfg, stored)

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    work = tmp_path / "id_work"
    st_a = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work, ptm_min_occurrences=stored_val)
    st_b = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work, ptm_min_occurrences=cfg_val)
    with st_a._exec_scope():
        st_a._check_identity()
    with st_b._exec_scope():
        if should_pass:
            st_b._check_identity(require_existing=True)
        else:
            with pytest.raises(RuntimeError, match="RUN_IDENTITY"):
                st_b._check_identity(require_existing=True)


def test_cli_resume_refuses_changed_ptm_min_occurrences_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STAGES_STUB", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ws / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = ws / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    cfg1 = ws / "run1.yaml"
    cfg2 = ws / "run2.yaml"
    common = (
        f"run_id: cli-ptm-res\ndataset_path: {msalign}\nfasta_path: {fasta}\n"
        "goal:\n  threshold: { metric: pfm, op: '>=', value: 99999 }\n"
        "budget:\n  max_cpu_hours: 10\n  max_wall_clock_hours: 10\n  max_disk_gb: 10\n"
    )
    cfg1.write_text(common + "ptm_min_occurrences: 2\n", encoding="utf-8")
    cfg2.write_text(common + "ptm_min_occurrences: 3\n", encoding="utf-8")
    db = state_db_file(tmp_path)
    outputs = ws / "out"

    async def _seed() -> None:
        js = await make_job_store(tmp_path)
        try:
            await seed_thread(js, "t-ptm-res")
        finally:
            await js.close()

    asyncio.run(_seed())
    assert cli_run.main([
        "--db", str(db), "start", "--config", str(cfg1), "--thread", "t-ptm-res",
        "--outputs", str(outputs), "--max-cycles", "1",
    ]) == 0

    async def _pause() -> None:
        js = await make_job_store(tmp_path)
        try:
            await ExperimentalistStore(js).update_run_state("cli-ptm-res", "PAUSED", expected_state="COMPLETED")
        finally:
            await js.close()

    asyncio.run(_pause())
    with pytest.raises(ValueError, match="ptm_min_occurrences"):
        cli_run.main(["--db", str(db), "resume", "cli-ptm-res", "--config", str(cfg2), "--outputs", str(outputs)])
    assert replace(RunConfig.from_yaml(cfg1)).ptm_min_occurrences == 2


def test_run_identity_unset_matches_base_format_and_resumes(tmp_path: Path) -> None:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    work = tmp_path / "id_work"
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work)
    with stage._exec_scope():
        assert "ptm_min_occurrences" not in stage.run_identity()
        # Base-format identity: exactly what run_identity wrote before the field existed.
        base_ident = json.loads(json.dumps(stage.run_identity(), sort_keys=True, default=str))
        work.mkdir(parents=True, exist_ok=True)
        (work / "RUN_IDENTITY.json").write_text(json.dumps(base_ident, sort_keys=True), encoding="utf-8")
        stage._check_identity(require_existing=True)

    with_field = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work, ptm_min_occurrences=2)
    with with_field._exec_scope():
        assert with_field.run_identity()["ptm_min_occurrences"] == 2
        with pytest.raises(RuntimeError, match="RUN_IDENTITY"):
            with_field._check_identity(require_existing=True)


def test_prompts_sav_clues_follow_explicit_threshold_and_default_unchanged() -> None:
    from topdown_agent.runtime.experimentalist.stages.llm import prompts as P

    ev = "累计搜索报告 2 个未知质量偏移。反复出现但无法解释的质量：+30.0106×2。"
    unset = P.render_gap_user(cycle_id=1, shift_evidence=ev)
    assert "候选 SAV" in unset  # base behaviour: no occurrence filter without a threshold
    strict = P.render_gap_user(cycle_id=1, shift_evidence=ev, min_occurrences=3)
    assert "候选 SAV" not in strict
    loose = P.render_gap_user(cycle_id=1, shift_evidence=ev, min_occurrences=2)
    assert "候选 SAV" in loose


def test_sav_table_unset_threshold_output_equals_base() -> None:
    text = "累计搜索报告 2 个未知质量偏移。反复出现但无法解释的质量：+30.0106×2。其中可由词典修饰解释的：methyl×2。"
    # Base: unexplained clusters were never filtered by count; matched PTMs below 3 were dropped.
    base = sav_table.extract_recurring_shifts_from_text(text)
    assert [round(m, 4) for m, _ in base] == [30.0106]
    assert len(sav_table.extract_recurring_shifts_from_text(text, min_occurrences=3)) == 0
    assert len(sav_table.extract_recurring_shifts_from_text(text, min_occurrences=2)) == 2

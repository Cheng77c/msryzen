"""Contract, WorldState, MAP-Elites Archive, EvidenceLedger, and checkpoint boundary tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.search_harness.contracts import (
    BudgetSpec,
    BuildVariantFastaAction,
    EvidenceBundle,
    EvidenceRecord,
    GenerateModTableAction,
    JudgeVerdict,
    RunAnalysisAction,
    SwitchPipelineAction,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    VerdictKind,
    action_from_dict,
    action_to_dict,
)
from topdown_agent.runtime.search_harness.world_state import Archive, EvidenceLedger, WorldState
from topdown_agent.service.beneath_io import BeneathPathError


@pytest.mark.parametrize(
    "action",
    [
        TuneParamsAction(step_id="s1", params={"tol_ppm": 5.0}, rationale="tighten tolerance"),
        GenerateModTableAction(
            step_id="s1",
            modifications=({"name": "Acetylation", "mass": 42.0106},),
            output_name="mods.txt",
            rationale="test acetylation",
        ),
        BuildVariantFastaAction(
            base_fasta="db.fasta",
            variants=({"protein": "P1", "pos": 10, "alt": "A"},),
            output_name="variant.fasta",
            rationale="probe sav",
        ),
        SwitchPipelineAction(pipeline_id="alt_pipe", reason="switch engine family"),
        RunAnalysisAction(
            analyzer_id="prsm_table",
            artifact_rel="trials/t0/out.tsv",
            params={"fdr": 0.01},
            rationale="re-analyze",
        ),
    ],
)
def test_action_discriminated_union_roundtrips_json_cleanly(action) -> None:
    payload = action_to_dict(action)
    restored = action_from_dict(payload)
    assert restored == action


def test_evidence_record_rejects_missing_provenance_or_bad_confidence() -> None:
    with pytest.raises(ValueError, match="evidence_id"):
        EvidenceRecord(
            evidence_id="", kind="mass_shift", source_trial_id="t0",
            payload={}, confidence=0.8, artifact_rel="a.tsv",
        )
    with pytest.raises(ValueError, match="source_trial_id"):
        EvidenceRecord(
            evidence_id="e1", kind="mass_shift", source_trial_id="",
            payload={}, confidence=0.8, artifact_rel="a.tsv",
        )
    with pytest.raises(ValueError, match="artifact_rel"):
        EvidenceRecord(
            evidence_id="e1", kind="mass_shift", source_trial_id="t0",
            payload={}, confidence=0.8, artifact_rel="",
        )
    with pytest.raises(ValueError, match="confidence"):
        EvidenceRecord(
            evidence_id="e1", kind="mass_shift", source_trial_id="t0",
            payload={}, confidence=1.5, artifact_rel="a.tsv",
        )


def test_budget_spec_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_cycles"):
        BudgetSpec(max_cycles=0)
    with pytest.raises(ValueError, match="validation_reserve_ratio"):
        BudgetSpec(validation_reserve_ratio=0.95)
    with pytest.raises(ValueError, match="max_concurrency"):
        BudgetSpec(max_concurrency=0)


def test_evidence_ledger_deduplicates_queries_and_folds_context() -> None:
    ledger = EvidenceLedger()
    e1 = EvidenceRecord(
        evidence_id="ev-1", kind="ptm_shift", source_trial_id="t0",
        payload={"delta": 42.01}, confidence=0.92, artifact_rel="t0/out.tsv",
    )
    e2 = EvidenceRecord(
        evidence_id="ev-2", kind="mass_error", source_trial_id="t1",
        payload={"median_ppm": 2.1}, confidence=0.75, artifact_rel="t1/out.tsv",
    )
    bundle = EvidenceBundle(records=(e1, e1, e2), summary="initial")
    assert bundle.summary == "initial"
    added = ledger.add_bundle(bundle)
    assert added == 2
    assert len(ledger.by_kind("ptm_shift")) == 1
    assert len(ledger.by_trial("t1")) == 1
    folded = ledger.fold_context(max_items=5)
    assert [row["evidence_id"] for row in folded] == ["ev-1", "ev-2"]
    assert folded[0]["source_trial_id"] == "t0"
    assert folded[0]["artifact_rel"] == "t0/out.tsv"


def test_archive_tracks_multidim_elites_and_ignores_incomparable_trials() -> None:
    archive = Archive()
    dims = {"depth": "primary", "annotation": "secondary", "truncation": "trunc_score", "sav": "sav_score"}
    t0 = TrialNode(
        trial_id="t0", parent_id=None, phase="p1", cycle=0, split="selection",
        action=TuneParamsAction(step_id="s1", params={}),
        config={"s1": {}},
        metrics={"primary": 50.0, "secondary": 10.0, "trunc_score": 3.0, "sav_score": 1.0},
        artifacts={"out": "t0.tsv"},
    )
    t1 = TrialNode(
        trial_id="t1", parent_id="t0", phase="p1", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={"tol_ppm": 5.0}),
        config={"s1": {"tol_ppm": 5.0}},
        metrics={"primary": 48.0, "secondary": 18.0, "trunc_score": 7.0, "sav_score": 4.0},
        artifacts={"out": "t1.tsv"},
    )
    t_bad = TrialNode(
        trial_id="t_bad", parent_id="t0", phase="p1", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={"tol_ppm": 99.0}),
        config={"s1": {"tol_ppm": 99.0}},
        metrics={"primary": 999.0, "secondary": 999.0},
        artifacts={"out": "t_bad.tsv"},
        status=TrialStatus.INCOMPARABLE,
    )
    t_skip = TrialNode(
        trial_id="t_skip", parent_id="t0", phase="p1", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={"tol_ppm": 1.0}),
        config={"s1": {"tol_ppm": 1.0}},
        metrics={"primary": 999.0},
        artifacts={},
        status=TrialStatus.SKIPPED,
    )
    archive.consider(t0, dims)
    updated = archive.consider(t1, dims)
    assert set(updated) == {"annotation", "truncation", "sav"}
    assert archive.consider(t_bad, dims) == []
    assert archive.consider(t_skip, dims) == []
    assert archive.elites == {"depth": "t0", "annotation": "t1", "truncation": "t1", "sav": "t1"}


def test_world_state_tree_queries_incumbent_guard_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    state = WorldState(run_id="run-1", program_name="param_tuning")
    root = TrialNode(
        trial_id="t0", parent_id=None, phase="tune", cycle=0, split="selection",
        action=TuneParamsAction(step_id="s1", params={}),
        config={"s1": {"tol_ppm": 10.0}},
        metrics={"primary": 40.0, "secondary": 5.0},
        artifacts={"s1": "t0.tsv"},
        verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="baseline"),
    )
    child = TrialNode(
        trial_id="t1", parent_id="t0", phase="tune", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={"tol_ppm": 5.0}),
        config={"s1": {"tol_ppm": 5.0}},
        metrics={"primary": 55.0, "secondary": 9.0},
        artifacts={"s1": "t1.tsv"},
        verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="depth"),
    )
    incomp = TrialNode(
        trial_id="t2", parent_id="t0", phase="tune", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={"tol_ppm": 20.0}),
        config={"s1": {"tol_ppm": 20.0}},
        metrics={"primary": 99.0},
        artifacts={"s1": "t2.tsv"},
        status=TrialStatus.INCOMPARABLE,
        verdict=JudgeVerdict(kind=VerdictKind.INCOMPARABLE, reason="dataset mismatch"),
    )
    state.add_trial(root)
    state.add_trial(child)
    state.add_trial(incomp)
    state.set_incumbent("t1", phase="tune")
    state.archive.consider(root, {"depth": "primary", "annotation": "secondary"})
    state.archive.consider(child, {"depth": "primary", "annotation": "secondary"})
    state.evidence.add(
        EvidenceRecord(
            evidence_id="e1", kind="mass_error", source_trial_id="t1",
            payload={"ppm": 2.4}, confidence=0.9, artifact_rel="t1.tsv",
        )
    )

    with pytest.raises(ValueError, match="incomparable"):
        state.set_incumbent("t2")

    assert [t.trial_id for t in state.children_of("t0")] == ["t1", "t2"]
    assert [t.trial_id for t in state.lineage("t1")] == ["t0", "t1"]
    assert len(state.query_trials(phase="tune", split="selection", status=TrialStatus.OK)) == 2

    state.save_checkpoint(tmp_path, "state/checkpoint.json")
    loaded = WorldState.load_checkpoint(tmp_path, "state/checkpoint.json")
    assert loaded.incumbent_id == "t1"
    assert loaded.elites == {"depth": "t1", "annotation": "t1"}
    assert len(loaded.evidence.all_records()) == 1
    assert [t.trial_id for t in loaded.lineage("t1")] == ["t0", "t1"]


def test_world_state_checkpoint_refuses_symlink_escape_and_traversal(tmp_path: Path) -> None:
    root = tmp_path / "run_root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "target.json"
    secret.write_text('{"untouched": true}\n', encoding="utf-8")

    (root / "escape.json").symlink_to(secret)
    (root / "escape_dir").symlink_to(outside)

    state = WorldState(run_id="run-sec", program_name="param_tuning")
    with pytest.raises(BeneathPathError):
        state.save_checkpoint(root, "escape.json")
    with pytest.raises(BeneathPathError):
        state.save_checkpoint(root, "escape_dir/checkpoint.json")
    with pytest.raises(BeneathPathError):
        state.save_checkpoint(root, "../outside/checkpoint.json")
    with pytest.raises(BeneathPathError):
        WorldState.load_checkpoint(root, "escape.json")
    assert secret.read_text(encoding="utf-8") == '{"untouched": true}\n'

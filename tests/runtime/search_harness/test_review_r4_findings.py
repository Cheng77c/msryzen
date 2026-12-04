"""Red tests for all 4 Card 1 Round 4 review P1 boundary findings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.runtime.search_harness.contracts import (
    EvidenceRecord,
    PipelineSpec,
    PipelineStepSpec,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    is_incomparable,
)
from topdown_agent.runtime.search_harness.input_binding import resolve_step_inputs
from topdown_agent.runtime.search_harness.pipeline_executor import resolve_confined_output
from topdown_agent.runtime.search_harness.tool_adapter import RegistryToolAdapter
from topdown_agent.runtime.search_harness.world_state import WorldState
from topdown_agent.service.models import ToolBinaryConfig
from topdown_agent.service.service import ToolService, ToolServiceConfig


def _make_fake_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_r4_p1_1_evidence_payload_nan_sanitized_in_checkpoint_roundtrip(tmp_path: Path) -> None:
    state = WorldState(run_id="r4-ev", program_name="param_tuning")
    state.evidence.add(
        EvidenceRecord(
            evidence_id="ev-nan",
            kind="stats",
            source_trial_id="t0",
            payload={"p_value": float("nan"), "nested": [1.0, float("inf")], "ok": 0.01},
            confidence=0.8,
            artifact_rel="trials/t0/out.tsv",
        )
    )
    cp_dir = tmp_path / "ev_cp"
    state.save_checkpoint(cp_dir)
    loaded = WorldState.load_checkpoint(cp_dir)
    records = loaded.evidence.all_records()
    assert len(records) == 1
    assert records[0].payload["ok"] == 0.01
    assert records[0].payload["p_value"] is None
    assert records[0].payload["nested"] == [1.0, None]


def test_r4_p1_2_incomparable_nan_metric_stays_incomparable_after_checkpoint_reload(tmp_path: Path) -> None:
    state = WorldState(run_id="r4-incomp", program_name="param_tuning")
    trial = TrialNode(
        trial_id="t_incomp_nan",
        parent_id=None,
        phase="tune",
        cycle=1,
        split="selection",
        action=TuneParamsAction(step_id="s1", params={}),
        config={"s1": {}},
        metrics={"primary": 50.0, "incomparable": float("nan")},
        artifacts={},
        verdict=None,
        status=TrialStatus.OK,
    )
    assert is_incomparable(trial) is True
    state.add_trial(trial)

    cp_dir = tmp_path / "incomp_cp"
    state.save_checkpoint(cp_dir)
    loaded = WorldState.load_checkpoint(cp_dir)
    reloaded = loaded.get_trial("t_incomp_nan")
    assert reloaded is not None
    assert is_incomparable(reloaded) is True
    with pytest.raises(ValueError, match="incomparable"):
        loaded.set_incumbent("t_incomp_nan")


def test_r4_p1_3_pipeline_and_world_state_from_dict_strict_fail_closed_validation() -> None:
    # Malicious step_id must fail closed via check_ident.
    with pytest.raises(ValueError):
        PipelineStepSpec.from_dict({"step_id": "../../etc/evil"})

    # None or non-str pipeline_id / step_id must fail closed.
    for bad_pid in (None, 123, "", "   "):
        with pytest.raises(ValueError):
            PipelineSpec.from_dict({"pipeline_id": bad_pid, "steps": [{"step_id": "s1"}]})
    for bad_sid in (None, 42, "", "   "):
        with pytest.raises(ValueError):
            PipelineStepSpec.from_dict({"step_id": bad_sid})

    # String passed for sequence fields must never be split into single characters.
    for seq_field in ("required_capabilities", "required_families", "locked_params", "input_from", "static_inputs"):
        with pytest.raises(ValueError):
            PipelineStepSpec.from_dict({"step_id": "s1", seq_field: "max_mods"})

    # Non-mapping base_params, step items, or WorldState pipelines must raise ValueError.
    with pytest.raises(ValueError):
        PipelineStepSpec.from_dict({"step_id": "s1", "base_params": ["not", "a", "map"]})
    with pytest.raises(ValueError):
        PipelineSpec.from_dict({"pipeline_id": "p1", "steps": ["not-a-mapping"]})
    with pytest.raises(ValueError):
        WorldState.from_dict({"run_id": "r", "program_name": "p", "pipelines": ["not-a-mapping"]})


def _prepare_r4_binding_fixtures(tmp_path: Path, adapter: RegistryToolAdapter) -> dict[str, Any]:
    search_tools = adapter.find_tools(families=("top-down", "search-engine"))
    toppic_name = next(
        t for t in search_tools if ".msalign" in [e.lower() for e in adapter.get_spec(t).supported_input_extensions]
    )
    ionquant_name = next(
        t for t in adapter.find_tools(families=("bottom-up", "quant"))
        if any(
            getattr(r.derive, "match", ()) == (("psm.tsv",),)
            for r in getattr(adapter.get_spec(t), "inputs", ())
            if getattr(r, "derive", None) is not None
        )
    )
    report_name = adapter.find_tools(capabilities=("sample_grouped_report",), families=("bottom-up", "report"))[0]
    up_td = tmp_path / "up_td"
    up_td.mkdir()
    (up_td / "sample_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    ms1_feat = up_td / "sample_ms1.feature"
    ms1_feat.write_text("ms1\n", encoding="utf-8")
    ms2_feat = tmp_path / "sample_ms2.feature"
    ms2_feat.write_text("ms2\n", encoding="utf-8")
    fasta = tmp_path / "decoy.fasta"
    fasta.write_text(">P00001\nMSEQVENCE\n>rev_P00001\nECNEVQESM\n", encoding="utf-8")
    up_rep = tmp_path / "up_rep"
    up_rep.mkdir()
    (up_rep / "peptide.tsv").write_text("pep\n", encoding="utf-8")
    (up_rep / "protein.tsv").write_text("prot\n", encoding="utf-8")
    psm_tsv = tmp_path / "psm.tsv"
    psm_tsv.write_text("Spectrum\n1\n", encoding="utf-8")
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML></mzML>\n", encoding="utf-8")
    up_val = tmp_path / "up_val"
    up_val.mkdir()
    pep_xml = up_val / "interact-sample.pep.xml"
    pep_xml.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
    fragpipe = tmp_path / "fragpipe"
    svc = ToolService(
        ToolServiceConfig(
            binaries={
                toppic_name: ToolBinaryConfig(binary=str(_make_fake_exe(tmp_path / "bin" / toppic_name))),
                ionquant_name: ToolBinaryConfig(
                    binary=str(_make_fake_exe(fragpipe / "ionquant" / "IonQuant-1.11.20.jar")),
                    launcher=str(_make_fake_exe(tmp_path / "bin" / "java")),
                ),
                report_name: ToolBinaryConfig(
                    binary=str(_make_fake_exe(fragpipe / "philosopher" / "philosopher")),
                ),
            },
            roots={"fragpipe": str(fragpipe)},
        )
    )
    return {
        "toppic": toppic_name, "ionquant": ionquant_name, "report": report_name,
        "up_td": up_td, "ms1_feat": ms1_feat, "ms2_feat": ms2_feat, "fasta": fasta,
        "up_rep": up_rep, "psm_tsv": psm_tsv, "mzml": mzml, "up_val": up_val, "pep_xml": pep_xml, "svc": svc,
    }


@pytest.mark.asyncio
async def test_r4_p1_4_input_binding_two_pass_derive_narrowing_and_pure_ext_fallback(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    fx = _prepare_r4_binding_fixtures(tmp_path, adapter)

    toppic_step = PipelineStepSpec(step_id="s_td", tool_name=fx["toppic"], input_from=("deconv",))
    bound_td = resolve_step_inputs(
        toppic_step, adapter.get_spec(fx["toppic"]), (str(fx["fasta"]), str(fx["ms2_feat"])),
        {"deconv": (fx["up_td"], ("sample_ms2.msalign", "sample_ms1.feature"))},
        resolve_output=resolve_confined_output,
    )
    assert bound_td is not None
    assert str(fx["ms2_feat"]) in bound_td and str(fx["ms1_feat"]) not in bound_td

    bound_td_nofeat = resolve_step_inputs(
        toppic_step, adapter.get_spec(fx["toppic"]), (str(fx["fasta"]),),
        {"deconv": (fx["up_td"], ("sample_ms2.msalign", "sample_ms1.feature"))},
        resolve_output=resolve_confined_output,
    )
    assert bound_td_nofeat is not None and str(fx["ms1_feat"]) not in bound_td_nofeat

    iq_step = PipelineStepSpec(step_id="s_iq", tool_name=fx["ionquant"], input_from=("rep",))
    bound_iq = resolve_step_inputs(
        iq_step, adapter.get_spec(fx["ionquant"]), (str(fx["mzml"]), str(fx["psm_tsv"])),
        {"rep": (fx["up_rep"], ("peptide.tsv", "protein.tsv"))},
        resolve_output=resolve_confined_output,
    )
    assert bound_iq is not None
    assert str(fx["psm_tsv"]) in bound_iq and str(fx["up_rep"] / "peptide.tsv") not in bound_iq

    rep_step = PipelineStepSpec(step_id="s_rep", tool_name=fx["report"], input_from=("val",))
    bound_rep = resolve_step_inputs(
        rep_step, adapter.get_spec(fx["report"]), (str(fx["fasta"]),),
        {"val": (fx["up_val"], ("interact-sample.pep.xml",))},
        resolve_output=resolve_confined_output,
    )
    assert bound_rep is not None and str(fx["pep_xml"]) in bound_rep and str(fx["fasta"]) in bound_rep

    for tname, inputs in ((fx["toppic"], bound_td), (fx["ionquant"], bound_iq), (fx["report"], bound_rep)):
        res = await fx["svc"].validate(tname, list(inputs), {})
        assert res.valid is True, f"{tname} failed ToolService.validate: {res.errors}"

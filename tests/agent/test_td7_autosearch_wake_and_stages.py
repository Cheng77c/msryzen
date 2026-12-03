"""Item B regression tests: real stage path fields, completion notice, and bounded summary trim priority."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest

from topdown_agent.agent import continuation, run_wake
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    RunController,
    StageOutput,
    StubStage,
)
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    ToppicRunResult,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

_TSV_HEADER = (
    "# proteoform_cutoff_type\tEVALUE\n"
    "# proteoform_cutoff_value\t0.01\n"
    "# spectrum_cutoff_type\tEVALUE\n"
    "# spectrum_cutoff_value\t0.01\n"
    "Data file name\tPrSM ID\tSpectrum ID\tFragmentation\tScans\t"
    "Retention time\t#peaks\tCharge\tPrecursor mass\tAdjusted precursor mass\t"
    "Proteoform ID\tFeature intensity\tFeature score\tFeature apex time\t"
    "#Protein hits\tProtein accession\tProtein description\tFirst residue\t"
    "Last residue\tSpecial amino acids\tDatabase protein sequence\tProteoform\t"
    "Proteoform mass\t#unexpected modifications\tMIScore\t#variable PTMs\t"
    "#matched peaks\t#matched fragment ions\tE-value\tSpectrum-level Q-value\t"
    "Proteoform-level Q-value\n"
)


def _write_proteoform_tsv(path: Path, n_rows: int) -> None:
    rows = [
        f"d.mzml\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000\t1000\t"
        f"pf-{i}\t\t\t\t1\tACC{i}\tdesc\t1\t10\t\tSEQ\tSEQ{i}\t1000\t0\t1\t0\t"
        f"5\t5\t0.001\t0.005\t0.005\n"
        for i in range(n_rows)
    ]
    path.write_text(_TSV_HEADER + "".join(rows), encoding="utf-8")


@dataclass
class _RealStageMockRunner:
    decision_target: str  # "default" or "tuned"
    candidate_n: int = 80  # selection-split candidate row count

    def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
        msalign = Path(cmd[-1])
        stem = msalign.stem
        path_str = str(cwd).replace("\\", "/")
        if "/verify/baseline-" in path_str:
            n = 40
        elif "/verify/incumbent-" in path_str:
            # 42 vs 40 gives McNemar +2/-0 -> p=0.25 > 0.1 -> keep defaults;
            # 75 vs 40 gives +35/-0 -> p<<0.1 -> adopt tuned.
            n = 42 if self.decision_target == "default" else 75
        elif "/final/" in path_str:
            n = 90 if self.decision_target == "default" else 150
        elif "/baseline-" in path_str:
            n = 50
        else:
            # Selection split candidate beats baseline significantly (80 vs 50).
            n = self.candidate_n
        _write_proteoform_tsv(cwd / f"{stem}_toppic_proteoform.tsv", n)
        return ToppicRunResult(returncode=0, stdout="ok", stderr="")


async def _run_real_pipeline(tmp_path: Path, decision_target: str, candidate_n: int = 80):
    tmp_path.mkdir(parents=True, exist_ok=True)
    scans = [
        f"BEGIN IONS\nID={i}\nSCANS={i}\nRETENTION_TIME={i * 10.0}\n"
        "ACTIVATION=HCD\nPRECURSOR_MZ=500.0\nPRECURSOR_CHARGE=2\nPRECURSOR_MASS=998.0\n"
        "100.0\t100.0\t1\nEND IONS\n"
        for i in range(1, 21)
    ]
    ms = tmp_path / "sample_ms2.msalign"
    ms.write_text("\n".join(scans), encoding="utf-8")
    feat = tmp_path / "sample_ms2.feature"
    feat.write_text("", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nMSEQ\n", encoding="utf-8")

    # Realistic long workspace path to exercise 700-char wake summary & 2400-char compact budgets.
    long_root = tmp_path / ("workspace_" + "a" * 35) / "autosearch_runs" / f"autosearch-{decision_target}-0001"
    long_root.mkdir(parents=True)
    js = await make_job_store(tmp_path)
    store = ExperimentalistStore(js)

    ex = ExecuteStage(
        fasta_path=fa,
        msalign_path=ms,
        feature_path=feat,
        work_root=long_root,
        runner=_RealStageMockRunner(decision_target, candidate_n),
        validation="holdout",
    )
    cfg = RunConfig.from_dict(
        {
            "run_id": f"autosearch-{decision_target}-0001",
            "dataset_path": str(ms),
            "fasta_path": str(fa),
            "validation": "holdout",
            "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1e9}},
            "budget": {"max_cpu_hours": 100, "max_wall_clock_hours": 100, "max_disk_gb": 100},
        }
    )
    ckpt = CheckpointManager(long_root)
    props = [{"proposal_id": "p-1", "op_type": "submit_toppic", "op_args": {"num_shift": 2}}]
    stages = [
        StubStage(name="gap"),
        StubStage(name="hypothesize"),
        StubStage(name="design"),
        StubStage(name="acquire", return_value=StageOutput(proposals=props)),
        ex,
        StubStage(name="reflect"),
    ]
    ctl = RunController(cfg, store, ckpt, stages, output_dir=long_root)
    try:
        await seed_thread(js, "t-real")
        await store.insert_run(
            cfg.run_id,
            json.dumps({"run_id": cfg.run_id}),
            thread_id="t-real",
            outputs_dir=str(long_root),
        )
        await ctl.start(max_cycles=1)
    except Exception:
        await js.close()
        raise
    return js, store, long_root, cfg.run_id


@pytest.mark.asyncio
async def test_real_stages_populate_paths_and_autosearch_wake_notice_names_comparison_files(tmp_path):
    # 1. Decision == "default"
    js_d, _, out_d, rid_d = await _run_real_pipeline(tmp_path / "case_default", "default")
    try:
        res_d = json.loads((out_d / "results.json").read_text(encoding="utf-8"))
        ver_d = res_d["verification"]
        for k in (
            "baseline_heldout_result_tsv",
            "incumbent_heldout_result_tsv",
            "final_full_result_tsv",
            "default_full_result_tsv",
        ):
            assert Path(ver_d[k]).is_file(), f"missing real file for verification.{k}"
        assert ver_d["final_full_result_tsv"] == ver_d["default_full_result_tsv"]

        ob_d = {"thread_id": "t-real", "data": {"run_id": rid_d, "outputs_dir": str(out_d)}}
        env_d = await run_wake._autosearch_envelope(lambda: js_d, ob_d)
        cp_d = env_d["data"]["comparison_paths"]
        assert cp_d["outputs_dir"] == str(out_d)
        assert cp_d["decision"] == "default"
        assert cp_d["adopted_config"] == "default"
        assert cp_d["final_full_result_tsv"] == ver_d["final_full_result_tsv"]
        assert cp_d["default_full_result_tsv"] == ver_d["default_full_result_tsv"]
        assert cp_d["same_config_same_full_file"] is True
        assert cp_d["heldout_result_tables"] == {
            "scope": "heldout_split_only",
            "baseline": ver_d["baseline_heldout_result_tsv"],
            "incumbent": ver_d["incumbent_heldout_result_tsv"],
        }

        msg_d = env_d["message"]
        assert str(out_d) in msg_d
        assert ver_d["final_full_result_tsv"] in msg_d
        assert ver_d["baseline_heldout_result_tsv"] in msg_d
        assert ver_d["incumbent_heldout_result_tsv"] in msg_d
        assert "same config and same file" in msg_d
        assert "held-out split only" in msg_d

        # Rendered model wake notice preserves the explicit sentence near the JSON payload.
        wake_d = run_wake.notice_text(json.dumps(env_d, ensure_ascii=False))
        assert "same config and same file" in wake_d
        assert "held-out split only" in wake_d

        # inspect_autosearch(view="report") also exposes outputs_dir, comparison_paths, and sentence.
        from unittest.mock import MagicMock
        from topdown_agent.agent.adapter import AgentAdapter
        from topdown_agent.agent.tools.sweep import build_sweep_tools

        adapter_d = MagicMock(spec=AgentAdapter)
        adapter_d._jm = MagicMock(_store=js_d)
        adapter_d._workspace_root = out_d.parent
        inspect_tool = next(t for t in build_sweep_tools(adapter_d) if t.name == "inspect_autosearch")
        rep_d = json.loads(await inspect_tool.coroutine(view="report", run_id=rid_d, response_format="detailed"))
        assert rep_d["ok"] is True
        assert rep_d["data"]["outputs_dir"] == out_d.name
        assert rep_d["data"]["comparison_paths"]["same_config_same_full_file"] is True
        assert "same config and same file" in rep_d["message"]
        assert "held-out split only" in rep_d["message"]
    finally:
        await js_d.close()

    # 2. Decision == "tuned"
    js_t, _, out_t, rid_t = await _run_real_pipeline(tmp_path / "case_tuned", "tuned")
    try:
        res_t = json.loads((out_t / "results.json").read_text(encoding="utf-8"))
        ver_t = res_t["verification"]
        for k in ("baseline_heldout_result_tsv", "incumbent_heldout_result_tsv", "final_full_result_tsv"):
            assert Path(ver_t[k]).is_file()
        assert ver_t["default_full_result_tsv"] is None

        ob_t = {"thread_id": "t-real", "data": {"run_id": rid_t, "outputs_dir": str(out_t)}}
        env_t = await run_wake._autosearch_envelope(lambda: js_t, ob_t)
        cp_t = env_t["data"]["comparison_paths"]
        assert cp_t["decision"] == "tuned"
        assert cp_t["same_config_same_full_file"] is False
        assert cp_t["default_full_result_tsv"] is None
        assert cp_t["final_full_result_tsv"] == ver_t["final_full_result_tsv"]
        assert "default evaluated on held-out split only" in env_t["message"]
        assert ver_t["final_full_result_tsv"] in env_t["message"]
    finally:
        await js_t.close()


@pytest.mark.asyncio
async def test_failed_autosearch_without_results_omits_comparison_paths_and_workflow_wake_unchanged(tmp_path):
    js = await make_job_store(tmp_path)
    try:
        store = ExperimentalistStore(js)
        out = tmp_path / "run_abort"
        out.mkdir()
        await seed_thread(js, "t-1")
        await store.insert_run(
            "r-abort",
            json.dumps({"run_id": "r-abort"}),
            state="ABORTED",
            thread_id="t-1",
            outputs_dir=str(out),
        )
        env = await run_wake._autosearch_envelope(
            lambda: js, {"thread_id": "t-1", "data": {"run_id": "r-abort", "outputs_dir": str(out)}}
        )
        assert "same config and same file" not in env["message"]
        assert "comparison_paths" not in env["data"] or not env["data"]["comparison_paths"].get("final_full_result_tsv")
    finally:
        await js.close()


def test_comparison_paths_require_existing_disk_paths_matching_continuation_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from topdown_agent.runtime.experimentalist.notifications import (
        autosearch_comparison_paths,
        autosearch_comparison_sentence,
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "rel_out").mkdir()
    (tmp_path / "rel_f.tsv").write_text("h\tv\n", encoding="utf-8")
    (tmp_path / "rel_d.tsv").write_text("h\tv\n", encoding="utf-8")

    missing_dir = tmp_path / "does_not_exist_dir"
    missing_tsv = missing_dir / "final" / "missing.tsv"
    fake_payload = {
        "outputs_dir": str(missing_dir),
        "results": {
            "verification": {
                "decision": "default",
                "final_full_result_tsv": str(missing_tsv),
                "default_full_result_tsv": str(missing_tsv),
                "baseline_heldout_result_tsv": str(missing_dir / "bh.tsv"),
                "incumbent_heldout_result_tsv": str(missing_dir / "ih.tsv"),
            },
            "final": {"decision": "default", "result_tsv": str(missing_tsv)},
        },
    }
    cp_missing = autosearch_comparison_paths(fake_payload)
    assert cp_missing is not None
    assert cp_missing["outputs_dir"] is None
    assert cp_missing["final_full_result_tsv"] is None
    assert cp_missing["default_full_result_tsv"] is None
    assert cp_missing["same_config_same_full_file"] is False
    assert "heldout_result_tables" not in cp_missing
    sent_missing = autosearch_comparison_sentence(cp_missing)
    assert "missing.tsv" not in sent_missing
    assert "same config and same file" not in sent_missing

    rel_payload = {
        "outputs_dir": "rel_out",
        "results": {
            "verification": {
                "decision": "default",
                "final_full_result_tsv": "rel_f.tsv",
                "default_full_result_tsv": "rel_f.tsv",
            },
            "final": {"decision": "default", "result_tsv": "rel_f.tsv"},
        },
    }
    cp_rel = autosearch_comparison_paths(rel_payload)
    assert cp_rel is not None
    assert cp_rel["outputs_dir"] is None
    assert cp_rel["final_full_result_tsv"] is None
    assert cp_rel["same_config_same_full_file"] is False

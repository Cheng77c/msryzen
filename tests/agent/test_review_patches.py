"""Red-green, edge-case, and equivalence tests for the three completion-review patches."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state  # noqa: F401
from topdown_agent.agent import continuation, hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools


def _tool_turn(name: str, args: dict, payload: dict, call_id: str, status: str = "success") -> list:
    return [
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}]),
        ToolMessage(name=name, tool_call_id=call_id, content=json.dumps(payload, ensure_ascii=False), status=status),
    ]


# ---------------------------------------------------------------------------
# Patch 1: terminal notices for AutoSearch, multi-tab batch, and conversion
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Patch 2a (narrowed): unique subdir candidate text reports touched/delivered this turn
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fix 1: AutoSearch control ops association, verification metrics, report compaction
# ---------------------------------------------------------------------------

_G64_RUN_ID = "g64retest-bb26493ba7"
_G64_DIR = "/w/.studio-demo-workspaces/cb842542-e014-415b-a9af-90a7774a41a1/autosearch_runs/g64retest-bb26493ba7"


def _g64_verification() -> dict:
    return {
        "adopt_p": 0.1,
        "adopted_config": {"topfd": {}, "toppic": {"num_shift": 2}},
        "baseline_config": {"topfd": {}, "toppic": {}},
        "baseline_heldout": 93.0,
        "baseline_selection": 75.0,
        "decision": "tuned",
        "final_full_pfm": 176.0,
        "final_trial_id": "t-15f940bb",
        "final_work_dir": f"{_G64_DIR}/final/t-21ddd0ad",
        "heldout_gain": 7.0,
        "heldout_paired": {
            "delta": 7, "gained": 11, "lost": 4,
            "p_gain": 0.0592, "p_loss": 0.9824, "p_two_sided": 0.1185, "z": 1.81,
        },
        "heldout_resolvable": False,
        "incumbent_config": {"topfd": {}, "toppic": {"num_shift": 2}},
        "incumbent_heldout": 100.0,
        "incumbent_selection": 78.0,
        "reason": "incumbent beat the baseline on the held-out half (+11/\u22124, one-sided exact p=0.0592)",
        "validation": "holdout",
    }


def _g64_results() -> dict:
    diag = {
        "avg_proteoforms_per_protein": 2.36, "decoy_hits": 0.0, "effective_fdr": 0.0,
        "isotope_error_fraction": 0.0128, "proteoform_multi_mod_ratio": 0.1795,
        "proteoform_total": 106.0, "proteoform_unmod_ratio": 0.0641,
        "topfd.deconv_coverage": 0.9911, "topfd.feature_dynamic_range_p95_p5": 675.27,
        "topfd.feature_rt_span_minutes": 126.8, "topfd.feature_total_rows": 8656.0,
        "topfd.median_peaks_per_spectrum": 22.0, "topfd.total_blocks": 3694.0,
        "unique_proteins_pass": 33.0,
    }
    final_diag = {**diag, "avg_proteoforms_per_protein": 3.83, "decoy_hits": 1.0,
                  "effective_fdr": 0.005681818181818182, "proteoform_total": 257.0,
                  "unique_proteins_pass": 46.0}
    return {
        "adopted_config": {"topfd": {}, "toppic": {"num_shift": 2}},
        "best_config": {"topfd": {}, "toppic": {"num_shift": 2}},
        "best_metric_values": {"proteoform_pass_count": 78.0},
        "best_params": {"num_shift": 2},
        "cycles": 2,
        "degradation": None,
        "diagnostic_metrics_best": diag,
        "diagnostic_metrics_last": diag,
        "final": {
            "config": {"topfd": {}, "toppic": {"num_shift": 2}}, "decision": "tuned",
            "diagnostics": final_diag, "pfm": 176.0, "split": "full", "status": "ok",
            "trial_id": "t-15f940bb", "work_dir": f"{_G64_DIR}/final/t-21ddd0ad",
        },
        "max_wall_clock_hours": 24.0,
        "mode": "joint",
        "n_trials": 8,
        "outcome_note": None,
        "proteoform_identity_rule": (
            "Two identifications are the same proteoform when they have the same protein accession "
            "and their masses differ by at most 1.2 Da. " * 4
        ),
        "run_id": _G64_RUN_ID,
        "selection_split": "A",
        "stop_reason": "finish_requested",
        "trajectory_file": f"{_G64_DIR}/trajectory.tsv",
        "trajectory_incumbent_note": "incumbent note",
        "verification": _g64_verification(),
        "wall_clock_hours_used": 0.5144,
    }


def _g64_report_envelope() -> dict:
    return {
        "allowed_actions": ["inspect_autosearch", "control_autosearch", "manage_autosearch"],
        "data": {
            "candidate_modifications": {
                "candidate_modifications": [[16.1, 15], [57.0, 13], [111.0, 10], [83.1, 7], [57.2, 6]],
                "recovered": {"Acetyl": 37, "GG-ubiquitin": 13, "Oxidation": 29},
            },
            "failure_reason": None,
            "finalized": True,
            "finished_at": "2026-11-13T20:36:18.011983Z",
            "hypotheses_count": 6,
            "hypotheses_summary": [
                {"expected_direction": "up", "hypothesis_id": f"h-{i}", "knob": "toppic.num_shift", "latest_verdict": None}
                for i in range(6)
            ],
            "results": _g64_results(),
            "run_id": _G64_RUN_ID,
            "stage_diagnostics": {
                "path": f"{_G64_DIR}/stage-diagnostics.jsonl",
                "recent": [
                    {
                        "attempt_id": f"att-{i}",
                        "average_cpu_cores": 9.0,
                        "cpu_seconds": 750.0,
                        "measurement_error": None,
                        "peak_rss_bytes": 9256964096,
                        "resource_assessment": "Sampled process-tree CPU/RSS/I/O; " * 6,
                        "stage": "toppic",
                        "status": "exited",
                        "work_dir": f"{_G64_DIR}/cycle_0000{i}/p",
                    }
                    for i in range(8)
                ],
            },
            "state": "COMPLETED",
            "stop_reason": "finish_requested",
            "verification_summary": {
                "next_action": "可查看配对结果与采纳配置。",
                "reason": "留出配对完成，决策为 tuned：incumbent beat the baseline on the held-out half (+11/\u22124, one-sided exact p=0.0592)",
                "status": "paired",
            },
        },
        "job_ref": None,
        "kind": "autosearch_report",
        "message": "终态结果已就绪；留出配对完成，决策为 tuned",
        "ok": True,
        "status": None,
    }


def _g64_wake_notice() -> dict:
    return {
        "allowed_actions": ["inspect_autosearch", "control_autosearch", "bash"],
        "data": {
            "baseline_id": "t-3b6696f8",
            "baseline_pfm": 75.0,
            "best_proteoform_pass_count": 78.0,
            "cycles_completed": 2,
            "cycles_total": 2,
            "decision": "tuned",
            "failure_reason": None,
            "final_pfm": 176.0,
            "finalized": True,
            "interrupt_reason": "dead_process",
            "outputs_dir": _G64_DIR,
            "results": _g64_results(),
            "run_id": _G64_RUN_ID,
            "state": "COMPLETED",
            "stop_reason": "finish_requested",
        },
        "job_ref": None,
        "kind": "autosearch_result",
        "message": f"AutoSearch {_G64_RUN_ID} ended as COMPLETED; stop_reason=finish_requested.",
        "ok": True,
        "status": "COMPLETED",
    }



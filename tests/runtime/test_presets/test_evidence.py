"""Tests for AutoSearch 6-condition eligibility and dual-channel workflow evidence extraction."""
from __future__ import annotations

from typing import Any

import pytest

from topdown_agent.runtime.presets.evidence import (
    NO_CONSTRAINT_LABEL,
    PresetError,
    evaluate_autosearch_eligibility,
    extract_autosearch_evidence,
    extract_workflow_evidence,
    parse_evidence,
)


def _eligible_run_row(ws: str = "/ws/project") -> dict[str, Any]:
    return {
        "run_id": "sweep-01",
        "thread_id": "t-1",
        "state": "COMPLETED",
        "finished_at": "2026-11-26T10:00:00Z",
        "comparability_uncertain": False,
        "ws_abs": ws,
    }


def _eligible_results() -> dict[str, Any]:
    return {
        "run_id": "sweep-01",
        "adopted_config": {"toppic": {"mass_error_tolerance": 10, "num_shift": 1}},
        "verification": {
            "decision": "tuned",
            "validation": "holdout",
            "heldout_resolvable": True,
            "suspect": False,
            "heldout_paired": {"gained": 48, "lost": 9, "p_gain": 0.0002},
        },
        "final": {"pfm": 1420, "status": "ok", "decision": "tuned"},
        "data_features": {"instrument_class": "orbitrap", "ptm_mode": "ptm_light"},
    }


def test_autosearch_eligibility_accepts_full_holdout_win() -> None:
    ok, reason = evaluate_autosearch_eligibility(
        _eligible_run_row(), _eligible_results(), workspace_root="/ws/project",
    )
    assert ok is True
    assert reason is None

    ev = extract_autosearch_evidence(
        _eligible_run_row(), _eligible_results(), workspace_root="/ws/project",
    )
    assert ev.source == "autosearch"
    assert ev.run_id == "sweep-01"
    assert ev.validation == "holdout"
    assert ev.heldout_paired == {"gained": 48, "lost": 9, "p_gain": 0.0002}
    assert ev.metrics and ev.metrics[0].id == "proteoform_pass_count"
    assert ev.metrics[0].value == 1420
    assert ev.metrics[0].constraint == {"fdr": 0.01, "level": "proteoform"}


@pytest.mark.parametrize(
    ("mutator", "ws_override"),
    [
        (lambda r, res: r.update(state="RUNNING"), None),
        (lambda r, res: r.update(state="ABORTED"), None),
        (lambda r, res: None, "/ws/other-project"),
        (lambda r, res: res["verification"].update(decision="default"), None),
        (lambda r, res: res["verification"].update(decision="unverified"), None),
        (lambda r, res: res["verification"].update(validation="none"), None),
        (lambda r, res: res["verification"].update(heldout_resolvable=False), None),
        (lambda r, res: res["verification"].update(heldout_resolvable=None), None),
        (lambda r, res: res["verification"].update(suspect=True), None),
        (lambda r, res: r.update(comparability_uncertain=True), None),
        (lambda r, res: res.update(adopted_config={}), None),
        (lambda r, res: res.update(adopted_config=None), None),
    ],
    ids=[
        "state_running",
        "state_aborted",
        "wrong_workspace",
        "decision_default",
        "decision_unverified",
        "validation_none_tuned",
        "heldout_not_resolvable_false",
        "heldout_not_resolvable_none",
        "suspect_true",
        "comparability_uncertain",
        "adopted_config_empty",
        "adopted_config_none",
    ],
)
def test_autosearch_eligibility_rejects_each_failing_condition(mutator, ws_override) -> None:
    row = _eligible_run_row()
    res = _eligible_results()
    mutator(row, res)
    ws = ws_override or "/ws/project"
    ok, reason = evaluate_autosearch_eligibility(row, res, workspace_root=ws)
    assert ok is False
    assert isinstance(reason, str) and reason.strip()

    with pytest.raises(PresetError) as exc_info:
        extract_autosearch_evidence(row, res, workspace_root=ws)
    assert exc_info.value.code == "EVIDENCE_NOT_ELIGIBLE"


def test_workflow_evidence_rejects_incomplete_or_empty_runs() -> None:
    tab = {
        "tab_id": "tab-1",
        "steps": [
            {"step_id": "deconv", "tool": "topfd", "params": {}},
            {"step_id": "search", "tool": "toppic", "params": {}},
        ],
        "edges": [{"from": "deconv", "to": "search"}],
    }
    only_one_step = [
        {
            "node_id": "n-1",
            "tool": "topfd",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:00:00Z",
            "metadata": {"workflow_step_id": "deconv", "execution": {"facts": {"features": {"count": 10}}}},
        }
    ]
    with pytest.raises(PresetError) as exc_missing:
        extract_workflow_evidence(tab, only_one_step, thread_id="t-1")
    assert exc_missing.value.code == "EVIDENCE_NOT_ELIGIBLE"

    failed_step = [
        *only_one_step,
        {
            "node_id": "n-2",
            "tool": "toppic",
            "status": "FAILED",
            "finished_at": "2026-11-26T10:01:00Z",
            "metadata": {"workflow_step_id": "search", "execution": {"facts": {"psm": {"count": 0}}}},
        },
    ]
    with pytest.raises(PresetError) as exc_failed:
        extract_workflow_evidence(tab, failed_step, thread_id="t-1")
    assert exc_failed.value.code == "EVIDENCE_NOT_ELIGIBLE"

    empty_facts = [
        {
            "node_id": "n-1",
            "tool": "topfd",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:00:00Z",
            "metadata": {"workflow_step_id": "deconv", "execution": {"facts": {"facts_status": "ok"}}},
        },
        {
            "node_id": "n-2",
            "tool": "toppic",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:01:00Z",
            "metadata": {"workflow_step_id": "search", "execution": {"facts": {"facts_status": "ok"}}},
        },
    ]
    with pytest.raises(PresetError) as exc_empty:
        extract_workflow_evidence(tab, empty_facts, thread_id="t-1")
    assert exc_empty.value.code == "EVIDENCE_NOT_ELIGIBLE"


def test_workflow_evidence_dual_channel_extraction() -> None:
    td_tab = {"tab_id": "tab-1", "steps": [{"step_id": "search", "tool": "toppic", "params": {}}], "edges": []}
    td_nodes = [
        {
            "node_id": "n-td",
            "tool": "toppic",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:05:00Z",
            "metadata": {
                "workflow_step_id": "search",
                "execution": {"facts": {"identifications": {"count": 500}}},
                "analysis": {
                    "profile": {"instrument_class": "orbitrap", "ptm_mode": "ptm_light"},
                    "metrics": [
                        {
                            "id": "proteoform_pass_count",
                            "value": 312,
                            "constraint": {"fdr": 0.01, "level": "proteoform"},
                        },
                        {"id": "ms2_count", "value": 4200, "constraint": None},
                    ],
                },
            },
        }
    ]
    td_ev = extract_workflow_evidence(td_tab, td_nodes, run_id="grp-td", thread_id="t-1")
    assert td_ev.source == "workflow_run"
    assert td_ev.validation == "workflow_completed"
    assert td_ev.data_features["instrument_class"] == "orbitrap"
    assert td_ev.data_features["spectra_bucket"] == "1k_10k"
    assert any(
        m.id == "proteoform_pass_count" and m.value == 312 and m.constraint == {"fdr": 0.01, "level": "proteoform"}
        for m in td_ev.metrics
    )

    bu_tab = {
        "tab_id": "tab-bu",
        "steps": [{"step_id": "report", "tool": "philosopher-report", "params": {}}],
        "edges": [],
    }
    bu_nodes = [
        {
            "node_id": "n-bu",
            "tool": "philosopher-report",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:06:00Z",
            "metadata": {
                "workflow_step_id": "report",
                "execution": {
                    "facts": {
                        "psm": {"count": 1200, "scope": "fdr_filtered", "fdr": 0.01},
                        "peptide_fdr": {"target_at_q": 640, "scope": "fdr_filtered", "q_threshold": 0.01},
                    }
                },
            },
        }
    ]
    bu_ev = extract_workflow_evidence(bu_tab, bu_nodes, run_id="grp-bu", thread_id="t-1")
    by_id = {m.id: m for m in bu_ev.metrics}
    assert by_id["psm"].value == 1200
    assert by_id["psm"].constraint == {"scope": "fdr_filtered", "fdr": 0.01, "level": "psm"}
    assert by_id["peptide_fdr"].value == 640
    assert by_id["peptide_fdr"].constraint == {"scope": "fdr_filtered", "fdr": 0.01, "level": "peptide_fdr"}


def test_workflow_evidence_unconstrained_fallback_marks_null_constraint() -> None:
    unconstrained_tab = {
        "tab_id": "tab-dq",
        "steps": [{"step_id": "quant", "tool": "diann", "params": {}}],
        "edges": [],
    }
    unconstrained_nodes = [
        {
            "node_id": "n-dq",
            "tool": "diann",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:07:00Z",
            "metadata": {
                "workflow_step_id": "quant",
                "execution": {"facts": {"report_rows": {"count": 880}}},
            },
        }
    ]
    unc_ev = extract_workflow_evidence(unconstrained_tab, unconstrained_nodes, run_id="grp-dq", thread_id="t-1")
    assert unc_ev.metrics
    assert all(m.constraint is None for m in unc_ev.metrics)
    assert unc_ev.metrics[0].format_constraint() == NO_CONSTRAINT_LABEL


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_metrics_and_out_of_range_fdr(bad_val: float) -> None:
    row = _eligible_run_row()
    res = _eligible_results()
    res["final"]["pfm"] = bad_val
    with pytest.raises(PresetError) as exc_pfm:
        extract_autosearch_evidence(row, res, workspace_root="/ws/project")
    assert exc_pfm.value.code == "EVIDENCE_NOT_ELIGIBLE"

    res_paired = _eligible_results()
    res_paired["verification"]["heldout_paired"]["p_gain"] = bad_val
    with pytest.raises(PresetError) as exc_paired:
        extract_autosearch_evidence(row, res_paired, workspace_root="/ws/project")
    assert exc_paired.value.code == "EVIDENCE_NOT_ELIGIBLE"

    assert parse_evidence(
        {
            "source": "workflow_run",
            "run_id": "wf-1",
            "thread_id": "t-1",
            "verified_at": "2026-11-26T10:00:00Z",
            "validation": "workflow_completed",
            "metrics": [{"id": "psm", "value": bad_val, "constraint": None}],
        }
    ) is None

    for bad_fdr in (-0.01, 1.5, bad_val):
        assert parse_evidence(
            {
                "source": "workflow_run",
                "run_id": "wf-1",
                "thread_id": "t-1",
                "verified_at": "2026-11-26T10:00:00Z",
                "validation": "workflow_completed",
                "metrics": [
                    {"id": "psm", "value": 100, "constraint": {"scope": "fdr_filtered", "fdr": bad_fdr, "level": "psm"}}
                ],
            }
        ) is None

        tab = {
            "tab_id": "tab-fdr",
            "steps": [{"step_id": "report", "tool": "philosopher-report", "params": {}}],
            "edges": [],
        }
        nodes = [
            {
                "node_id": "n-fdr",
                "tool": "philosopher-report",
                "status": "COMPLETED",
                "finished_at": "2026-11-26T10:00:00Z",
                "metadata": {
                    "workflow_step_id": "report",
                    "execution": {"facts": {"psm": {"count": 100, "scope": "fdr_filtered", "fdr": bad_fdr}}},
                },
            }
        ]
        ev = extract_workflow_evidence(tab, nodes, run_id="grp-fdr", thread_id="t-1")
        assert all(m.constraint is None for m in ev.metrics)


def test_workflow_evidence_selects_same_node_as_summarise_nodes_by_node_id() -> None:
    tab = {"tab_id": "tab-align", "steps": [{"step_id": "search", "tool": "toppic", "params": {}}], "edges": []}
    nodes = [
        {
            "node_id": "n-empty",
            "tool": "toppic",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T09:00:00Z",
            "metadata": {"workflow_step_id": "search", "execution": {"facts": {}}},
        },
        {
            "node_id": "n-rich",
            "tool": "toppic",
            "status": "COMPLETED",
            "finished_at": "2026-11-26T10:00:00Z",
            "metadata": {
                "workflow_step_id": "search",
                "execution": {"facts": {"identifications": {"count": 777}}},
                "analysis": {
                    "metrics": [
                        {
                            "id": "proteoform_pass_count",
                            "value": 777,
                            "constraint": {"fdr": 0.01, "level": "proteoform"},
                        }
                    ]
                },
            },
        },
    ]
    ev = extract_workflow_evidence(tab, nodes, thread_id="t-1")
    assert ev.run_id == "n-rich"
    assert any(m.id == "proteoform_pass_count" and m.value == 777 for m in ev.metrics)


def test_workflow_evidence_rejects_mismatched_tool_or_modified_params() -> None:
    """P1: evidence node tool and effective params must match the current tab step."""
    node = {
        "node_id": "n-1",
        "tool": "topfd",
        "status": "COMPLETED",
        "params": {"max_charge": 30, "threads": 8},
        "finished_at": "2026-11-26T10:00:00Z",
        "metadata": {"workflow_step_id": "deconv", "execution": {"facts": {"features": {"count": 50}}}},
    }
    matching_tab = {"tab_id": "t1", "steps": [{"step_id": "deconv", "tool": "topfd", "params": {}}], "edges": []}
    ev = extract_workflow_evidence(matching_tab, [node], thread_id="t-1")
    assert ev.run_id == "n-1"

    wrong_tool_tab = {
        "tab_id": "t1", "steps": [{"step_id": "deconv", "tool": "flashdeconv", "params": {}}], "edges": [],
    }
    with pytest.raises(PresetError) as exc_tool:
        extract_workflow_evidence(wrong_tool_tab, [node], thread_id="t-1")
    assert exc_tool.value.code == "EVIDENCE_NOT_ELIGIBLE"

    edited_param_tab = {
        "tab_id": "t1", "steps": [{"step_id": "deconv", "tool": "topfd", "params": {"max_charge": 25}}], "edges": [],
    }
    with pytest.raises(PresetError) as exc_param:
        extract_workflow_evidence(edited_param_tab, [node], thread_id="t-1")
    assert exc_param.value.code == "EVIDENCE_NOT_ELIGIBLE"


def test_workflow_evidence_rejects_edges_changed_after_the_run() -> None:
    """P2: the edges of the run (parent links of its nodes) must equal the edges now on the tab."""
    nodes = [
        {"node_id": "n-a", "tool": "msconvert", "status": "COMPLETED", "params": {}, "parent_node_ids": [],
         "finished_at": "2026-11-26T10:00:00Z",
         "metadata": {"workflow_step_id": "a", "execution": {"facts": {"spectra": {"count": 5}}}}},
        {"node_id": "n-b", "tool": "topfd", "status": "COMPLETED", "params": {}, "parent_node_ids": ["n-a"],
         "finished_at": "2026-11-26T10:01:00Z",
         "metadata": {"workflow_step_id": "b", "execution": {"facts": {"features": {"count": 9}}}}},
    ]
    steps = [{"step_id": "a", "tool": "msconvert", "params": {}}, {"step_id": "b", "tool": "topfd", "params": {}}]
    same = {"tab_id": "t1", "steps": steps, "edges": [{"from": "a", "to": "b"}]}
    assert extract_workflow_evidence(same, nodes, thread_id="t-1").run_id
    for edges in ([], [{"from": "b", "to": "a"}]):
        with pytest.raises(PresetError) as exc:
            extract_workflow_evidence({**same, "edges": edges}, nodes, thread_id="t-1")
        assert exc.value.code == "EVIDENCE_NOT_ELIGIBLE"


def _bound_node(sid: str, tool: str = "msconvert", parents: list[str] | None = None, **meta: Any) -> dict[str, Any]:
    return {"node_id": f"n-{sid}", "tool": tool, "status": "COMPLETED", "params": {},
            "parent_node_ids": [f"n-{p}" for p in parents or []], "finished_at": "2026-11-26T10:00:00Z",
            "metadata": {"workflow_step_id": sid, "execution": {"facts": {"spectra": {"count": 5}}}, **meta}}


def _ineligible(step: dict[str, Any], nodes: list[dict[str, Any]], steps: list[dict[str, Any]] | None = None,
                edges: list[dict[str, Any]] | None = None) -> str:
    tab = {"tab_id": "t1", "steps": steps or [step], "edges": edges or []}
    with pytest.raises(PresetError) as exc:
        extract_workflow_evidence(tab, nodes, thread_id="t-1")
    assert exc.value.code == "EVIDENCE_NOT_ELIGIBLE"
    return exc.value.message


_RAW = {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]}}


@pytest.mark.parametrize("canvas", [
    {"spectra": {"from": "workflow.raw", "sample_keys": ("a", "b")}},
    {"spectra": {"sample_keys": ["a", "b"], "from": "workflow.raw"}, "empty": {}},
])
def test_evidence_accepts_equal_bindings_regardless_of_key_order_or_tuple(canvas) -> None:
    node = _bound_node("c", input_bindings=_RAW, map_over="samples")
    tab = {"tab_id": "t1", "steps": [{"step_id": "c", "tool": "msconvert", "inputs": canvas,
                                      "map_over": "samples"}], "edges": []}
    first = extract_workflow_evidence(tab, [node], thread_id="t-1")
    assert extract_workflow_evidence(tab, [node], thread_id="t-1") == first


@pytest.mark.parametrize("canvas", [
    {"spectra": {"from": "workflow.raw", "sample_keys": ["b", "a"]}},
    {"spectra": {"from": "workflow.raw", "sample_keys": ["a"]}},
    {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b", "c"]}},
    {"spectra": {"from": "workflow.raw"}},
    {"spectra": {"from": "other.mzML"}},
    {},
])
def test_evidence_rejects_bindings_that_differ_from_the_run(canvas) -> None:
    node = _bound_node("c", input_bindings=_RAW)
    msg = _ineligible({"step_id": "c", "tool": "msconvert", "inputs": canvas}, [node])
    assert "input binding" in msg


@pytest.mark.parametrize("ran, now", [("samples", None), ("samples", "other"), (None, "samples")])
def test_evidence_rejects_changed_map_over_axis(ran, now) -> None:
    nodes = [_bound_node(f"c[{k}]", map_over=ran) for k in ("a", "b")]
    nodes = [{**n, "metadata": {**n["metadata"], "workflow_step_id": "c"}} for n in nodes[:1]]
    assert "map_over" in _ineligible({"step_id": "c", "tool": "msconvert", "map_over": now}, nodes)


def test_evidence_rejects_rebinding_to_another_upstream_step_or_suffix() -> None:
    nodes = [_bound_node("a"), _bound_node("b"),
             _bound_node("c", parents=["a"], input_bindings={"db": {"from": "a.tsv"}})]
    steps = [{"step_id": s, "tool": "msconvert"} for s in "ab"]
    edges = [{"from": "a", "to": "c"}]
    good = {"step_id": "c", "tool": "msconvert", "inputs": {"db": {"from": "a.tsv"}}}
    ok = {"tab_id": "t1", "steps": [*steps, good], "edges": edges}
    assert extract_workflow_evidence(ok, nodes, thread_id="t-1").run_id
    for source in ("b.tsv", "a.csv", "workflow.raw", "a"):
        bad = {**good, "inputs": {"db": {"from": source}}}
        _ineligible(bad, nodes, [*steps, bad], edges)
    unbound = {"step_id": "c", "tool": "msconvert"}
    _ineligible(unbound, nodes, [*steps, unbound], edges)


def test_evidence_run_without_input_bindings_key_counts_as_empty_binding() -> None:
    """Runs recorded before bindings were kept: pass without explicit bindings, ask for a re-run with them."""
    node = _bound_node("c")
    plain = {"tab_id": "t1", "steps": [{"step_id": "c", "tool": "msconvert", "inputs": {}}], "edges": []}
    assert extract_workflow_evidence(plain, [node], thread_id="t-1").run_id
    msg = _ineligible({"step_id": "c", "tool": "msconvert", "inputs": _RAW}, [node])
    assert "input binding" in msg


def test_eligibility_needs_a_workspace_to_judge_against() -> None:
    ok, reason = evaluate_autosearch_eligibility(_eligible_run_row(), _eligible_results())
    assert ok is False and "no workspace selected" in reason
    with pytest.raises(PresetError) as exc_info:
        extract_autosearch_evidence(_eligible_run_row(), _eligible_results())
    assert exc_info.value.code == "EVIDENCE_NOT_ELIGIBLE"


def test_a_relative_outputs_dir_is_never_judged_against_the_process_cwd(tmp_path, monkeypatch) -> None:
    (tmp_path / "ws" / "runs" / "r").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    row = {k: v for k, v in _eligible_run_row().items() if k != "ws_abs"} | {"outputs_dir": "ws/runs/r"}
    ok, reason = evaluate_autosearch_eligibility(row, _eligible_results(), workspace_root=str(tmp_path / "ws"))
    assert ok is False and "relative" in reason


def test_a_symlinked_outputs_dir_is_judged_where_the_link_sits(tmp_path) -> None:
    ws, elsewhere = tmp_path / "ws", tmp_path / "elsewhere"
    (ws / "runs" / "r").mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "link").symlink_to(ws / "runs" / "r")
    row = {k: v for k, v in _eligible_run_row().items() if k != "ws_abs"} | {"outputs_dir": str(elsewhere / "link")}
    ok, reason = evaluate_autosearch_eligibility(row, _eligible_results(), workspace_root=str(ws))
    assert ok is False and "workspace" in reason

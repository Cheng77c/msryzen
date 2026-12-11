"""P2-Q4 fix round 2 through the real entries: a run's record with shards reused from an earlier run,
the record of ``extra_params`` and what the tool changed, and the refusal of an entry no parameter can hold."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _thread
from tests.api.test_p2q4_fix1 import _edit_plan, _keys, _run_with_node, _template_steps
from tests.packs.msfragger.test_wrapper import JAR
from topdown_agent.api.deps import get_job_manager
from topdown_agent.runtime import param_record as pr
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS


def _insert(api_client: TestClient, group: str, node_id: str, label: str, tool: str, record: dict,
            used: dict | None = None) -> None:
    store = get_job_manager()._store
    meta: dict = {"workflow_step_id": label, "param_record": record}
    if used is not None:
        meta["execution"] = {"params_effective": used}
    root = api_client.portal.call(store.list_nodes_by_job_group, group)[0].root_id
    api_client.portal.call(store.insert_node, NodeFact(
        node_id=node_id, root_id=root, parent_node_id=None, job_group_id=group, tool=tool, params={},
        status="COMPLETED", metadata=meta))


def _plan_step(plan: dict, sid: str, tool: str, planned: dict) -> dict:
    plan["params"]["steps"][sid] = {"tool": tool, "template": {}, "graph": {}, "planned": planned,
                                    "source": {}, "by": {}, "diff_tg": [], "planned_overrides": []}
    return plan


# ── 2. a step carried over from an earlier run reads every one of its shards ───────────────────

def test_a_reused_step_with_shards_reports_each_shard_of_the_run_it_came_from(api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix2-shards", {"threads": 2})
    earlier, _ = _run_with_node(api_client, "t-fix2-shards-earlier", {"threads": 2})   # the run it came from
    _insert(api_client, earlier, "n-r1", "old[s1]", "topfd", {"effective": {"threads": 3}, "overrides": []})
    _insert(api_client, earlier, "n-r2", "old[s2]", "topfd", {"effective": {"threads": 6}, "overrides": []})

    def carry_over(plan: dict) -> dict:
        _plan_step(plan, "old", "topfd", {"threads": 3})
        plan["reused"] = {"old": {"node_id": "n-r1", "output_files": [], "shards": {
            "s1": {"node_id": "n-r1", "output_files": []}, "s2": {"node_id": "n-r2", "output_files": []}}}}
        return plan
    _edit_plan("t-fix2-shards", carry_over)
    out = api_client.get(f"/dag/runs/{group}/params").json()
    recs = {n["node_id"]: n for n in out["steps"]["old"]["node_records"]}
    assert set(recs) == {"n-r1", "n-r2"}, recs
    assert (recs["n-r1"]["shard"], recs["n-r2"]["shard"]) == ("s1", "s2")
    assert all(r["reused"] and r["recorded"] for r in recs.values())
    k = _keys(out, "old")["threads"]
    assert k["consistent"] is False and k["effective_by_node"] == {"n-r1": 3, "n-r2": 6}


def test_a_reused_step_without_shards_still_reads_its_node(api_client: TestClient) -> None:
    group, _ = _run_with_node(api_client, "t-fix2-noshard", {"threads": 2})
    earlier, _ = _run_with_node(api_client, "t-fix2-noshard-earlier", {"threads": 2})
    _insert(api_client, earlier, "n-r3", "old", "topfd", {"effective": {"threads": 4}, "overrides": []})

    def carry_over(plan: dict) -> dict:
        _plan_step(plan, "old", "topfd", {"threads": 4})
        plan["reused"] = {"old": {"node_id": "n-r3", "output_files": []}}
        return plan
    _edit_plan("t-fix2-noshard", carry_over)
    out = api_client.get(f"/dag/runs/{group}/params").json()
    assert [n["node_id"] for n in out["steps"]["old"]["node_records"]] == ["n-r3"]
    assert _keys(out, "old")["threads"]["effective"] == 4


# ── 4. the run's record keeps what extra_params set, and marks only what the tool changed ──────

def _fragger_run(
    api_client: TestClient,
    tid: str,
    graph: dict,
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    total: int = 64,
):
    """Run MSFragger through the real run_tool_process pipeline and query /dag/runs/<id>/params."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    spec = TOOL_SPECS["msfragger-closed"]
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=total)
    run_dir = tmp_path / tid
    in_dir, out_dir = run_dir / "in", run_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = in_dir / "db.fasta"
    db.write_text(">sp|P1|T\nACDEFGHIK\n>rev_sp|P1|D\nKIHGFEDCA\n", encoding="utf-8")
    mzml = in_dir / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fake_java = run_dir / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "params_file = pathlib.Path(sys.argv[sys.argv.index('-jar') + 2])\n"
        "(params_file.parent / 'a.pepXML').write_text('<msms_pipeline_analysis/>')\n"
        "(params_file.parent / 'a.pin').write_text('SpecId\\n')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    run_params = {
        **{k: v.default for k, v in spec.param_defs.items() if v.default is not None},
        **eff.run_params,
        "binary_path": JAR,
        "launcher_path": str(fake_java),
        "database_path": str(db),
        "ram_gb": 8,
        "run_id": f"mf-{tid}",
        "_workspace_root": str(run_dir),
    }
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = api_client.portal.call(
        run_tool_process,
        spec,
        (InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        run_params,
        cfg,
    )
    assert res.status == "completed", res.error_message
    group, _ = _run_with_node(api_client, tid, {"threads": 2})
    _insert(api_client, group, "n-mf", "mf", "msfragger-closed", eff.record(), used=dict(res.params_used))
    _edit_plan(tid, lambda p: _plan_step(p, "mf", "msfragger-closed", dict(eff.values)))
    return api_client.get(f"/dag/runs/{group}/params").json()


def test_extra_params_that_rewrites_a_declared_parameter_is_not_undone_by_the_tools_report(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _fragger_run(
        api_client, "t-fix2-extra", {"calibrate_mass": 2, "extra_params": "calibrate_mass=0"},
        tmp_path=tmp_path, monkeypatch=monkeypatch,
    )
    k = _keys(out, "mf")["calibrate_mass"]
    assert k["effective"] == 0, k
    assert (k["reason"], k["override_by"]) == ("EXTRA_PARAMS", "user")


def test_an_alias_set_through_extra_params_is_not_marked_as_changed_by_the_tool(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _fragger_run(
        api_client, "t-fix2-alias",
        {"precursor_true_tolerance_ppm": 20.0, "extra_params": "precursor_true_tolerance = 15"},
        tmp_path=tmp_path, monkeypatch=monkeypatch,
    )
    k = _keys(out, "mf")["precursor_true_tolerance_ppm"]
    assert k["effective"] == 15.0 and k["reason"] == "EXTRA_PARAMS", k


def test_a_rewrite_the_tool_really_makes_is_still_marked_as_the_tools(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A DIA search: the tool turns isotope_error into 0; nothing in extra_params says otherwise."""
    out = _fragger_run(
        api_client, "t-fix2-dia",
        {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "calibrate_mass = 0"},
        tmp_path=tmp_path, monkeypatch=monkeypatch,
    )
    k = _keys(out, "mf")["isotope_error"]
    assert k["effective"] == "0" and k["reason"] == "TOOL_ADJUSTED" and k["override_by"] == "system", k
    assert _keys(out, "mf")["calibrate_mass"]["reason"] == "EXTRA_PARAMS"


def test_extra_params_isotope_error_in_dia_stays_extra_params_not_tool_adjusted(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A DIA search where extra_params explicitly sets isotope_error keeps user EXTRA_PARAMS."""
    out = _fragger_run(
        api_client, "t-fix2-dia-extra-iso",
        {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "isotope_error = 0/1"},
        tmp_path=tmp_path, monkeypatch=monkeypatch,
    )
    k = _keys(out, "mf")["isotope_error"]
    assert k["effective"] == "0/1" and k["reason"] == "EXTRA_PARAMS" and k["override_by"] == "user", k


def test_a_capped_value_inside_extra_params_is_the_effective_one(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _fragger_run(
        api_client, "t-fix2-cap", {"extra_params": "num_threads = 99"},
        tmp_path=tmp_path, monkeypatch=monkeypatch, total=8,
    )
    k = _keys(out, "mf")["threads"]
    assert k["effective"] == 8 and k["reason"] == "RESOURCE_CAP", k


# ── 1. an entry no declared parameter can hold is refused before anything starts ───────────────

def _fragger_body(tid: str, ws, extra: str) -> dict:
    steps = [s for s in _template_steps("bottomup-closed") if s["tool"] == "msfragger-closed"]
    steps[0]["params"]["extra_params"] = extra
    fasta = ws / "db.fasta"
    fasta.write_text(">p\nAAAAAAAAAAAK\n")
    return {"thread_id": tid, "steps": steps, "edges": [], "raw_paths": [str(_good(ws))],
            "fasta_path": str(fasta)}


def test_a_preflight_and_a_submission_refuse_an_entry_that_cannot_be_rendered(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-fix2-refuse")
    body = _fragger_body("t-fix2-refuse", ws, "digest_mass_range = 500")
    pre = api_client.post("/dag/preflight", json=body).json()
    errs = [e for e in pre["errors"] if e["code"] == "PARAM_EXTRA_CONFLICT"]
    assert len(errs) == 1 and "digest_mass_range" in errs[0]["message"], pre
    assert errs[0]["field"].endswith(".extra_params")
    sub = api_client.post("/dag/submit", json=body)
    assert sub.status_code == 400 and "PARAM_EXTRA_CONFLICT" in sub.text, sub.text


@pytest.mark.parametrize("extra", ["precursor_true_tolerance = 15", "precursor_true_units = 1", "calibrate_mass = 0"])
def test_an_entry_a_parameter_can_hold_or_none_renders_is_not_refused(api_client: TestClient, extra: str) -> None:
    tid = "t-fix2-ok"
    ws = _thread(api_client, tid)
    pre = api_client.post("/dag/preflight", json=_fragger_body(tid, ws, extra)).json()
    assert "PARAM_EXTRA_CONFLICT" not in [e["code"] for e in pre["errors"]], pre

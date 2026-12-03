"""L11-S6e: the evidence gate compares explicit input bindings and the map_over axis with the run."""
from __future__ import annotations

from typing import Any

import pytest

from topdown_agent.runtime.presets import store as ps
from topdown_agent.runtime.presets.evidence import PresetError, extract_workflow_evidence
from topdown_agent.service.specs import TOOL_SPECS

_RAW = {"spectra": {"from": "workflow.raw", "sample_keys": ["a", "b"]}}


def _nid(label: str) -> str:
    return "n-" + "".join(c if c.isalnum() else "_" for c in label)


def _node(sid: str, tool: str = "msconvert", parents: tuple[str, ...] = (), status: str = "COMPLETED",
          **meta: Any) -> dict[str, Any]:
    return {"node_id": _nid(sid), "tool": tool, "status": status, "params": {},
            "parent_node_ids": [_nid(p) for p in parents], "finished_at": "2026-11-26T10:00:00Z",
            "metadata": {"workflow_step_id": sid, "execution": {"facts": {"spectra": {"count": 5}}}, **meta}}


def _tab(*steps: dict[str, Any], edges: tuple[dict[str, str], ...] = ()) -> dict[str, Any]:
    return {"tab_id": "t1", "steps": list(steps), "edges": list(edges)}


def _refused(tab: dict[str, Any], nodes: list[dict[str, Any]]) -> PresetError:
    with pytest.raises(PresetError) as exc:
        extract_workflow_evidence(tab, nodes, thread_id="t-1")
    assert exc.value.code == "EVIDENCE_NOT_ELIGIBLE"
    return exc.value


@pytest.mark.parametrize("keys", [("a", "b", "c"), ("a",), ("x[1]", "y")])
def test_map_over_all_shards_completed_passes(keys) -> None:
    nodes = [_node(f"c[{k}]", map_over="samples") for k in keys]
    tab = _tab({"step_id": "c", "tool": "msconvert", "map_over": "samples"})
    assert extract_workflow_evidence(tab, nodes, thread_id="t-1").run_id


_FANNED = _tab({"step_id": "c", "tool": "msconvert", "map_over": "samples"})


def test_shards_of_one_step_that_disagree_on_params_or_bindings_are_refused() -> None:
    same = [_node("c[a]", map_over="samples"), _node("c[b]", map_over="samples")]
    assert extract_workflow_evidence(_FANNED, same, thread_id="t-1").run_id
    for field, value in (("params", {"x": 1}), ("map_over", None), ("tool", "topfd")):
        odd = _node("c[b]", map_over="samples")
        if field == "params":
            odd["params"] = value
        elif field == "tool":
            odd["tool"] = value
        else:
            odd["metadata"]["map_over"] = value
        _refused(_FANNED, [same[0], odd])
    drifted = _node("c[b]", map_over="samples", input_bindings={"spectra": {"from": "workflow.raw"}})
    _refused(_FANNED, [same[0], drifted])


def test_shards_of_one_step_with_a_different_upstream_are_refused() -> None:
    up = [_node("u[a]"), _node("u[b]")]
    tab = _tab({"step_id": "u", "tool": "msconvert"}, {"step_id": "c", "tool": "msconvert"},
               edges=({"from": "u", "to": "c"},))
    ok = [_node("c[a]", parents=("u[a]",)), _node("c[b]", parents=("u[b]",))]
    assert extract_workflow_evidence(tab, [*up, *ok], thread_id="t-1").run_id
    _refused(tab, [*up, ok[0], _node("c[b]")])


def test_map_over_with_a_failed_shard_is_refused() -> None:
    nodes = [_node("c[a]", map_over="samples"), _node("c[b]", status="FAILED", map_over="samples")]
    _refused(_tab({"step_id": "c", "tool": "msconvert", "map_over": "samples"}), nodes)


@pytest.mark.parametrize("ran, now", [("samples", None), ("samples", "other"), (None, "samples")])
def test_map_over_axis_changed_after_the_run_is_refused(ran, now) -> None:
    err = _refused(_tab({"step_id": "c", "tool": "msconvert", "map_over": now}), [_node("c", map_over=ran)])
    assert "map_over" in err.message


_CHAIN = (_node("a"), _node("b"),
          _node("c", parents=("a",), input_bindings={"db": {"from": "a.tsv"}, "raw": {"from": "workflow.raw"}}))


def _chain_tab(inputs: dict[str, Any] | None) -> dict[str, Any]:
    step: dict[str, Any] = {"step_id": "c", "tool": "msconvert"}
    if inputs is not None:
        step["inputs"] = inputs
    return _tab({"step_id": "a", "tool": "msconvert"}, {"step_id": "b", "tool": "msconvert"}, step,
                edges=({"from": "a", "to": "c"},))


_SAME = {"db": {"from": "a.tsv"}, "raw": {"from": "workflow.raw"}}


def test_bindings_equal_to_the_run_pass() -> None:
    assert extract_workflow_evidence(_chain_tab(_SAME), list(_CHAIN), thread_id="t-1").run_id


@pytest.mark.parametrize("changed", [
    {**_SAME, "db": {"from": "b.tsv"}},
    {**_SAME, "db": {"from": "a.csv"}},
    {**_SAME, "db": {"from": "a"}},
    {**_SAME, "db": {"from": "workflow.raw"}},
    {"raw": _SAME["raw"]},
    {**_SAME, "raw": {"from": "workflow.raw", "sample_keys": ["a"]}},
], ids=["other-step", "other-suffix", "no-suffix", "to-workflow-raw", "deleted", "key-added"])
def test_rebound_suffix_changed_or_deleted_binding_is_refused(changed) -> None:
    assert "input binding" in _refused(_chain_tab(changed), list(_CHAIN)).message


def test_sample_key_removed_or_reordered_is_refused() -> None:
    node = _node("c", input_bindings=_RAW)
    for keys in (["a"], ["b", "a"], ["a", "b", "c"]):
        spectra = {"from": "workflow.raw", "sample_keys": keys}
        step = {"step_id": "c", "tool": "msconvert", "inputs": {"spectra": spectra}}
        _refused(_tab(step), [node])


def test_consistent_run_gives_field_equal_evidence_and_unchanged_fingerprints(tmp_path) -> None:
    node = _node("c", input_bindings=_RAW, map_over="samples")
    canvas = {"step_id": "c", "tool": "msconvert", "map_over": "samples",
              "inputs": {"spectra": {"sample_keys": ("a", "b"), "from": "workflow.raw"}}}
    first = extract_workflow_evidence(_tab(canvas), [node], thread_id="t-1")
    again = extract_workflow_evidence(_tab(canvas), [node], thread_id="t-1")
    assert first == again and first.to_dict() == again.to_dict()
    issued = [ps.issue_preset(ps.PresetIssueInput(
        kind="workflow_template", preset_id=pid, scope="workspace", label="l", description="d",
        evidence=ev, tab=_tab({"step_id": "c", "tool": "msconvert"})),
        workspace_root=tmp_path) for pid, ev in (("one", first), ("two", again))]
    want = {"msconvert": ps.tool_schema_fingerprint(TOOL_SPECS["msconvert"])}
    assert [r.tool_schema_fingerprints for r in issued] == [want, want]
    assert set(first.to_dict()) == set(again.to_dict()) and "input_bindings" not in first.to_dict()


@pytest.mark.parametrize("meta_keys", [{"b": 1, "a": 2}, {"a": 2, "b": 1}])
def test_binding_dict_key_order_does_not_matter(meta_keys) -> None:
    ran = {role: {"from": f"s{n}.tsv"} for role, n in meta_keys.items()}
    canvas = {role: {"from": f"s{n}.tsv"} for role, n in sorted(meta_keys.items())}
    assert extract_workflow_evidence(
        _tab({"step_id": "c", "tool": "msconvert", "inputs": canvas}), [_node("c", input_bindings=ran)],
        thread_id="t-1").run_id


def test_rerun_mixes_old_nodes_without_the_key_and_new_ones_with_it() -> None:
    """A scoped rerun keeps the earlier nodes of steps it reused and records new ones for the rest."""
    old_a, new_b = _node("a"), _node("b", parents=("a",), input_bindings={"db": {"from": "a.tsv"}})
    edges = ({"from": "a", "to": "b"},)
    plain_a = {"step_id": "a", "tool": "msconvert"}
    bound_b = {"step_id": "b", "tool": "msconvert", "inputs": {"db": {"from": "a.tsv"}}}
    assert extract_workflow_evidence(_tab(plain_a, bound_b, edges=edges), [old_a, new_b], thread_id="t-1").run_id
    bound_a = {**plain_a, "inputs": {"spectra": {"from": "workflow.raw"}}}
    err = _refused(_tab(bound_a, bound_b, edges=edges), [old_a, new_b])
    assert "input binding" in err.message and "Re-run" in err.next_step

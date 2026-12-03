"""P2-Q4 in the runner: a resource parameter is capped before the service sees it, and the node
keeps the effective values and the reason (PF-33)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.dag_runner import submit_workflow
from tests.runtime.test_dag_runner import (  # noqa: F401  (fixtures)
    TH, _Edge, _FakeToolService, _Step, _Template, _isolated_out, _result, fake_svc, manager, store,
)

CORES = resource_gate.GATE.total


class _Recording(_FakeToolService):
    async def submit(self, tool, input_specs, output_dir, params=None):
        self.calls.append({"tool": tool, "params": dict(params or {})})
        return await super().submit(tool, input_specs, output_dir, params)


@pytest.fixture
def rec_svc(manager) -> _Recording:  # noqa: F811
    svc = _Recording()
    manager._service = svc
    return svc


async def _run(manager, svc, params):
    svc.set("topfd", _result("topfd", outs=("/out/a_ms2.msalign",)))
    tpl = _Template(id="t", steps=[_Step("deconv", "topfd", dict(params))], edges=[])
    ref = await submit_workflow(manager, template=tpl, raw_files=["/data/a.raw"], fasta_path=None,
                                output_root=Path(manager._workspace_root), thread_id=TH)
    assert ref.ok, ref
    node = await manager._store.get_node(ref.steps[0].node_id)
    return ref, node


@pytest.mark.asyncio
async def test_pf33_a_thread_count_above_the_cores_reaches_the_tool_capped_and_the_node_says_why(
        manager, rec_svc) -> None:
    _, node = await _run(manager, rec_svc, {"threads": CORES + 8})
    assert rec_svc.calls[0]["params"]["threads"] == CORES            # the tool is handed the cap
    assert node.params["threads"] == CORES                           # and so is the node's record
    rec = node.metadata["param_record"]
    assert rec["effective"]["threads"] == CORES
    assert rec["overrides"] == [{"k": "threads", "from": CORES + 8, "to": CORES,
                                 "reason": "RESOURCE_CAP", "by": "system", "detail": f"本机可用 {CORES} 核"}]


@pytest.mark.asyncio
async def test_a_thread_count_within_the_cores_is_left_as_it_is(manager, rec_svc) -> None:
    _, node = await _run(manager, rec_svc, {"threads": 2})
    assert rec_svc.calls[0]["params"]["threads"] == 2
    assert node.metadata["param_record"]["overrides"] == []


@pytest.mark.asyncio
async def test_defaults_fill_the_effective_record_but_not_what_the_tool_is_handed(manager, rec_svc) -> None:
    _, node = await _run(manager, rec_svc, {"max_charge": 25})
    assert rec_svc.calls[0]["params"] == {"max_charge": 25}
    eff = node.metadata["param_record"]["effective"]
    assert eff["max_charge"] == 25 and eff["activation"] == "FILE" and "threads" not in eff


@pytest.mark.asyncio
async def test_a_cap_triggered_by_the_configured_parameters_is_recorded(manager, rec_svc) -> None:
    """The service merges its configured parameters after the step's own; a thread count they
    ask for above the cores is capped there and the node's record says RESOURCE_CAP."""
    from types import SimpleNamespace
    rec_svc.config = SimpleNamespace(binaries={"topfd": SimpleNamespace(
        version=None, params={"threads": CORES + 8})})
    _, node = await _run(manager, rec_svc, {})
    overrides = node.metadata["param_record"]["overrides"]
    assert [(o["k"], o["from"], o["to"], o["reason"]) for o in overrides] == [
        ("threads", CORES + 8, CORES, "RESOURCE_CAP")], overrides


@pytest.mark.asyncio
async def test_a_configured_override_that_changes_a_derived_value_keeps_the_resource_cap_in_the_record(
        manager, rec_svc, monkeypatch) -> None:  # noqa: F811 -- pytest fixture parameters
    """The record recomputed for the configured parameters starts from the step's own parameters,
    not from the already capped ones, so the RESOURCE_CAP entry survives (X-QN1 follow-up)."""
    from topdown_agent.runtime import identity as identity_mod

    real = identity_mod.resolve_runtime

    def configured(service, spec):
        return dataclasses.replace(real(service, spec), params={"decoy": False})

    monkeypatch.setattr(identity_mod, "resolve_runtime", configured)
    rec_svc.set("toppic", _result("toppic", outs=("/out/a_ms2_toppic_prsm.tsv",)))
    tpl = _Template(id="t", steps=[_Step("search", "toppic", {"decoy": True, "threads": CORES + 8})], edges=[])
    ref = await submit_workflow(manager, template=tpl, raw_files=["/data/a.raw"], fasta_path=None,
                                output_root=Path(manager._workspace_root), thread_id=TH)
    assert ref.ok, ref
    node = await manager._store.get_node(ref.steps[0].node_id)
    overrides = node.metadata["param_record"]["overrides"]
    assert [o["reason"] for o in overrides if o["k"] == "threads"] == ["RESOURCE_CAP"]
    assert not [o for o in overrides if o["reason"] == "TOOL_ADJUSTED"]

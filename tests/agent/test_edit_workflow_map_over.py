"""P3-B1a (N35, C08): ``edit_workflow`` sets and clears ``map_over``.

A tab the agent or the user builds by hand could not be given a fan-out axis: only
a template carried ``map_over`` in. DIA-Umpire writes three pseudo-DDA files per
run, and the single-file steps behind it need ``map_over`` to run once per file.
The rules are the loader's and the semantic preflight's (one rule, not a second
copy), and the whole run goes through the real ``submit_workflow`` fan-out.
"""
from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.agent.tools.edit_workflow import OPS, EditWorkflowSchema
from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (fixture)
from tests.helpers.state import make_job_store, seed_thread

CHAIN = [
    {"op": "add_step", "step_id": "umpire", "tool": "diaumpire"},
    {"op": "add_step", "step_id": "search", "tool": "msfragger-closed"},
    {"op": "add_step", "step_id": "perc", "tool": "percolator"},
    {"op": "connect", "from": "umpire", "to": "search"},
    {"op": "connect", "from": "search", "to": "perc"},
]


async def _chain(adapter) -> str:  # noqa: F811
    env = await _edit(adapter, CHAIN)
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


def test_the_operation_is_declared_and_described_for_the_agent() -> None:
    assert "set_map_over" in OPS
    text = EditWorkflowSchema.model_fields["ops"].description
    assert "set_map_over" in text and "扇出" in text


@pytest.mark.asyncio
async def test_set_map_over_writes_the_axis_and_null_clears_it(adapter) -> None:  # noqa: F811
    tab_id = await _chain(adapter)
    env = await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}], tab_id)
    assert env["ok"] is True, env
    assert env["data"]["applied"] == [{"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}]
    perc = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "perc")
    assert perc["map_over"] == "umpire"
    # (the search's database is not set on this bare tab: that error is not about the axis)
    assert not [e for e in env["data"]["preflight"]["errors"] if "map_over" in e["field"] + e["message"]]

    env = await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": None}], tab_id)
    assert env["ok"] is True, env
    perc = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "perc")
    assert "map_over" not in perc


@pytest.mark.asyncio
async def test_building_and_mapping_in_one_call_follows_the_order_of_the_ops(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [*CHAIN, {"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}])
    assert env["ok"] is True, env
    # the same op before the edge exists is refused: the axis must already be upstream
    env = await _edit(adapter, [CHAIN[0], CHAIN[2],
                                {"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}], new_tab=True)
    assert env["ok"] is False and "upstream" in env["message"], env


@pytest.mark.asyncio
@pytest.mark.parametrize("op, fragment", [
    ({"step_id": "perc", "map_over": "perc"}, "is not upstream"),            # itself
    ({"step_id": "umpire", "map_over": "perc"}, "is not upstream"),          # downstream
    ({"step_id": "perc", "map_over": "ghost"}, "unknown step"),
    ({"step_id": "perc", "map_over": "search"}, "spectra producer"),        # an ancestor, not a spectra producer
    ({"step_id": "ghost", "map_over": "umpire"}, "unknown step"),
    ({"step_id": "perc"}, "required field map_over"),                                    # field missing
    ({"step_id": "perc", "map_over": 3}, "id of an upstream step"),                     # wrong type
])
async def test_an_axis_that_would_not_load_is_refused_and_nothing_is_written(adapter, op, fragment) -> None:  # noqa: F811
    tab_id = await _chain(adapter)
    before = await _tab(adapter, tab_id)
    env = await _edit(adapter, [{"op": "set_map_over", **op}], tab_id)
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert fragment in env["message"], env["message"]
    assert env["data"]["op"] == "set_map_over"
    assert await _tab(adapter, tab_id) == before


@pytest.mark.asyncio
async def test_a_spectra_producer_that_is_not_upstream_is_refused(adapter) -> None:  # noqa: F811
    tab_id = await _chain(adapter)
    await _edit(adapter, [{"op": "add_step", "step_id": "other", "tool": "msconvert"}], tab_id)
    env = await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": "other"}], tab_id)
    assert env["ok"] is False and "is not upstream" in env["message"], env


@pytest.mark.asyncio
async def test_samples_needs_a_sample_list_on_the_tab(adapter) -> None:  # noqa: F811
    # with a list on the tab it is accepted: test_edit_workflow_map_over_samples.py
    tab_id = await _chain(adapter)
    env = await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": "samples"}], tab_id)
    assert env["ok"] is False and env["data"]["reason"] == "SAMPLES_REQUIRED", env
    assert "样本清单" in env["message"]


@pytest.mark.asyncio
async def test_cutting_the_edge_under_a_mapped_step_is_caught_by_the_preflight(adapter) -> None:  # noqa: F811
    tab_id = await _chain(adapter)
    assert (await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}], tab_id))["ok"]
    env = await _edit(adapter, [{"op": "disconnect", "from": "search", "to": "perc"}], tab_id)
    assert env["ok"] is True
    errors = env["data"]["preflight"]["errors"]
    assert [e for e in errors if "map_over" in e["field"] + e["message"]], \
        f"a map_over axis that is no longer upstream must be reported: {errors}"


# ── the whole path: the edited tab is what runs, one shard per pseudo-spectra file ──

async def _run_tab(tmp_path: Path, tab: dict) -> Any:
    from tests.runtime.test_dag_runner import _Edge, _Step, _Template
    from topdown_agent.runtime.dag_runner import submit_workflow
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from tests.runtime.test_dag_runner import _FakeToolService, _result

    class Svc(_FakeToolService):
        """diaumpire writes Q1-Q3; the search writes one .pin per mzML it is handed."""
        async def submit(self, tool, input_specs, output_dir, params=None):
            out = Path(output_dir)
            if tool == "diaumpire":
                self._results[tool] = _result(tool, outs=tuple(f"/out/run1_Q{q}.mzML" for q in (1, 2, 3)))
            elif tool == "msfragger-closed":
                stems = sorted(Path(i.path).name.split(".", 1)[0] for i in input_specs if i.path.endswith(".mzML"))
                self._results[tool] = _result(tool, outs=tuple(f"/out/{s}.pin" for s in stems))
            elif tool == "percolator":
                self._results[tool] = _result(tool, outs=("/out/perc.pep.xml",))
            return await super().submit(tool, input_specs, str(out), params)

    store = await make_job_store(tmp_path)
    await seed_thread(store, "t-map-over")
    svc = Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    steps = [_Step(s["step_id"], s["tool"], map_over=s.get("map_over")) for s in tab["steps"]]
    edges = [_Edge(e["from"], e["to"]) for e in tab["edges"]]
    ref = await submit_workflow(jm, template=_Template(id="b1a", steps=steps, edges=edges),
                                raw_files=["/data/run1.mzML"], fasta_path="/data/db.fasta",
                                output_root=tmp_path, thread_id="t-map-over")
    recorded = {st.step_id: ((await store.get_node(st.node_id)).metadata or {}).get("map_over", "<absent>")
                for st in ref.steps if st.node_id}
    await store.close()
    return svc, ref, recorded


@pytest.mark.asyncio
async def test_the_edited_tab_runs_the_single_file_step_once_per_pseudo_spectra_file(adapter, tmp_path) -> None:  # noqa: F811
    tab_id = await _chain(adapter)

    env = await _edit(adapter, [{"op": "set_map_over", "step_id": "perc", "map_over": "umpire"}], tab_id)
    assert env["ok"] is True, env
    (tmp_path / "mapped").mkdir()
    svc, ref, recorded = await _run_tab(tmp_path / "mapped", await _tab(adapter, tab_id))
    perc = [c for c in svc.calls if c["tool"] == "percolator"]
    assert len(perc) == 3, (svc.calls, [(s.step_id, s.status, s.error) for s in ref.steps])
    assert sorted(Path(c["inputs"][0]).name for c in perc) == [f"run1_Q{q}.pin" for q in (1, 2, 3)]
    # what each run records about its fan-out axis is what a later scoped rerun compares (fix 1)
    assert recorded["perc[run1_Q1]"] == "umpire" and recorded["umpire"] is None, recorded

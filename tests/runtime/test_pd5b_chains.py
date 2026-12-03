"""PD-5 B (cx-1 fixes): the library each chain reads is one plan, from the parameters the
run will use, carried to every step that reads one."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers.state import seed_thread
from tests.runtime.test_dag_runner import (  # noqa: F401  (store is a fixture)
    TH,
    LineageStore,
    _Edge,
    _FakeRunHandle,
    _FakeToolService,
    _result,
    _Step,
    _Template,
    store,
)
from topdown_agent.runtime.dag_runner import chain_fasta, submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _tpl(steps, edges):
    return validate({"id": "t", "label": "t", "description": "t", "steps": steps, "edges": edges},
                    origin="user")


def _codes(report, code):
    return [e for e in report.errors if e.code == code]


# ── 1. the fallback library travels downstream and takes part in the ambiguity check ──

def _fallback_join():
    return _tpl(
        [{"step_id": "s_a", "tool": "msfragger-closed", "params": {"database_path": "/db/a.fasta"}},
         {"step_id": "s_b", "tool": "msfragger-closed", "params": {"database_path": "/db/b.fasta"}},
         {"step_id": "s_c", "tool": "msfragger-closed"},          # reads the fallback: a.fasta
         {"step_id": "pp", "tool": "peptideprophet"}],
        [{"from": "s_b", "to": "pp"}, {"from": "s_c", "to": "pp"}])


def test_a_join_of_an_explicit_library_and_a_fallback_one_is_refused() -> None:
    found = _codes(preflight_template(_fallback_join()), "MULTIPLE_DATABASES")
    assert found and found[0].field == "steps.pp", found
    assert "/db/a.fasta" in found[0].message and "/db/b.fasta" in found[0].message


def test_the_fallback_goes_to_the_steps_that_read_a_library_only() -> None:
    pick = chain_fasta(_fallback_join(), None)
    assert pick("s_c") == "/db/a.fasta" and pick("s_b") == "/db/b.fasta"
    # msconvert reads no library: it takes no fallback, so it cannot make a join ambiguous
    from topdown_agent.templates.semantic_preflight import nearest_databases
    assert nearest_databases(_fallback_join(), TOOL_SPECS)["s_c"] == ["/db/a.fasta"]
    t = _tpl([{"step_id": "s_a", "tool": "msfragger-closed", "params": {"database_path": "/db/a.fasta"}},
              {"step_id": "s_b", "tool": "msfragger-closed", "params": {"database_path": "/db/b.fasta"}},
              {"step_id": "conv", "tool": "msconvert"}], [])
    assert nearest_databases(t, TOOL_SPECS)["conv"] == []


# ── 2. one philosopher-database cannot serve two different libraries ──

def _db_step_two_searches(db_b: str):
    return _tpl(
        [{"step_id": "db", "tool": "philosopher-database"},
         {"step_id": "s_a", "tool": "msfragger-closed", "params": {"database_path": "/db/a.fasta"}},
         {"step_id": "s_b", "tool": "msfragger-closed", "params": {"database_path": db_b}}], [])


def test_one_decoy_step_next_to_two_libraries_is_refused_with_the_reason() -> None:
    found = _codes(preflight_template(_db_step_two_searches("/db/b.fasta")), "MULTIPLE_DATABASES")
    assert found and "诱饵" in found[0].message and "/db/b.fasta" in found[0].message, found


def test_one_decoy_step_next_to_one_library_is_fine() -> None:
    assert not _codes(preflight_template(_db_step_two_searches("/db/a.fasta")), "MULTIPLE_DATABASES")


# ── 3. one plan from the effective parameters (the caller's overrides over the step's own) ──

def _two_chains() -> _Template:
    return _Template(
        id="t3",
        steps=[_Step("search_full", "msfragger-closed", params={"database_path": "/db/full.fasta"}),
               _Step("search_half", "msfragger-closed", params={"database_path": "/db/half.fasta"}),
               _Step("pp_full", "peptideprophet"), _Step("pp_half", "peptideprophet")],
        edges=[_Edge("search_full", "pp_full"), _Edge("search_half", "pp_half")])


def test_an_override_moves_the_chain_downstream_with_it() -> None:
    tpl = _two_chains()
    assert chain_fasta(tpl, None)("pp_half") == "/db/half.fasta"
    pick = chain_fasta(tpl, None, {"search_half": {"database_path": "/db/other.fasta"}})
    assert pick("search_half") == "/db/other.fasta" and pick("pp_half") == "/db/other.fasta"
    assert pick("pp_full") == "/db/full.fasta"


@pytest.mark.asyncio
async def test_the_run_gives_the_validator_the_overridden_library(
        store, tmp_path: Path) -> None:
    seen: dict[str, list[str]] = {}

    class _Svc(_FakeToolService):
        async def submit(self, tool, input_specs, output_dir, params=None):
            seen[Path(output_dir).name] = [i.path for i in input_specs] + [
                (params or {}).get("database_path")]
            outs = (str(Path(output_dir) / "x.pepXML"),) if tool == "msfragger-closed" else ()
            return _FakeRunHandle(replace(_result(tool, outs=outs),
                                          run_id=f"r-{len(seen)}-{tool}"))

    jm = JobManager(service=_Svc(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    await submit_workflow(jm, template=_two_chains(), raw_files=["/d/a.mzML"], fasta_path=None,
                          output_root=tmp_path, overrides={"search_half": {"database_path": "/db/other.fasta"}},
                          thread_id=TH)
    assert "/db/other.fasta" in seen["pp_half"] and "/db/half.fasta" not in seen["pp_half"]
    assert "/db/full.fasta" in seen["pp_full"]


# ── 4. two chains really executed: the changed library's chain reruns, the other is reused ──

@pytest.mark.asyncio
async def test_changing_one_library_reruns_only_its_chain(store, tmp_path: Path, monkeypatch,
                                                         installed_programs) -> None:
    await seed_thread(store, "t1")
    installed_programs("msfragger-closed", "peptideprophet")   # the identity needs a program on disk
    for tool in ("msfragger-closed", "peptideprophet"):     # reusable here so the rerun is a real question
        monkeypatch.setitem(TOOL_SPECS, tool, replace(TOOL_SPECS[tool], reuse_completed_runs=True))
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.mzML").write_text("<mzML/>")
    (data / "full.fasta").write_text(">p\nAAAA\n>rev_p\nAAAA\n")
    (data / "half.fasta").write_text(">q\nCCCC\n>rev_q\nCCCC\n")
    calls: list[tuple[str, list[str]]] = []

    class _Svc(_FakeToolService):
        async def submit(self, tool, input_specs, output_dir, params=None):
            step = Path(output_dir).name
            calls.append((step, [i.path for i in input_specs] + [(params or {}).get("database_path")]))
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            out = Path(output_dir) / ("a.pepXML" if tool == "msfragger-closed" else "interact-a.pep.xml")
            out.write_text(step)
            return _FakeRunHandle(replace(_result(tool, outs=(str(out),)),
                                          run_id=f"r-{len(calls)}-{step}"))

    jm = JobManager(service=_Svc(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    tpl = _Template(
        id="t4",
        steps=[_Step("search_full", "msfragger-closed", params={"database_path": str(data / "full.fasta")}),
               _Step("search_half", "msfragger-closed", params={"database_path": str(data / "half.fasta")}),
               _Step("pp_full", "peptideprophet"), _Step("pp_half", "peptideprophet")],
        edges=[_Edge("search_full", "pp_full"), _Edge("search_half", "pp_half")])

    async def run(root: str):
        calls.clear()
        ref = await submit_workflow(jm, template=tpl, raw_files=[str(data / "a.mzML")], fasta_path=None,
                                    output_root=tmp_path / root, thread_id="t1")
        assert ref.ok, ref
        return {s for s, _ in calls}

    assert await run("r1") == {"search_full", "search_half", "pp_full", "pp_half"}
    first = dict(calls)
    assert await run("r2") == set()                          # nothing changed: all reused
    await asyncio.sleep(0.02)
    (data / "half.fasta").write_text(">q\nCCCCGGGG\n>rev_q\nGGGGCCCC\n")   # other size too
    assert await run("r3") == {"search_half", "pp_half"}     # only that chain reruns
    assert str(data / "half.fasta") in dict(calls)["pp_half"]
    assert str(data / "full.fasta") in first["pp_full"]

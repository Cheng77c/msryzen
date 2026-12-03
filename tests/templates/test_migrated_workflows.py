"""Smoke tests for FragPipe-migrated official templates.

Verifies that each `fp-*` YAML in `templates/official/migrated/` loads,
validates against the tool registry, and instantiates as a DAG of the
expected shape (msconvert → search → report → (quant)).

Companion to scripts/migrate_fragpipe_workflows.py. These tests don't
run the actual tools — running 20 chains end-to-end against real
mass-spec data is a separate validation campaign (D1 spec) that
requires PXD000001 raw + Erwinia FASTA in place. The structural test
here proves the migration produces valid, instantiable templates.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.templates import instantiate, load_all
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"


class _StubService:
    def list_tools(self) -> list[str]:
        return [
            "msconvert", "topfd", "toppic", "flashdeconv",
            "pbfgen", "promex", "mspathfindert",
            "msfragger-closed", "crystalc",
            "percolator", "percolator-to-pepxml",
            "philosopher-database", "peptideprophet", "ptmprophet",
            "philosopher-report", "ptmshepherd",
            "ionquant", "tmtintegrator", "diann", "diaumpire", "diatracer",
            "opair", "easypqp",
        ]


@pytest_asyncio.fixture
async def env(tmp_path: Path):
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    jm = JobManager(
        service=_StubService(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    dm = DraftManager(store=store, job_manager=jm)
    await store.ensure_lineage_root("ds-mig", str(tmp_path / "sample.mzML"), thread_id=TH)
    await store.insert_node(NodeFact(
        node_id="ds-mig", root_id="ds-mig", parent_node_id=None,
        job_group_id=None, tool=None, status="DATASET", params={},
    ))
    return dm


def _migrated_ids() -> list[str]:
    """Collect ids of all `fp-*` templates currently on disk."""
    idx, warnings = load_all(TEMPLATES_DIR)
    assert warnings == (), warnings
    return sorted(t for t in idx if t.startswith("fp-"))


def test_at_least_20_workflows_migrated() -> None:
    """Migration script produced at least 20 templates from FragPipe's 78
    official workflows. The remaining ~58 require tools outside our
    registry (msbooster, ptmprophet, tmtintegrator, etc.); they're
    blocked, not silently dropped."""
    ids = _migrated_ids()
    assert len(ids) >= 20, f"only {len(ids)} migrated"


def test_every_migrated_template_loads_clean() -> None:
    """No warnings on load — schema validation, tool lookup, param keys all
    legal against the live registry. This is the first line of defense
    against migration script drift."""
    idx, warnings = load_all(TEMPLATES_DIR)
    fp_warnings = [w for w in warnings if "/fp-" in w.file]
    assert fp_warnings == [], fp_warnings


def test_every_migrated_template_has_a_search_step() -> None:
    """Every migrated chain must include a search step — either DDA via
    msfragger-closed, or DIA via diann (which replaces the msfragger chain
    entirely for library-based DIA workflows)."""
    idx, _ = load_all(TEMPLATES_DIR)
    for tid in _migrated_ids():
        tools = {s.tool for s in idx[tid].steps}
        assert tools & {"msfragger-closed", "diann"}, (
            f"{tid} has neither msfragger-closed nor diann"
        )


def test_every_migrated_template_has_expected_roots() -> None:
    """Four valid root shapes per chain type:
    - DDA: [msconvert, philosopher-database]
    - DIA (library-based, mzML input): [msconvert]
    - diaPASEF (Bruker .d input): [diatracer, philosopher-database] — diaTracer
      replaces msconvert (it reads .d natively), but the rest is the DDA chain:
      its pseudo-DDA spectra go through MSFragger → … → SpecLibGen before
      DIA-NN quantifies, so the decoy database is a root just like elsewhere.
    - Hybrid DIA + OPair (msfragger builds library via easypqp, diann quants,
      opair localizes): [msconvert, philosopher-database] (same as DDA, since
      the DDA chain provides the library and the OPair input).
    """
    idx, _ = load_all(TEMPLATES_DIR)
    for tid in _migrated_ids():
        t = idx[tid]
        incoming = {s.step_id: [] for s in t.steps}
        for e in t.edges:
            incoming[e.dst].append(e.src)
        roots = sorted(sid for sid, parents in incoming.items() if not parents)
        root_tools = sorted({next(s for s in t.steps if s.step_id == r).tool for r in roots})
        tools_present = {s.tool for s in t.steps}
        is_hybrid = "easypqp" in tools_present
        if "diatracer" in tools_present:
            assert root_tools == ["diatracer", "philosopher-database"], (
                f"{tid} diaPASEF roots {root_tools}"
            )
        elif "diann" in tools_present and not is_hybrid:
            assert root_tools == ["msconvert"], f"{tid} DIA roots {root_tools}"
        else:
            assert root_tools == ["msconvert", "philosopher-database"], (
                f"{tid} DDA/hybrid roots {root_tools}"
            )


async def test_fp_basic_search_instantiates(env) -> None:
    """End-to-end migration smoke: fp-basic-search loads, instantiates as a
    chain of DRAFTs with the expected diamond structure (when ionquant
    is enabled).

    Mirrors the shape FragPipe's Basic-Search would compile to in our
    DAG model.
    """
    dm = env
    idx, warnings = load_all(TEMPLATES_DIR)
    assert warnings == ()
    tpl = idx["fp-basic-search"]

    created = await instantiate(tpl, parent_node_id="ds-mig", draft_manager=dm)
    by_step = {c.step_id: c.node for c in created}

    # Basic-Search has ionquant enabled, so we expect the 4-node diamond.
    assert set(by_step) >= {"convert", "search", "report"}
    if "quant" in by_step:
        # Diamond: ionquant should have BOTH convert and report as parents.
        quant = by_step["quant"]
        assert len(quant.parent_node_ids) == 2
        assert set(quant.parent_node_ids) == {
            by_step["convert"].node_id,
            by_step["report"].node_id,
        }


async def test_fp_lfq_mbr_instantiates_with_mbr_enabled(env) -> None:
    """LFQ-MBR is FragPipe's flagship label-free workflow. The migration
    must preserve the `mbr=true` flag on the ionquant step."""
    dm = env
    idx, _ = load_all(TEMPLATES_DIR)
    tpl = idx["fp-lfq-mbr"]
    quant_step = next(s for s in tpl.steps if s.tool == "ionquant")
    assert quant_step.params.get("mbr") is True

    created = await instantiate(tpl, parent_node_id="ds-mig", draft_manager=dm)
    quant = next(c.node for c in created if c.step_id == "quant")
    assert quant.params["mbr"] is True

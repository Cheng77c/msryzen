"""Template instantiator — turn a Template into a chain of DRAFT NodeFacts.

Spec: docs/design/template-system-design.md §5 (PR-T2).

Tests use the real JobStore (in tempdir) + real DraftManager so the topo-
sort + parent_node_id wiring + metadata persistence is exercised
end-to-end. A stub ToolService is enough because we never actually run
the nodes.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from topdown_agent.templates import (
    MultiParentNotSupported,
    Template,
    TemplateEdge,
    TemplateStep,
    instantiate,
)
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


class _StubService:
    def list_tools(self) -> list[str]:
        return [
            "msconvert", "topfd", "toppic", "flashdeconv",
            "pbfgen", "promex", "mspathfindert",
            "msfragger-closed", "percolator",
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
    # Seed a DATASET parent so we have something to attach the first draft to.
    await store.ensure_lineage_root("dataset-root", str(tmp_path / "sample.mzML"), thread_id=TH)
    parent = NodeFact(
        node_id="dataset-root",
        root_id="dataset-root",
        parent_node_id=None,
        job_group_id=None,
        tool=None,
        status="DATASET",
        inputs=[InputSpec(path=str(tmp_path / "sample.mzML"), input_type=InputType.PRIMARY, name="spectrum")],
        params={},
    )
    await store.insert_node(parent)
    return store, dm, parent


def _linear_template(tool_a="msconvert", tool_b="topfd", tool_c="toppic") -> Template:
    return Template(
        id="linear-test",
        label="linear",
        description="",
        steps=(
            TemplateStep(step_id="s1", tool=tool_a, params={"output_format": "mzML"}),
            TemplateStep(step_id="s2", tool=tool_b, params={}),
            TemplateStep(step_id="s3", tool=tool_c, params={}),
        ),
        edges=(
            TemplateEdge(src="s1", dst="s2"),
            TemplateEdge(src="s2", dst="s3"),
        ),
    )


async def test_creates_drafts_in_topo_order(env):
    _store, dm, parent = env
    tpl = _linear_template()
    created = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    assert [c.step_id for c in created] == ["s1", "s2", "s3"]
    assert [c.node.tool for c in created] == ["msconvert", "topfd", "toppic"]
    for c in created:
        assert c.node.status == "DRAFT"


async def test_first_step_attaches_to_external_parent(env):
    _store, dm, parent = env
    created = await instantiate(_linear_template(), parent_node_id=parent.node_id, draft_manager=dm)
    assert created[0].node.parent_node_id == parent.node_id


async def test_chain_parents_use_node_map(env):
    _store, dm, parent = env
    created = await instantiate(_linear_template(), parent_node_id=parent.node_id, draft_manager=dm)
    assert created[1].node.parent_node_id == created[0].node.node_id
    assert created[2].node.parent_node_id == created[1].node.node_id


async def test_metadata_records_template_provenance(env):
    _store, dm, parent = env
    tpl = _linear_template()
    created = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    for c in created:
        assert c.node.metadata["from_template"] == "linear-test"
        assert c.node.metadata["template_step_id"] == c.step_id


async def test_params_copied_not_shared(env):
    """Spec F3.2: instantiated nodes are decoupled from the template — later
    mutating template.steps shouldn't affect already-created drafts."""
    _store, dm, parent = env
    tpl = _linear_template()
    created = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    # Mutating the returned dict shouldn't ripple back to the template via shared ref.
    created[0].node.params["output_format"] = "pretend"
    # New instantiation should re-read pristine template params.
    second = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    assert second[0].node.params["output_format"] == "mzML"


def _diamond_template() -> Template:
    return Template(
        id="diamond",
        label="diamond",
        description="",
        steps=(
            TemplateStep(step_id="a", tool="msconvert", params={}),
            TemplateStep(step_id="b", tool="topfd", params={}),
            TemplateStep(step_id="c", tool="flashdeconv", params={}),
            TemplateStep(step_id="d", tool="toppic", params={}),  # 2 parents (b, c)
        ),
        edges=(
            TemplateEdge(src="a", dst="b"),
            TemplateEdge(src="a", dst="c"),
            TemplateEdge(src="b", dst="d"),
            TemplateEdge(src="c", dst="d"),
        ),
    )


async def test_multi_parent_template_creates_diamond(env):
    """PR-MP1: diamond templates instantiate end-to-end via DraftManager's
    parent_node_ids surface. The merge step's NodeFact carries both parent
    ids in topological order."""
    _store, dm, parent = env
    tpl = _diamond_template()
    created = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    by_step = {c.step_id: c.node for c in created}
    # a, then b+c, then d.
    assert {s.step_id for s in created} == {"a", "b", "c", "d"}
    # Merge node d has both b and c as parents.
    d_node = by_step["d"]
    assert set(d_node.parent_node_ids) == {by_step["b"].node_id, by_step["c"].node_id}
    assert len(d_node.parent_versions) == 2


async def test_multi_parent_template_opt_out_raises(env):
    _store, dm, parent = env
    with pytest.raises(MultiParentNotSupported):
        await instantiate(
            _diamond_template(),
            parent_node_id=parent.node_id,
            draft_manager=dm,
            allow_multi_parent=False,
        )


async def test_real_bottomup_lfq_template_instantiates(env):
    """End-to-end: the bottomup-lfq YAML on disk loads + instantiates as a
    chain. Confirms loader + instantiator + DraftManager work together against
    a real template."""
    from pathlib import Path

    from topdown_agent.templates import load_all
    _store, dm, parent = env
    root = Path(__file__).resolve().parent.parent.parent / "templates"
    idx, warnings = load_all(root)
    assert warnings == ()
    tpl = idx["bottomup-lfq"]
    created = await instantiate(tpl, parent_node_id=parent.node_id, draft_manager=dm)
    by_step = {c.step_id: c.node for c in created}
    # 4 drafts created, each under the step before it.
    assert len(created) == 4
    for child, parent in (("validate", "search"), ("report", "validate"),
                          ("quant", "report")):
        assert by_step[child].parent_node_ids == [by_step[parent].node_id]


async def test_inputs_left_empty_for_frontend(env):
    """Backend doesn't populate input_specs — that's the frontend's job."""
    _store, dm, parent = env
    created = await instantiate(_linear_template(), parent_node_id=parent.node_id, draft_manager=dm)
    for c in created:
        assert c.node.inputs == []

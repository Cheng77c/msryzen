"""BE-2: DraftManager happy + error paths."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from topdown_agent.runtime.draft_manager import (
    DraftManager,
    ParamValidationError,
)
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import (
    InputSpec,
    InputType,
    NodeFact,
    NodeLineageError,
    _utcnow,
)
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


# Where a fake run "wrote". The node's run record (.run/status.json, ro-crate)
# is written into the result's output_dir, so a fixed "/tmp/out" put those
# files in a directory every test run on the host shares. Per test instead.
_OUT = Path("/nonexistent-test-output")


@pytest.fixture(autouse=True)
def _isolated_out(tmp_path: Path) -> None:
    global _OUT
    _OUT = tmp_path / "fake-run-out"
    _OUT.mkdir()


# ─── Minimal fake ToolService that completes synchronously ────────────────

class FakeHandle:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.log_file: str | None = None
        self._event = asyncio.Event()
        self._event.set()

    @property
    def done(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "completed"

    async def wait(self, timeout: float | None = None) -> ToolResult:
        now = _utcnow()
        return ToolResult(
            tool="topfd",
            run_id=self.run_id,
            status="completed",
            output_dir=str(_OUT),
            output_files=(str(_OUT / f"{self.run_id}.txt"),),
            params_used={},
            exit_code=0,
            started_at=now,
            finished_at=now,
            duration_seconds=0.1,
        )

    def cancel(self) -> bool:
        return False

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        raise RuntimeError("not yet")


class FakeSvc:
    def __init__(self) -> None:
        self._counter = 0

    async def submit(self, tool: str, specs: list[Any], out: str, params: dict) -> FakeHandle:
        self._counter += 1
        return FakeHandle(f"run-{self._counter}")

    def list_tools(self) -> list[str]:
        return ["topfd", "msconvert"]


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def job_manager(store: JobStore, tmp_path: Path) -> JobManager:
    return JobManager(
        service=FakeSvc(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )


@pytest.fixture
def draft_manager(store: JobStore, job_manager: JobManager) -> DraftManager:
    return DraftManager(store=store, job_manager=job_manager)


async def _seed_parent_completed(store: JobStore, node_id: str = "p1") -> NodeFact:
    await store.ensure_lineage_root(node_id, "/data/f.raw", thread_id=TH)
    parent = NodeFact(
        node_id=node_id, root_id=node_id, parent_node_id=None,
        job_group_id=None, tool="msconvert", params={}, status="PENDING",
    )
    await store.insert_node(parent)
    await store.update_node_running(node_id, f"run-{node_id}")
    await store.finalize_node(
        node_id,
        ToolResult(
            tool="msconvert", run_id=f"run-{node_id}", status="completed",
            output_dir=f"/out/{node_id}",
            output_files=(f"/out/{node_id}/f.mzML",),
            params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ),
    )
    got = await store.get_node(node_id)
    assert got is not None
    return got


# ── create_draft ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_draft_happy_path(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    draft = await draft_manager.create_draft(
        parent_node_id=parent.node_id,
        tool="topfd",
        input_specs=[InputSpec(
            path="/out/p1/f.mzML", input_type=InputType.PRIMARY,
            name="spectrum", source_node_id=parent.node_id,
        )],
        params={"max_charge": 30, "max_mass": 70000.0}, thread_id=TH
    )
    assert draft.status == "DRAFT"
    assert draft.parent_node_id == parent.node_id
    assert draft.root_id == parent.root_id
    assert draft.tool == "topfd"


@pytest.mark.asyncio
async def test_create_draft_rejects_invalid_parent_state(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    # Seed a PENDING parent (not in VALID_PARENT_STATES).
    await store.ensure_lineage_root("pr", "/data/f.raw", thread_id=TH)
    pending = NodeFact(
        node_id="pr", root_id="pr", parent_node_id=None, job_group_id=None,
        tool="msconvert", params={}, status="PENDING",
    )
    await store.insert_node(pending)

    with pytest.raises(NodeLineageError):
        await draft_manager.create_draft(
            parent_node_id="pr", tool="topfd", input_specs=[],
            params={"max_charge": 30}, thread_id=TH
        )


@pytest.mark.asyncio
async def test_create_draft_rejects_missing_parent(
    draft_manager: DraftManager,
) -> None:
    with pytest.raises(NodeLineageError):
        await draft_manager.create_draft(
            parent_node_id="ghost", tool="topfd", input_specs=[], params={}, thread_id=TH
        )


@pytest.mark.asyncio
async def test_create_draft_rejects_bogus_params(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    with pytest.raises(ParamValidationError) as excinfo:
        await draft_manager.create_draft(
            parent_node_id=parent.node_id,
            tool="topfd",
            input_specs=[],
            # max_charge must be integer; supplying a string triggers schema.
            params={"max_charge": "not-an-int"}, thread_id=TH
        )
    assert excinfo.value.field_errors
    # At least one error points at "max_charge".
    fields = {e["field"] for e in excinfo.value.field_errors}
    assert "max_charge" in fields


# ── edit_draft_params ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_edit_draft_params_happy_path(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    draft = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    updated = await draft_manager.edit_draft_params(
        draft.node_id, {"max_charge": 50},
    )
    assert updated.params == {"max_charge": 50}


@pytest.mark.asyncio
async def test_edit_draft_params_rejects_non_draft_non_failed(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)  # COMPLETED node
    with pytest.raises(NodeLineageError) as ei:
        await draft_manager.edit_draft_params(parent.node_id, {})
    # AWAITING_APPROVAL is retired: the guard only allows DRAFT/FAILED and its
    # message must no longer mention the dead status.
    assert "AWAITING_APPROVAL" not in str(ei.value)


# ── delete_node ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delete_node_without_cascade_fails_if_has_children(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    a = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    await draft_manager.create_draft(
        parent_node_id=a.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    with pytest.raises(NodeLineageError):
        await draft_manager.delete_node(a.node_id, cascade=False)


@pytest.mark.asyncio
async def test_delete_node_with_cascade_removes_all(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    a = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    b = await draft_manager.create_draft(
        parent_node_id=a.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    report = await draft_manager.delete_node(a.node_id, cascade=True)
    assert set(report.deleted) == {a.node_id, b.node_id}
    assert await store.get_node(a.node_id) is None
    assert await store.get_node(b.node_id) is None


@pytest.mark.asyncio
async def test_delete_node_physically_removes_output_dir(
    store: JobStore, draft_manager: DraftManager, tmp_path: Path,
) -> None:
    parent = await _seed_parent_completed(store)
    out_dir = tmp_path / "draft-out"
    out_dir.mkdir()
    (out_dir / "artifact.txt").write_text("hello")

    d = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir=str(out_dir), thread_id=TH
    )
    report = await draft_manager.delete_node(d.node_id, cascade=False)
    assert not out_dir.exists()
    assert str(out_dir) in report.removed_paths


# ── run_draft ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_draft_blocked_by_draft_ancestor(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    a = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    b = await draft_manager.create_draft(
        parent_node_id=a.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    with pytest.raises(NodeLineageError):
        await draft_manager.run_draft(b.node_id)


@pytest.mark.asyncio
async def test_run_draft_happy_path(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    d = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir="/tmp/out-rd", thread_id=TH
    )
    ref = await draft_manager.run_draft(d.node_id)
    assert ref.node_id == d.node_id
    await asyncio.sleep(0.05)
    # NodeRun version 1 should exist.
    runs = await store.list_node_runs(d.node_id)
    assert len(runs) == 1
    assert runs[0].version == 1


# ── run_to_target: prefix commit ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_run_to_target_without_draft_blocks(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)

    report = await draft_manager.run_to_target(parent.node_id)

    assert report.committed == []
    assert report.blocked_at is not None
    assert report.blocked_at["node_id"] == parent.node_id
    assert report.blocked_at["errors"][0]["message"] == "no DRAFT steps to submit"


@pytest.mark.asyncio
async def test_run_to_target_prefix_commit_blocked(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    """A chain A→B→C→D where B has invalid params.

    Expectation: A is submitted (committed list has 1 entry), B is blocked,
    C and D remain DRAFT.
    """
    parent = await _seed_parent_completed(store)
    a = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir="/tmp/out-A", thread_id=TH
    )
    b = await draft_manager.create_draft(
        parent_node_id=a.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir="/tmp/out-B", thread_id=TH
    )
    c = await draft_manager.create_draft(
        parent_node_id=b.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir="/tmp/out-C", thread_id=TH
    )
    d = await draft_manager.create_draft(
        parent_node_id=c.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, output_dir="/tmp/out-D", thread_id=TH
    )

    # Now poison B's params so submit-time validation fails.
    # Direct store bypass to get past edit_draft_params' schema check.
    from topdown_agent.runtime.models import compute_params_fingerprint
    import json as _json
    # Write invalid params directly to the DB.
    async with store.transaction() as db:
        await db.execute(
            "UPDATE nodes SET params_json = ?, params_fingerprint = ? WHERE node_id = ?",
            (_json.dumps({"max_charge": "not-int"}),
             compute_params_fingerprint({"max_charge": "not-int"}),
             b.node_id),
        )

    report = await draft_manager.run_to_target(d.node_id)
    assert len(report.committed) == 1
    assert report.committed[0]["node_id"] == a.node_id
    assert report.blocked_at is not None
    assert report.blocked_at["node_id"] == b.node_id

    # C and D remain DRAFT.
    c_node = await store.get_node(c.node_id)
    d_node = await store.get_node(d.node_id)
    assert c_node is not None and c_node.status == "DRAFT"
    assert d_node is not None and d_node.status == "DRAFT"


# ── fork_node ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_fork_node_copies_params_and_lineage(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    """Forking a node creates a NEW DRAFT sharing the source's parents/tool,
    copying its params, leaving the source untouched (no in-place version)."""
    parent = await _seed_parent_completed(store)
    draft = await draft_manager.create_draft(
        parent_node_id=parent.node_id,
        tool="topfd",
        input_specs=[InputSpec(
            path="/out/p1/f.mzML", input_type=InputType.PRIMARY,
            name="spectrum", source_node_id=parent.node_id,
        )],
        params={"max_charge": 30, "max_mass": 70000.0}, thread_id=TH
    )

    fork = await draft_manager.fork_node(draft.node_id)

    # Distinct node, same lineage + tool + params.
    assert fork.node_id != draft.node_id
    assert fork.status == "DRAFT"
    assert fork.tool == "topfd"
    assert fork.parent_node_ids == draft.parent_node_ids
    assert fork.root_id == draft.root_id
    assert fork.params == {"max_charge": 30, "max_mass": 70000.0}
    assert fork.metadata.get("forked_from") == draft.node_id
    # Fresh output dir — must not overwrite the source's outputs.
    assert fork.output_dir is None
    # Inputs carried over verbatim.
    assert [i.path for i in fork.inputs] == [i.path for i in draft.inputs]

    # Source is untouched (still its own DRAFT, not versioned).
    src = await store.get_node(draft.node_id)
    assert src is not None and src.status == "DRAFT"


@pytest.mark.asyncio
async def test_fork_node_applies_new_params(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    draft = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    fork = await draft_manager.fork_node(draft.node_id, new_params={"max_charge": 50})
    assert fork.params == {"max_charge": 50}
    # Source params unchanged.
    src = await store.get_node(draft.node_id)
    assert src is not None and src.params == {"max_charge": 30}


@pytest.mark.asyncio
async def test_fork_completed_node(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    """Forking a COMPLETED node is the canonical 'change params & re-run' —
    the COMPLETED source stays immutable, the fork is a fresh DRAFT."""
    parent = await _seed_parent_completed(store)
    child = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    # Drive the child to COMPLETED via the store (no executor needed).
    await store.update_node_running(child.node_id, "run-child")
    await store.finalize_node(
        child.node_id,
        ToolResult(
            tool="topfd", run_id="run-child", status="completed",
            output_dir="/out/child", output_files=("/out/child/r.msalign",),
            params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ),
    )
    completed = await store.get_node(child.node_id)
    assert completed is not None and completed.status == "COMPLETED"

    fork = await draft_manager.fork_node(child.node_id)
    assert fork.status == "DRAFT"
    assert fork.tool == "topfd"
    assert fork.parent_node_ids == child.parent_node_ids
    # COMPLETED source untouched.
    src = await store.get_node(child.node_id)
    assert src is not None and src.status == "COMPLETED"


@pytest.mark.asyncio
async def test_fork_node_rejects_rootless(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    """A root node (no parents) cannot be forked — create_draft needs a parent."""
    parent = await _seed_parent_completed(store)  # root: parent_node_id=None
    assert parent.parent_node_ids == []
    with pytest.raises(NodeLineageError):
        await draft_manager.fork_node(parent.node_id)


@pytest.mark.asyncio
async def test_fork_node_rejects_missing(draft_manager: DraftManager) -> None:
    with pytest.raises(NodeLineageError):
        await draft_manager.fork_node("ghost")


# ── submit-time input auto-derivation (agent chain path) ──────────────────

@pytest.mark.asyncio
async def test_submit_derives_inputs_from_parent_outputs(
    store: JobStore, job_manager: JobManager, draft_manager: DraftManager,
) -> None:
    """A draft created with empty input_specs (agent path) derives its
    PRIMARY input from the parent's actual outputs at submit time."""
    parent = await _seed_parent_completed(store)  # msconvert, outputs f.mzML
    # topfd child with NO inputs (what the agent's create_draft produces).
    child = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=[],
        params={"max_charge": 30}, thread_id=TH
    )
    eff = await job_manager._derive_effective_inputs(
        (await store.get_node(child.node_id)),  # type: ignore[arg-type]
    )
    assert len(eff) == 1
    assert eff[0].input_type.value == "primary"
    assert eff[0].path == "/out/p1/f.mzML"
    assert eff[0].source_node_id == parent.node_id


@pytest.mark.asyncio
async def test_submit_derivation_rejects_missing_external_fasta(
    store: JobStore, job_manager: JobManager, draft_manager: DraftManager,
) -> None:
    await store.ensure_lineage_root("topfd-parent", "/data/f.raw", thread_id=TH)
    parent = NodeFact(
        node_id="topfd-parent", root_id="topfd-parent", parent_node_id=None,
        job_group_id=None, tool="topfd", params={}, status="PENDING",
    )
    await store.insert_node(parent)
    await store.update_node_running(parent.node_id, "run-topfd")
    await store.finalize_node(
        parent.node_id,
        ToolResult(
            tool="topfd", run_id="run-topfd", status="completed",
            output_dir="/out/p1",
            output_files=(
                "/out/p1/f_ms2.msalign",
                "/out/p1/f_ms2.feature",
            ),
            params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ),
    )
    child = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="toppic", input_specs=[],
        params={}, thread_id=TH
    )
    with pytest.raises(NodeLineageError, match="missing fasta"):
        await job_manager._derive_effective_inputs(
            (await store.get_node(child.node_id)),  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_submit_derives_inputs_from_all_multi_parents(
    store: JobStore, job_manager: JobManager, draft_manager: DraftManager,
) -> None:
    await store.ensure_lineage_root("root-iq", "/data/f.raw", thread_id=TH)
    for nid in ("pa", "pb"):
        parent = NodeFact(
            node_id=nid, root_id="root-iq", parent_node_id=None,
            job_group_id=None, tool="philosopher-report", params={}, status="PENDING",
        )
        await store.insert_node(parent)
        await store.update_node_running(nid, f"run-{nid}")
        await store.finalize_node(
            nid,
            ToolResult(
                tool="philosopher-report", run_id=f"run-{nid}", status="completed",
                output_dir=f"/out/{nid}",
                output_files=(f"/out/{nid}/run.mzML", f"/out/{nid}/psm.tsv"),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
    child = await draft_manager.create_draft(
        parent_node_id="", parent_node_ids=["pa", "pb"],
        tool="ionquant", input_specs=[], params={}, thread_id=TH
    )

    eff = await job_manager._derive_effective_inputs(
        (await store.get_node(child.node_id)),  # type: ignore[arg-type]
    )

    assert {s.path for s in eff} == {
        "/out/pa/run.mzML", "/out/pa/psm.tsv",
        "/out/pb/run.mzML", "/out/pb/psm.tsv",
    }
    assert {s.source_node_id for s in eff} == {"pa", "pb"}


@pytest.mark.asyncio
async def test_submit_respects_explicit_inputs(
    store: JobStore, job_manager: JobManager, draft_manager: DraftManager,
) -> None:
    """When a node already has a PRIMARY input (canvas path), derivation is
    skipped and the explicit inputs are used unchanged."""
    parent = await _seed_parent_completed(store)
    explicit = [InputSpec(
        path="/custom/path.mzML", input_type=InputType.PRIMARY,
        name="input_0", source_node_id=parent.node_id,
    )]
    child = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd", input_specs=explicit,
        params={"max_charge": 30}, thread_id=TH
    )
    eff = await job_manager._derive_effective_inputs(
        (await store.get_node(child.node_id)),  # type: ignore[arg-type]
    )
    assert [s.path for s in eff] == ["/custom/path.mzML"]


# ── build_pipeline_chain (agent one-call chain) ───────────────────────────

@pytest.mark.asyncio
async def test_build_pipeline_chain_links_and_externals(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)  # acts as dataset/root
    chain = await draft_manager.build_pipeline_chain(
        parent.node_id,
        steps=[
            {"tool": "topfd", "params": {"max_charge": 30}},
            {"tool": "toppic", "params": {}, "external": {"fasta": "/db/up.fasta"}},
        ],
    )
    assert [n.tool for n in chain] == ["topfd", "toppic"]
    # Chain is linked: topfd→toppic; topfd's parent is the seed.
    topfd, toppic = chain
    assert topfd.parent_node_id == parent.node_id
    assert toppic.parent_node_id == topfd.node_id
    assert all(n.status == "DRAFT" for n in chain)
    # PRIMARY inputs are empty (derived at submit); FASTA rides as EXTERNAL.
    assert topfd.inputs == []
    ext = [s for s in toppic.inputs if s.input_type.value == "external"]
    assert len(ext) == 1 and ext[0].name == "fasta" and ext[0].path == "/db/up.fasta"


@pytest.mark.asyncio
async def test_build_pipeline_chain_rejects_empty(draft_manager: DraftManager) -> None:
    with pytest.raises(NodeLineageError):
        await draft_manager.build_pipeline_chain("whatever", steps=[])


# ── preview_run (rich run_draft approval) ──────────────────────────────────

@pytest.mark.asyncio
async def test_preview_run_single_returns_self(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    draft = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd",
        input_specs=[InputSpec(
            path="/out/p1/f.mzML", input_type=InputType.PRIMARY,
            name="spectrum", source_node_id=parent.node_id)],
        params={"max_charge": 30, "max_mass": 70000.0}, thread_id=TH
    )
    steps = await draft_manager.preview_run(draft.node_id, "single")
    assert [s["node_id"] for s in steps] == [draft.node_id]
    assert steps[0]["tool"] == "topfd"
    assert steps[0]["valid"] is True
    assert steps[0]["display_params"]["max_charge"] == 30


@pytest.mark.asyncio
async def test_preview_run_to_target_chain_root_first(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    a = await draft_manager.create_draft(
        parent_node_id=parent.node_id, tool="topfd",
        input_specs=[InputSpec(
            path="/out/p1/f.mzML", input_type=InputType.PRIMARY,
            name="spectrum", source_node_id=parent.node_id)],
        params={"max_charge": 30, "max_mass": 70000.0}, thread_id=TH
    )
    b = await draft_manager.create_draft(
        parent_node_id=a.node_id, tool="topfd",
        input_specs=[], params={"max_charge": 20, "max_mass": 50000.0}, thread_id=TH
    )
    steps = await draft_manager.preview_run(b.node_id, "to_target")
    # Root-first: ancestor a before self b.
    assert [s["node_id"] for s in steps] == [a.node_id, b.node_id]
    assert all(s["valid"] for s in steps)


@pytest.mark.asyncio
async def test_preview_run_single_non_draft_returns_empty(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)  # COMPLETED, not DRAFT
    assert await draft_manager.preview_run(parent.node_id, "single") == []


@pytest.mark.asyncio
async def test_preview_run_flags_invalid_params(
    store: JobStore, draft_manager: DraftManager,
) -> None:
    parent = await _seed_parent_completed(store)
    # Insert a DRAFT node directly with schema-invalid params (bypassing
    # create_draft's validation) to exercise the valid=False path.
    bad = NodeFact(
        node_id="bad1", root_id=parent.root_id, parent_node_id=parent.node_id,
        job_group_id=None, tool="topfd",
        params={"max_charge": "not-an-int"}, status="DRAFT",
    )
    await store.insert_node(bad)
    steps = await draft_manager.preview_run("bad1", "single")
    assert len(steps) == 1
    assert steps[0]["valid"] is False
    assert steps[0]["errors"]

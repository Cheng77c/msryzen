"""dag_runner: workflow template → JobManager.submit_step sequence.

Uses the same FakeToolService / FakeRunHandle pattern as test_job_manager.py.
A minimal 2- and 3-step template is hand-built in tests to avoid coupling to
specific yaml templates (the template_loader is exercised separately).
"""
from __future__ import annotations

import asyncio
import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.dag_runner import (
    _ROLE_BY_EXT,
    WorkflowRef,
    _attribute_inputs,
    _collect_input_paths,
    _role_for,
    _topological_order,
    submit_workflow,
)
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from topdown_agent.service.specs import TOOL_SPECS, InputRole
from topdown_agent.templates.models import InputBinding
from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.service import checks

TH = "t-test"


# ── Minimal template stand-ins (same shape as templates.WorkflowTemplate) ────


@dataclass
class _Step:
    step_id: str
    tool: str
    params: dict = field(default_factory=dict)
    inputs: tuple = ()
    map_over: str | None = None


@dataclass
class _Edge:
    src: str
    dst: str


@dataclass
class _Template:
    id: str
    steps: list[_Step]
    edges: list[_Edge]


# ── FakeToolService (copied minimal from test_job_manager) ────────────────────


# Where a fake run "wrote". The node's run record (.run/status.json, ro-crate)
# is written into the result's output_dir, so a fixed path here put those files
# at a shared location on the host (/out; C:\out on Windows). Per test instead.
_OUT = Path("/nonexistent-test-output")


@pytest.fixture(autouse=True)
def _isolated_out(tmp_path: Path) -> None:
    global _OUT
    _OUT = tmp_path / "fake-run-out"
    _OUT.mkdir()


_run_seq = itertools.count()


def _result(tool: str, status: str = "completed",
            outs: tuple[str, ...] = ()) -> ToolResult:
    now = _utcnow()
    return ToolResult(
        tool=tool, run_id=f"run-{tool}",
        status=status, output_dir=str(_OUT), output_files=outs,
        params_used={}, exit_code=0 if status == "completed" else 1,
        started_at=now, finished_at=now, duration_seconds=0.1,
    )


class _FakeRunHandle:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None
        self._done = asyncio.Event()
        # Auto-complete on creation — these tests don't exercise progress.
        self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def status(self) -> str:
        return self._result.status

    def cancel(self) -> bool:
        return False

    async def wait(self, timeout: float | None = None) -> ToolResult:
        await self._done.wait()
        return self._result

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        return self._result


class _FakeToolService:
    def __init__(self) -> None:
        self._results: dict[str, ToolResult] = {}
        self.calls: list[dict] = []

    def set(self, tool: str, result: ToolResult) -> None:
        self._results[tool] = result

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        r = self._results.get(tool)
        self.calls.append({"tool": tool,
                           "inputs": [i.path for i in input_specs]})
        if r is None:
            raise RuntimeError(f"no result configured for {tool}")
        # Fresh run_id per submission: a step that fans out runs the same tool
        # once per shard, and JobManager keys in-flight work by run_id — reusing
        # one id makes the second shard wait on the first shard's handle.
        return _FakeRunHandle(replace(r, run_id=f"{r.run_id}-{next(_run_seq)}"))


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest.fixture
def fake_svc() -> _FakeToolService:
    return _FakeToolService()


@pytest_asyncio.fixture
async def manager(fake_svc: _FakeToolService, tmp_path: Path, store: JobStore) -> JobManager:
    return JobManager(
        service=fake_svc, workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )


# ── Unit tests for helpers ───────────────────────────────────────────────────


class TestTopologicalOrder:
    def test_linear_chain(self) -> None:
        steps = [_Step("a", "t1"), _Step("b", "t2"), _Step("c", "t3")]
        edges = [_Edge("a", "b"), _Edge("b", "c")]
        order = _topological_order(steps, edges)
        assert [s.step_id for s in order] == ["a", "b", "c"]

    def test_diamond(self) -> None:
        # a → b → d; a → c → d
        steps = [_Step(s, "t") for s in ("a", "b", "c", "d")]
        edges = [_Edge("a", "b"), _Edge("a", "c"), _Edge("b", "d"), _Edge("c", "d")]
        order = [s.step_id for s in _topological_order(steps, edges)]
        # a first, d last; b/c between
        assert order[0] == "a"
        assert order[-1] == "d"
        assert set(order[1:3]) == {"b", "c"}

    def test_cycle_raises(self) -> None:
        steps = [_Step("a", "t"), _Step("b", "t")]
        edges = [_Edge("a", "b"), _Edge("b", "a")]
        with pytest.raises(ValueError, match="cycle"):
            _topological_order(steps, edges)


class _FakeSpec:
    def __init__(self, exts: tuple[str, ...], capabilities: tuple[str, ...] = ()) -> None:
        self.supported_input_extensions = exts
        self.input_roles: tuple[InputRole, ...] = ()
        self.capabilities = capabilities


class TestCollectInputPaths:
    def test_root_msfragger_pulls_raw_files(self) -> None:
        step = _Step("search", "msfragger-closed")
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML", "/data/b.mzML"],
            fasta_path="/db.fas",
            spec=_FakeSpec((".mzML",)),
        )
        assert paths == ["/data/a.mzML", "/data/b.mzML"]

    def test_root_philosopher_database_pulls_fasta(self) -> None:
        step = _Step("db", "philosopher-database")
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML"],
            fasta_path="/db.fas",
            spec=_FakeSpec((".fasta",), ("decoy_database_producer",)),
        )
        assert paths == ["/db.fas"]

    def test_a_tool_that_declares_slots_gets_every_one_of_them(self) -> None:
        """The case the name rule could not express.

        A search engine a customer integrates needs a spectrum file AND a
        database. `supported_input_extensions` is a flat union — it says the
        tool can read both kinds, not that it needs one of each — so the old
        root rule handed it the mzML alone and the run died inside
        validate_inputs on a missing slot.
        """
        step = _Step("search", "some-search-engine")
        spec = _FakeSpec((".mzML", ".fasta"))
        spec.input_roles = (
            InputRole("database", (".fasta", ".fa")),
            InputRole("spectra", (".mzml",)),
        )
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML"], fasta_path="/db.fasta", spec=spec,
        )
        assert paths == ["/db.fasta", "/data/a.mzML"]

    def test_a_fasta_only_tool_needs_no_name_check(self) -> None:
        """Same answer the hardcoded `philosopher-database` branch gives, from
        the declaration instead of the name."""
        step = _Step("db", "a-customers-decoy-tool")
        spec = _FakeSpec((".fasta",))
        spec.input_roles = (InputRole("database", (".fasta", ".fa", ".fas")),)
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML"], fasta_path="/db.fas", spec=spec,
        )
        assert paths == ["/db.fas"]

    def test_one_file_does_not_fill_two_slots(self) -> None:
        step = _Step("x", "t")
        spec = _FakeSpec((".fasta",))
        spec.input_roles = (InputRole("target", (".fasta",)),
                            InputRole("decoy", (".fasta",)))
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=[], fasta_path="/db.fasta", spec=spec,
        )
        assert paths == ["/db.fasta"]

    def test_an_unfillable_slot_is_left_to_the_tool_to_report(self) -> None:
        """Not an omission. validate_inputs names the missing role and is the
        one that knows whether it was required; a second judgement here would
        be free to disagree with it."""
        step = _Step("search", "t")
        spec = _FakeSpec((".mzML", ".fasta"))
        spec.input_roles = (InputRole("database", (".fasta",)),
                            InputRole("spectra", (".mzml",)))
        paths = _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML"], fasta_path=None, spec=spec,
        )
        assert paths == ["/data/a.mzML"]


    def test_downstream_filters_by_extension(self) -> None:
        step = _Step("rescore", "percolator")
        edges = [_Edge("search", "rescore")]
        outs = {"search": ["/out/s.pepXML", "/out/s.pin", "/out/s.tsv"]}
        paths = _collect_input_paths(
            step, edges=edges, outputs_by_step=outs,
            raw_files=[], fasta_path=None,
            spec=_FakeSpec((".pin",)),
        )
        assert paths == ["/out/s.pin"]

    def test_downstream_fails_when_parent_has_no_supported_extension(self) -> None:
        step = _Step("rescore", "percolator")
        edges = [_Edge("search", "rescore")]
        outs = {"search": ["/out/s.pepXML", "/out/search.log"]}
        with pytest.raises(ValueError, match="produced no supported input"):
            _collect_input_paths(
                step, edges=edges, outputs_by_step=outs,
                raw_files=[], fasta_path=None,
                spec=_FakeSpec((".pin",)),
            )

    def test_binding_reaches_past_the_dag_for_the_original_runs(self) -> None:
        """DIA-NN quantifies the workflow's own spectra, not its parent's output.

        Without a binding a non-root step can only see its predecessors, so
        DIA-NN was handed diaTracer's pseudo-DDA mzML and identified nothing.
        """
        step = _Step("diann_quant", "diann", inputs=(
            InputBinding("spectra", "workflow.raw"),
            InputBinding("library", "build_library.tsv"),
        ))
        edges = [_Edge("build_library", "diann_quant"),
                 _Edge("pasef_convert", "diann_quant")]
        outs = {"build_library": ["/out/library.tsv", "/out/log.txt"],
                "pasef_convert": ["/out/run_diatracer.mzML"]}
        paths = _collect_input_paths(
            step, edges=edges, outputs_by_step=outs,
            raw_files=["/data/run.d"], fasta_path=None,
            spec=_FakeSpec((".d", ".mzML", ".tsv")),
        )
        assert paths == ["/data/run.d", "/out/library.tsv"]

    def test_binding_without_suffix_takes_every_output_of_that_step(self) -> None:
        step = _Step("report", "philosopher-report",
                     inputs=(InputBinding("psm", "quant"),))
        edges = [_Edge("quant", "report")]
        outs = {"quant": ["/out/psm.tsv", "/out/peptide.tsv"]}
        paths = _collect_input_paths(
            step, edges=edges, outputs_by_step=outs, raw_files=[],
            fasta_path=None, spec=None,
        )
        assert paths == ["/out/psm.tsv", "/out/peptide.tsv"]

    def test_binding_selects_topfd_ms2_msalign_for_toppic(self) -> None:
        step = _Step(
            "search",
            "toppic",
            inputs=(
                InputBinding("spectra", "deconv._ms2.msalign"),
                InputBinding("fasta", "workflow.fasta"),
                InputBinding("feature", "deconv._ms2.feature"),
            ),
        )
        paths = _collect_input_paths(
            step,
            edges=[_Edge("deconv", "search")],
            outputs_by_step={
                "deconv": [
                    "/out/sample_ms1.msalign",
                    "/out/sample_ms2.msalign",
                    "/out/sample_ms2.feature",
                ]
            },
            raw_files=[],
            fasta_path="/db/proteome.fasta",
            spec=_FakeSpec((".msalign",)),
        )
        assert paths == [
            "/out/sample_ms2.msalign",
            "/db/proteome.fasta",
            "/out/sample_ms2.feature",
        ]

    def test_binding_can_pull_the_workflow_fasta(self) -> None:
        step = _Step("search", "msfragger-closed",
                     inputs=(InputBinding("fasta", "workflow.fasta"),))
        paths = _collect_input_paths(
            step, edges=[_Edge("convert", "search")], outputs_by_step={},
            raw_files=["/data/a.mzML"], fasta_path="/db.fas", spec=None,
        )
        assert paths == ["/db.fas"]

    def test_steps_without_bindings_keep_the_old_behaviour(self) -> None:
        step = _Step("rescore", "percolator")
        paths = _collect_input_paths(
            step, edges=[_Edge("search", "rescore")],
            outputs_by_step={"search": ["/out/s.pin", "/out/s.pepXML"]},
            raw_files=[], fasta_path=None, spec=_FakeSpec((".pin",)),
        )
        assert paths == ["/out/s.pin"]

    def test_root_step_reads_the_raw_files(self) -> None:
        step = _Step("A", "msconvert")
        out = _collect_input_paths(
            step, edges=[], outputs_by_step={}, raw_files=["/raw/x.raw"],
            fasta_path=None, spec=None,
        )
        assert out == ["/raw/x.raw"]


# ── End-to-end integration tests ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_linear_workflow_runs_all_steps(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    # Use real tools (msconvert + topfd) so spec.supported_input_extensions lookup works.
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    fake_svc.set("topfd", _result("topfd", outs=("/out/a_ms2.msalign",)))

    template = _Template(
        id="test-linear",
        steps=[_Step("convert", "msconvert"), _Step("deconv", "topfd")],
        edges=[_Edge("convert", "deconv")],
    )
    ref = await submit_workflow(
        manager,
        template=template,
        raw_files=["/data/a.raw"],
        fasta_path=None,
        output_root=tmp_path, thread_id=TH
    )
    assert isinstance(ref, WorkflowRef)
    assert ref.ok is True
    assert ref.failed_at is None
    assert len(ref.steps) == 2
    assert ref.steps[0].step_id == "convert"
    assert ref.steps[1].step_id == "deconv"
    assert all(s.status == "COMPLETED" for s in ref.steps)
    assert ref.head_node_id == ref.steps[0].node_id
    assert ref.tail_node_id == ref.steps[1].node_id


@pytest.mark.asyncio
async def test_map_over_runs_one_step_per_upstream_artifact(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    """DIA-Umpire splits one run into _Q1/_Q2/_Q3 and FragPipe rescores each.

    Executing the branch once handed Percolator a single .pin and dropped the
    other two shards without a word.
    """
    fake_svc.set("diaumpire", _result("diaumpire", outs=(
        "/out/run_Q1.mzML", "/out/run_Q2.mzML", "/out/run_Q3.mzML")))
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=(
        "/out/run_Q1.pin", "/out/run_Q2.pin", "/out/run_Q3.pin")))
    fake_svc.set("percolator", _result("percolator", outs=("/out/psms.tsv",)))

    template = _Template(
        id="test-fanout",
        steps=[
            _Step("umpire", "diaumpire"),
            _Step("search", "msfragger-closed"),
            _Step("rescore", "percolator", map_over="search"),
        ],
        edges=[_Edge("umpire", "search"), _Edge("search", "rescore")],
    )
    ref = await submit_workflow(
        manager, template=template, raw_files=["/data/dia.mzML"],
        fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    assert ref.ok is True
    rescores = [s for s in ref.steps if s.tool == "percolator"]
    assert [s.step_id for s in rescores] == [
        "rescore[run_Q1]", "rescore[run_Q2]", "rescore[run_Q3]"
    ]
    # each shard gets its own directory, so their outputs don't collide
    assert len({s.output_dir for s in rescores}) == 3
    # and each shard is fed only its own .pin — percolator takes exactly one
    submitted = [c for c in fake_svc.calls if c["tool"] == "percolator"]
    assert [sorted(p for p in c["inputs"] if p.endswith(".pin"))
            for c in submitted] == [[str(Path(f"/out/run_Q{i}.pin"))] for i in (1, 2, 3)]


@pytest.mark.asyncio
async def test_map_over_with_no_shardable_outputs_fails(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/convert.log",)))

    template = _Template(
        id="test-empty-fanout",
        steps=[
            _Step("convert", "msconvert"),
            _Step("rescore", "percolator", map_over="convert"),
        ],
        edges=[_Edge("convert", "rescore")],
    )
    ref = await submit_workflow(
        manager, template=template, raw_files=["/data/a.raw"],
        fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    assert ref.ok is False
    assert ref.failed_at == "rescore"
    assert ref.steps[-1].status == "SUBMIT_FAILED"
    assert "no shardable artifacts" in (ref.steps[-1].error or "")


@pytest.mark.asyncio
async def test_auto_fanout_single_input_root_tools(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    fake_svc.set("diaumpire", _result("diaumpire", outs=("/out/a_Q1.mzML",)))
    template = _Template(
        id="test-dia-root-fanout",
        steps=[_Step("umpire", "diaumpire")],
        edges=[],
    )

    ref = await submit_workflow(
        manager, template=template,
        raw_files=["/data/a.mzML", "/data/b.mzML"],
        fasta_path=None, output_root=tmp_path, thread_id=TH
    )

    assert ref.ok is True
    assert [s.step_id for s in ref.steps] == ["umpire[a]", "umpire[b]"]
    submitted = [c for c in fake_svc.calls if c["tool"] == "diaumpire"]
    assert [c["inputs"] for c in submitted] == [[str(Path("/data/a.mzML"))],
                                                [str(Path("/data/b.mzML"))]]


class _PerRunToolService(_FakeToolService):
    """topfd writes <run>_ms2.msalign per input and fails on run "b"."""

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        paths = [i.path for i in input_specs]
        if tool == "topfd":
            stem = Path(paths[0]).name.split(".", 1)[0]
            self._results["topfd"] = _result(
                "topfd", status="failed" if stem == "b" else "completed",
                outs=(f"/out/{stem}_ms2.msalign",))
        return await super().submit(tool, input_specs, output_dir, params)


@pytest.mark.asyncio
async def test_a_per_run_chain_fans_out_and_survives_one_bad_run(
    store: JobStore, tmp_path: Path,
) -> None:
    """Several spectra into topfd → toppic: topfd runs once per file, toppic
    follows its runs one msalign at a time, and a corrupt run drops out alone.
    Before, topfd refused the batch ("requires exactly one input file"), and a
    single failed run stopped the whole walk."""
    svc = _PerRunToolService()
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="test-td-fanout",
        steps=[_Step("deconv", "topfd"), _Step("search", "toppic")],
        edges=[_Edge("deconv", "search")],
    )
    ref = await submit_workflow(
        jm, template=template,
        raw_files=["/data/a.mzML", "/data/b.mzML", "/data/c.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH
    )

    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"deconv[a]": "COMPLETED", "deconv[b]": "FAILED",
                      "deconv[c]": "COMPLETED",
                      "search[a]": "COMPLETED", "search[c]": "COMPLETED"}
    searched = [c["inputs"] for c in svc.calls if c["tool"] == "toppic"]
    assert len(searched) == 2
    assert all(sum(p.endswith(".msalign") for p in ins) == 1 for ins in searched)
    assert ref.failed_at == "deconv[b]" and ref.ok is False


@pytest.mark.asyncio
async def test_a_decoding_failure_names_the_damaged_input(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """Each tool words a damaged mzML array differently; the step's error names
    the file and the spectrum so the agent does not guess ("unsupported
    compression", "truncated file")."""
    from tests.runtime.test_mzml_integrity import write_mzml
    raw = tmp_path / "a.mzML"
    write_mzml(raw, bad_spectrum=2)
    failed = replace(_result("topfd", status="failed"),
                     error_message="topfd failed with exit code 3",
                     log_tail="Parsing error: 'zlib::inflate failed with code -3 .'")
    fake_svc.set("topfd", failed)
    template = _Template(id="t-damaged", steps=[_Step("deconv", "topfd")], edges=[])
    ref = await submit_workflow(manager, template=template, raw_files=[str(raw)],
                                fasta_path=None, output_root=tmp_path / "out", thread_id=TH)
    error = ref.steps[0].error or ""
    assert "damaged input: a.mzML: 1 of 3" in error and "spectrum index 2" in error


@pytest.mark.asyncio
async def test_a_decoding_failure_says_which_inputs_it_could_not_finish_checking(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path, monkeypatch,
) -> None:
    """A scan that ran out of time is reported as such, not as a clean result."""
    from tests.runtime.test_mzml_integrity import write_mzml
    from topdown_agent.runtime import mzml_integrity
    raw = tmp_path / "big.mzML"
    write_mzml(raw, bad_spectrum=None, n=600)
    real = mzml_integrity.check_inputs
    monkeypatch.setattr(mzml_integrity, "check_inputs",
                        lambda paths, **kw: real(paths, max_seconds=0.0, workers=1))
    failed = replace(_result("maxquant", status="failed"),
                     error_message="maxquant failed with exit code -6",
                     log_tail="at PluginRawMzMl.MzMLRawFile.DecompressZlib(Byte[] binaryArray)")
    fake_svc.set("maxquant", failed)
    template = _Template(id="t-unchecked", steps=[_Step("mq", "maxquant")], edges=[])
    ref = await submit_workflow(manager, template=template, raw_files=[str(raw)],
                                fasta_path=None, output_root=tmp_path / "out", thread_id=TH)
    error = ref.steps[0].error or ""
    assert "not fully checked within the time limit: big.mzML" in error


class _PerRunSubmitError(_PerRunToolService):
    """Like _PerRunToolService, but the submit of run "b" raises."""

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        if tool == "topfd" and Path(input_specs[0].path).name.startswith("b."):
            raise RuntimeError("refused")
        return await super().submit(tool, input_specs, output_dir, params)


@pytest.mark.asyncio
async def test_an_aggregate_after_a_partial_per_run_chain_is_skipped(
    store: JobStore, tmp_path: Path,
) -> None:
    """deconv[b] fails; search carries on for a and c, but the aggregating
    step must not run on two of three samples."""
    svc = _PerRunToolService()
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))
    svc.set("ionquant", _result("ionquant", outs=("/out/combined.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="t-partial",
        steps=[_Step("deconv", "topfd"), _Step("search", "toppic"), _Step("quant", "ionquant")],
        edges=[_Edge("deconv", "search"), _Edge("search", "quant")],
    )
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML", "/data/c.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status["quant"] == "SKIPPED"
    assert "partial batch" in next(s.error for s in ref.steps if s.step_id == "quant")
    assert not any(c["tool"] == "ionquant" for c in svc.calls)


@pytest.mark.asyncio
async def test_a_per_run_step_hangs_under_its_own_shard(
    store: JobStore, tmp_path: Path,
) -> None:
    svc = _PerRunToolService()
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-lineage",
                         steps=[_Step("deconv", "topfd"), _Step("search", "toppic")],
                         edges=[_Edge("deconv", "search")])
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/c.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    node = {s.step_id: s.node_id for s in ref.steps}
    for key in ("a", "c"):
        search = await store.get_node(node[f"search[{key}]"])
        assert search.parent_node_id == node[f"deconv[{key}]"], key


@pytest.mark.asyncio
async def test_a_join_runs_only_the_shards_every_parent_completed(
    store: JobStore, tmp_path: Path,
) -> None:
    svc = _PerRunToolService()   # topfd fails on b; flashdeconv succeeds on all
    svc.set("flashdeconv", _result("flashdeconv", outs=()))
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))

    async def fd_submit(tool, input_specs, output_dir, params=None, _orig=svc.submit):
        if tool == "flashdeconv":
            stem = Path(input_specs[0].path).name.split(".", 1)[0]
            svc._results["flashdeconv"] = _result("flashdeconv", outs=(f"/out/{stem}_fd.tsv",))
        return await _orig(tool, input_specs, output_dir, params)
    svc.submit = fd_submit  # type: ignore[method-assign]
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="t-join",
        steps=[_Step("deconv", "topfd"), _Step("fd", "flashdeconv"), _Step("search", "toppic")],
        edges=[_Edge("deconv", "search"), _Edge("fd", "search")],
    )
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML", "/data/c.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    searched = sorted(s.step_id for s in ref.steps if s.step_id.startswith("search"))
    assert searched == ["search[a]", "search[c]"]


@pytest.mark.asyncio
async def test_a_shard_that_fails_to_submit_is_recorded_under_its_label(
    store: JobStore, tmp_path: Path,
) -> None:
    svc = _PerRunSubmitError()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-submit", steps=[_Step("deconv", "topfd")], edges=[])
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML"],
        fasta_path=None, output_root=tmp_path, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"deconv[a]": "COMPLETED", "deconv[b]": "SUBMIT_FAILED"}
    assert ref.failed_at == "deconv[b]"


class _PerRunDiaUmpire(_FakeToolService):
    """diaumpire writes <run>_Q1.mzML per input run."""

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        if tool == "diaumpire":
            stem = Path(input_specs[0].path).name.split(".", 1)[0]
            self._results["diaumpire"] = _result("diaumpire", outs=(f"/out/{stem}_Q1.mzML",))
        if tool == "msfragger-closed":
            stem = Path([i.path for i in input_specs if i.path.endswith(".mzML")][0]).name.split(".", 1)[0]
            self._results["msfragger-closed"] = _result("msfragger-closed", outs=(f"/out/{stem}.pin",))
        return await super().submit(tool, input_specs, output_dir, params)


@pytest.mark.asyncio
async def test_a_map_over_shard_hangs_under_the_run_it_came_from(
    store: JobStore, tmp_path: Path,
) -> None:
    """umpire[a] writes a_Q1; the mapped child a_Q1 must hang under umpire[a],
    not under the last umpire shard."""
    svc = _PerRunDiaUmpire()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="t-mapover-lineage",
        steps=[_Step("umpire", "diaumpire"),
               _Step("search", "msfragger-closed", map_over="umpire")],
        edges=[_Edge("umpire", "search")],
    )
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    node = {s.step_id: s.node_id for s in ref.steps}
    for run in ("a", "b"):
        child = await store.get_node(node[f"search[{run}_Q1]"])
        assert child.parent_node_id == node[f"umpire[{run}]"], run


@pytest.mark.asyncio
async def test_a_run_named_like_another_runs_product_is_refused(
    store: JobStore, tmp_path: Path,
) -> None:
    """Runs a and a_Q1: umpire[a] writes a_Q1.mzML, which the name-based
    pairing would confuse with run a_Q1. The mapped step must refuse the batch,
    not quietly search the wrong spectra."""
    svc = _PerRunDiaUmpire()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="t-clash",
        steps=[_Step("umpire", "diaumpire"),
               _Step("search", "msfragger-closed", map_over="umpire",
                     inputs=(InputBinding("spectra", "umpire"),))],
        edges=[_Edge("umpire", "search")],
    )
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/a_Q1.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    search = next(s for s in ref.steps if s.step_id == "search")
    assert search.status == "SUBMIT_FAILED" and "ambiguous shard names" in (search.error or "")
    assert "a_Q1.mzML (from run a)" in search.error
    assert not any(c["tool"] == "msfragger-closed" for c in svc.calls)


@pytest.mark.asyncio
async def test_a_per_run_chain_refuses_clashing_names_but_not_plain_prefixes(
    store: JobStore, tmp_path: Path,
) -> None:
    """topfd writes a_ms2.msalign for run a; with a run literally named a_ms2
    the pairing would drop run a's file. run1/run10 are ordinary and pass."""
    svc = _PerRunToolService()
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-chain-clash",
                         steps=[_Step("deconv", "topfd"), _Step("search", "toppic")],
                         edges=[_Edge("deconv", "search")])
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/a_ms2.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path / "clash", thread_id=TH)
    search = next(s for s in ref.steps if s.step_id == "search")
    assert search.status == "SUBMIT_FAILED" and "a_ms2.msalign (from run a)" in search.error

    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/run1.mzML", "/data/run10.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path / "plain", thread_id=TH)
    assert {s.step_id: s.status for s in ref.steps if s.step_id.startswith("search")} == {
        "search[run1]": "COMPLETED", "search[run10]": "COMPLETED"}


@pytest.mark.asyncio
async def test_a_reused_step_does_not_inherit_a_partial_upstream(
    store: JobStore, tmp_path: Path,
) -> None:
    """deconv partially fails this time, but search is reused whole from an
    earlier run, so the aggregate after search still runs."""
    svc = _PerRunToolService()
    svc.set("ionquant", _result("ionquant", outs=("/out/combined.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(
        id="t-reused-partial",
        steps=[_Step("deconv", "topfd"), _Step("search", "toppic"), _Step("quant", "ionquant")],
        edges=[_Edge("deconv", "search"), _Edge("search", "quant")],
    )
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path,
        reused={"search": {"node_id": None, "source": "pinned",
                           "output_files": ["/out/a_prsm.tsv", "/out/b_prsm.tsv"]}}, thread_id=TH)
    status = {s.step_id: s.status for s in ref.steps}
    assert status["quant"] == "COMPLETED", status


@pytest.mark.asyncio
async def test_a_per_run_step_behind_a_partial_upstream_is_marked_partial(
    store: JobStore, tmp_path: Path,
) -> None:
    """The node records that it ran on a partial batch, so a later scoped rerun
    does not take it for a complete one."""
    svc = _PerRunToolService()
    svc.set("toppic", _result("toppic", outs=("/out/x_toppic_prsm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-partial-meta",
                         steps=[_Step("deconv", "topfd"), _Step("search", "toppic")],
                         edges=[_Edge("deconv", "search")])
    ref = await submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML", "/data/b.mzML"],
        fasta_path="/data/db.fasta", output_root=tmp_path, thread_id=TH)
    search_a = await store.get_node(next(s.node_id for s in ref.steps if s.step_id == "search[a]"))
    assert (search_a.metadata or {}).get("partial_batch") is True


@pytest.mark.asyncio
async def test_workflow_nodes_keep_canvas_tab_metadata(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    template = _Template(
        id="test-tab-metadata",
        steps=[_Step("convert", "msconvert")],
        edges=[],
    )

    ref = await submit_workflow(
        manager,
        template=template,
        raw_files=["/data/a.raw"],
        fasta_path=None,
        output_root=tmp_path,
        tab_id="tab-live", thread_id=TH
    )

    node = await manager._store.get_node(ref.steps[0].node_id)
    assert node is not None
    assert node.metadata["workflow_step_id"] == "convert"
    assert node.metadata["tab_id"] == "tab-live"


@pytest.mark.asyncio
async def test_workflow_short_circuits_on_failure(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    fake_svc.set("topfd", _result("topfd", status="failed"))

    template = _Template(
        id="test-fail",
        steps=[_Step("convert", "msconvert"), _Step("deconv", "topfd"), _Step("toppic", "toppic")],
        edges=[_Edge("convert", "deconv"), _Edge("deconv", "toppic")],
    )
    ref = await submit_workflow(
        manager, template=template,
        raw_files=["/data/a.raw"], fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    assert ref.ok is False
    assert ref.failed_at == "deconv"
    # toppic depends on deconv: recorded as skipped, never submitted.
    assert [s.status for s in ref.steps] == ["COMPLETED", "FAILED", "SKIPPED"]
    assert ref.steps[2].node_id == "" and "deconv" in (ref.steps[2].error or "")
    assert [c["tool"] for c in fake_svc.calls] == ["msconvert", "topfd"]


@pytest.mark.asyncio
async def test_a_failure_skips_its_dependents_but_not_independent_branches(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    """Two branches from separate roots: the failed one's child is skipped,
    the other branch runs to the end."""
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/a.mzML",)))
    fake_svc.set("topfd", _result("topfd", status="failed"))
    fake_svc.set("flashdeconv", _result("flashdeconv", outs=("/out/a.tsv",)))
    template = _Template(
        id="test-branches",
        steps=[_Step("deconv", "topfd"), _Step("search", "toppic"),
               _Step("convert", "msconvert"), _Step("fd", "flashdeconv")],
        edges=[_Edge("deconv", "search"), _Edge("convert", "fd")],
    )
    ref = await submit_workflow(
        manager, template=template,
        raw_files=["/data/a.raw"], fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    status = {s.step_id: s.status for s in ref.steps}
    assert status == {"deconv": "FAILED", "search": "SKIPPED",
                      "convert": "COMPLETED", "fd": "COMPLETED"}
    assert ref.failed_at == "deconv" and ref.ok is False


@pytest.mark.asyncio
async def test_unknown_tool_records_submit_failed(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    template = _Template(
        id="test-unknown",
        steps=[_Step("bogus", "not-a-tool")],
        edges=[],
    )
    ref = await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.raw"], fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    assert ref.ok is False
    assert ref.failed_at == "bogus"
    assert ref.steps[0].status == "SUBMIT_FAILED"
    assert "unknown tool" in (ref.steps[0].error or "")


@pytest.mark.asyncio
async def test_overrides_merge_with_template_params(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    captured: dict[str, dict] = {}

    async def _capturing_submit(tool, input_specs, output_dir, params=None):
        captured[tool] = dict(params or {})
        return _FakeRunHandle(_result(tool))

    fake_svc.submit = _capturing_submit  # type: ignore[assignment]
    template = _Template(
        id="test-ovr",
        steps=[_Step("convert", "msconvert", params={"threads": 4, "format": "mzML"})],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.raw"], fasta_path=None, output_root=tmp_path,
        overrides={"convert": {"threads": 16}}, thread_id=TH
    )
    assert captured["msconvert"]["threads"] == 16   # overridden
    assert captured["msconvert"]["format"] == "mzML"  # preserved


@pytest.mark.asyncio
async def test_database_path_overridden_to_decoy_db(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """A philosopher-database step's decoy DB output must OVERRIDE a target-only
    database_path the agent set on msfragger. A target-only DB makes MSFragger
    emit 0 decoys, silently breaking PeptideProphet/Percolator FDR downstream
    (dag-upgrade decoy regression). No real edge → the synthetic ordering edge
    must still run the database step first so its output is available."""
    captured: dict[str, dict] = {}
    decoy = "/out/2026-05-24-decoys-contam-target.fas"

    async def _cap(tool, input_specs, output_dir, params=None):
        captured[tool] = dict(params or {})
        outs = (decoy,) if tool == "philosopher-database" else ()
        return _FakeRunHandle(_result(tool, outs=outs))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-dbpath",
        steps=[
            _Step("database", "philosopher-database", params={"decoy_prefix": "rev_"}),
            _Step("search", "msfragger-closed",
                  params={"database_path": "/data/target_only.fasta"}),
        ],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/target.fasta", output_root=tmp_path, thread_id=TH
    )
    assert captured["msfragger-closed"]["database_path"] == decoy  # overridden


@pytest.mark.asyncio
async def test_database_path_explicit_override_wins(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """An explicit caller override of database_path (the deliberate escape
    hatch) beats the philosopher-database decoy DB."""
    captured: dict[str, dict] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured[tool] = dict(params or {})
        outs = ("/out/decoy.fas",) if tool == "philosopher-database" else ()
        return _FakeRunHandle(_result(tool, outs=outs))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-dbpath2",
        steps=[
            _Step("database", "philosopher-database", params={}),
            _Step("search", "msfragger-closed", params={}),
        ],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/t.fasta", output_root=tmp_path,
        overrides={"search": {"database_path": "/data/explicit.fasta"}}, thread_id=TH
    )
    assert captured["msfragger-closed"]["database_path"] == "/data/explicit.fasta"


@pytest.mark.asyncio
async def test_decoy_fasta_autosupplied_to_validator_without_edge(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """peptideprophet requires the decoy FASTA. When the agent builds a lean
    chain (msfragger→peptideprophet) and omits the database→peptideprophet edge,
    the runner must auto-supply the database step's decoy FASTA — else the step
    dies 'input validation failed' for a missing fasta (dag-upgrade run-5)."""
    decoy = "/out/2026-decoys-contam.fas"
    captured_inputs: dict[str, list] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured_inputs[tool] = [s.path for s in input_specs]
        if tool == "philosopher-database":
            outs = (decoy,)
        elif tool == "msfragger-closed":
            outs = ("/out/x.pepXML",)
        else:
            outs = ()
        return _FakeRunHandle(_result(tool, outs=outs))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-fasta-inject",
        steps=[
            _Step("database", "philosopher-database"),
            _Step("msfragger", "msfragger-closed", params={"database_path": "/data/t.fasta"}),
            _Step("pp", "peptideprophet"),
        ],
        edges=[_Edge("msfragger", "pp")],  # NO database→pp edge
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/t.fasta", output_root=tmp_path, thread_id=TH
    )
    pp_inputs = captured_inputs["peptideprophet"]
    assert any(p.endswith(".fas") for p in pp_inputs), pp_inputs     # decoy auto-supplied
    assert any(p.endswith(".pepXML") for p in pp_inputs), pp_inputs  # plus msfragger pepXML


@pytest.mark.asyncio
async def test_database_fasta_derived_from_consumer_database_path(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """philosopher-database's input FASTA canonically comes from the run-level
    fasta_path. But the database node exposes no fasta *param*, so the agent
    routinely supplies the raw fasta via a consumer's database_path instead
    (observed: fp-basic-search loaded to canvas, database_path set on search,
    run_dag called WITHOUT fasta_path → database step SUBMIT_FAILED 'input
    validation failed'). When no run-level fasta is given, derive it from a
    consumer's database_path so the database step gets its input."""
    captured_inputs: dict[str, list] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured_inputs[tool] = [s.path for s in input_specs]
        outs = ("/out/decoys-contam.fas",) if tool == "philosopher-database" else ()
        return _FakeRunHandle(_result(tool, outs=outs))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-derive-fasta",
        steps=[
            _Step("database", "philosopher-database", params={}),
            _Step("search", "msfragger-closed",
                  params={"database_path": "/data/erwinia.fasta"}),
        ],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    db_inputs = captured_inputs["philosopher-database"]
    assert db_inputs == ["/data/erwinia.fasta"], db_inputs  # derived, not empty


@pytest.mark.asyncio
async def test_decoy_fasta_consumer_without_database_step(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """Class 2: decoy-fasta consumers (peptideprophet, philosopher-report) in a
    chain with NO philosopher-database step (e.g. the official bottomup-lfq
    template). The decoy-FASTA auto-supply needs a database step's output,
    which is absent here, so they would die 'requires a decoy fasta input'.
    Fall back to the fasta the agent set on a consumer's database_path param —
    the chain's only fasta source."""
    captured_inputs: dict[str, list] = {}
    outputs = {"msfragger-closed": ("/out/x.pepXML",),
               "peptideprophet": ("/out/interact-x.pep.xml",)}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured_inputs[tool] = [s.path for s in input_specs]
        return _FakeRunHandle(_result(tool, outs=outputs.get(tool, ())))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-dbless-consumer",
        steps=[
            _Step("search", "msfragger-closed",
                  params={"database_path": "/data/target_decoy.fasta"}),
            _Step("validate", "peptideprophet"),
            _Step("report", "philosopher-report"),
        ],
        edges=[_Edge("search", "validate"), _Edge("validate", "report")],  # no database step
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path=None, output_root=tmp_path, thread_id=TH
    )
    for tool in ("peptideprophet", "philosopher-report"):
        assert "/data/target_decoy.fasta" in captured_inputs[tool], captured_inputs  # derived
    assert "/out/x.pepXML" in captured_inputs["peptideprophet"]
    assert "/out/interact-x.pep.xml" in captured_inputs["philosopher-report"]


@pytest.mark.asyncio
async def test_a_report_straight_after_the_search_gets_no_raw_pepxml(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """P13: MSFragger's own pepXML carries no PeptideProphet probabilities, and
    ProteinProphet stops on it at run time. Binding keeps it out of report's
    psms slot, so the step fails at submission on its own validator instead."""
    captured_inputs: dict[str, list] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured_inputs[tool] = [s.path for s in input_specs]
        outs = ("/out/x.pepXML",) if tool == "msfragger-closed" else ()
        return _FakeRunHandle(_result(tool, outs=outs))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-unvalidated-report",
        steps=[_Step("search", "msfragger-closed"), _Step("report", "philosopher-report")],
        edges=[_Edge("search", "report")],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/db.fasta", output_root=tmp_path, thread_id=TH
    )
    assert captured_inputs["philosopher-report"] == ["/d/db.fasta"]


@pytest.mark.asyncio
async def test_a_reused_step_is_not_submitted_and_feeds_the_steps_that_run(
    manager: JobManager, fake_svc: _FakeToolService, store: JobStore, tmp_path: Path,
) -> None:
    """P14/P15: a reused step (a pinned run, or upstream of a scoped run) stays
    in the graph without running. Its products bind like fresh ones — an
    explicit binding to it included — and its node is the lineage parent."""
    import json

    from topdown_agent.runtime import run_records
    from topdown_agent.runtime.models import NodeFact

    await seed_thread(store, "t")
    await store.ensure_lineage_root("root-s", "/d/a.mzML", thread_id="t")
    await store.insert_node(NodeFact(
        node_id="node-search", root_id="root-s", parent_node_id=None,
        job_group_id=None, tool="msfragger-closed", status="COMPLETED",
        output_files=("/prior/a.pepXML",), metadata={},
    ))
    fake_svc.set("peptideprophet",
                 _result("peptideprophet", outs=("/out/interact-a.pep.xml",)))
    template = _Template(
        id="test-reuse",
        steps=[_Step("search", "msfragger-closed"),
               _Step("validate", "peptideprophet",
                     inputs=(InputBinding("psms", "search"),))],
        edges=[_Edge("search", "validate")],
    )

    ref = await submit_workflow(
        manager, template=template, raw_files=["/d/a.mzML"],
        fasta_path="/d/db.fasta", output_root=tmp_path, thread_id="t",
        reused={"search": {"node_id": "node-search", "source": "pinned",
                           "output_files": ["/prior/a.pepXML"]}},
    )

    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert [c["tool"] for c in fake_svc.calls] == ["peptideprophet"]
    assert "/prior/a.pepXML" in fake_svc.calls[0]["inputs"]
    node = await store.get_node(ref.head_node_id)
    assert node.parent_node_id == "node-search"
    manifest = json.loads(
        (run_records.run_dir(Path(ref.output_dir)) / "run.json").read_text())
    first = dict(manifest["steps"][0])
    assert first.pop("finished_at"), "every step ends with a finished_at (S2)"
    assert first == {
        "step_id": "search", "tool": "msfragger-closed", "status": "REUSED",
        "node_id": "node-search", "reused": "pinned"}


@pytest.mark.asyncio
async def test_dbless_search_database_path_filled_from_run_fasta(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """db-less canvas: a search step (database_path param) with an EMPTY
    database_path and NO philosopher-database step. The user supplied the decoy
    DB as the run-level fasta_path. Without a fill, msfragger submits
    database_path="" → specs raises 'database_path is required' → SUBMIT_FAILED
    (the diamond-LFQ bottomup-lfq template path). Fill from the run-level fasta."""
    captured: dict[str, dict] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured[tool] = dict(params or {})
        return _FakeRunHandle(_result(tool))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-dbless-fill",
        steps=[_Step("search", "msfragger-closed", params={"database_path": ""})],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/decoys.fas", output_root=tmp_path, thread_id=TH
    )
    assert captured["msfragger-closed"]["database_path"] == "/d/decoys.fas"


@pytest.mark.asyncio
async def test_dbless_search_explicit_override_beats_fill(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """An explicit caller override of database_path beats the run-level fasta
    fill (the deliberate escape hatch must never be clobbered)."""
    captured: dict[str, dict] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        captured[tool] = dict(params or {})
        return _FakeRunHandle(_result(tool))

    fake_svc.submit = _cap  # type: ignore[assignment]
    template = _Template(
        id="test-dbless-fill-ovr",
        steps=[_Step("search", "msfragger-closed", params={"database_path": ""})],
        edges=[],
    )
    await submit_workflow(
        manager, template=template,
        raw_files=["/d/a.mzML"], fasta_path="/d/decoys.fas", output_root=tmp_path,
        overrides={"search": {"database_path": "/data/explicit.fasta"}}, thread_id=TH
    )
    assert captured["msfragger-closed"]["database_path"] == "/data/explicit.fasta"


def test_role_for_maps_extensions():
    """英文 id，不是显示文案：前端既显示它又拿它拼 data-testid（B18）。"""
    assert _role_for("/x/a.mzML") == "spectra"
    assert _role_for("/x/db-decoys-1.fas") == "database"
    assert _role_for("/x/a.pin") == "pin"
    assert _role_for("/x/a.pepXML") == "pepxml"
    assert _role_for("/x/psm.tsv") == "psm_tsv"
    assert _role_for("/x/a.unknown") is None


def test_role_ids_are_ascii_slugs():
    """新值要能直接进 `data-testid` 与字典键：小写字母、数字、下划线。"""
    import re as _re
    for _exts, role in _ROLE_BY_EXT:
        assert _re.fullmatch(r"[a-z][a-z0-9_]*", role), role


def test_attribute_inputs_msfragger_spectra_edge_plus_db_param_injection():
    rows = _attribute_inputs(
        input_paths=["/ws/msconvert/sample.mzML"],
        outputs_by_step={"msconvert": ["/ws/msconvert/sample.mzML"]},
        tool_by_step={"msconvert": "msconvert", "phdb": "philosopher-database"},
        db_inject=("phdb", "/ws/phdb/db-decoys-1.fas"),
    )
    by_wiring = {r["wiring"]: r for r in rows}
    assert by_wiring["edge"]["source_step_id"] == "msconvert"
    assert by_wiring["edge"]["source_tool"] == "msconvert"
    assert by_wiring["edge"]["files"] == ["/ws/msconvert/sample.mzML"]
    assert by_wiring["edge"]["role"] == "spectra"
    assert by_wiring["param_injection"]["source_step_id"] == "phdb"
    assert by_wiring["param_injection"]["source_tool"] == "philosopher-database"
    assert by_wiring["param_injection"]["files"] == ["/ws/phdb/db-decoys-1.fas"]
    assert by_wiring["param_injection"]["role"] == "database"


def test_attribute_inputs_peptideprophet_autosupplied_fasta_is_edge():
    rows = _attribute_inputs(
        input_paths=["/ws/msfragger/x.pepXML", "/ws/phdb/db-decoys-1.fas"],
        outputs_by_step={
            "msfragger": ["/ws/msfragger/x.pepXML"],
            "phdb": ["/ws/phdb/db-decoys-1.fas"],
        },
        tool_by_step={"msfragger": "msfragger-closed", "phdb": "philosopher-database"},
        db_inject=None,
    )
    srcs = {r["source_step_id"]: r for r in rows}
    assert srcs["msfragger"]["wiring"] == "edge"
    assert srcs["phdb"]["wiring"] == "edge"
    assert srcs["phdb"]["role"] == "database"


def test_attribute_inputs_root_exposure_has_null_source():
    rows = _attribute_inputs(
        input_paths=["/data/raw1.raw"],
        outputs_by_step={},
        tool_by_step={},
        db_inject=None,
    )
    assert len(rows) == 1
    assert rows[0]["wiring"] == "exposure"
    assert rows[0]["source_step_id"] is None
    assert rows[0]["files"] == ["/data/raw1.raw"]


def test_attribute_inputs_diamond_attributes_each_file_to_correct_parent():
    rows = _attribute_inputs(
        input_paths=["/ws/msconvert/s.mzML", "/ws/report/psm.tsv"],
        outputs_by_step={
            "msconvert": ["/ws/msconvert/s.mzML"],
            "report": ["/ws/report/psm.tsv"],
        },
        tool_by_step={"msconvert": "msconvert", "report": "philosopher-report"},
        db_inject=None,
    )
    srcs = {r["source_step_id"]: r["files"] for r in rows}
    assert srcs["msconvert"] == ["/ws/msconvert/s.mzML"]
    assert srcs["report"] == ["/ws/report/psm.tsv"]


@pytest.mark.asyncio
async def test_submit_workflow_writes_resolved_inputs_metadata(
    manager: JobManager,
    fake_svc: _FakeToolService,
    tmp_path: Path,
) -> None:
    # convert(root,吃 raw)→ search(吃 convert 产的 mzML,edge 归因)
    fake_svc.set("msconvert", _result("msconvert", outs=("/out/sample.mzML",)))
    fake_svc.set("msfragger-closed", _result("msfragger-closed", outs=("/out/x.pepXML",)))
    template = _Template(
        id="test-resolved-inputs",
        steps=[_Step("convert", "msconvert"), _Step("search", "msfragger-closed")],
        edges=[_Edge("convert", "search")],
    )
    ref = await submit_workflow(
        manager,
        template=template,
        raw_files=["/data/a.raw"],
        fasta_path=None,
        output_root=tmp_path,
        tab_id="tab1", thread_id=TH
    )
    search = next(s for s in ref.steps if s.tool == "msfragger-closed")
    node = await manager._store.get_node(search.node_id)
    ri = node.metadata.get("resolved_inputs")
    assert isinstance(ri, list) and ri
    edge = next(r for r in ri if r["wiring"] == "edge")
    assert edge["source_step_id"] == "convert"
    assert edge["files"] == ["/out/sample.mzML"]
class TestDeclaredSlotsChangeNothingElse:
    """The abstraction is judged by re-solving the original instance set.

    Binding a root step by declared slots is only safe if it leaves every tool
    that declares none exactly where it was. The instances are the registry, so
    the check runs over all of it rather than over a hand-picked few — a rule
    that filtered user inputs by `supported_input_extensions` looked just as
    reasonable and moved 24 of the 32.
    """

    @staticmethod
    def _old_rule(tool: str, raw_files: list[str], fasta_path: str | None) -> list[str]:
        """dag_runner's root binding as it stood before declared slots."""
        if tool == "philosopher-database":
            return [fasta_path] if fasta_path else []
        return list(raw_files)

    RAW = ["/data/a.mzML", "/data/b.raw"]
    FASTA = "/data/db.fasta"

    @pytest.mark.parametrize("tool", sorted(TOOL_SPECS))
    def test_a_tool_that_declares_no_slots_binds_exactly_as_before(self, tool: str) -> None:
        spec = TOOL_SPECS[tool]
        if spec.input_roles:
            pytest.skip(f"{tool} declares slots; covered by the cases above")
        paths = _collect_input_paths(
            _Step("root", tool), edges=[], outputs_by_step={},
            raw_files=list(self.RAW), fasta_path=self.FASTA, spec=spec,
        )
        assert paths == self._old_rule(tool, list(self.RAW), self.FASTA)

    def test_only_declarative_toolpacks_declare_slots(self) -> None:
        """In-tree specs have no slots to declare, so none of them takes the
        new path. If this ever fails, an in-tree spec grew `input_roles` and
        the test above stopped covering it."""
        declaring = {t for t, s in TOOL_SPECS.items() if s.input_roles}
        assert declaring == {"sage", "decoy-database"}, declaring

    def test_sage_as_a_root_step_receives_both_of_its_inputs(self) -> None:
        """End to end on the real registered spec, not a fake: this is the
        binding a customer's pipeline actually gets."""
        paths = _collect_input_paths(
            _Step("search", "sage"), edges=[], outputs_by_step={},
            raw_files=["/data/run.mzML"], fasta_path="/data/db.fasta",
            spec=TOOL_SPECS["sage"],
        )
        assert paths == ["/data/db.fasta", "/data/run.mzML"]

    def test_sage_accepts_the_binding_the_dag_produces(self, tmp_path) -> None:
        """The binding being *shaped* right is not the same as the tool taking
        it; validate_inputs is what actually decides, so ask it."""
        db, mz = tmp_path / "db.fasta", tmp_path / "run.mzML"
        db.write_text(">sp|P1|X\nACDE\n")
        mz.write_text("<mzML/>")
        paths = _collect_input_paths(
            _Step("search", "sage"), edges=[], outputs_by_step={},
            raw_files=[str(mz)], fasta_path=str(db), spec=TOOL_SPECS["sage"],
        )
        checks.validate_inputs(TOOL_SPECS["sage"], tuple(Path(p) for p in paths), {})


class TestDeclaredSlotsMidDag:
    """A declaring tool usually needs more than its parents produce.

    The non-root branch returns parent outputs and nothing else, which is right
    for a chain where each step consumes the last. It is wrong for a search
    engine: `decoy-database → sage` gives sage the database and leaves the
    spectra — a user input, not anyone's output — with nowhere to come from.
    """
    SAGE = "sage"

    def test_it_takes_the_database_from_the_parent_and_the_spectra_from_the_run(self) -> None:
        paths = _collect_input_paths(
            _Step("search", self.SAGE), edges=[_Edge("db", "search")],
            outputs_by_step={"db": ["/w/db_with_decoys.fasta"]},
            raw_files=["/w/run.mzML"], fasta_path="/w/plain.fasta",
            spec=TOOL_SPECS[self.SAGE],
        )
        assert paths == ["/w/db_with_decoys.fasta", "/w/run.mzML"]

    def test_the_parents_database_beats_the_users(self) -> None:
        """Putting a decoy step upstream is a statement about which database to
        search. Searching the user's plain one instead would still finish, still
        write a full table, and report an FDR estimated against no decoys."""
        paths = _collect_input_paths(
            _Step("search", self.SAGE), edges=[_Edge("db", "search")],
            outputs_by_step={"db": ["/w/db_with_decoys.fasta"]},
            raw_files=["/w/run.mzML"], fasta_path="/w/plain.fasta",
            spec=TOOL_SPECS[self.SAGE],
        )
        assert "/w/plain.fasta" not in paths

    def test_a_multiple_slot_takes_every_match_a_single_slot_takes_one(self) -> None:
        paths = _collect_input_paths(
            _Step("search", self.SAGE), edges=[_Edge("db", "search")],
            outputs_by_step={"db": ["/w/db_with_decoys.fasta"]},
            raw_files=["/w/a.mzML", "/w/b.mzML"], fasta_path="/w/plain.fasta",
            spec=TOOL_SPECS[self.SAGE],
        )
        assert paths == ["/w/db_with_decoys.fasta", "/w/a.mzML", "/w/b.mzML"]

    def test_an_upstream_that_fits_no_slot_is_an_error_not_a_fallback(self) -> None:
        """Falling back to the user's inputs here would run the wrong search
        quietly — the edge said this parent feeds it, and it does not."""
        with pytest.raises(ValueError, match="declares a slot for"):
            _collect_input_paths(
                _Step("search", self.SAGE), edges=[_Edge("x", "search")],
                outputs_by_step={"x": ["/w/junk.pin"]},
                raw_files=["/w/run.mzML"], fasta_path="/w/db.fasta",
                spec=TOOL_SPECS[self.SAGE],
            )




class _ConvertService(_FakeToolService):
    """msconvert writes <run>.mzML into its output dir and fails on the runs
    in ``broken``; the search writes one result."""

    def __init__(self) -> None:
        super().__init__()
        self.broken: set[str] = set()

    async def submit(self, tool: str, input_specs: list, output_dir: str,
                     params: dict | None = None):
        paths = [i.path for i in input_specs]
        if tool == "msconvert":
            stems = [Path(p).name.split(".", 1)[0] for p in paths]
            outs = tuple(str(Path(output_dir) / f"{s}.mzML") for s in stems)
            ok = not self.broken.intersection(stems)
            if ok:
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                for o in outs:
                    Path(o).write_text("mzML")
            self._results["msconvert"] = _result(
                "msconvert", status="completed" if ok else "failed", outs=outs)
        return await super().submit(tool, input_specs, output_dir, params)


def _convert_then_search() -> _Template:
    return _Template(
        id="test-convert-search",
        steps=[_Step("convert", "msconvert"), _Step("search", "msfragger-closed")],
        edges=[_Edge("convert", "search")],
    )


@pytest.mark.asyncio
async def test_a_rerun_converts_only_the_raw_file_that_failed(
    store: JobStore, tmp_path: Path,
) -> None:
    """One damaged raw file failed the whole 21-file msconvert batch and every
    retry reconverted all of them (~75 min each, cai2019 goal run). Converted
    one file at a time, a rerun redoes only the file that failed and the search
    still gets every file."""
    await seed_thread(store, "t1")
    raws = []
    for name in ("a", "b", "c"):
        raw = tmp_path / "raw" / f"{name}.raw"
        raw.parent.mkdir(exist_ok=True)
        raw.write_text(name)
        raws.append(str(raw))
    svc = _ConvertService()
    svc.broken = {"c"}
    svc.set("msfragger-closed", _result("msfragger-closed", outs=("/out/psm.tsv",)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())

    first = await submit_workflow(
        jm, template=_convert_then_search(), raw_files=raws, fasta_path="/db.fasta",
        output_root=tmp_path / "run1", thread_id="t1")
    status = {s.step_id: s.status for s in first.steps}
    assert status["convert[a]"] == status["convert[b]"] == "COMPLETED"
    assert status["convert[c]"] == "FAILED"
    assert not any(c["tool"] == "msfragger-closed" for c in svc.calls)

    await asyncio.sleep(0.01)
    Path(raws[2]).write_text("c, repaired")      # the fix: a new file
    svc.broken = set()
    svc.calls.clear()
    second = await submit_workflow(
        jm, template=_convert_then_search(), raw_files=raws, fasta_path="/db.fasta",
        output_root=tmp_path / "run2", thread_id="t1")

    assert second.ok is True
    converted = [c["inputs"] for c in svc.calls if c["tool"] == "msconvert"]
    assert converted == [[raws[2]]]
    reused = {s.step_id: s for s in second.steps if s.reused}
    assert set(reused) == {"convert[a]", "convert[b]"}
    first_nodes = {s.step_id: s.node_id for s in first.steps}
    # Each reused step is a node of the second run pointing at the first's.
    aliases = {k: await store.get_node(s.node_id) for k, s in reused.items()}
    assert all(n.job_group_id == second.job_group_id and n.status == "COMPLETED"
               and n.output_dir is None and n.metadata["workflow_step_id"] == k
               and n.metadata["reused_from"] == first_nodes[k]
               for k, n in aliases.items())
    searched = next(c["inputs"] for c in svc.calls if c["tool"] == "msfragger-closed")
    assert sorted(Path(p).name for p in searched if p.endswith(".mzML")) == [
        "a.mzML", "b.mzML", "c.mzML"]


@pytest.mark.asyncio
async def test_a_run_is_not_reused_when_its_input_changed_or_its_product_is_gone(
    store: JobStore, tmp_path: Path,
) -> None:
    await seed_thread(store, "t1")
    raws = []
    for name in ("a", "b"):
        raw = tmp_path / f"{name}.raw"
        raw.write_text(name)
        raws.append(str(raw))
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-convert", steps=[_Step("convert", "msconvert")], edges=[])

    first = await submit_workflow(jm, template=template, raw_files=raws,
                                  fasta_path=None, output_root=tmp_path / "r1",
                                  thread_id="t1")
    await asyncio.sleep(0.01)
    Path(raws[0]).write_text("a, changed")
    Path(next(s for s in first.steps if s.step_id == "convert[b]").output_files[0]).unlink()
    svc.calls.clear()
    second = await submit_workflow(jm, template=template, raw_files=raws,
                                   fasta_path=None, output_root=tmp_path / "r2",
                                   thread_id="t1")
    assert not any(s.reused for s in second.steps)
    assert len([c for c in svc.calls if c["tool"] == "msconvert"]) == 2

    # Another thread, or other parameters, never borrows these runs.
    svc.calls.clear()
    await seed_thread(store, "t2")
    await submit_workflow(jm, template=template, raw_files=raws, fasta_path=None,
                          output_root=tmp_path / "r3", thread_id="t2")
    await submit_workflow(jm, template=template, raw_files=raws, fasta_path=None,
                          output_root=tmp_path / "r4", thread_id="t1",
                          overrides={"convert": {"zlib": False}})
    assert len([c for c in svc.calls if c["tool"] == "msconvert"]) == 4


@pytest.mark.asyncio
async def test_msconvert_asked_to_merge_runs_once_on_every_file(
    store: JobStore, tmp_path: Path,
) -> None:
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-merge", steps=[
        _Step("convert", "msconvert", params={"merge": True})], edges=[])
    await submit_workflow(jm, template=template,
                          raw_files=["/data/a.raw", "/data/b.raw"], fasta_path=None,
                          output_root=tmp_path, thread_id=TH)
    assert [c["inputs"] for c in svc.calls if c["tool"] == "msconvert"] == [
        ["/data/a.raw", "/data/b.raw"]]


async def _convert_twice(store: JobStore, tmp_path: Path, between, *,
                         params: dict | None = None) -> _ConvertService:
    """Convert a.raw, run ``between(first_ref)``, convert again; the service
    of the second run is returned with only its calls."""
    await seed_thread(store, "t1")
    raw = tmp_path / "a.raw"
    raw.write_text("a")
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t", steps=[_Step("convert", "msconvert", params=dict(params or {}))],
                         edges=[])
    first = await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                  fasta_path=None, output_root=tmp_path / "r1", thread_id="t1")
    assert first.ok
    await asyncio.sleep(0.02)
    between(first, raw)
    svc.calls.clear()
    await submit_workflow(jm, template=template, raw_files=[str(raw)], fasta_path=None,
                          output_root=tmp_path / "r2", thread_id="t1")
    return svc


def _reran(svc: _ConvertService) -> bool:
    return any(c["tool"] == "msconvert" for c in svc.calls)


@pytest.mark.asyncio
async def test_an_unchanged_input_is_reused(store: JobStore, tmp_path: Path) -> None:
    assert not _reran(await _convert_twice(store, tmp_path, lambda ref, raw: None))


@pytest.mark.asyncio
async def test_a_replacement_that_kept_the_old_mtime_is_not_reused(
    store: JobStore, tmp_path: Path,
) -> None:
    """`cp -p` over the input: same path, same mtime, other content."""
    import os

    def replace_keeping_mtime(ref, raw: Path) -> None:
        st = raw.stat()
        raw.write_text("another sample")
        os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns))

    assert _reran(await _convert_twice(store, tmp_path, replace_keeping_mtime))


@pytest.mark.asyncio
async def test_a_product_changed_after_its_run_is_not_reused(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    import topdown_agent.runtime.dag_runner as dr
    monkeypatch.setattr(dr, "_PRODUCT_SETTLE_SECONDS", 0.0)

    def truncate(ref, raw: Path) -> None:
        Path(ref.steps[0].output_files[0]).write_text("half")

    assert _reran(await _convert_twice(store, tmp_path, truncate))


@pytest.mark.asyncio
async def test_a_run_of_another_tool_version_is_not_reused(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    spec = TOOL_SPECS["msconvert"]

    def upgrade(ref, raw: Path) -> None:
        monkeypatch.setitem(TOOL_SPECS, "msconvert", replace(spec, version=spec.version + "-next"))

    assert _reran(await _convert_twice(store, tmp_path, upgrade))


@pytest.mark.asyncio
async def test_a_step_reading_a_config_file_always_runs(
    store: JobStore, tmp_path: Path,
) -> None:
    """The config file's contents are not compared; editing it must count."""
    cfg = tmp_path / "convert.cfg"
    cfg.write_text("filter=peakPicking true 1-")
    svc = await _convert_twice(store, tmp_path, lambda ref, raw: None,
                               params={"config_file": str(cfg)})
    assert _reran(svc)


@pytest.mark.asyncio
async def test_msconvert_given_a_file_list_is_not_fanned_out(
    store: JobStore, tmp_path: Path,
) -> None:
    """--filelist adds inputs of its own: every per-file run would convert them."""
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-list", steps=[
        _Step("convert", "msconvert", params={"filelist": "/data/more.txt"})], edges=[])
    await submit_workflow(jm, template=template, raw_files=["/data/a.raw", "/data/b.raw"],
                          fasta_path=None, output_root=tmp_path, thread_id=TH)
    assert len([c for c in svc.calls if c["tool"] == "msconvert"]) == 1


@pytest.mark.asyncio
async def test_identical_steps_of_one_run_run_once(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """Seven flashdeconv root steps meant as one-per-file each fanned out over all
    seven files: 49 runs for 7 results (cai2019 goal run)."""
    fake_svc.set("diaumpire", _result("diaumpire", outs=("/out/a_Q1.mzML",)))
    template = _Template(id="t-dup", steps=[
        _Step("s1", "diaumpire"), _Step("s2", "diaumpire"), _Step("s3", "diaumpire",
                                                                 params={"x": 1})], edges=[])
    raws = []
    for name in ("a", "b"):      # step identity digests the inputs: they must exist
        (tmp_path / f"{name}.mzML").write_text(name)
        raws.append(str(tmp_path / f"{name}.mzML"))
    ref = await submit_workflow(manager, template=template,
                                raw_files=raws,
                                fasta_path=None, output_root=tmp_path / "out", thread_id=TH)
    assert ref.ok
    assert len([c for c in fake_svc.calls if c["tool"] == "diaumpire"]) == 4  # s1 ×2, s3 ×2
    reused = {s.step_id for s in ref.steps if s.reused}
    assert reused == {"s2[a]", "s2[b]"}


@pytest.mark.asyncio
async def test_a_workspace_tool_is_never_deduplicated_within_a_run(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """A workspace tool may read its output directory or step name, which differ
    between two otherwise identical steps: only built-in tools are deduplicated."""
    ws_spec = replace(TOOL_SPECS["diaumpire"])        # same shape, not the built-in object
    fake_svc.set("diaumpire", _result("diaumpire", outs=("/out/a_Q1.mzML",)))
    template = _Template(id="t-ws", steps=[_Step("s1", "diaumpire"), _Step("s2", "diaumpire")],
                         edges=[])
    await submit_workflow(manager, template=template, raw_files=["/data/a.mzML"],
                          fasta_path=None, output_root=tmp_path,
                          specs={**TOOL_SPECS, "diaumpire": ws_spec}, thread_id=TH)
    assert len([c for c in fake_svc.calls if c["tool"] == "diaumpire"]) == 2


class _SlowHandle(_FakeRunHandle):
    def __init__(self, result: ToolResult) -> None:
        super().__init__(result)
        self._done.clear()
        asyncio.get_running_loop().call_later(1.0, self._done.set)


class _SlowService(_FakeToolService):
    async def submit(self, tool, input_specs, output_dir, params=None):
        self.calls.append({"tool": tool, "inputs": [i.path for i in input_specs]})
        r = self._results[tool]
        return _SlowHandle(replace(r, run_id=f"{r.run_id}-{next(_run_seq)}"))


@pytest.mark.asyncio
async def test_a_workflow_waits_for_an_identical_run_already_under_way(
    store: JobStore, tmp_path: Path,
) -> None:
    """Two workflows started a minute apart ran the same flashdeconv on the same
    file side by side: reuse only saw runs that had finished (cai2019 goal run)."""
    await seed_thread(store, "t1")
    raw = tmp_path / "a.mzML"
    raw.write_text("x")
    (tmp_path / "a_Q1.mzML").write_text("q1")
    svc = _SlowService()
    svc.set("diaumpire", _result("diaumpire", outs=(str(tmp_path / "a_Q1.mzML"),)))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-fly", steps=[_Step("umpire", "diaumpire")], edges=[])

    async def run(i: int, after_first_started: bool):
        # The second starts once the first's run exists — not after a fixed
        # delay, which a loaded machine outruns.
        while after_first_started and not svc.calls:
            await asyncio.sleep(0.01)
        return await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                     fasta_path=None, output_root=tmp_path / f"r{i}",
                                     thread_id="t1")

    first, second = await asyncio.gather(run(1, False), run(2, True))
    assert first.ok and second.ok
    assert len([c for c in svc.calls if c["tool"] == "diaumpire"]) == 1
    assert [s.reused for s in second.steps] == [True]


@pytest.mark.asyncio
async def test_when_the_run_waited_for_fails_the_workflow_runs_its_own(
    store: JobStore, tmp_path: Path,
) -> None:
    await seed_thread(store, "t1")
    raw = tmp_path / "a.mzML"
    raw.write_text("x")
    svc = _SlowService()
    svc.set("diaumpire", _result("diaumpire", status="failed"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-fly2", steps=[_Step("umpire", "diaumpire")], edges=[])

    async def run(i: int, delay: float):
        await asyncio.sleep(delay)
        return await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                     fasta_path=None, output_root=tmp_path / f"r{i}",
                                     thread_id="t1")

    await asyncio.gather(run(1, 0), run(2, 0.1))
    assert len([c for c in svc.calls if c["tool"] == "diaumpire"]) == 2


@pytest.mark.asyncio
async def test_an_alias_keeps_the_original_times_and_execution_and_goes_with_it(
    store: JobStore, tmp_path: Path,
) -> None:
    """Reuse checks inputs and products against when the products were made,
    so an alias carries the original's times, points at its execution directory
    (also when an alias is reused in turn) and is deleted with it."""
    await seed_thread(store, "t1")
    raw = tmp_path / "a.raw"
    raw.write_text("a")
    svc = _ConvertService()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t", steps=[_Step("convert", "msconvert")], edges=[])
    refs = []
    for i in range(3):
        refs.append(await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                          fasta_path=None, output_root=tmp_path / f"r{i}",
                                          thread_id="t1", tab_id="tab-a"))   # same tab: goes with it
        await asyncio.sleep(0.02)
    original = await store.get_node(refs[0].steps[0].node_id)
    third = refs[2].steps[0]
    alias = await store.get_node(third.node_id)
    assert third.reused and alias.metadata["reused_from"] == original.node_id
    # the third run reused the second run's alias, not the original directly
    assert (await store.get_node(refs[1].steps[0].node_id)).node_id != original.node_id
    assert (alias.started_at, alias.finished_at) == (original.started_at, original.finished_at)
    assert third.output_dir == original.output_dir
    deleted = await store.delete_node_cascade(original.node_id)
    assert {refs[1].steps[0].node_id, third.node_id} <= set(deleted)


def test_deterministic_spectrum_tools_reuse_a_finished_identical_run():
    """A rerun of the same deconvolution cost 56 min (cai2019 goal run): these
    tools opt in, and any parameter naming a file the run reads blocks it."""
    for name in ("msconvert", "flashdeconv", "topfd", "toppic", "promex", "pbfgen",
                 "mspathfindert"):
        spec = TOOL_SPECS[name]
        assert spec.reuse_completed_runs, name
        assert name == "msconvert" or "extra_cmdline" in spec.reuse_blocked_by_params, name


class _TimedService(_FakeToolService):
    """Each run of ``tool`` takes ``durations[stem]`` seconds; records how many
    ran at once.

    ``rendezvous=n``: after the first run, no run starts its clock until ``n`` runs are in flight at
    once, so "they ran side by side" is decided by the product, not by how fast
    the machine starts them. Sequential shards never reach ``n`` and the
    rendezvous times out (a failure), instead of passing or failing on wall time."""

    def __init__(self, durations: dict[str, float], rendezvous: int = 0) -> None:
        super().__init__()
        self.durations = durations
        self.running = 0
        self.peak = 0
        self._rendezvous = rendezvous
        self._met = asyncio.Event()

    async def submit(self, tool, input_specs, output_dir, params=None):
        paths = [i.path for i in input_specs]
        self.calls.append({"tool": tool, "inputs": paths})
        stem = Path(paths[0]).name.split(".", 1)[0]
        r = replace(self._results[tool], run_id=f"run-{tool}-{next(_run_seq)}",
                    output_files=(f"/out/{stem}_Q1.mzML",))
        handle = _FakeRunHandle(r)
        handle._done.clear()
        self.running += 1
        self.peak = max(self.peak, self.running)

        def finish() -> None:
            self.running -= 1
            handle._done.set()
        delay = self.durations.get(stem, 0.3)
        if not self._rendezvous or len(self.calls) == 1:   # the first run settles the head alone
            asyncio.get_running_loop().call_later(delay, finish)
            return handle
        if self.running >= self._rendezvous:
            self._met.set()

        async def finish_after_rendezvous() -> None:
            await asyncio.wait_for(self._met.wait(), 60)
            asyncio.get_running_loop().call_later(delay, finish)
        asyncio.ensure_future(finish_after_rendezvous())
        return handle


@pytest.mark.asyncio
async def test_a_steps_shards_run_side_by_side_and_hand_on_in_shard_order(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """16 files through ProMex one after another on a 128-core host used about
    one core (cai2019 goal run). Shards now run together, and the next step still
    gets their products in shard order, however they finish."""
    from topdown_agent.runtime import resource_gate
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=64))
    svc = _TimedService({"a": 0.2, "b": 0.8, "c": 0.6, "d": 0.4}, rendezvous=3)
    svc.set("diaumpire", _result("diaumpire"))
    svc.set("msfragger-closed", _result("msfragger-closed"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-par", steps=[_Step("umpire", "diaumpire"),
                                           _Step("search", "msfragger-closed")],
                         edges=[_Edge("umpire", "search")])
    ref = await submit_workflow(jm, template=template,
                                raw_files=[f"/data/{k}.mzML" for k in "abcd"],
                                fasta_path="/db.fasta", output_root=tmp_path, thread_id=TH)
    assert ref.ok
    assert svc.peak >= 3                     # not one after another
    search = next(c["inputs"] for c in svc.calls if c["tool"] == "msfragger-closed")
    assert [Path(p).name for p in search if p.endswith("_Q1.mzML")] == [
        f"{k}_Q1.mzML" for k in "abcd"]


@pytest.mark.asyncio
async def test_shards_wait_their_turn_when_the_host_has_no_room(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    from topdown_agent.runtime import resource_gate
    monkeypatch.setattr(resource_gate, "GATE",
                        resource_gate.ResourceGate(cpus=4, poll_seconds=0.02))
    svc = _TimedService({})
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-gate", steps=[
        _Step("umpire", "diaumpire", params={"threads": 4})], edges=[])
    await submit_workflow(jm, template=template,
                          raw_files=[f"/data/{k}.mzML" for k in "abc"],
                          fasta_path=None, output_root=tmp_path, thread_id=TH)
    assert svc.peak == 1                     # each run takes all four shares
    assert len(svc.calls) == 3


@pytest.mark.asyncio
async def test_cancelling_a_run_mid_submission_gives_its_shares_back(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    from topdown_agent.runtime import resource_gate
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.01)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    started = asyncio.Event()

    class _Hangs(_FakeToolService):
        async def submit(self, tool, input_specs, output_dir, params=None):
            started.set()
            await asyncio.sleep(3600)

    jm = JobManager(service=_Hangs(), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-cancel", steps=[_Step("umpire", "diaumpire",
                                                     params={"threads": 4})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, thread_id=TH))
    await asyncio.wait_for(started.wait(), 5)
    assert gate.used == 3     # an all-cores step leaves the last share free (V3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.used == 0


@pytest.mark.asyncio
async def test_identical_sibling_shards_starting_together_run_once(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """Shards that resolve to the same inputs and parameters used to reuse the
    first one's result one after another; started together, they must still."""
    import topdown_agent.runtime.dag_runner as dr
    from topdown_agent.runtime import resource_gate
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=64))
    real = dr._build_input_specs
    shared = tmp_path / "shared.mzML"      # step identity digests the inputs
    shared.write_text("s")
    monkeypatch.setattr(dr, "_build_input_specs",
                        lambda paths, *a, **k: real([str(shared)], *a, **k))
    svc = _TimedService({"shared": 0.4})
    svc.set("msconvert", _result("msconvert"))
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    # The first step settles the run's head; the second step's four identical
    # shards then start together.
    template = _Template(id="t-sib", steps=[_Step("convert", "msconvert"),
                                           _Step("umpire", "diaumpire")], edges=[])
    ref = await submit_workflow(jm, template=template,
                                raw_files=[f"/data/{k}.mzML" for k in "abcd"],
                                fasta_path=None, output_root=tmp_path, thread_id=TH)
    assert ref.ok
    assert len([c for c in svc.calls if c["tool"] == "diaumpire"]) == 1
    assert sum(s.reused for s in ref.steps if s.step_id.startswith("umpire[")) == 3


@pytest.mark.asyncio
async def test_a_following_per_run_step_sees_shards_in_order_and_one_head(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """Shards finishing c, b, a: the next per-run step and the settled steps
    still go a, b, c, and only one node carries the run's head marker even when
    the first shard fails before submitting."""
    from topdown_agent.runtime import resource_gate
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=64))
    svc = _TimedService({"a": 0.6, "b": 0.4, "c": 0.2})
    svc.set("topfd", _result("topfd"))
    svc.set("toppic", _result("toppic"))
    real_submit = svc.submit

    async def submit(tool, input_specs, output_dir, params=None):
        paths = [i.path for i in input_specs]
        if tool == "topfd" and paths and Path(paths[0]).name.startswith("x."):
            raise RuntimeError("refused")      # first shard fails before any node
        r = await real_submit(tool, input_specs, output_dir, params)
        stem = Path(paths[0]).name.split(".", 1)[0].split("_", 1)[0]
        r._result = replace(r._result, output_files=(f"/out/{stem}_ms2.msalign",))
        return r
    svc.submit = submit
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-order", steps=[_Step("deconv", "topfd"), _Step("search", "toppic")],
                         edges=[_Edge("deconv", "search")])
    ref = await submit_workflow(jm, template=template,
                                raw_files=[f"/data/{k}.mzML" for k in ("x", "a", "b", "c")],
                                fasta_path="/db.fasta", output_root=tmp_path, thread_id=TH)
    labels = [s.step_id for s in ref.steps if s.step_id.startswith("search[")]
    assert labels == ["search[a]", "search[b]", "search[c]"]
    deconv = [s.step_id for s in ref.steps if s.step_id.startswith("deconv[")]
    assert deconv == ["deconv[x]", "deconv[a]", "deconv[b]", "deconv[c]"]
    nodes = await store.list_nodes_by_job_group(ref.job_group_id)
    # The refused first shard's node was created before the refusal, as when
    # shards ran one after another; among the runs that went, one head.
    assert sum(1 for n in nodes if n.status == "COMPLETED"
               and (n.metadata or {}).get("template_id")) == 1


@pytest.mark.asyncio
async def test_a_workflow_run_is_labelled_on_the_gate_by_group_and_step(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    from topdown_agent.runtime import resource_gate
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.01)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    started = asyncio.Event()

    class _Hangs(_FakeToolService):
        async def submit(self, tool, input_specs, output_dir, params=None):
            started.set()
            await asyncio.sleep(3600)

    jm = JobManager(service=_Hangs(), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-label", steps=[_Step("umpire", "diaumpire",
                                                    params={"threads": 2})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="grp-1", thread_id=TH))
    await asyncio.wait_for(started.wait(), 5)
    holders = gate.snapshot()["holders"]
    assert len(holders) == 1 and holders[0]["taken"] == 2
    assert holders[0]["label"].startswith("grp-1/umpire")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.snapshot()["holders"] == [] and gate.used == 0


# ── PD-5 B tier: every search chain reads its own library ─────────────────────


def _two_library_chains() -> _Template:
    """b4-compare-database shape: two searches, each with its own database_path and
    its own validator, no run-level fasta."""
    return _Template(
        id="test-two-libs",
        steps=[
            _Step("search_full", "msfragger-closed", params={"database_path": "/db/full.fasta"}),
            _Step("search_half", "msfragger-closed", params={"database_path": "/db/half.fasta"}),
            _Step("pp_full", "peptideprophet"),
            _Step("pp_half", "peptideprophet"),
        ],
        edges=[_Edge("search_full", "pp_full"), _Edge("search_half", "pp_half")],
    )


async def _run_capturing(manager, fake_svc, tmp_path, template, **kw):
    seen: dict[str, dict] = {}

    async def _cap(tool, input_specs, output_dir, params=None):
        step = Path(output_dir).name
        seen[step] = {"params": dict(params or {}), "inputs": [s.path for s in input_specs]}
        outs = {"msfragger-closed": (f"/out/{step}.pepXML",)}.get(tool, ())
        r = _result(tool, outs=outs)
        return _FakeRunHandle(replace(r, run_id=f"{r.run_id}-{next(_run_seq)}"))

    fake_svc.submit = _cap  # type: ignore[assignment]
    ref = await submit_workflow(
        manager, template=template, raw_files=["/d/a.mzML"],
        fasta_path=kw.pop("fasta_path", None), output_root=tmp_path, **kw, thread_id=TH)
    return ref, seen


@pytest.mark.asyncio
async def test_pd5b_each_chain_searches_and_validates_against_its_own_library(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    ref, seen = await _run_capturing(manager, fake_svc, tmp_path, _two_library_chains())
    assert ref.ok is True, ref
    assert seen["search_full"]["params"]["database_path"] == "/db/full.fasta"
    assert seen["search_half"]["params"]["database_path"] == "/db/half.fasta"
    assert "/db/full.fasta" in seen["pp_full"]["inputs"] + [seen["pp_full"]["params"].get("database_path")]
    assert "/db/half.fasta" in seen["pp_half"]["inputs"] + [seen["pp_half"]["params"].get("database_path")]
    assert "/db/full.fasta" not in seen["pp_half"]["inputs"] + [seen["pp_half"]["params"].get("database_path")]
    # and they are two runs, not one reused for both (distinct parameters, distinct nodes)
    nodes = {s.step_id: s.node_id for s in ref.steps}
    assert nodes["search_full"] != nodes["search_half"]


@pytest.mark.asyncio
async def test_pd5b_a_run_level_fasta_still_wins_over_every_chain(
    manager: JobManager, fake_svc: _FakeToolService, tmp_path: Path,
) -> None:
    """Unchanged: an explicit run-level FASTA is the caller's one library."""
    _, seen = await _run_capturing(
        manager, fake_svc, tmp_path, _two_library_chains(), fasta_path="/db/run.fasta")
    assert seen["search_full"]["params"]["database_path"] == "/db/run.fasta"
    assert seen["search_half"]["params"]["database_path"] == "/db/run.fasta"


class _HeldService(_FakeToolService):
    """Runs start, then wait for ``release`` before finishing."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def submit(self, tool, input_specs, output_dir, params=None):
        self.calls.append({"tool": tool, "inputs": [i.path for i in input_specs]})
        r = replace(self._results[tool], run_id=f"run-{tool}-{next(_run_seq)}",
                    output_files=("/out/a_Q1.mzML",))
        handle = _FakeRunHandle(r)
        handle._done.clear()

        async def finish() -> None:
            await self.release.wait()
            handle._done.set()
        asyncio.get_running_loop().create_task(finish())
        return handle


def _run_json(root: Path, template_id: str, job_group_id: str) -> Path:
    from topdown_agent.runtime import run_records
    from topdown_agent.runtime.run_naming import group_dirname
    return run_records.run_dir(root / group_dirname(template_id, job_group_id)) / "run.json"


async def _entry_when(record: Path, ok) -> dict:
    import json
    for _ in range(250):
        await asyncio.sleep(0.02)
        if record.exists():
            entry = json.loads(record.read_text())["steps"][0]
            if ok(entry):
                return entry
    return json.loads(record.read_text())["steps"][0]


@pytest.mark.asyncio
async def test_a_step_queued_for_cpu_says_so_in_run_json_until_it_starts(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """pruk2026 PXD060431: behind a 128-thread MaxQuant every other run waited
    with a bare PENDING; read as never started, it was submitted four more
    times. The wait is named in run.json, and only while it lasts."""
    from topdown_agent.runtime import resource_gate
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.02)
    gate.used = 4                                   # another run holds the host
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _HeldService()
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-queued", steps=[
        _Step("umpire", "diaumpire", params={"threads": 2})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="abcdef0123456789", thread_id=TH))
    record = _run_json(tmp_path, "t-queued", "abcdef0123456789")
    entry = await _entry_when(record, lambda e: e.get("waiting"))
    assert entry["status"] == "PENDING" and "queued for CPU" in entry["waiting"]
    assert svc.calls == []
    gate.used = 0                                   # the other run ends
    for _ in range(250):
        if svc.calls:
            break
        await asyncio.sleep(0.02)
    entry = await _entry_when(record, lambda e: "waiting" not in e)
    assert svc.calls and "waiting" not in entry     # running: the note is gone
    svc.release.set()
    await asyncio.wait_for(task, 10)
    entry = await _entry_when(record, lambda e: e["status"] == "COMPLETED")
    assert entry["status"] == "COMPLETED" and "waiting" not in entry


@pytest.mark.asyncio
async def test_a_step_cancelled_while_queued_for_cpu_drops_the_note(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    from topdown_agent.runtime import resource_gate
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.02)
    gate.used = 4
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _HeldService()
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-qcancel", steps=[
        _Step("umpire", "diaumpire", params={"threads": 2})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="feedface01234567", thread_id=TH))
    record = _run_json(tmp_path, "t-qcancel", "feedface01234567")
    await _entry_when(record, lambda e: e.get("waiting"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    entry = await _entry_when(record, lambda e: "waiting" not in e)
    assert "waiting" not in entry and svc.calls == []
    assert gate.used == 4                           # nothing taken, nothing given back


@pytest.mark.asyncio
async def test_a_failed_queue_note_does_not_keep_the_cpu_it_waited_for(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """The note is cosmetic: a run.json write failing (EDQUOT on /share) right
    after the step got its CPU must neither stop the step nor keep its shares —
    the gate is shared by the whole process, and a 128-thread step that leaked
    would hold every later run on the host forever."""
    from topdown_agent.runtime import resource_gate, run_records
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.02)
    gate.used = 4
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _HeldService()
    svc.set("diaumpire", _result("diaumpire"))
    real_write = run_records.write_run_manifest

    def write(group_dir, manifest):
        steps = manifest.get("steps") or []
        if (gate.used == 2 and not svc.calls and steps
                and steps[0].get("status") == "PENDING" and "waiting" not in steps[0]):
            raise OSError(122, "Disk quota exceeded")   # the note's clearing write
        real_write(group_dir, manifest)

    monkeypatch.setattr(run_records, "write_run_manifest", write)
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-qfail", steps=[
        _Step("umpire", "diaumpire", params={"threads": 2})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="0badc0de01234567", thread_id=TH))
    await asyncio.sleep(0.2)
    gate.used = 0
    for _ in range(250):
        if svc.calls:
            break
        await asyncio.sleep(0.02)
    svc.release.set()
    ref = await asyncio.wait_for(task, 10)
    assert svc.calls and ref.steps[0].status == "COMPLETED"
    assert gate.used == 0


@pytest.mark.asyncio
async def test_a_running_step_reads_running_in_run_json(
    store: JobStore, tmp_path: Path,
) -> None:
    """pruk2026 PXD060431: run.json said PENDING until a step settled, so a
    MaxQuant hours into its run read as never begun and the agent started the
    same workflow again. A submitted step reads RUNNING, with its node."""
    svc = _HeldService()
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-running", steps=[
        _Step("umpire", "diaumpire", params={"threads": 1})], edges=[])
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="0123456789abcdef", thread_id=TH))
    record = _run_json(tmp_path, "t-running", "0123456789abcdef")
    entry = await _entry_when(record, lambda e: e["status"] == "RUNNING")
    assert entry["status"] == "RUNNING" and entry["node_id"]
    svc.release.set()
    await asyncio.wait_for(task, 10)
    done = await _entry_when(record, lambda e: e["status"] == "COMPLETED")
    assert done["status"] == "COMPLETED" and done["node_id"] == entry["node_id"]
    assert len(__import__("json").loads(record.read_text())["steps"]) == 1


@pytest.mark.asyncio
async def test_a_cancel_landing_as_the_queue_note_is_written_still_drops_it(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """The note is on disk before the await that wrote it returns; a cancel in
    that gap must not leave the note behind (seen under load in the suite)."""
    import json

    from topdown_agent.runtime import resource_gate, run_records
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.02)
    gate.used = 4
    monkeypatch.setattr(resource_gate, "GATE", gate)
    loop = asyncio.get_running_loop()
    held: dict = {}
    real_write = run_records.write_run_manifest

    def write(group_dir, manifest):
        real_write(group_dir, manifest)
        steps = manifest.get("steps") or []
        if steps and steps[0].get("waiting") and not held.get("cut"):
            held["cut"] = True
            loop.call_soon_threadsafe(held["task"].cancel)

    monkeypatch.setattr(run_records, "write_run_manifest", write)
    svc = _HeldService()
    svc.set("diaumpire", _result("diaumpire"))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    template = _Template(id="t-qgap", steps=[
        _Step("umpire", "diaumpire", params={"threads": 2})], edges=[])
    held["task"] = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id="c0ffee0123456789", thread_id=TH))
    with pytest.raises(asyncio.CancelledError):
        await held["task"]
    await asyncio.sleep(0.2)                        # the shielded clearing write
    record = _run_json(tmp_path, "t-qgap", "c0ffee0123456789")
    assert held.get("cut") and "waiting" not in json.loads(record.read_text())["steps"][0]

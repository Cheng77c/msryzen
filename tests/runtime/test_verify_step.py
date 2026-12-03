"""Unit and integration tests for verify steps and accept_and_continue decisions."""
from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from tests.agent.test_run_wake import _Client
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import run_wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.approval import approval_graph_key
from topdown_agent.agent.graph import _NOT_A_START
from topdown_agent.agent.tool_registry import OP_POLICY
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import dag_runner, decision, decision_seed, run_table
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact, NodeStatus, _utcnow
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.models import ToolResult
from topdown_agent.templates.models import InputBinding, Template, TemplateEdge, TemplateStep

TH = "t-verify"
CFG = {"configurable": {"thread_id": TH}}


def _step(
    step_id: str,
    tool: str = "verify",
    *,
    kind: Literal["tool", "verify"] = "tool",
    checks: tuple[dict[str, Any], ...] = (),
    severity: Literal["block", "warn"] = "block",
    inputs: tuple[InputBinding, ...] = (),
    map_over: str | None = None,
    params: dict[str, Any] | None = None,
) -> TemplateStep:
    return TemplateStep(
        step_id=step_id,
        tool=tool,
        params=params or {},
        inputs=inputs,
        map_over=map_over,
        kind=kind,
        checks=checks,
        severity=severity,
    )


class _FakeToolService:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self._seq = 0

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None

    def list_tools(self) -> list[str]:
        return ["topfd", "toppic", "msconvert"]

    async def submit(
        self, tool: str, input_specs: Any, output_dir: str,
        params: dict[str, Any], **kwargs: Any,
    ) -> Any:
        self._seq += 1
        run_id = f"fake-{tool}-{self._seq}"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        result = self._handler(tool, input_specs, Path(output_dir), params, run_id)
        done = asyncio.Event()
        done.set()
        return types.SimpleNamespace(
            run_id=run_id,
            log_file=None,
            is_done=done.is_set,
            wait=self._make_wait(result),
        )

    @staticmethod
    def _make_wait(result: ToolResult) -> Any:
        async def _wait() -> ToolResult:
            return result

        return _wait


def _tool_result(
    tool: str,
    run_id: str,
    out_dir: Path,
    files: tuple[str, ...],
    *,
    params_used: dict[str, Any] | None = None,
) -> ToolResult:
    now = _utcnow()
    return ToolResult(
        tool=tool,
        run_id=run_id,
        status="completed",
        output_dir=str(out_dir),
        output_files=files,
        params_used=params_used or {},
        exit_code=0,
        started_at=now,
        finished_at=now,
        duration_seconds=0.05,
    )


def _block_template() -> Template:
    return Template(
        id="t-block",
        label="block",
        description="block verify",
        steps=[
            _step("deconv", "topfd"),
            _step(
                "qc",
                kind="verify",
                severity="block",
                inputs=(InputBinding("msalign", "deconv._ms2.msalign"),),
                checks=(
                    {"id": "min_lines", "type": "count_range", "of": "deconv._ms2.msalign", "min": 50, "max": 500},
                ),
            ),
            _step(
                "post", "toppic",
                inputs=(InputBinding("spectra", "deconv._ms2.msalign"), InputBinding("fasta", "workflow.fasta")),
            ),
        ],
        edges=[TemplateEdge("deconv", "qc"), TemplateEdge("qc", "post"), TemplateEdge("deconv", "post")],
    )


def _steps_map(ref: dag_runner.WorkflowRef) -> dict[str, dag_runner.StepRun]:
    return {s.step_id: s for s in ref.steps}


@pytest.mark.parametrize(
    ("check", "rel_files", "expected_ok"),
    [
        ({"id": "c1", "type": "exists", "of": "search.tsv"}, {"out/a.tsv": "h1\n"}, True),
        ({"id": "c1", "type": "exists", "of": "search.tsv"}, {"out/a.mzML": "x"}, False),
        (
            {"id": "c1", "type": "exists", "of": "search.tsv", "min_files": 2},
            {"out/a.tsv": "h1\n", "out/b.tsv": "h2\n"}, True,
        ),
        (
            {"id": "c1", "type": "exists", "of": "search.tsv", "min_files": 2},
            {"out/a.tsv": "h1\n"}, False,
        ),
        ({"id": "c2", "type": "nonempty", "of": "search.tsv"}, {"out/a.tsv": "col\n1\n"}, True),
        ({"id": "c2", "type": "nonempty", "of": "search.tsv"}, {"out/empty.tsv": ""}, False),
        (
            {"id": "c3", "type": "count_range", "of": "search.tsv", "unit": "rows", "min": 2, "max": 4},
            {"out/a.tsv": "a\nb\nc\n"}, True,
        ),
        (
            {"id": "c3", "type": "count_range", "of": "search.tsv", "unit": "rows", "min": 3, "max": 5, "header": 1},
            {"out/a.tsv": "hdr\nr1\nr2\n"}, False,
        ),
        (
            {"id": "c3f", "type": "count_range", "of": "search.tsv", "unit": "files", "min": 2, "max": 3},
            {"out/a.tsv": "1\n", "out/b.tsv": "2\n"}, True,
        ),
        (
            {"id": "c3r", "type": "count_range", "of": "seq.fasta", "unit": "records", "min": 2, "max": 2},
            {"out/seq.fasta": ">P1\nAAA\n>P2\nBBB\n"}, True,
        ),
        (
            {
                "id": "c4", "type": "schema", "of": "search.tsv",
                "format": "tsv", "required_columns": ["scan", "peptide"],
            },
            {"out/a.tsv": "scan\tpeptide\tscore\n1\tAAA\t0.1\n"}, True,
        ),
        (
            {
                "id": "c4c", "type": "schema", "of": "search.csv",
                "format": "csv", "required_columns": ["scan", "peptide"],
            },
            {"out/a.csv": "scan,peptide,score\n1,AAA,0.1\n"}, True,
        ),
        (
            {
                "id": "c4", "type": "schema", "of": "search.tsv",
                "format": "tsv", "required_columns": ["scan", "missing_col"],
            },
            {"out/a.tsv": "scan\tpeptide\n1\tAAA\n"}, False,
        ),
        (
            {
                "id": "c5",
                "type": "schema",
                "of": "report.json",
                "format": "json",
                "json_schema": {
                    "type": "object",
                    "required": ["total", "items"],
                    "properties": {"total": {"type": "integer"}, "items": {"type": "array"}},
                },
            },
            {"out/r.json": json.dumps({"total": 2, "items": ["x", "y"]})},
            True,
        ),
        (
            {
                "id": "c5",
                "type": "schema",
                "of": "report.json",
                "format": "json",
                "json_schema": {
                    "type": "object",
                    "required": ["total", "items"],
                    "properties": {"total": {"type": "integer"}},
                },
            },
            {"out/r.json": json.dumps({"total": "wrong"})},
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_declarative_checks_pass_and_fail(
    tmp_path: Path, check: dict[str, Any], rel_files: dict[str, str], expected_ok: bool,
) -> None:
    from topdown_agent.runtime import verify_step

    created: list[str] = []
    for rel, content in rel_files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        created.append(str(p))

    step_key = check["of"].split(".", 1)[0]
    outcome = await verify_step.run_checks(
        [check],
        step_outputs={step_key: created},
        allowed_roots=[tmp_path],
    )
    assert outcome["passed"] is expected_ok
    assert outcome["checks"][0]["passed"] is expected_ok


@pytest.mark.asyncio
async def test_count_range_streams_in_thread_with_read_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import verify_step

    big = tmp_path / "out" / "big.tsv"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_text("line\n" * 2000, encoding="utf-8")

    thread_calls: list[Any] = []
    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        thread_calls.append(func)
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)
    monkeypatch.setattr(verify_step, "READ_LIMIT_BYTES", 512)

    outcome = await verify_step.run_checks(
        [{"id": "rows", "type": "count_range", "of": "search.tsv", "min": 1, "max": 5000}],
        step_outputs={"search": [str(big)]},
        allowed_roots=[tmp_path],
    )
    assert thread_calls, "count_range must execute via asyncio.to_thread"
    assert outcome["passed"] is False
    detail = outcome["checks"][0]
    assert detail["truncated"] is True
    assert detail["read_limit_bytes"] == 512
    assert detail["bytes_read"] >= 512


@pytest.mark.asyncio
async def test_verify_step_rejects_escaped_symlink_path(tmp_path: Path) -> None:
    from topdown_agent.runtime import verify_step

    outside = tmp_path / "secret.tsv"
    outside.write_text("a\tb\n1\t2\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    link = run_dir / "leak.tsv"
    link.symlink_to(outside)

    outcome = await verify_step.run_checks(
        [{"id": "c1", "type": "nonempty", "of": "search.tsv"}],
        step_outputs={"search": [str(link)]},
        allowed_roots=[run_dir],
    )
    assert outcome["passed"] is False
    reason = outcome["checks"][0]["reason"].lower()
    assert "escape" in reason or "outside" in reason


@pytest.mark.asyncio
async def test_params_match_plan_detects_mismatches_with_evidence() -> None:
    from topdown_agent.runtime import verify_step

    plan_steps = {
        "search": {
            "tool": "toppic",
            "planned": {"decoy": True, "error_tolerance": 15, "max_mods": 1},
            "graph": {"error_tolerance": 15},
            "template": {"decoy": True},
        },
    }
    step_records = {
        "search": [
            {
                "node_id": "n-search",
                "param_record": {
                    "effective": {"decoy": True, "error_tolerance": 25, "max_mods": 1},
                    "overrides": [{"k": "error_tolerance", "from": 15, "to": 25, "by": "user"}],
                },
                "params_effective": {"decoy": True, "error_tolerance": 25, "max_mods": 1, "extra_injected": "val"},
            },
        ],
    }
    outcome = await verify_step.run_checks(
        [{"id": "pcheck", "type": "params_match_plan", "steps": ["search"]}],
        step_outputs={},
        allowed_roots=[],
        plan_steps=plan_steps,
        step_records=step_records,
    )
    assert outcome["passed"] is False
    by_key = {m["key"]: m for m in outcome["checks"][0]["mismatches"]}
    assert by_key["error_tolerance"]["plan_value"] == 15
    assert by_key["error_tolerance"]["actual_value"] == 25
    assert by_key["error_tolerance"]["source"]
    assert by_key["extra_injected"]["plan_value"] is None
    assert by_key["extra_injected"]["actual_value"] == "val"


def test_check_decision_moved_out_of_run_table_and_validates_accept() -> None:
    assert not hasattr(run_table, "check_decision")

    offer = {
        "kind": "verify",
        "step_id": "qc",
        "failed_checks": [{"id": "rows", "reason": "count 0 < min 1"}],
        "failed": [{"step_id": "qc", "sample_key": None, "error_code": "VERIFY_FAILED", "error_message": "failed"}],
        "skipped_steps": ["report"],
        "options": ["accept_and_continue"],
    }
    rows = [{"pass_no": 1, "kind": "offered", "action": None, "payload": offer}]

    ok = decision.check_decision(
        run_table.NEEDS_DECISION, rows, "accept_and_continue", expect_pass=1,
    )
    assert ok == {"excluded": [], "repeat": False, "pass": 1, "offered": offer}

    with pytest.raises(run_table.DecisionError) as bad_excl:
        decision.check_decision(
            run_table.NEEDS_DECISION, rows, "accept_and_continue",
            exclude=["s1"], expect_pass=1,
        )
    assert bad_excl.value.code == decision.DECISION_INVALID

    non_verify_rows = [{
        "pass_no": 1,
        "kind": "offered",
        "action": None,
        "payload": {"failed": [{"step_id": "s"}], "skipped_steps": [], "options": ["retry_failed"]},
    }]
    with pytest.raises(run_table.DecisionError) as wrong_opt:
        decision.check_decision(
            run_table.NEEDS_DECISION, non_verify_rows, "accept_and_continue", expect_pass=1,
        )
    assert wrong_opt.value.code == decision.DECISION_INVALID

    decided_rows = [{"pass_no": 1, "kind": "decided", "action": "accept_and_continue", "payload": {"exclude": []}}]
    rep = decision.check_decision(
        run_table.RUNNING, decided_rows, "accept_and_continue", expect_pass=1,
    )
    assert rep["repeat"] is True


@pytest.mark.asyncio
async def test_dag_runner_verify_warn_completes_with_warnings(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        (raw := tmp_path / "s1.mzML").write_text("<mzML/>", encoding="utf-8")
        (fasta := tmp_path / "db.fasta").write_text(">P1\nM\n", encoding="utf-8")

        def handler(tool: str, _in: Any, out: Path, _p: dict, rid: str) -> ToolResult:
            f = out / ("s1_ms2.msalign" if tool == "topfd" else "s1.tsv")
            f.write_text("BEGIN IONS\nEND IONS\n" if tool == "topfd" else "scan\n1\n", encoding="utf-8")
            return _tool_result(tool, rid, out, (str(f),))

        jm = JobManager(
            service=_FakeToolService(handler), workspace_root=tmp_path,
            store=store, lineage_store=LineageStore(),
        )
        tpl = Template(
            id="t-warn",
            label="warn",
            description="warn verify",
            steps=[
                _step("deconv", "topfd"),
                _step(
                    "qc", kind="verify", severity="warn",
                    inputs=(InputBinding("msalign", "deconv._ms2.msalign"),),
                    checks=(
                        {"id": "min_lines", "type": "count_range", "of": "deconv._ms2.msalign", "min": 100, "max": 500},
                    ),
                ),
                _step(
                    "post", "toppic",
                    inputs=(InputBinding("spectra", "deconv._ms2.msalign"), InputBinding("fasta", "workflow.fasta")),
                ),
            ],
            edges=[TemplateEdge("deconv", "qc"), TemplateEdge("qc", "post"), TemplateEdge("deconv", "post")],
        )
        ref = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(raw)], fasta_path=str(fasta),
            output_root=tmp_path / "run-warn", thread_id=TH, job_group_id="grp-warn",
        )
        by_step = _steps_map(ref)
        assert by_step["qc"].status == "COMPLETED"
        assert by_step["qc"].tool == "verify"
        assert by_step["post"].status == "COMPLETED"
        data = json.loads((Path(by_step["qc"].output_dir or "") / "verify.json").read_text(encoding="utf-8"))
        assert data["passed"] is False and data["severity"] == "warn"
        assert ref.verify_warnings
        env = await run_wake._envelope_from_store(
            lambda: store, {"job_id": "grp-warn", "thread_id": TH, "data": {"output_dir": str(tmp_path / "run-warn")}},
        )
        assert env["status"] == "COMPLETED" and env["data"]["verify_warnings"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_dag_runner_verify_block_and_accept_and_continue_second_pass(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        (raw := tmp_path / "s1.mzML").write_text("<mzML/>", encoding="utf-8")
        (fasta := tmp_path / "db.fasta").write_text(">P1\nM\n", encoding="utf-8")
        post_calls = 0

        def handler(tool: str, _in: Any, out: Path, _p: dict, rid: str) -> ToolResult:
            nonlocal post_calls
            if tool != "topfd":
                post_calls += 1
            f = out / ("s1_ms2.msalign" if tool == "topfd" else "s1.tsv")
            f.write_text("BEGIN IONS\nEND IONS\n" if tool == "topfd" else "scan\n1\n", encoding="utf-8")
            return _tool_result(tool, rid, out, (str(f),))

        jm = JobManager(
            service=_FakeToolService(handler), workspace_root=tmp_path, store=store, lineage_store=LineageStore(),
        )
        await store.create_run(
            run_id="run-1", thread_id=TH, panel="top-down", tab_id="tab-1",
            job_group_id="grp-block", plan={"steps": []},
        )
        await store.transition_run(run_id="run-1", to=run_table.RUNNING)
        ref1 = await dag_runner.submit_workflow(
            jm, template=_block_template(), raw_files=[str(raw)], fasta_path=str(fasta),
            output_root=tmp_path / "run-block", thread_id=TH, job_group_id="grp-block",
        )
        by_step1 = _steps_map(ref1)
        assert by_step1["qc"].status == "FAILED"
        assert by_step1["qc"].error_code == "VERIFY_FAILED"
        assert by_step1["post"].status == "SKIPPED" and post_calls == 0

        offer = decision.offer_for_ref(ref1)
        assert offer is not None and offer["kind"] == "verify"
        assert "accept_and_continue" in offer["options"]
        assert "post" in offer["skipped_steps"] and offer["failed_checks"]

        assert await store.enter_decision("run-1", offer) is True
        dec_out = await store.decide_run("run-1", "accept_and_continue", expect_pass=1, actor="user", reason="blank QC")
        assert dec_out["pass"] == 2
        async with store.read() as db, db.execute(
            "SELECT payload_json FROM run_decisions WHERE run_id = ? AND pass_no = 1 AND kind = 'decided'",
            ("run-1",),
        ) as cur:
            dec_row = await cur.fetchone()
        assert json.loads(dec_row["payload_json"])["reason"] == "blank QC"

        seed = await decision_seed.load_seed(
            store, "grp-block", offer, action="accept_and_continue", excluded=[], pass_no=2, manifest=None,
        )
        assert seed.seeds["qc"]["done"] is True
        ref2 = await dag_runner.submit_workflow(
            jm, template=_block_template(), raw_files=[str(raw)], fasta_path=str(fasta),
            output_root=tmp_path / "run-block", thread_id=TH, job_group_id="grp-block", resume=seed,
        )
        by_step2 = _steps_map(ref2)
        assert "qc" not in by_step2
        assert by_step2["post"].status == "COMPLETED" and post_calls == 1
        run_manifest = Path(ref2.output_dir) / ".run" / "run.json"
        manifest_steps = {s["step_id"]: s for s in json.loads(run_manifest.read_text(encoding="utf-8"))["steps"]}
        assert manifest_steps["qc"]["reused"] == "accepted"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_map_over_verify_single_sample_failure_offers_exclude_and_completes_second_pass(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        s1, s2 = tmp_path / "s1.mzML", tmp_path / "s2.mzML"
        s1.write_text("<mzML/>", encoding="utf-8")
        s2.write_text("<mzML/>", encoding="utf-8")
        (fasta := tmp_path / "db.fasta").write_text(">P1\nM\n", encoding="utf-8")
        samples = SampleSet.build(["s1", "s2"], [str(s1), str(s2)])

        seen_post_inputs: list[str] = []

        def handler(tool: str, in_specs: Any, out: Path, _p: dict, rid: str) -> ToolResult:
            stem = Path(in_specs[0].path).stem.split(".")[0]
            if tool == "sage":
                f = out / f"{stem}.tsv"
                f.write_text("scan\n1\n" if stem == "s1" else "", encoding="utf-8")
            else:
                seen_post_inputs.extend(s.path for s in in_specs)
                f = out / "report.tsv"
                f.write_text("scan\n1\n", encoding="utf-8")
            return _tool_result(tool, rid, out, (str(f),))

        jm = JobManager(
            service=_FakeToolService(handler), workspace_root=tmp_path, store=store, lineage_store=LineageStore(),
        )
        tpl = Template(
            id="t-shard-verify", label="shard", description="sharded verify",
            steps=[
                _step("deconv", "sage", map_over="samples",
                      inputs=(InputBinding("spectra", "workflow.raw"), InputBinding("database", "workflow.fasta"))),
                _step("qc", kind="verify", severity="block", map_over="samples",
                      inputs=(InputBinding("psms", "deconv.tsv"),),
                      checks=({"id": "nonempty_tsv", "type": "nonempty", "of": "deconv.tsv"},)),
                _step("post", "abacus",
                      inputs=(InputBinding("psms", "deconv.tsv"),)),
            ],
            edges=[TemplateEdge("deconv", "qc"), TemplateEdge("qc", "post"), TemplateEdge("deconv", "post")],
        )
        await store.create_run(
            run_id="run-s", thread_id=TH, panel="bottom-up", tab_id="t1", job_group_id="grp-s", plan={"steps": []},
        )
        await store.transition_run(run_id="run-s", to=run_table.RUNNING)
        ref1 = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(s1), str(s2)], fasta_path=str(fasta),
            output_root=tmp_path / "run-s", thread_id=TH, job_group_id="grp-s", samples=samples,
        )
        offer = decision.offer_for_ref(ref1, has_samples=True)
        assert offer is not None and offer["kind"] == "verify"
        assert "exclude_and_continue" in offer["options"]
        assert "accept_and_continue" in offer["options"]

        await store.enter_decision("run-s", offer)
        await store.decide_run("run-s", "exclude_and_continue", exclude=["s2"], expect_pass=1, valid_keys={"s1", "s2"})
        seed = await decision_seed.load_seed(
            store, "grp-s", offer, action="exclude_and_continue", excluded=["s2"], pass_no=2, manifest=None,
        )
        ref2 = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(s1), str(s2)], fasta_path=str(fasta),
            output_root=tmp_path / "run-s", thread_id=TH, job_group_id="grp-s", samples=samples, resume=seed,
        )
        by_step2 = _steps_map(ref2)
        assert by_step2["post"].status == "COMPLETED"
        assert any("s1.tsv" in p for p in seen_post_inputs), seen_post_inputs
        assert not any("s2.tsv" in p for p in seen_post_inputs), seen_post_inputs
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_adapter_verify_block_without_samples_and_run_workflow_accept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        (raw := tmp_path / "s1.mzML").write_text("<mzML/>", encoding="utf-8")
        (fasta := tmp_path / "db.fasta").write_text(">P1\nM\n", encoding="utf-8")
        post_calls = 0

        def handler(tool: str, _in: Any, out: Path, _p: dict, rid: str) -> ToolResult:
            nonlocal post_calls
            if tool != "topfd":
                post_calls += 1
            f = out / ("s1_ms2.msalign" if tool == "topfd" else "s1.tsv")
            f.write_text("BEGIN IONS\nEND IONS\n" if tool == "topfd" else "scan\n1\n", encoding="utf-8")
            return _tool_result(tool, rid, out, (str(f),))

        jm = JobManager(
            service=_FakeToolService(handler), workspace_root=tmp_path,
            store=store, lineage_store=LineageStore(),
        )
        adapter = AgentAdapter(jm, _FakeToolService(handler), tmp_path)
        tpl = _block_template()
        await store.create_run(
            run_id="run-adp", thread_id=TH, panel="top-down", tab_id="tab-a", job_group_id="grp-adp",
            plan={
                "steps": [
                    {
                        "step_id": s.step_id, "tool": s.tool, "params": s.params,
                        **({"inputs": {b.name: {"from": b.source} for b in s.inputs}} if s.inputs else {}),
                        **({"kind": s.kind, "checks": list(s.checks), "severity": s.severity}
                           if getattr(s, "kind", "tool") == "verify" else {}),
                    }
                    for s in tpl.steps
                ],
                "edges": [{"from": e.src, "to": e.dst} for e in tpl.edges],
                "abs_raws": [str(raw)],
                "abs_fasta": str(fasta),
            },
            metadata={"output_dir": str(tmp_path / "run-adp")},
        )
        await store.transition_run(run_id="run-adp", to=run_table.RUNNING)
        ref1 = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(raw)], fasta_path=str(fasta),
            output_root=tmp_path / "run-adp", thread_id=TH, job_group_id="grp-adp",
        )
        stopped = await adapter._stop_for_decision("run-adp", ref1, has_samples=False)
        assert stopped is True
        run_row = await store.get_run(run_id="run-adp")
        assert run_row is not None and run_row["state"] == run_table.NEEDS_DECISION

        rw_tool = next(t for t in build_agent_tools(adapter) if t.name == "run_workflow")
        wake_delivery.ensure_started(lambda: store, client=_Client())
        facts_wait = await run_wake._enrich_delivery_facts(
            {"job_kind": "workflow", "job_group_id": "grp-adp"}, lambda: store, store.database, run_row,
        )
        assert facts_wait["offered"]["kind"] == "verify" and facts_wait["failed_checks"]

        res = json.loads(await rw_tool.ainvoke(
            {"action": "accept_and_continue", "id": "grp-adp", "reason": "manual override"},
            CFG,
        ))
        assert res["ok"] is True, res
        final_row = await store.get_run(run_id="run-adp")
        assert final_row is not None and final_row["state"] == run_table.COMPLETED
        assert post_calls == 1

        warn_env = await run_wake._envelope_from_store(
            lambda: store, {"job_id": "grp-adp", "thread_id": TH, "data": {"output_dir": str(tmp_path / "run-adp")}},
        )
        assert warn_env["status"] == "COMPLETED"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_api_decision_accept_and_continue_records_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from httpx import ASGITransport, AsyncClient

    from topdown_agent.api import dag as dag_api
    from topdown_agent.api.app import app

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        await store.create_run(
            run_id="run-rest", thread_id=TH, panel="top-down", tab_id="t-rest",
            job_group_id="grp-rest", plan={"steps": []},
        )
        await store.transition_run(run_id="run-rest", to=run_table.RUNNING)
        offer = {
            "kind": "verify", "step_id": "qc",
            "failed_checks": [{"id": "c1", "reason": "low count"}],
            "failed": [{
                "step_id": "qc", "sample_key": None,
                "error_code": "VERIFY_FAILED", "error_message": "low count",
            }],
            "skipped_steps": [], "options": ["accept_and_continue"],
        }
        await store.enter_decision("run-rest", offer)

        async def _fake_decide_run(group_id: str, action: str, **kw: Any) -> dict[str, Any]:
            out = await store.decide_run("run-rest", action, **kw)
            return {"state": "RUNNING", "pass": out["pass"], "repeat": False}

        monkeypatch.setattr(dag_api, "_get_adapter", lambda: types.SimpleNamespace(decide_run=_fake_decide_run))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/dag/runs/grp-rest/decision",
                json={"action": "accept_and_continue", "expect_pass": 1, "actor": "reviewer", "reason": "rest ok"},
            )
        assert resp.status_code == 200 and resp.json()["pass"] == 2
        async with store.read() as db, db.execute(
            "SELECT payload_json FROM run_decisions WHERE run_id = ? AND pass_no = 1 AND kind = 'decided'",
            ("run-rest",),
        ) as cur:
            row = await cur.fetchone()
        payload = json.loads(row["payload_json"])
        assert payload["actor"] == "reviewer" and payload["reason"] == "rest ok"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_params_match_plan_in_workflow_detects_override_mismatch(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH, tmp_path)
        (raw := tmp_path / "s1.mzML").write_text("<mzML/>", encoding="utf-8")
        (fasta := tmp_path / "db.fasta").write_text(">P1\nM\n", encoding="utf-8")

        def handler(tool: str, _in: Any, out: Path, params: dict, rid: str) -> ToolResult:
            f = out / "s1_ms2.msalign"
            f.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
            return _tool_result(tool, rid, out, (str(f),), params_used={**params, "ms1_signal_noise_ratio": 9.9})

        jm = JobManager(
            service=_FakeToolService(handler), workspace_root=tmp_path, store=store, lineage_store=LineageStore(),
        )
        await store.create_run(
            run_id="run-p", thread_id=TH, panel="top-down", tab_id="tab-p", job_group_id="grp-p",
            plan={"params": {"steps": {"deconv": {"tool": "topfd", "planned": {"ms1_signal_noise_ratio": 3.0}}}}},
        )
        tpl = Template(
            id="t-pcheck", label="pcheck", description="params match",
            steps=[
                _step("deconv", "topfd", params={"ms1_signal_noise_ratio": 3.0}),
                _step("qc", kind="verify", severity="block",
                      checks=({"id": "p_ok", "type": "params_match_plan", "steps": ["deconv"]},)),
            ],
            edges=[TemplateEdge("deconv", "qc")],
        )
        ref = await dag_runner.submit_workflow(
            jm, template=tpl, raw_files=[str(raw)], fasta_path=str(fasta),
            output_root=tmp_path / "run-p", thread_id=TH, job_group_id="grp-p",
            overrides={"deconv": {"ms1_signal_noise_ratio": 5.0}},
        )
        by_step = _steps_map(ref)
        assert by_step["qc"].status == "FAILED"
        vjson = json.loads((Path(by_step["qc"].output_dir or "") / "verify.json").read_text(encoding="utf-8"))
        mismatches = vjson["checks"][0]["mismatches"]
        assert any(
            m["key"] == "ms1_signal_noise_ratio" and m["plan_value"] == 3.0 and m["actual_value"] == 5.0
            for m in mismatches
        )
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_accept_and_continue_registered_in_policies() -> None:
    assert "run_workflow.accept_and_continue" in OP_POLICY
    assert OP_POLICY["run_workflow.accept_and_continue"].risk == "low"
    assert "accept_and_continue" in _NOT_A_START
    key = await approval_graph_key(
        cast(AgentAdapter, None), TH, "run_workflow", {"action": "accept_and_continue"},
    )
    assert key == ""
    assert NodeFact.__name__ == "NodeFact"
    assert NodeStatus is not None


@pytest.mark.asyncio
async def test_schema_checks_fail_when_second_matched_file_is_invalid(tmp_path: Path) -> None:
    from topdown_agent.runtime import verify_step

    t1, t2 = tmp_path / "good.tsv", tmp_path / "bad.tsv"
    t1.write_text("scan\tpeptide\n1\tAAA\n", encoding="utf-8")
    t2.write_text("scan\n1\n", encoding="utf-8")
    tsv_res = await verify_step.run_checks(
        [{
            "id": "cols", "type": "schema", "of": "search.tsv",
            "format": "tsv", "required_columns": ["scan", "peptide"],
        }],
        step_outputs={"search": [str(t1), str(t2)]},
        allowed_roots=[tmp_path],
    )
    assert tsv_res["passed"] is False
    chk_tsv = tsv_res["checks"][0]
    assert str(t2) in chk_tsv["failed_files"] and "bad.tsv" in chk_tsv["reason"]

    j1, j2 = tmp_path / "good.json", tmp_path / "bad.json"
    j1.write_text(json.dumps({"total": 1}), encoding="utf-8")
    j2.write_text(json.dumps({"total": "oops"}), encoding="utf-8")
    jschema = {"type": "object", "required": ["total"], "properties": {"total": {"type": "integer"}}}
    json_res = await verify_step.run_checks(
        [{"id": "js", "type": "schema", "of": "rep.json", "format": "json", "json_schema": jschema}],
        step_outputs={"rep": [str(j1), str(j2)]},
        allowed_roots=[tmp_path],
    )
    assert json_res["passed"] is False
    chk_json = json_res["checks"][0]
    assert str(j2) in chk_json["failed_files"] and "bad.json" in chk_json["reason"]


def test_verify_offer_returns_none_when_tool_shard_failure_coexists() -> None:
    ref = types.SimpleNamespace(
        steps=[types.SimpleNamespace(status="FAILED"), types.SimpleNamespace(status="COMPLETED")],
        verify_failures=[{
            "step_id": "qc",
            "step_label": "qc[s2]",
            "sample_key": "s2",
            "failed_checks": [{"id": "c1", "reason": "bad"}],
        }],
        other_failures=[],
        shard_failures=[
            {"step_id": "qc", "label": "qc[s2]", "sample_key": "s2"},
            {"step_id": "deconv", "label": "deconv[s1]", "sample_key": "s1"},
        ],
        sharded_ok={"qc": 1, "deconv": 1},
        skipped_for_partial=["post"],
    )
    assert decision.offer_for_ref(ref, has_samples=True) is None


def test_run_workflow_restores_stack_base_guidance_within_budget() -> None:
    from topdown_agent.agent.tools.run_workflow import RunWorkflowSchema

    tools = build_agent_tools(types.SimpleNamespace(_workspace_root="/tmp"))
    rw_tool = next(t for t in tools if t.name == "run_workflow")
    rendered = json.dumps(convert_to_openai_tool(rw_tool), ensure_ascii=False)
    assert len(rendered) <= 2000
    assert "改覆盖" in rw_tool.description
    assert "省=当前" in (RunWorkflowSchema.model_fields["tab_id"].description or "")
    assert ".fa/.fas" in (RunWorkflowSchema.model_fields["datasets"].description or "")
    assert "cancel/决策/resume 目标 id" in (RunWorkflowSchema.model_fields["id"].description or "")

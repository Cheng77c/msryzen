"""Red tests reproducing all 12 Track A / Track B review findings."""
from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from tests.runtime.search_harness.conftest import FakeClock, FakeStepExecutor, make_synthetic_specs
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.runtime.search_harness.contracts import (
    BudgetSpec,
    GenerateModTableAction,
    JudgeVerdict,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    ProgramMetadata,
    SearchAxis,
    SearchRequest,
    StopReason,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    VerdictKind,
)
from topdown_agent.runtime.search_harness.engine import CompositeProgram, SearchHarness
from topdown_agent.runtime.search_harness.judges import (
    JudgeConfig,
    PairedMetricCascadeJudge,
    binom_tail,
)
from topdown_agent.runtime.search_harness.programs.param_tuning import (
    DeterministicCoordinatePolicy,
    ParamTuningProgram,
)
from topdown_agent.runtime.search_harness.protocols import ParsedResult, StepExecutionRequest
from topdown_agent.runtime.search_harness.tool_adapter import (
    ArtifactCache,
    DeclarativePipelineExecutor,
    ParameterValidationError,
    RegistryToolAdapter,
    ResultParserRegistry,
)
from topdown_agent.runtime.search_harness.world_state import Archive, WorldState
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.checks import ParamRule
from topdown_agent.service.models import ParamDef, ToolResult
from topdown_agent.service.specs import InputRole, ToolSpec
from topdown_agent.service.tooldefs.fields import EscapeHatch


def _noop_cmd(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
    return ["noop"]


def test_p0_1_step_id_and_output_path_escape_refused(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    for bad_id in ("../escape", "a/b", "a\\b", "", "/abs"):
        pipe = PipelineSpec(
            pipeline_id="bad-step-id",
            steps=(PipelineStepSpec(step_id=bad_id, required_capabilities=("psm_search",)),),
        )
        with pytest.raises((PathBoundsError, ValueError)):
            adapter.validate_pipeline(pipe)

    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.tsv"
    secret.write_text("secret\n", encoding="utf-8")
    step_dir = tmp_path / "work" / "search"
    step_dir.mkdir(parents=True)
    (step_dir / "escape.tsv").symlink_to(secret)

    class _ReadParser:
        def parse(self, path: Path, *, context=None) -> ParsedResult:
            return ParsedResult(metrics={"len": float(len(path.read_text(encoding="utf-8")))})

    parsers = ResultParserRegistry()
    parsers.register("fake_search_qc", _ReadParser())
    spec = make_synthetic_specs()["alpha-search"]

    for evil_output in (str(secret), "../outside/secret.tsv", "escape.tsv"):
        with pytest.raises(BeneathPathError):
            parsers.parse_step_outputs(spec, (evil_output,), step_dir)


def test_p0_1_symlinked_workspace_anchor_allows_run_and_still_blocks_inner_symlink(tmp_path: Path) -> None:
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)
    run_root = link_ws / ".msryzen" / "runs" / "r1"
    outside = tmp_path / "outside.json"
    outside.write_text('{"safe": true}\n', encoding="utf-8")

    state = WorldState(run_id="r1", program_name="param_tuning")
    state.save_checkpoint(run_root, "checkpoint.json", anchor=link_ws)
    loaded = WorldState.load_checkpoint(run_root, "checkpoint.json", anchor=link_ws)
    assert loaded.run_id == "r1"

    (run_root / "evil.json").symlink_to(outside)
    with pytest.raises(BeneathPathError):
        state.save_checkpoint(run_root, "evil.json", anchor=link_ws)


@pytest.mark.asyncio
async def test_p0_2_real_tool_specs_optional_none_required_and_validate_rules(tmp_path: Path) -> None:
    # Custom spec verifying required=True, optional None, and validate_rules.
    spec = ToolSpec(
        name="custom-rule-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={
            "req_param": ParamDef(name="req_param", type="str", default=None, required=True),
            "opt_num": ParamDef(name="opt_num", type="float", default=None, required=False, min_value=1.0),
            "mode_a": ParamDef(name="mode_a", type="str", default="", required=False),
            "mode_b": ParamDef(name="mode_b", type="str", default="", required=False),
        },
        expected_output_patterns=("*.tsv",),
        build_command=_noop_cmd,
        capabilities=("psm_search",),
        validate_rules=(
            ParamRule(
                rule="conflicts",
                params=("mode_b",),
                message="mode_b conflicts with mode_a",
                code="CONFLICT",
                when=("mode_a", "truthy", True),
            ),
        ),
    )
    adapter = RegistryToolAdapter(specs={"custom-rule-tool": spec})
    ok = adapter.validate_params("custom-rule-tool", {"req_param": "ok", "opt_num": None})
    assert ok["opt_num"] is None
    with pytest.raises(ParameterValidationError, match="required"):
        adapter.validate_params("custom-rule-tool", {"req_param": None})
    with pytest.raises(ParameterValidationError, match="conflicts"):
        adapter.validate_params("custom-rule-tool", {"req_param": "ok", "mode_a": "on", "mode_b": "on"})

    # Real TOOL_SPECS end-to-end declarative pipeline run (no tool names hardcoded).
    real_adapter = RegistryToolAdapter()
    real_pipe = PipelineSpec(
        pipeline_id="real-topdown-pipe",
        steps=(
            PipelineStepSpec(
                step_id="deconv",
                required_capabilities=("deconvolution",),
                required_families=("top-down",),
            ),
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                input_from=("deconv",),
            ),
        ),
    )
    real_adapter.validate_pipeline(real_pipe)
    fake_exec = FakeStepExecutor(scorer=lambda s, _t, _p, _sp: {"metrics": {"primary": 25.0}})
    executor = DeclarativePipelineExecutor(
        adapter=real_adapter, step_executor=fake_exec, cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=real_adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="real-specs-run",
        program_name="param_tuning",
        pipeline=real_pipe,
        inputs=("sample.mzML",),
        output_root=str(tmp_path / "real_specs"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="depth",
    )
    report = await harness.run(req, ParamTuningProgram(require_paired_stats=False))
    assert report.total_trials >= 2


@pytest.mark.asyncio
async def test_p0_3_runtime_blocks_locked_escape_hatch_resource_input_param_and_unknown_step(tmp_path: Path) -> None:
    spec = ToolSpec(
        name="guarded-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={
            "tol": ParamDef(name="tol", type="float", default=10.0, min_value=1.0, max_value=50.0, effect="result"),
            "threads": ParamDef(name="threads", type="int", default=4, min_value=1, max_value=16, effect="resource"),
            "extra_args": ParamDef(name="extra_args", type="str", default=""),
            "res_jar": ParamDef(name="res_jar", type="str", default="a.jar"),
            "db_path": ParamDef(name="db_path", type="str", default="db.fasta"),
        },
        expected_output_patterns=("*.tsv",),
        build_command=_noop_cmd,
        capabilities=("psm_search",),
        escape_hatches=(EscapeHatch(param="extra_args", style="argv"),),
        resource_params={"res_jar": ("root", "a.jar")},
        inputs=(InputRole(role="db", extensions=(".fasta",), as_="param:db_path"),),
    )
    adapter = RegistryToolAdapter(specs={"guarded-tool": spec})
    pipe = PipelineSpec(
        pipeline_id="guarded",
        steps=(PipelineStepSpec(step_id="s1", required_capabilities=("psm_search",)),),
    )
    axes = {a.name: a for a in adapter.discover_axes(pipe, locked={"s1": ("tol",)})}
    for name in ("tol", "threads", "extra_args", "res_jar", "db_path"):
        assert axes[name].locked is True

    for key, val in (("threads", 8), ("extra_args", "--evil"), ("res_jar", "/etc/passwd"), ("db_path", "/etc/shadow")):
        with pytest.raises(ParameterValidationError, match="locked"):
            adapter.validate_params("guarded-tool", {key: val})

    # Unknown step_id or request-locked param proposed by policy must fail-closed as FAILED trial.
    async def _bad_proposer(_ctx, _axes, _max):
        return (
            TuneParamsAction(step_id="unknown_step", params={"tol": 5.0}),
            TuneParamsAction(step_id="s1", params={"tol": 5.0}),
        )

    executor = DeclarativePipelineExecutor(
        adapter=adapter,
        step_executor=FakeStepExecutor(scorer=lambda s, _t, _p, _sp: {"metrics": {"primary": 10.0}}),
        cache=ArtifactCache(),
        parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="lock-run",
        program_name="param_tuning",
        pipeline=pipe,
        inputs=("x.raw",),
        output_root=str(tmp_path / "lock_run"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=2),
        objective="depth",
        locked_params={"s1": ("tol",)},
    )
    report = await harness.run(req, ParamTuningProgram(proposer=_bad_proposer, require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "lock_run", report.checkpoint_rel)
    failed = loaded.query_trials(status=TrialStatus.FAILED)
    assert len(failed) == 2


@pytest.mark.asyncio
async def test_p1_4_blockbuster_allows_default_registry_and_disk_reading_parser(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()

    class _DiskWritingExec:
        async def execute_step(self, request: StepExecutionRequest):
            import asyncio

            from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome

            def _write() -> str:
                request.work_dir.mkdir(parents=True, exist_ok=True)
                out = request.work_dir / f"{request.step_id}.tsv"
                out.write_text("score\t42\n", encoding="utf-8")
                return out.name

            fname = await asyncio.to_thread(_write)
            return StepExecutionOutcome(
                step_id=request.step_id,
                tool_name=request.tool_name,
                status="ok",
                output_files=(fname,),
                metrics={"primary": 30.0},
            )

    class _DiskReadingParser:
        def parse(self, artifact_path: Path, *, context=None) -> ParsedResult:
            text = artifact_path.read_text(encoding="utf-8")
            return ParsedResult(metrics={"bytes_read": float(len(text))})

    pipe = PipelineSpec(
        pipeline_id="bb-pipe",
        steps=(
            PipelineStepSpec(step_id="search", required_families=("top-down", "search-engine")),
        ),
    )
    parsers = ResultParserRegistry()
    # Register under the analyzer ID declared on the resolved real tool if any, plus test direct call.
    real_spec = adapter.get_spec(adapter.resolve_step_tool(pipe.steps[0]))
    if real_spec.analyzers:
        parsers.register(real_spec.analyzers[0].analyzer, _DiskReadingParser())
    fresh_adapter = RegistryToolAdapter()  # uncached specs so _load_specs reads disk!
    executor = DeclarativePipelineExecutor(
        adapter=fresh_adapter, step_executor=_DiskWritingExec(), cache=ArtifactCache(), parsers=parsers,
    )
    harness = SearchHarness(adapter=fresh_adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="bb-run",
        program_name="param_tuning",
        pipeline=pipe,
        inputs=("sample.mzML",),
        output_root=str(tmp_path / "bb_run"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="depth",
    )
    with blockbuster_ctx():
        report = await harness.run(req, ParamTuningProgram(require_paired_stats=False))
    assert report.total_trials >= 2


@pytest.mark.asyncio
async def test_p1_5_cache_key_includes_upstream_source_dir_builtin_error_and_empty_upstream(tmp_path: Path) -> None:
    specs = make_synthetic_specs()
    adapter = RegistryToolAdapter(specs=specs)
    calls: list[tuple[str, tuple[str, ...]]] = []

    class _WritingExec:
        async def execute_step(self, req: StepExecutionRequest):
            from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome

            calls.append((req.step_id, req.inputs))
            req.work_dir.mkdir(parents=True, exist_ok=True)
            ext = ".prep" if req.step_id == "prep" else ".tsv"
            fname = f"{req.step_id}{ext}"
            (req.work_dir / fname).write_text(f"data:{req.params}\n", encoding="utf-8")
            return StepExecutionOutcome(
                step_id=req.step_id, tool_name=req.tool_name, status="ok", output_files=(fname,),
                metrics={"primary": 10.0},
            )

    class _ReadParser:
        def parse(self, path: Path, *, context=None) -> ParsedResult:
            return ParsedResult(metrics={"parsed_len": float(len(path.read_text(encoding="utf-8")))})

    parsers = ResultParserRegistry()
    parsers.register("fake_search_qc", _ReadParser())
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_WritingExec(), cache=ArtifactCache(), parsers=parsers,
    )
    pipe = PipelineSpec(
        pipeline_id="alpha-pipe",
        steps=(
            PipelineStepSpec(
                step_id="prep", required_capabilities=("deconvolution",), required_families=("family-alpha",),
            ),
            PipelineStepSpec(
                step_id="search", required_capabilities=("psm_search",), required_families=("family-alpha",),
                input_from=("prep",),
            ),
        ),
    )
    # Run 1: snr=2.0, tol=10.0
    out1 = await executor.execute(
        pipe, config={"prep": {"snr_cutoff": 2.0}, "search": {"tol_ppm": 10.0}},
        inputs=("in.raw",), split="selection", work_dir=tmp_path / "t0",
    )
    # Run 2: same params -> BOTH steps hit cache AND parser reads real file from t0's work_dir!
    out2 = await executor.execute(
        pipe, config={"prep": {"snr_cutoff": 2.0}, "search": {"tol_ppm": 10.0}},
        inputs=("in.raw",), split="selection", work_dir=tmp_path / "t1",
    )
    assert out1.cache_hits == 0 and out2.cache_hits == 2
    assert out2.step_outcomes[0].cached is True
    assert out2.metrics["parsed_len"] > 0.0

    # Run 3: upstream snr changed to 4.0, downstream tol unchanged -> downstream MUST NOT hit stale cache!
    out3 = await executor.execute(
        pipe, config={"prep": {"snr_cutoff": 4.0}, "search": {"tol_ppm": 10.0}},
        inputs=("in.raw",), split="selection", work_dir=tmp_path / "t2",
    )
    assert out3.cache_hits == 0

    # Empty upstream output must fail-closed instead of falling back to initial_inputs.
    class _EmptyPrepExec:
        async def execute_step(self, req: StepExecutionRequest):
            from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome

            return StepExecutionOutcome(step_id=req.step_id, tool_name=req.tool_name, status="ok", output_files=())

    empty_exec = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_EmptyPrepExec(), cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    out_empty = await empty_exec.execute(
        pipe, config={}, inputs=("in.raw",), split="selection", work_dir=tmp_path / "t_empty",
    )
    assert out_empty.status is TrialStatus.FAILED


def test_p1_6_nan_inf_bool_enum_unknown_type_and_archive_direction() -> None:
    spec = ToolSpec(
        name="edge-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={
            "rate": ParamDef(name="rate", type="float", default=1.0, min_value=0.0, max_value=10.0),
            "choice": ParamDef(name="choice", type="enum", default=1, enum_values=(0, 1, 2)),
            "empty_enum": ParamDef(name="empty_enum", type="enum", default=None, enum_values=()),
            "weird": ParamDef(name="weird", type="mystery", default="x"),  # type: ignore[arg-type]  # testing unknown type
        },
        expected_output_patterns=("*.tsv",),
        build_command=_noop_cmd,
        capabilities=("psm_search",),
    )
    adapter = RegistryToolAdapter(specs={"edge-tool": spec})
    with pytest.raises(ParameterValidationError, match="finite"):
        adapter.validate_params("edge-tool", {"rate": float("nan")})
    with pytest.raises(ParameterValidationError, match="finite"):
        adapter.validate_params("edge-tool", {"rate": float("inf")})
    with pytest.raises(ParameterValidationError, match="enum"):
        adapter.validate_params("edge-tool", {"choice": True})
    with pytest.raises(ParameterValidationError, match="enum"):
        adapter.validate_params("edge-tool", {"empty_enum": "anything"})
    with pytest.raises(ParameterValidationError, match="type"):
        adapter.validate_params("edge-tool", {"weird": "x"})

    # NaN metric must not pollute Archive or Judge.
    arch = Archive()
    t_ok = TrialNode(
        trial_id="t0", parent_id=None, phase="p", cycle=0, split="selection",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"err": 5.0, "primary": 10.0}, artifacts={},
    )
    t_better_err = TrialNode(
        trial_id="t1", parent_id="t0", phase="p", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"err": 2.0, "primary": 10.0}, artifacts={},
    )
    t_nan = TrialNode(
        trial_id="t_nan", parent_id="t0", phase="p", cycle=1, split="selection",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"err": float("nan"), "primary": float("nan")}, artifacts={},
    )
    arch.consider(t_ok, {"error": "err"}, higher_is_better={"error": False})
    arch.consider(t_better_err, {"error": "err"}, higher_is_better={"error": False})
    assert arch.consider(t_nan, {"error": "err"}, higher_is_better={"error": False}) == []
    assert arch.elites["error"] == "t1"

    judge = PairedMetricCascadeJudge(JudgeConfig(objective="depth", require_paired_stats=False))
    assert judge.screen(t_ok, t_nan).adopted is False
    assert judge.evaluate_selection(t_ok, t_nan).adopted is False


def test_p1_7_heldout_missing_paired_keys_unified_incomparable_checkpoint_and_fast_binom_tail() -> None:
    # Held-out with require_paired_stats=True and missing primary paired keys must fail-closed.
    judge = PairedMetricCascadeJudge(JudgeConfig(objective="annotation", require_paired_stats=True))
    base = TrialNode(
        trial_id="b", parent_id=None, phase="p", cycle=0, split="heldout",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"primary": 100.0, "secondary": 10.0}, artifacts={},
        paired_keys={"secondary": tuple(f"s{i}" for i in range(10))},
    )
    cand = TrialNode(
        trial_id="c", parent_id="b", phase="p", cycle=1, split="heldout",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"primary": 99.0, "secondary": 20.0}, artifacts={},
        paired_keys={"secondary": tuple(f"s{i}" for i in range(20))},
    )
    assert judge.evaluate_heldout(base, cand).adopted is False

    # WorldState.set_incumbent and from_dict must both refuse metrics={"incomparable": 1.0}.
    state = WorldState(run_id="r", program_name="p")
    bad = TrialNode(
        trial_id="t_incomp", parent_id=None, phase="p", cycle=0, split="selection",
        action=TuneParamsAction(step_id="s1", params={}), config={"s1": {}},
        metrics={"primary": 100.0, "incomparable": 1.0}, artifacts={},
    )
    state.add_trial(bad)
    with pytest.raises(ValueError, match="incomparable"):
        state.set_incumbent("t_incomp")
    tampered = state.to_dict()
    tampered["incumbent_id"] = "t_incomp"
    with pytest.raises(ValueError, match="incomparable"):
        WorldState.from_dict(tampered)

    # O(n) binom_tail must handle n=5000 quickly and accurately.
    t0 = time.perf_counter()
    p_val = binom_tail(2600, 5000)
    elapsed = time.perf_counter() - t0
    assert 0.0 < p_val < 0.01
    assert elapsed < 0.5
    assert math.isclose(binom_tail(6, 6), 1.0 / 64.0, rel_tol=1e-9)


@pytest.mark.asyncio
async def test_p1_8_unregistered_action_fails_closed_and_trial_records_lineage(tmp_path: Path) -> None:
    async def _mod_proposer(_ctx, _axes, _max):
        return (
            GenerateModTableAction(
                step_id="search",
                modifications=({"name": "Acetyl", "mass": 42.01},),
                output_name="mods.txt",
            ),
        )

    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    executor = DeclarativePipelineExecutor(
        adapter=adapter,
        step_executor=FakeStepExecutor(scorer=lambda s, _t, _p, _sp: {"metrics": {"primary": 20.0}}),
        cache=ArtifactCache(),
        parsers=ResultParserRegistry(),
    )
    pipe = PipelineSpec(
        pipeline_id="alpha-pipe",
        steps=(
            PipelineStepSpec(
                step_id="search", required_capabilities=("psm_search",), required_families=("family-alpha",),
            ),
        ),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="act-run",
        program_name="param_tuning",
        pipeline=pipe,
        inputs=("in.raw",),
        output_root=str(tmp_path / "act_run"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="depth",
    )
    report = await harness.run(req, ParamTuningProgram(proposer=_mod_proposer, require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "act_run", report.checkpoint_rel)
    base = loaded.get_trial(loaded.baseline_id)
    assert base is not None and base.pipeline_id == "alpha-pipe" and base.inputs == ("in.raw",)
    failed = loaded.query_trials(status=TrialStatus.FAILED)
    assert len(failed) == 1
    assert "handler" in (failed[0].error or "").lower()


@pytest.mark.asyncio
async def test_p1_9_tool_service_step_executor_and_split_provider(tmp_path: Path) -> None:
    from topdown_agent.runtime.search_harness.service_executor import (
        StaticSplitProvider,
        ToolServiceStepExecutor,
    )

    work_dir = tmp_path / "step_out"
    work_dir.mkdir()
    good_file = work_dir / "result.tsv"
    good_file.write_text("ok\n", encoding="utf-8")

    class _FakeToolService:
        def __init__(self, status: str = "completed", files: tuple[str, ...] = ()) -> None:
            self._status = status
            self._files = files

        async def submit(self, tool, input_specs, output_dir, params=None, *, workspace=None):
            res = ToolResult(
                tool=tool, run_id="r1", status=self._status, output_dir=output_dir,
                output_files=self._files, params_used=dict(params or {}), exit_code=0,
                started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z",
                duration_seconds=0.2, error_message=None if self._status == "completed" else "boom",
            )
            return SimpleNamespace(wait=lambda timeout=None: _async_return(res))

    async def _async_return(val):
        return val

    exec_ok = ToolServiceStepExecutor(tool_service=_FakeToolService("completed", (str(good_file),)))
    out_ok = await exec_ok.execute_step(
        StepExecutionRequest("s1", "alpha-search", {}, ("in.raw",), "selection", work_dir)
    )
    assert out_ok.status == "ok" and out_ok.output_files == ("result.tsv",)

    exec_fail = ToolServiceStepExecutor(tool_service=_FakeToolService("failed", ()))
    out_fail = await exec_fail.execute_step(
        StepExecutionRequest("s1", "alpha-search", {}, ("in.raw",), "selection", work_dir)
    )
    assert out_fail.status == "failed" and out_fail.error == "boom"

    outside = tmp_path / "escaped.tsv"
    outside.write_text("bad\n", encoding="utf-8")
    exec_escape = ToolServiceStepExecutor(tool_service=_FakeToolService("completed", (str(outside),)))
    with pytest.raises(BeneathPathError):
        await exec_escape.execute_step(
            StepExecutionRequest("s1", "alpha-search", {}, ("in.raw",), "selection", work_dir)
        )

    provider = StaticSplitProvider({"selection": ("sel.raw",), "heldout": ("held.raw",)})
    assert await provider.resolve_inputs(("orig.raw",), "selection", tmp_path) == ("sel.raw",)
    assert await provider.resolve_inputs(("orig.raw",), "heldout", tmp_path) == ("held.raw",)


class _RecordingProg:
    def __init__(self, name: str, seen_objectives: list[str], seen_calls: list[str]) -> None:
        self.metadata = ProgramMetadata(name=name, title=name, description=name)
        self._seen_objectives = seen_objectives
        self._seen_calls = seen_calls

    def build_policy(self, _a, req):
        self._seen_objectives.append(req.objective)
        calls = self._seen_calls

        class _P:
            async def propose(self, _st, _ax, *, phase, cycle, max_candidates):
                calls.append(phase)
                return (TuneParamsAction(step_id="search", params={"max_mods": min(4, cycle)}),)

        return _P()

    def build_fallback_policy(self, _a, _req):
        calls = self._seen_calls

        class _P:
            async def propose(self, _st, _ax, *, phase, cycle, max_candidates):
                calls.append(phase)
                return (TuneParamsAction(step_id="search", params={"max_mods": min(4, cycle)}),)

        return _P()

    def build_judge(self, _req):
        return PairedMetricCascadeJudge(JudgeConfig(objective="depth", require_paired_stats=False))

    def elite_dimensions(self, req):
        return {"depth": req.primary_metric}


class _PauseAfterOne:
    def __init__(self) -> None:
        self.done = 0

    async def on_event(self, event: str, _p) -> None:
        if event == "cycle_completed":
            self.done += 1

    def should_pause(self) -> bool:
        return self.done >= 1

    def should_abort(self) -> bool:
        return False

    def drain_steering(self) -> tuple[str, ...]:
        return ()


@pytest.mark.asyncio
async def test_p1_10_int_exclusive_min_invalid_objective_phase_objective_and_resume(tmp_path: Path) -> None:
    axis = SearchAxis(step_id="s1", name="k", value_type="int", default=2, min_value=1, max_value=5, exclusive_min=True)
    actions = await DeterministicCoordinatePolicy().propose(
        WorldState(run_id="r", program_name="p"), (axis,), phase="tune", cycle=1, max_candidates=5,
    )
    assert actions and all(isinstance(a, TuneParamsAction) and a.params["k"] > 1 for a in actions)

    bad_req = SearchRequest(
        run_id="bad-obj", program_name="param_tuning",
        pipeline=PipelineSpec("p", (PipelineStepSpec("s1", required_capabilities=("psm_search",)),)),
        inputs=("in.raw",), output_root=str(tmp_path / "bad_obj"), objective="bogus",
    )
    with pytest.raises(ValueError, match="objective"):
        ParamTuningProgram().build_judge(bad_req)

    phase_objectives_seen: list[str] = []
    phase_calls: list[str] = []
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    executor = DeclarativePipelineExecutor(
        adapter=adapter,
        step_executor=FakeStepExecutor(
            scorer=lambda _s, _t, p, _sp: {"metrics": {"primary": 20.0 + p.get("max_mods", 1)}},
        ),
        cache=ArtifactCache(),
        parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    comp = CompositeProgram(
        name="two_stage",
        phases=(
            (
                PhaseSpec(phase_id="p1", program_name="p1", budget_weight=0.5, objective="depth"),
                _RecordingProg("p1", phase_objectives_seen, phase_calls),
            ),
            (
                PhaseSpec(phase_id="p2", program_name="p2", budget_weight=0.5, objective="annotation"),
                _RecordingProg("p2", phase_objectives_seen, phase_calls),
            ),
        ),
    )
    step = PipelineStepSpec("search", required_capabilities=("psm_search",), required_families=("family-alpha",))
    req = SearchRequest(
        run_id="resume-run", program_name="two_stage",
        pipeline=PipelineSpec("p", (step,)),
        inputs=("in.raw",), output_root=str(tmp_path / "resume_run"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="balanced",
    )
    r1 = await harness.run(req, comp, observer=_PauseAfterOne())
    assert r1.stop_reason is StopReason.PAUSED
    r2 = await harness.run(req, comp)
    assert r2.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert phase_calls == ["p1", "p2"]
    assert phase_objectives_seen == ["depth", "annotation"]


@pytest.mark.asyncio
async def test_p1_11_t5_harness_blocks_broken_judge_and_user_abort(tmp_path: Path) -> None:
    from topdown_agent.runtime.search_harness.contracts import CascadeResult

    class _BrokenJudge:
        def screen(self, _base, cand):
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.SCREENED), candidate_trial_id=cand.trial_id,
                stage="screen", adopted=True,
            )

        def evaluate_selection(self, _inc, cand, *, baseline=None):
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="bug"),
                candidate_trial_id=cand.trial_id, stage="selection", adopted=True,
            )

        def evaluate_heldout(self, base, inc, **_kw):
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="bug"),
                incumbent_trial_id=base.trial_id, candidate_trial_id=inc.trial_id, stage="heldout", adopted=True,
            )

    class _BrokenJudgeProgram(ParamTuningProgram):
        def build_judge(self, request):
            return _BrokenJudge()

    def _incomp_scorer(_s, _t, params, _sp):
        if params.get("tol_ppm", 10.0) != 10.0:
            return {"metrics": {"primary": 999.0, "incomparable": 1.0}}
        return {"metrics": {"primary": 20.0}}

    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=FakeStepExecutor(scorer=_incomp_scorer),
        cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    pipe = PipelineSpec(
        "p", (PipelineStepSpec("search", required_capabilities=("psm_search",), required_families=("family-alpha",)),),
    )
    req = SearchRequest(
        run_id="t5-incomp", program_name="param_tuning", pipeline=pipe,
        inputs=("in.raw",), output_root=str(tmp_path / "t5_incomp"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1), objective="depth",
    )
    report = await harness.run(req, _BrokenJudgeProgram())
    assert report.incumbent_trial_id == "base_0"

    # USER_ABORTED end-to-end check.
    class _AbortObserver:
        async def on_event(self, _e, _p) -> None:
            return None

        def should_pause(self) -> bool:
            return False

        def should_abort(self) -> bool:
            return True

        def drain_steering(self) -> tuple[str, ...]:
            return ()

    req_abort = SearchRequest(
        run_id="abort-run", program_name="param_tuning", pipeline=pipe,
        inputs=("in.raw",), output_root=str(tmp_path / "abort_run"),
        budget=BudgetSpec(max_cycles=3, max_concurrency=1), objective="depth",
    )
    report_abort = await harness.run(
        req_abort, ParamTuningProgram(require_paired_stats=False), observer=_AbortObserver(),
    )
    assert report_abort.stop_reason is StopReason.USER_ABORTED
    assert report_abort.heldout_result is None


def test_p1_12_clean_subprocess_cold_start_under_2s_with_no_heavy_sdks() -> None:
    repo = Path(__file__).resolve().parents[3]
    code = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import topdown_agent.runtime.search_harness\n"
        "elapsed = time.perf_counter() - t0\n"
        "bad = {'langchain', 'langchain_core', 'langchain_openai', 'langchain_anthropic', "
        "'langchain_deepseek', 'langgraph', 'openai', 'anthropic', 'scipy', 'pandas', 'torch'}\n"
        "loaded = sorted({m.split('.')[0] for m in sys.modules} & bad)\n"
        "print(json.dumps({'elapsed': elapsed, 'loaded': loaded}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["loaded"] == [], f"heavy SDKs loaded on cold start: {data['loaded']}"
    assert data["elapsed"] < 2.0, f"cold start took {data['elapsed']:.3f}s >= 2.0s"

"""Red tests for all Card 1 Round 2 review findings (P0, P1, and P2)."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

import topdown_agent.runtime as runtime_pkg
from tests.runtime.search_harness.conftest import FakeClock, FakeStepExecutor, make_synthetic_specs
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.runtime.search_harness.contracts import (
    BudgetSpec,
    BuildVariantFastaAction,
    EvidenceRecord,
    GenerateModTableAction,
    PipelineSpec,
    PipelineStepSpec,
    RunAnalysisAction,
    SearchRequest,
    SwitchPipelineAction,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
)
from topdown_agent.runtime.search_harness.engine import SearchHarness
from topdown_agent.runtime.search_harness.judges import JudgeConfig, PairedMetricCascadeJudge
from topdown_agent.runtime.search_harness.pipeline_executor import (
    ArtifactCache,
    DeclarativePipelineExecutor,
    ExecuteOptions,
    ResultParserRegistry,
    _hash_reuse_blocked_files,
    resolve_confined_output,
)
from topdown_agent.runtime.search_harness.programs.param_tuning import ParamTuningProgram
from topdown_agent.runtime.search_harness.protocols import (
    ActionResolution,
    PipelineOutcome,
    StepExecutionOutcome,
    StepExecutionRequest,
)
from topdown_agent.runtime.search_harness.service_executor import (
    StaticSplitProvider,
    ToolServiceStepExecutor,
)
from topdown_agent.runtime.search_harness.tool_adapter import (
    CapabilityError,
    ParameterValidationError,
    RegistryToolAdapter,
    ValidationOptions,
)
from topdown_agent.runtime.search_harness.world_state import Archive, WorldState
from topdown_agent.service import beneath_io
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import ParamDef, ToolBinaryConfig, ToolResult
from topdown_agent.service.service import ToolService, ToolServiceConfig
from topdown_agent.service.specs import InputRole, ToolSpec
from topdown_agent.service.tooldefs.fields import EscapeHatch, FileParam, ParentInput


def _noop_cmd(_p: dict[str, Any], _i: tuple[Path, ...], _o: Path) -> list[str]:
    return ["noop"]


def _alpha_pipe() -> PipelineSpec:
    return PipelineSpec(
        pipeline_id="alpha-pipe",
        steps=(
            PipelineStepSpec(
                step_id="prep",
                required_capabilities=("deconvolution",),
                required_families=("family-alpha",),
            ),
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                required_families=("family-alpha",),
                input_from=("prep",),
            ),
        ),
    )


def _beta_pipe() -> PipelineSpec:
    return PipelineSpec(
        pipeline_id="beta-pipe",
        steps=(
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                required_families=("family-beta",),
            ),
            PipelineStepSpec(
                step_id="val",
                required_capabilities=("psm_validation",),
                required_families=("family-beta",),
                input_from=("search",),
            ),
        ),
    )


@pytest.mark.asyncio
async def test_r2_p0_1_executor_and_dynamic_pipeline_enforce_validation(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    step_exec = FakeStepExecutor(scorer=lambda _s, _t, _p, _sp: {"metrics": {"primary": 10.0}})
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=step_exec, cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )

    bad_step_pipe = PipelineSpec(
        pipeline_id="evil-step",
        steps=(PipelineStepSpec(step_id="../escape", required_capabilities=("psm_search",)),),
    )
    with pytest.raises((PathBoundsError, ValueError, CapabilityError)):
        await executor.execute(
            bad_step_pipe, config={}, inputs=("in.raw",), split="selection", work_dir=tmp_path / "t0",
        )
    assert step_exec.calls == []

    class _EvilSwitchHandler:
        def resolve(self, action: Any, context: Any) -> ActionResolution:
            return ActionResolution(config={}, pipeline=bad_step_pipe)

    class _SwitchProg(ParamTuningProgram):
        def action_handlers(self):
            return {"switch_pipeline": _EvilSwitchHandler()}

    async def _propose_switch(_ctx, _axes, _max):
        return (SwitchPipelineAction(pipeline_id="evil-step", reason="attack"),)

    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="r2-p0-1",
        program_name="param_tuning",
        pipeline=_alpha_pipe(),
        inputs=("in.raw",),
        output_root=str(tmp_path / "run_p0"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1),
        objective="depth",
    )
    report = await harness.run(req, _SwitchProg(proposer=_propose_switch, require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "run_p0", report.checkpoint_rel)
    failed = loaded.query_trials(status=TrialStatus.FAILED)
    assert len(failed) == 1
    assert all(c.step_id != "../escape" for c in step_exec.calls)


def test_r2_p1_2_parent_symlink_escape_and_strict_authorized_file_params(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    step_dir = tmp_path / "step_dir"
    step_dir.mkdir()
    (step_dir / "linkdir").symlink_to(outside)

    # Nonexistent leaf beneath symlinked intermediate directory must fail closed.
    with pytest.raises(BeneathPathError):
        resolve_confined_output(step_dir, "linkdir/future.tsv")
    with pytest.raises(BeneathPathError):
        resolve_confined_output(step_dir, "linkdir/nested/future.tsv")

    spec = ToolSpec(
        name="strict-auth-tool",
        default_binary="/bin/true",
        version="1.0",
        supported_input_extensions=(".raw",),
        param_defs={
            "mod_file": ParamDef(name="mod_file", type="str", default=""),
            "threads": ParamDef(name="threads", type="int", default=4, effect="resource"),
            "extra_args": ParamDef(name="extra_args", type="str", default=""),
            "res_jar": ParamDef(name="res_jar", type="str", default="a.jar"),
            "db_path": ParamDef(name="db_path", type="str", default="db.fasta"),
        },
        expected_output_patterns=("*.tsv",),
        build_command=_noop_cmd,
        capabilities=("psm_search",),
        file_params=(FileParam(param="mod_file", format="ptm_table"),),
        escape_hatches=(EscapeHatch(param="extra_args", style="argv"),),
        resource_params={"res_jar": ("root", "a.jar")},
        inputs=(InputRole(role="db", extensions=(".fasta",), as_="param:db_path"),),
    )
    adapter = RegistryToolAdapter(specs={"strict-auth-tool": spec})
    all_auth = ("mod_file", "threads", "extra_args", "res_jar", "db_path")
    ok = adapter.validate_params(
        "strict-auth-tool",
        {"mod_file": "/tmp/mods.txt"},
        options=ValidationOptions(authorized_file_params=all_auth),
    )
    assert ok["mod_file"] == "/tmp/mods.txt"

    for key, val in (("threads", 8), ("extra_args", "--evil"), ("res_jar", "/etc/passwd"), ("db_path", "/etc/shadow")):
        with pytest.raises(ParameterValidationError, match="locked"):
            adapter.validate_params(
                "strict-auth-tool",
                {key: val},
                options=ValidationOptions(authorized_file_params=all_auth),
            )


def _specs_with_fasta_search() -> dict[str, ToolSpec]:
    from dataclasses import replace as dc_replace

    specs = make_synthetic_specs()
    specs["alpha-search"] = dc_replace(
        specs["alpha-search"],
        supported_input_extensions=(".tsv", ".prep", ".fasta"),
        inputs=(
            InputRole(role="spectra", extensions=(".tsv", ".prep")),
            InputRole(
                role="database", extensions=(".fasta",), required=False,
                derive=ParentInput(name="fasta", source="external"),
            ),
        ),
    )
    return specs


@pytest.mark.asyncio
async def test_r2_p1_3_inherit_authorized_file_params_and_inputs(tmp_path: Path) -> None:
    mod_file = tmp_path / "mods.txt"
    mod_file.write_text("Acetyl,42.01\n", encoding="utf-8")
    variant_fasta = tmp_path / "variant.fasta"
    variant_fasta.write_text(">P1\nMSEQ\n", encoding="utf-8")

    # TrialNode checkpoint persistence of authorized_file_params.
    ws = WorldState(run_id="r-auth", program_name="param_tuning")
    ws.add_trial(
        TrialNode(
            trial_id="t0", parent_id=None, phase="p", cycle=0, split="selection",
            action=TuneParamsAction(step_id="prep", params={}), config={"prep": {}},
            metrics={"primary": 10.0}, artifacts={},
            authorized_file_params={"prep": ("config_file",)},
        )
    )
    ws.save_checkpoint(tmp_path / "cp_auth")
    reloaded = WorldState.load_checkpoint(tmp_path / "cp_auth")
    t0 = reloaded.get_trial("t0")
    assert t0 is not None and t0.authorized_file_params == {"prep": ("config_file",)}

    seen_inputs: list[tuple[str, tuple[str, ...]]] = []

    class _TrackingExec(FakeStepExecutor):
        async def execute_step(self, request: Any) -> Any:
            seen_inputs.append((request.split, request.inputs))
            return await super().execute_step(request)

    class _ModHandler:
        def resolve(self, action: Any, context: Any) -> ActionResolution:
            cfg = {k: dict(v) for k, v in context.base_config.items()}
            cfg.setdefault("prep", {})["config_file"] = str(mod_file)
            return ActionResolution(
                config=cfg, pipeline=context.pipeline,
                authorized_file_params={"prep": ("config_file",)},
                inputs=(*context.inputs, str(variant_fasta)),
            )

    class _ModProgram(ParamTuningProgram):
        def action_handlers(self):
            return {"generate_mod_table": _ModHandler()}

    step_num = 0

    async def _proposer(_ctx, _axes, _max):
        nonlocal step_num
        step_num += 1
        if step_num == 1:
            return (GenerateModTableAction(step_id="prep", modifications=(), output_name="mods.txt"),)
        return (TuneParamsAction(step_id="prep", params={"snr_cutoff": 4.0}),)

    def _scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "search":
            return {"metrics": {}}
        return {"metrics": {"primary": 10.0 + 15.0 * step_num}}

    adapter = RegistryToolAdapter(specs=_specs_with_fasta_search())
    exec_obj = _TrackingExec(scorer=_scorer)
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=exec_obj, cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="r-inherit", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("sample.raw",), output_root=str(tmp_path / "inherit_run"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="depth",
    )
    report = await harness.run(req, _ModProgram(proposer=_proposer, require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "inherit_run", report.checkpoint_rel)
    assert loaded.query_trials(status=TrialStatus.FAILED) == ()
    inc = loaded.get_trial(report.incumbent_trial_id)
    assert inc is not None and inc.authorized_file_params == {"prep": ("config_file",)}
    assert str(variant_fasta) in inc.inputs
    heldout_inputs = [inp for split, inp in seen_inputs if split == "heldout"]
    assert any(str(variant_fasta) in inp for inp in heldout_inputs)


@pytest.mark.asyncio
async def test_r2_p1_3_switch_pipeline_refreshes_axes_and_runs_heldout_on_new_pipeline(tmp_path: Path) -> None:
    beta = _beta_pipe()
    seen_axes_steps: list[set[str]] = []

    class _SwitchHandler:
        def resolve(self, action: Any, context: Any) -> ActionResolution:
            return ActionResolution(
                config={"search": {"mass_window": 20.0, "enzyme": "trypsin"}, "val": {"fdr_cutoff": 0.01}},
                pipeline=beta,
            )

    class _SwitchProg(ParamTuningProgram):
        def action_handlers(self):
            return {"switch_pipeline": _SwitchHandler()}

    cycle_idx = 0

    async def _proposer(_ctx, axes, _max):
        nonlocal cycle_idx
        cycle_idx += 1
        seen_axes_steps.append({a.step_id for a in axes})
        if cycle_idx == 1:
            return (SwitchPipelineAction(pipeline_id="beta-pipe", reason="switch"),)
        return (TuneParamsAction(step_id="val", params={"rescore": True}),)

    def _scorer(step_id: str, tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if tool == "alpha-search":
            return {"metrics": {"primary": 10.0}}
        if tool == "beta-validate":
            return {"metrics": {"primary": 40.0 if params.get("rescore") else 25.0}}
        return {"metrics": {}}

    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=FakeStepExecutor(scorer=_scorer),
        cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())
    req = SearchRequest(
        run_id="r-switch", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("sample.raw",), output_root=str(tmp_path / "switch_run"),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="depth",
    )
    report = await harness.run(req, _SwitchProg(proposer=_proposer, require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "switch_run", report.checkpoint_rel)
    assert loaded.query_trials(status=TrialStatus.FAILED) == ()
    assert "val" in seen_axes_steps[1]
    assert report.heldout_result is not None and report.heldout_result.adopted is True


@pytest.mark.asyncio
async def test_r2_p1_4_action_context_off_loop_and_direct_outcome(tmp_path: Path) -> None:
    from topdown_agent.runtime.search_harness.protocols import ActionContext

    captured_ctx: list[ActionContext] = []

    class _DiskWritingFastaHandler:
        def resolve(self, action: Any, context: ActionContext) -> ActionResolution:
            captured_ctx.append(context)
            beneath_io.call_with_anchor(
                context.workspace_anchor,
                beneath_io.ensure_root_dir,
                context.work_dir,
            )
            beneath_io.call_with_anchor(
                context.workspace_anchor,
                beneath_io.write_text_atomic,
                context.work_dir,
                action.output_name,
                ">V1\nMSEQ\n",
            )
            out_path = str(context.work_dir / action.output_name)
            return ActionResolution(
                config={k: dict(v) for k, v in context.base_config.items()},
                pipeline=context.pipeline,
                inputs=(*context.inputs, out_path),
            )

    class _DirectAnalysisHandler:
        def resolve(self, action: Any, context: ActionContext) -> ActionResolution:
            rec = EvidenceRecord(
                evidence_id="ev-direct-1", kind="mass_shift", source_trial_id="pending",
                payload={"shift": 42.01}, confidence=0.9, artifact_rel=action.artifact_rel,
            )
            return ActionResolution(
                config={k: dict(v) for k, v in context.base_config.items()},
                pipeline=context.pipeline,
                direct_outcome=PipelineOutcome(
                    status=TrialStatus.OK, metrics={}, artifacts={"analysis": action.artifact_rel},
                    evidence=(rec,), elapsed_s=0.05,
                ),
            )

    class _ExtProg(ParamTuningProgram):
        def action_handlers(self):
            return {
                "build_variant_fasta": _DiskWritingFastaHandler(),
                "run_analysis": _DirectAnalysisHandler(),
            }

    step_exec = FakeStepExecutor(scorer=lambda s, _t, _p, _sp: {"metrics": {"primary": 20.0}})
    adapter = RegistryToolAdapter(specs=_specs_with_fasta_search())
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=step_exec, cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())

    async def _proposer(_ctx, _axes, _max):
        return (
            BuildVariantFastaAction(base_fasta="db.fasta", variants=(), output_name="var.fasta"),
            RunAnalysisAction(analyzer_id="shift", artifact_rel="trials/base_0/out.tsv"),
        )

    req = SearchRequest(
        run_id="r-ctx", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("sample.raw",), output_root=str(tmp_path / "ctx_run"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=2), objective="depth",
    )
    with blockbuster_ctx():
        report = await harness.run(req, _ExtProg(proposer=_proposer, require_paired_stats=False))

    assert len(captured_ctx) == 1
    assert captured_ctx[0].state.run_id == "r-ctx"
    assert report.evidence_count == 1
    # Baseline (2 steps) + variant fasta (prep cached, search re-runs with new fasta = +1);
    # RunAnalysisAction must NOT run any pipeline step!
    assert len(step_exec.calls) == 3


def _make_fake_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _prepare_real_tool_fixtures(tmp_path: Path, adapter: RegistryToolAdapter) -> dict[str, Any]:
    deconv_tool = adapter.find_tools(capabilities=("deconvolution",), families=("top-down",))[0]
    feature_tool = adapter.find_tools(families=("top-down", "feature"))[0]
    search_tools = adapter.find_tools(families=("top-down", "search-engine"))
    msalign_search = next(
        t for t in search_tools if ".msalign" in [e.lower() for e in adapter.get_spec(t).supported_input_extensions]
    )
    ms1ft_search = next(
        t for t in search_tools if ".ms1ft" in [e.lower() for e in adapter.get_spec(t).supported_input_extensions]
    )
    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML></mzML>\n", encoding="utf-8")
    pbf = tmp_path / "sample.pbf"
    pbf.write_bytes(b"PBF_DATA")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P00001\nMSEQVENCE\n", encoding="utf-8")
    override_fasta = tmp_path / "override.fasta"
    override_fasta.write_text(">P00002\nMSEQOVERRIDE\n", encoding="utf-8")
    ip_root = tmp_path / "ip_root"
    binaries = {
        deconv_tool: ToolBinaryConfig(binary=str(_make_fake_exe(tmp_path / "bin" / deconv_tool))),
        msalign_search: ToolBinaryConfig(binary=str(_make_fake_exe(tmp_path / "bin" / msalign_search))),
        feature_tool: ToolBinaryConfig(binary=str(_make_fake_exe(ip_root / "ProMex.exe")), launcher=""),
        ms1ft_search: ToolBinaryConfig(binary=str(_make_fake_exe(ip_root / "MSPathFinderT.exe")), launcher=""),
    }
    svc = ToolService(ToolServiceConfig(binaries=binaries, roots={"informed_proteomics": str(ip_root)}))
    return {
        "deconv": deconv_tool, "feature": feature_tool,
        "msalign_search": msalign_search, "ms1ft_search": ms1ft_search,
        "mzml": mzml, "pbf": pbf, "fasta": fasta, "override_fasta": override_fasta, "svc": svc,
    }


@pytest.mark.asyncio
async def test_r2_p1_5_real_two_step_input_slot_binding_validates_with_tool_service(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    fx = _prepare_real_tool_fixtures(tmp_path, adapter)
    svc = fx["svc"]
    validations: list[tuple[str, bool, tuple[Any, ...], tuple[str, ...]]] = []

    class _ValidatingExec:
        async def execute_step(self, req: StepExecutionRequest) -> StepExecutionOutcome:
            res = await svc.validate(req.tool_name, list(req.inputs), dict(req.params))
            validations.append((req.step_id, res.valid, res.errors, req.inputs))
            req.work_dir.mkdir(parents=True, exist_ok=True)
            if req.step_id == "deconv":
                (req.work_dir / "sample_ms1.msalign").write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
                (req.work_dir / "sample_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
                (req.work_dir / "sample_ms1.feature").write_text("f1\n", encoding="utf-8")
                (req.work_dir / "sample_ms2.feature").write_text("f2\n", encoding="utf-8")
                files: tuple[str, ...] = (
                    "sample_ms1.msalign", "sample_ms2.msalign", "sample_ms1.feature", "sample_ms2.feature",
                )
            elif req.step_id == "feat":
                (req.work_dir / "sample.ms1ft").write_text("ms1ft\n", encoding="utf-8")
                (req.work_dir / "sample.csv").write_text("csv\n", encoding="utf-8")
                files = ("sample.ms1ft", "sample.csv")
            else:
                files = ("out.tsv",)
            return StepExecutionOutcome(step_id=req.step_id, tool_name=req.tool_name, status="ok", output_files=files)

    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_ValidatingExec(), cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    pipe_deconv = PipelineSpec(
        pipeline_id="real-deconv-search",
        steps=(
            PipelineStepSpec(step_id="deconv", tool_name=fx["deconv"]),
            PipelineStepSpec(
                step_id="search_a", tool_name=fx["msalign_search"], input_from=("deconv",),
                static_inputs=(str(fx["override_fasta"]),),
            ),
        ),
    )
    pipe_feat = PipelineSpec(
        pipeline_id="real-feat-search",
        steps=(
            PipelineStepSpec(step_id="feat", tool_name=fx["feature"]),
            PipelineStepSpec(step_id="search_b", tool_name=fx["ms1ft_search"], input_from=("feat",)),
        ),
    )
    out_a = await executor.execute(
        pipe_deconv, config={}, inputs=(str(fx["mzml"]), str(fx["fasta"])), split="selection", work_dir=tmp_path / "a",
    )
    out_b = await executor.execute(
        pipe_feat, config={}, inputs=(str(fx["pbf"]), str(fx["fasta"])), split="selection", work_dir=tmp_path / "b",
    )
    assert out_a.status is TrialStatus.OK and out_b.status is TrialStatus.OK
    assert len(validations) == 4
    for step_id, valid, errs, _inp in validations:
        assert valid is True, f"step {step_id} failed ToolService.validate: {errs}"
    search_a_inputs = next(inp for sid, _v, _e, inp in validations if sid == "search_a")
    assert str(fx["override_fasta"]) in search_a_inputs and str(fx["fasta"]) not in search_a_inputs


@pytest.mark.asyncio
async def test_r2_p1_6_unset_resource_params_preserve_roots_resolution(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    validated = adapter.validate_params("crystalc", {})
    assert "grppr_jar_path" not in validated

    custom_fragpipe = tmp_path / "custom_fragpipe"
    jar = _make_fake_exe(custom_fragpipe / "fragpipe-24.0" / "tools" / "original-crystalc-1.5.10.jar")
    grppr = custom_fragpipe / "crystal-c" / "grppr-0.3.23.jar"
    grppr.parent.mkdir(parents=True, exist_ok=True)
    grppr.write_text("jar", encoding="utf-8")
    pepxml = tmp_path / "a.pepXML"
    pepxml.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMSEQ\n", encoding="utf-8")
    mzml = tmp_path / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")

    svc = ToolService(
        ToolServiceConfig(
            binaries={"crystalc": ToolBinaryConfig(binary=str(jar))},
            roots={"fragpipe": str(custom_fragpipe)},
        )
    )
    res = await svc.validate("crystalc", [str(pepxml), str(fasta), str(mzml)], validated)
    assert res.normalized_params["grppr_jar_path"] == str(grppr)


@pytest.mark.asyncio
async def test_r2_p1_7_anchor_passthrough_lazy_init_off_loop_and_timeout_cancels_handle(tmp_path: Path) -> None:
    # Anchor passthrough through StepExecutionRequest on symlinked workspace.
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)

    seen_anchors: list[str | None] = []

    class _AnchorSpyExec:
        async def execute_step(self, req: StepExecutionRequest) -> StepExecutionOutcome:
            seen_anchors.append(req.anchor)
            return StepExecutionOutcome(step_id=req.step_id, tool_name=req.tool_name, status="ok")

    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    pipe = PipelineSpec("p", (PipelineStepSpec("search", required_capabilities=("psm_search",)),))
    executor = DeclarativePipelineExecutor(
        adapter=adapter, step_executor=_AnchorSpyExec(), cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    await executor.execute(
        pipe, config={}, inputs=("a.raw",), split="selection",
        work_dir=link_ws / "work", options=ExecuteOptions(anchor=link_ws),
    )
    assert seen_anchors == [str(link_ws)]

    # Timeout and CancelledError both invoke handle.cancel().
    cancelled_events: list[str] = []

    class _SlowToolService:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def submit(self, tool, input_specs, output_dir, params=None, *, workspace=None):
            exc = self._exc

            async def _wait(timeout=None):
                raise exc

            def _cancel() -> bool:
                cancelled_events.append(type(exc).__name__)
                return True

            return SimpleNamespace(wait=_wait, cancel=_cancel)

    for err in (TimeoutError("timed out"), asyncio.CancelledError()):
        step_dir = link_ws / f"s_{type(err).__name__}"
        exec_slow = ToolServiceStepExecutor(tool_service=_SlowToolService(err), timeout_s=0.01)
        with pytest.raises(type(err)):
            await exec_slow.execute_step(
                StepExecutionRequest("s1", "alpha-search", {}, ("in.raw",), "selection", step_dir, anchor=str(link_ws))
            )
    assert cancelled_events == ["TimeoutError", "CancelledError"]

    # Default lazy ToolServiceStepExecutor() initializes off-loop under blockbuster_ctx().
    lazy_exec = ToolServiceStepExecutor()

    def _disk_reading_get_service() -> Any:
        (tmp_path / "probe.txt").write_text("ok", encoding="utf-8")
        res = ToolResult(
            tool="alpha-search", run_id="r1", status="completed", output_dir=str(tmp_path / "lazy_out"),
            output_files=(), params_used={}, exit_code=0,
            started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:00:01Z", duration_seconds=0.1,
        )

        async def _submit(*_a, **_kw):
            async def _wait(timeout=None):
                return res

            return SimpleNamespace(wait=_wait, cancel=lambda: True)

        return SimpleNamespace(submit=_submit)

    lazy_exec._get_service = _disk_reading_get_service  # type: ignore[method-assign]  # inject disk-reading stub for blockbuster test
    with blockbuster_ctx():
        out = await lazy_exec.execute_step(
            StepExecutionRequest("s1", "alpha-search", {}, ("in.raw",), "selection", tmp_path / "lazy_out")
        )
    assert out.status == "ok"


def test_r2_p1_8_heldout_secondary_finiteness_and_judge_config_p_bounds() -> None:
    for field_name in ("selection_p_threshold", "heldout_primary_p", "heldout_secondary_p", "max_primary_loss_p"):
        for bad_val in (0.0, -0.05, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=field_name):
                JudgeConfig(**{field_name: bad_val})  # type: ignore[arg-type]  # dynamic keyword for parametrized validation check

    judge = PairedMetricCascadeJudge(JudgeConfig(objective="annotation", require_paired_stats=True))
    p_keys = tuple(f"p{i}" for i in range(100))
    base = TrialNode(
        trial_id="b", parent_id=None, phase="p", cycle=0, split="heldout",
        action=TuneParamsAction("s1", {}), config={"s1": {}},
        metrics={"primary": 100.0, "secondary": 10.0}, artifacts={},
        paired_keys={"primary": p_keys, "secondary": tuple(f"s{i}" for i in range(10))},
    )
    cand_nan = TrialNode(
        trial_id="c", parent_id="b", phase="p", cycle=1, split="heldout",
        action=TuneParamsAction("s1", {}), config={"s1": {}},
        metrics={"primary": 100.0, "secondary": float("nan")}, artifacts={},
        paired_keys={"primary": p_keys, "secondary": tuple(f"s{i}" for i in range(25))},
    )
    cand_inf = TrialNode(
        trial_id="c2", parent_id="b", phase="p", cycle=1, split="heldout",
        action=TuneParamsAction("s1", {}), config={"s1": {}},
        metrics={"primary": 100.0, "secondary": float("inf")}, artifacts={},
        paired_keys={"primary": p_keys, "secondary": tuple(f"s{i}" for i in range(25))},
    )
    assert judge.evaluate_heldout(base, cand_nan).adopted is False
    assert judge.evaluate_heldout(base, cand_inf).adopted is False


@pytest.mark.asyncio
async def test_r2_p1_9_budget_spec_finiteness_and_nan_elapsed_s_guard(tmp_path: Path) -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_wall_s"):
            BudgetSpec(max_wall_s=bad)
        with pytest.raises(ValueError, match="max_cpu_s"):
            BudgetSpec(max_cpu_s=bad)

    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    step_exec = FakeStepExecutor(
        scorer=lambda _s, _t, _p, _sp: {"metrics": {"primary": 20.0}, "elapsed_s": float("nan")},
    )

    class _NanOutcomeExecutor(DeclarativePipelineExecutor):
        async def execute(self, *args, **kwargs):
            out = await super().execute(*args, **kwargs)
            return PipelineOutcome(
                status=out.status, metrics=out.metrics, artifacts=out.artifacts,
                elapsed_s=float("nan"),
            )

    nan_exec = _NanOutcomeExecutor(
        adapter=adapter, step_executor=step_exec, cache=ArtifactCache(), parsers=ResultParserRegistry(),
    )
    harness = SearchHarness(adapter=adapter, executor=nan_exec, clock=FakeClock())
    req = SearchRequest(
        run_id="r-nan-cpu", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("in.raw",), output_root=str(tmp_path / "nan_cpu"),
        budget=BudgetSpec(max_cycles=1, max_concurrency=1), objective="depth",
    )
    report = await harness.run(req, ParamTuningProgram(require_paired_stats=False))
    loaded = WorldState.load_checkpoint(tmp_path / "nan_cpu", report.checkpoint_rel)
    assert all(math.isfinite(t.elapsed_s) and t.elapsed_s >= 0.0 for t in loaded.query_trials())


def test_r2_p1_10_baseline_id_archive_finiteness_and_json_nan_rejection(tmp_path: Path) -> None:
    state = WorldState(run_id="r10", program_name="p")
    bad_base = state.to_dict()
    bad_base["baseline_id"] = "nonexistent_trial"
    with pytest.raises(ValueError, match="baseline_id"):
        WorldState.from_dict(bad_base)

    with pytest.raises(ValueError, match="finite"):
        Archive.from_dict({"elites": {"depth": "t0"}, "scores": {"depth": float("nan")}, "higher_is_better": {}})
    with pytest.raises(ValueError, match="finite"):
        Archive.from_dict({"elites": {"depth": "t0"}, "scores": {"depth": float("inf")}, "higher_is_better": {}})

    cp_dir = tmp_path / "nan_json"
    cp_dir.mkdir()
    (cp_dir / "checkpoint.json").write_text(
        '{"run_id": "r10", "program_name": "p", "trials": [], "archive": {"scores": {"x": NaN}}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="JSON"):
        WorldState.load_checkpoint(cp_dir)


@pytest.mark.asyncio
async def test_r2_p2_11_static_split_runtime_dir_and_streaming_file_hash(tmp_path: Path) -> None:
    provider = StaticSplitProvider({"selection": ("sel.raw",)})
    with pytest.raises(KeyError, match="heldout"):
        await provider.resolve_inputs(("orig.raw",), "heldout", tmp_path)

    exported = set(dir(runtime_pkg))
    assert set(runtime_pkg.__all__).issubset(exported)

    spec = make_synthetic_specs()["alpha-prep"]
    cfg_file = tmp_path / "cfg.txt"
    cfg_file.write_text("v1\n", encoding="utf-8")
    extra_file = tmp_path / "extra.txt"
    extra_file.write_text("e1\n", encoding="utf-8")

    h1 = _hash_reuse_blocked_files(
        spec, {"config_file": str(cfg_file), "extra_fp": str(extra_file)}, ("extra_fp",),
    )
    assert h1 is not None and "config_file" in h1 and "extra_fp" in h1

    cfg_file.write_text("v2\n", encoding="utf-8")
    h2 = _hash_reuse_blocked_files(
        spec, {"config_file": str(cfg_file), "extra_fp": str(extra_file)}, ("extra_fp",),
    )
    assert h2 is not None and h2["config_file"] != h1["config_file"]

    # Directory or unreadable path returns None cleanly instead of raising OSError.
    unreadable_dir = tmp_path / "a_dir"
    unreadable_dir.mkdir()
    assert _hash_reuse_blocked_files(spec, {"config_file": str(unreadable_dir)}) is None

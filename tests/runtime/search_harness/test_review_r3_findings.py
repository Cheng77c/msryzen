"""Red tests for all 4 Card 1 Round 3 review P1 findings."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.runtime.search_harness.conftest import FakeClock, FakeStepExecutor, make_synthetic_specs
from topdown_agent.runtime.search_harness.contracts import (
    BudgetSpec,
    PipelineSpec,
    PipelineStepSpec,
    SearchRequest,
    StopReason,
    SwitchPipelineAction,
    TrialStatus,
    TuneParamsAction,
    VerdictKind,
)
from topdown_agent.runtime.search_harness.engine import SearchHarness
from topdown_agent.runtime.search_harness.input_binding import resolve_step_inputs
from topdown_agent.runtime.search_harness.pipeline_executor import (
    ArtifactCache,
    DeclarativePipelineExecutor,
    ResultParserRegistry,
    resolve_confined_output,
)
from topdown_agent.runtime.search_harness.programs.param_tuning import ParamTuningProgram
from topdown_agent.runtime.search_harness.protocols import ActionResolution, StepExecutionRequest
from topdown_agent.runtime.search_harness.service_executor import ToolServiceStepExecutor
from topdown_agent.runtime.search_harness.tool_adapter import RegistryToolAdapter
from topdown_agent.runtime.search_harness.world_state import WorldState
from topdown_agent.service.models import ToolBinaryConfig
from topdown_agent.service.service import ToolService, ToolServiceConfig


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


class _PauseAfterOneCycle:
    def __init__(self) -> None:
        self.done = 0

    async def on_event(self, event: str, _payload: Any) -> None:
        if event == "cycle_completed":
            self.done += 1

    def should_pause(self) -> bool:
        return self.done >= 1

    def should_abort(self) -> bool:
        return False

    def drain_steering(self) -> tuple[str, ...]:
        return ()


@pytest.mark.asyncio
async def test_r3_p1_1_nonfinite_trial_metrics_survive_checkpoint_reload_and_resume(tmp_path: Path) -> None:
    def _scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "search":
            return {"metrics": {}}
        if params.get("max_mods") == 2:
            return {"metrics": {"primary": float("nan"), "secondary": float("inf")}}
        if params.get("max_mods") == 3:
            return {"metrics": {"primary": 35.0}}
        return {"metrics": {"primary": 20.0}}

    async def _proposer(ctx: dict[str, Any], _axes: Any, _max: int):
        cycle = int(ctx["cycle"])
        return (TuneParamsAction(step_id="search", params={"max_mods": 2 if cycle == 1 else 3}),)

    def _make_harness() -> SearchHarness:
        adapter = RegistryToolAdapter(specs=make_synthetic_specs())
        executor = DeclarativePipelineExecutor(
            adapter=adapter, step_executor=FakeStepExecutor(scorer=_scorer),
            cache=ArtifactCache(), parsers=ResultParserRegistry(),
        )
        return SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())

    out_dir = tmp_path / "nan_resume"
    req = SearchRequest(
        run_id="r3-nan", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("sample.raw",), output_root=str(out_dir),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="depth",
    )
    prog = ParamTuningProgram(proposer=_proposer, require_paired_stats=False)
    r1 = await _make_harness().run(req, prog, observer=_PauseAfterOneCycle())
    assert r1.stop_reason is StopReason.PAUSED

    # Checkpoint and report must be strict RFC-8259 JSON and reload cleanly.
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"non-standard JSON constant {tok!r}")

    json.loads((out_dir / r1.checkpoint_rel).read_text(encoding="utf-8"), parse_constant=_reject_const)
    json.loads((out_dir / r1.report_rel).read_text(encoding="utf-8"), parse_constant=_reject_const)
    loaded = WorldState.load_checkpoint(out_dir, r1.checkpoint_rel)
    assert loaded.incumbent_id == loaded.baseline_id
    nan_trials = [t for t in loaded.query_trials() if t.cycle == 1]
    assert len(nan_trials) == 1
    assert nan_trials[0].verdict is not None and nan_trials[0].verdict.kind is VerdictKind.REJECTED

    # A fresh SearchHarness resumes cleanly from the checkpoint and completes cycle 2.
    r2 = await _make_harness().run(req, prog)
    assert r2.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert r2.incumbent_trial_id != loaded.baseline_id


@pytest.mark.asyncio
async def test_r3_p1_2_input_binding_falls_back_to_role_extensions_for_philosopher_report(tmp_path: Path) -> None:
    adapter = RegistryToolAdapter()
    report_tools = adapter.find_tools(capabilities=("sample_grouped_report",), families=("bottom-up", "report"))
    assert report_tools
    tool_name = report_tools[0]
    spec = adapter.get_spec(tool_name)

    upstream_dir = tmp_path / "validate_out"
    upstream_dir.mkdir()
    pep_xml = upstream_dir / "interact-sample.pep.xml"
    pep_xml.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
    decoy_fasta = tmp_path / "decoy.fasta"
    decoy_fasta.write_text(">P00001\nMSEQVENCE\n>rev_P00001\nECNEVQESM\n", encoding="utf-8")

    step = PipelineStepSpec(step_id="report", tool_name=tool_name, input_from=("validate",))
    bound = resolve_step_inputs(
        step,
        spec,
        (str(decoy_fasta),),
        {"validate": (upstream_dir, ("interact-sample.pep.xml",))},
        resolve_output=resolve_confined_output,
    )
    assert bound is not None
    assert str(pep_xml) in bound
    assert str(decoy_fasta) in bound

    fragpipe_root = tmp_path / "fragpipe"
    fake_bin = fragpipe_root / "philosopher" / "philosopher"
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    svc = ToolService(
        ToolServiceConfig(
            binaries={tool_name: ToolBinaryConfig(binary=str(fake_bin))},
            roots={"fragpipe": str(fragpipe_root)},
        )
    )
    res = await svc.validate(tool_name, list(bound), {})
    assert res.valid is True, f"ToolService.validate failed: {res.errors}"


@pytest.mark.asyncio
async def test_r3_p1_3_switch_pipeline_persists_across_fresh_search_harness_resume(tmp_path: Path) -> None:
    beta = _beta_pipe()
    assert PipelineSpec.from_dict(beta.to_dict()) == beta

    seen_axes_by_cycle: dict[int, set[str]] = {}

    class _SwitchHandler:
        def resolve(self, _action: Any, _context: Any) -> ActionResolution:
            return ActionResolution(
                config={"search": {"mass_window": 20.0, "enzyme": "trypsin"}, "val": {"fdr_cutoff": 0.01}},
                pipeline=beta,
            )

    class _SwitchProg(ParamTuningProgram):
        def action_handlers(self):
            return {"switch_pipeline": _SwitchHandler()}

    async def _proposer(ctx: dict[str, Any], axes: Any, _max: int):
        cycle = int(ctx["cycle"])
        seen_axes_by_cycle[cycle] = {a.step_id for a in axes}
        if cycle == 1:
            return (SwitchPipelineAction(pipeline_id="beta-pipe", reason="switch"),)
        return (TuneParamsAction(step_id="val", params={"rescore": True}),)

    def _scorer(_step_id: str, tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if tool == "alpha-search":
            return {"metrics": {"primary": 10.0}}
        if tool == "beta-validate":
            return {"metrics": {"primary": 40.0 if params.get("rescore") else 25.0}}
        return {"metrics": {}}

    def _fresh_harness() -> SearchHarness:
        adapter = RegistryToolAdapter(specs=make_synthetic_specs())
        executor = DeclarativePipelineExecutor(
            adapter=adapter, step_executor=FakeStepExecutor(scorer=_scorer),
            cache=ArtifactCache(), parsers=ResultParserRegistry(),
        )
        return SearchHarness(adapter=adapter, executor=executor, clock=FakeClock())

    out_dir = tmp_path / "switch_resume"
    req = SearchRequest(
        run_id="r3-switch-resume", program_name="param_tuning", pipeline=_alpha_pipe(),
        inputs=("sample.raw",), output_root=str(out_dir),
        budget=BudgetSpec(max_cycles=2, max_concurrency=1), objective="depth",
    )
    prog = _SwitchProg(proposer=_proposer, require_paired_stats=False)
    r1 = await _fresh_harness().run(req, prog, observer=_PauseAfterOneCycle())
    assert r1.stop_reason is StopReason.PAUSED

    # Resume with a brand-new SearchHarness instance (no in-memory pipeline cache).
    r2 = await _fresh_harness().run(req, prog)
    loaded = WorldState.load_checkpoint(out_dir, r2.checkpoint_rel)
    assert loaded.query_trials(status=TrialStatus.FAILED) == ()
    assert "val" in seen_axes_by_cycle[2]
    assert r2.heldout_result is not None and r2.heldout_result.adopted is True
    held_inc = loaded.get_trial(r2.heldout_result.candidate_trial_id)
    assert held_inc is not None and held_inc.pipeline_id == "beta-pipe"


@pytest.mark.asyncio
async def test_r3_p1_4_tool_service_step_executor_forwards_effective_anchor_as_workspace(tmp_path: Path) -> None:
    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)

    mzml = link_ws / "sample.mzML"
    mzml.write_text("<mzML></mzML>\n", encoding="utf-8")

    adapter = RegistryToolAdapter()
    tool_name = adapter.find_tools(capabilities=("deconvolution",), families=("top-down",))[0]
    fake_bin = tmp_path / "bin" / f"fake_{tool_name}"
    fake_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_bin.write_text(
        "#!/bin/sh\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-out\" ]; then\n"
        "    printf 'ok\\n' > \"$2\"\n"
        "    shift 2\n"
        "  else\n"
        "    shift\n"
        "  fi\n"
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    svc = ToolService(ToolServiceConfig(binaries={tool_name: ToolBinaryConfig(binary=str(fake_bin))}))
    # workspace=None and anchor=None on executor; symlinked workspace comes solely via request.anchor.
    step_exec = ToolServiceStepExecutor(tool_service=svc, workspace=None, anchor=None)
    work_dir = link_ws / ".msryzen" / "runs" / "r3_sym" / "deconv"
    out = await step_exec.execute_step(
        StepExecutionRequest(
            step_id="deconv",
            tool_name=tool_name,
            params={},
            inputs=(str(mzml),),
            split="selection",
            work_dir=work_dir,
            anchor=str(link_ws),
        )
    )
    assert out.status == "ok", f"expected ok under symlinked anchor, got status={out.status!r} error={out.error!r}"

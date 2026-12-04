"""End-to-end SearchHarness, CompositeProgram, degradation circuit breaker, blockbuster, and cold-start tests."""
from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any

import pytest
from blockbuster import blockbuster_ctx

from tests.runtime.search_harness.conftest import FakeClock, FakeStepExecutor, make_synthetic_specs
from topdown_agent.runtime.search_harness.contracts import (
    BudgetSpec,
    EvidenceRecord,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    ProgramMetadata,
    SearchRequest,
    StopReason,
    TuneParamsAction,
)
from topdown_agent.runtime.search_harness.engine import CompositeProgram, SearchHarness
from topdown_agent.runtime.search_harness.judges import JudgeConfig, PairedMetricCascadeJudge
from topdown_agent.runtime.search_harness.programs.param_tuning import ParamTuningProgram
from topdown_agent.runtime.search_harness.registry import HarnessRegistry, default_registry
from topdown_agent.runtime.search_harness.tool_adapter import (
    ArtifactCache,
    CapabilityError,
    DeclarativePipelineExecutor,
    RegistryToolAdapter,
)
from topdown_agent.runtime.search_harness.world_state import WorldState


def _alpha_pipeline() -> PipelineSpec:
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


def _beta_pipeline() -> PipelineSpec:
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


def _make_harness(scorer, clock: FakeClock | None = None) -> tuple[SearchHarness, RegistryToolAdapter]:
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    executor = DeclarativePipelineExecutor(
        adapter=adapter,
        step_executor=FakeStepExecutor(scorer=scorer),
        cache=ArtifactCache(),
    )
    return SearchHarness(adapter=adapter, executor=executor, clock=clock or FakeClock()), adapter


@pytest.mark.asyncio
async def test_param_tuning_runs_end_to_end_on_two_distinct_tool_families(tmp_path: Path) -> None:
    def _alpha_scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "search":
            return {"metrics": {"prep_ok": 1.0}}
        tol = float(params.get("tol_ppm", 10.0))
        count = 36 if tol <= 6.0 else 20
        return {
            "metrics": {"primary": float(count), "secondary": float(count // 2)},
            "paired_keys": {
                "primary": tuple(f"p{i}" for i in range(count)),
                "secondary": tuple(f"s{i}" for i in range(count // 2)),
            },
        }

    def _beta_scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "val":
            return {"metrics": {"search_ok": 1.0}}
        rescore = bool(params.get("rescore", False))
        count = 34 if rescore else 18
        return {
            "metrics": {"primary": float(count), "secondary": float(count // 3)},
            "paired_keys": {
                "primary": tuple(f"b{i}" for i in range(count)),
                "secondary": tuple(f"bs{i}" for i in range(count // 3)),
            },
        }

    program = ParamTuningProgram()
    for label, pipe, scorer in (
        ("alpha", _alpha_pipeline(), _alpha_scorer),
        ("beta", _beta_pipeline(), _beta_scorer),
    ):
        harness, _adapter = _make_harness(scorer)
        req = SearchRequest(
            run_id=f"run-{label}",
            program_name="param_tuning",
            pipeline=pipe,
            inputs=(f"{label}.raw",),
            output_root=str(tmp_path / label),
            budget=BudgetSpec(max_cycles=3, max_concurrency=2),
            objective="depth",
        )
        report = await harness.run(req, program)
        assert report.incumbent_trial_id is not None
        assert report.best_config
        assert report.cycles_completed >= 1
        assert report.total_trials >= 2
        assert report.summary
        assert report.heldout_result is not None
        assert report.heldout_result.adopted is True
        assert report.heldout_result.candidate_trial_id is not None
        assert (tmp_path / label / report.checkpoint_rel).is_file()
        assert (tmp_path / label / report.report_rel).is_file()


class _StaticProgram:
    def __init__(self, name: str, policy: Any) -> None:
        self.metadata = ProgramMetadata(name=name, title=name, description=name)
        self._policy = policy

    def build_policy(self, _adapter, _req):
        return self._policy

    def build_fallback_policy(self, _adapter, _req):
        return self._policy

    def build_judge(self, req):
        return PairedMetricCascadeJudge(JudgeConfig(objective="depth", require_paired_stats=False))

    def elite_dimensions(self, req):
        return {"depth": req.primary_metric}


@pytest.mark.asyncio
async def test_composite_program_shares_world_state_evidence_and_respects_budget_exhaustion(tmp_path: Path) -> None:
    seen_phase2_evidence: list[dict[str, Any]] = []

    class _Phase1Policy:
        async def propose(self, _state, _axes, *, phase, cycle, max_candidates):
            return (TuneParamsAction(step_id="search", params={"tol_ppm": 6.0}, rationale="probe mass error"),)

    class _Phase2Policy:
        async def propose(self, state, _axes, *, phase, cycle, max_candidates):
            ctx = state.fold_context(kinds=("mass_error_signal",))
            seen_phase2_evidence.extend(ctx["evidence"])
            if ctx["evidence"] and ctx["evidence"][0]["payload"].get("suggest_mods") == 2:
                return (
                    TuneParamsAction(step_id="search", params={"max_mods": 2}, rationale="follow phase 1 evidence"),
                )
            return ()

    def _scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "search":
            return {"metrics": {}}
        tol = float(params.get("tol_ppm", 10.0))
        mods = int(params.get("max_mods", 1))
        evidence = ()
        if tol == 6.0:
            evidence = (
                EvidenceRecord(
                    evidence_id="ev-p1-mods",
                    kind="mass_error_signal",
                    source_trial_id="pending",
                    payload={"suggest_mods": 2},
                    confidence=0.95,
                    artifact_rel="search_selection.tsv",
                ),
            )
        primary = 20.0 + (10.0 if tol == 6.0 else 0.0) + (15.0 if mods == 2 else 0.0)
        return {"metrics": {"primary": primary}, "evidence": evidence}

    clock = FakeClock(start=0.0, step=0.0)
    harness, _ = _make_harness(_scorer, clock=clock)
    composite = CompositeProgram(
        name="two_phase_search",
        phases=(
            (PhaseSpec(phase_id="phase1", program_name="p1", budget_weight=0.5), _StaticProgram("p1", _Phase1Policy())),
            (PhaseSpec(phase_id="phase2", program_name="p2", budget_weight=0.5), _StaticProgram("p2", _Phase2Policy())),
        ),
    )
    req = SearchRequest(
        run_id="run-comp",
        program_name="two_phase_search",
        pipeline=_alpha_pipeline(),
        inputs=("sample.raw",),
        output_root=str(tmp_path / "comp"),
        budget=BudgetSpec(max_cycles=2, max_wall_s=100.0, max_concurrency=1),
        objective="depth",
    )
    report = await harness.run(req, composite)
    assert seen_phase2_evidence, "Phase 2 must observe Phase 1 evidence via WorldState.fold_context()"
    assert seen_phase2_evidence[0]["evidence_id"] == "ev-p1-mods"
    assert seen_phase2_evidence[0]["source_trial_id"] != "pending"
    assert report.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert report.evidence_count == 1
    loaded = WorldState.load_checkpoint(tmp_path / "comp", report.checkpoint_rel)
    assert len(loaded.evidence.by_kind("mass_error_signal")) == 1
    assert any(t.phase == "phase2" and t.config["search"]["max_mods"] == 2 for t in loaded.query_trials())


@pytest.mark.asyncio
async def test_policy_degradation_falls_back_and_trips_degraded_limit_under_blockbuster(tmp_path: Path) -> None:
    attempts = 0

    async def _always_failing_proposer(_ctx, _axes, _max_candidates):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("simulated LLM outage")

    def _scorer(step_id: str, _tool: str, params: dict[str, Any], _split: str) -> dict[str, Any]:
        if step_id != "search":
            return {"metrics": {}}
        return {"metrics": {"primary": 25.0 + float(params.get("max_mods", 1))}}

    harness, _ = _make_harness(_scorer)
    program = ParamTuningProgram(proposer=_always_failing_proposer, require_paired_stats=False)
    req = SearchRequest(
        run_id="run-degrade",
        program_name="param_tuning",
        pipeline=_alpha_pipeline(),
        inputs=("sample.raw",),
        output_root=str(tmp_path / "degrade"),
        budget=BudgetSpec(max_cycles=6, max_concurrency=2),
        objective="depth",
    )
    with blockbuster_ctx():
        report = await harness.run(req, program)

    assert attempts == 3
    assert report.degraded_cycles == 3
    assert report.stop_reason is StopReason.DEGRADED_LIMIT
    assert report.total_trials >= 4


@pytest.mark.asyncio
async def test_policy_degradation_resets_streak_after_recovery(tmp_path: Path) -> None:
    calls = 0

    async def _flaky_proposer(_ctx, _axes, _max_candidates):
        nonlocal calls
        calls += 1
        if calls in (1, 3):
            raise RuntimeError("transient fault")
        return (TuneParamsAction(step_id="search", params={"max_mods": min(4, calls)}, rationale="recovered"),)

    harness, _ = _make_harness(lambda s, _t, p, _sp: {"metrics": {"primary": 20.0 + float(p.get("max_mods", 1))}})
    program = ParamTuningProgram(proposer=_flaky_proposer, require_paired_stats=False)
    req = SearchRequest(
        run_id="run-recover",
        program_name="param_tuning",
        pipeline=_alpha_pipeline(),
        inputs=("sample.raw",),
        output_root=str(tmp_path / "recover"),
        budget=BudgetSpec(max_cycles=4, max_concurrency=1),
        objective="depth",
    )
    report = await harness.run(req, program)
    assert report.degraded_cycles == 2
    assert report.stop_reason is StopReason.BUDGET_EXHAUSTED


@pytest.mark.asyncio
async def test_observer_pause_abort_and_steering_hooks(tmp_path: Path) -> None:
    class _PauseObserver:
        def __init__(self) -> None:
            self.events: list[str] = []
            self.notes_sent = False
            self.cycles_seen = 0

        async def on_event(self, event: str, payload: dict[str, Any]) -> None:
            self.events.append(event)
            if event == "cycle_completed":
                self.cycles_seen += 1

        def should_pause(self) -> bool:
            return self.cycles_seen >= 1

        def should_abort(self) -> bool:
            return False

        def drain_steering(self) -> tuple[str, ...]:
            if not self.notes_sent:
                self.notes_sent = True
                return ("focus on tolerance",)
            return ()

    harness, _ = _make_harness(lambda s, _t, _p, _sp: {"metrics": {"primary": 20.0}})
    program = ParamTuningProgram(require_paired_stats=False)
    req = SearchRequest(
        run_id="run-pause",
        program_name="param_tuning",
        pipeline=_alpha_pipeline(),
        inputs=("sample.raw",),
        output_root=str(tmp_path / "pause"),
        budget=BudgetSpec(max_cycles=5, max_concurrency=1),
        objective="depth",
    )
    obs = _PauseObserver()
    report = await harness.run(req, program, observer=obs)
    assert report.stop_reason is StopReason.PAUSED
    loaded = WorldState.load_checkpoint(tmp_path / "pause", report.checkpoint_rel)
    assert "focus on tolerance" in loaded.steering_notes


def test_registry_lists_metadata_and_preflights_capabilities_fail_closed() -> None:
    reg = default_registry()
    metas = reg.list_programs()
    pt_meta = next(m for m in metas if m.name == "param_tuning")
    assert "balanced" in pt_meta.supported_objectives
    assert pt_meta.version == "1"

    class _SpecializedProgram(ParamTuningProgram):
        @property
        def metadata(self) -> ProgramMetadata:
            return ProgramMetadata(
                name="ptm_discovery_stub",
                title="PTM Stub",
                description="Needs localization",
                required_capabilities=("ptm_localization",),
            )

    custom_reg = HarnessRegistry()
    custom_reg.register(_SpecializedProgram())
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    with pytest.raises(CapabilityError, match="ptm_localization"):
        custom_reg.preflight("ptm_discovery_stub", adapter, _alpha_pipeline())


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_search_harness_imports_no_heavy_model_sdks_and_loads_quickly() -> None:
    repo = Path(__file__).resolve().parents[3]
    harness_dir = repo / "topdown_agent" / "runtime" / "search_harness"
    forbidden_roots = {
        "langchain",
        "langchain_core",
        "langchain_openai",
        "langchain_anthropic",
        "langgraph",
        "openai",
        "anthropic",
        "scipy",
        "pandas",
        "torch",
    }
    for py_file in sorted(harness_dir.rglob("*.py")):
        assert _imported_roots(py_file).isdisjoint(forbidden_roots)

    t0 = time.perf_counter()
    import topdown_agent.runtime.search_harness as pkg

    elapsed = time.perf_counter() - t0
    assert pkg is not None
    assert elapsed < 2.0

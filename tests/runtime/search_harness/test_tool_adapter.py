"""Declarative tool adapter, capability/parameter fail-closed checks, caching, and decoupling invariants."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.runtime.search_harness.conftest import FakeStepExecutor, make_synthetic_specs
from topdown_agent.runtime.search_harness.contracts import PipelineSpec, PipelineStepSpec
from topdown_agent.runtime.search_harness.protocols import ParsedResult
from topdown_agent.runtime.search_harness.tool_adapter import (
    ArtifactCache,
    CapabilityError,
    DeclarativePipelineExecutor,
    ParameterValidationError,
    RegistryToolAdapter,
    ResultParserRegistry,
)


def _load_tool_name_checker():
    repo = Path(__file__).resolve().parents[3]
    path = repo / "ci" / "check_tool_name_literals.py"
    spec = importlib.util.spec_from_file_location("check_tool_name_literals_harness", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, repo


def test_search_harness_has_zero_tool_name_literal_violations() -> None:
    checker, repo = _load_tool_name_checker()
    names = checker.tool_names(repo)
    harness_dir = repo / "topdown_agent" / "runtime" / "search_harness"
    violations = []
    for path in sorted(harness_dir.rglob("*.py")):
        rel = path.relative_to(repo / "topdown_agent").as_posix()
        violations.extend(checker.violations_in(path.read_text(encoding="utf-8"), rel, names))
    assert violations == []


def test_tool_name_checker_turns_red_on_tool_branch_in_harness_t5(tmp_path: Path) -> None:
    """T-5 red test: branching on a registered tool name inside search_harness fails the checker."""
    checker, repo = _load_tool_name_checker()
    names = checker.tool_names(repo)
    bad_source = 'def pick(tool: str) -> int:\n    return 1 if tool == "toppic" else 0\n'
    found = checker.violations_in(bad_source, "runtime/search_harness/broken.py", names)
    assert len(found) == 1
    assert found[0].name == "toppic"


def test_adapter_discovers_tools_by_capabilities_and_derives_axes() -> None:
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    pipeline = PipelineSpec(
        pipeline_id="alpha-pipe",
        steps=(
            PipelineStepSpec(
                step_id="prep",
                required_capabilities=("deconvolution",),
                required_families=("family-alpha",),
                locked_params=("mode",),
            ),
            PipelineStepSpec(
                step_id="search",
                required_capabilities=("psm_search",),
                required_families=("family-alpha",),
                input_from=("prep",),
            ),
        ),
    )
    adapter.validate_pipeline(pipeline)
    assert adapter.resolve_step_tool(pipeline.steps[0]) == "alpha-prep"
    assert adapter.resolve_step_tool(pipeline.steps[1]) == "alpha-search"

    axes = adapter.discover_axes(pipeline, locked={"search": ("use_decoy",)})
    by_key = {(a.step_id, a.name): a for a in axes}
    assert by_key[("prep", "snr_cutoff")].locked is False
    assert by_key[("prep", "mode")].locked is True
    assert by_key[("prep", "threads")].locked is True
    assert by_key[("prep", "config_file")].locked is True
    assert by_key[("search", "tol_ppm")].locked is False
    assert by_key[("search", "use_decoy")].locked is True


def test_adapter_fails_closed_on_missing_capability_locked_and_out_of_range_params() -> None:
    adapter = RegistryToolAdapter(specs=make_synthetic_specs())
    missing_cap_pipe = PipelineSpec(
        pipeline_id="missing-cap",
        steps=(PipelineStepSpec(step_id="s1", required_capabilities=("nonexistent_cap",)),),
    )
    with pytest.raises(CapabilityError, match="nonexistent_cap"):
        adapter.validate_pipeline(missing_cap_pipe)

    wrong_cap_explicit = PipelineSpec(
        pipeline_id="wrong-explicit",
        steps=(
            PipelineStepSpec(
                step_id="s1",
                tool_name="alpha-search",
                required_capabilities=("deconvolution",),
            ),
        ),
    )
    with pytest.raises(CapabilityError, match="deconvolution"):
        adapter.validate_pipeline(wrong_cap_explicit)

    with pytest.raises(ParameterValidationError, match="unknown"):
        adapter.validate_params("alpha-search", {"does_not_exist": 1})
    with pytest.raises(ParameterValidationError, match="locked"):
        adapter.validate_params(
            "alpha-search", {"tol_ppm": 5.0}, locked=("tol_ppm",), base_params={"tol_ppm": 10.0},
        )
    with pytest.raises(ParameterValidationError, match="range"):
        adapter.validate_params("alpha-search", {"tol_ppm": 99.0})
    with pytest.raises(ParameterValidationError, match="range"):
        adapter.validate_params("beta-search", {"mass_window": 2.0})
    with pytest.raises(ParameterValidationError, match="enum"):
        adapter.validate_params("alpha-prep", {"mode": "invalid"})
    with pytest.raises(ParameterValidationError, match="type"):
        adapter.validate_params("alpha-search", {"max_mods": True})


@pytest.mark.asyncio
async def test_declarative_executor_reuses_content_addressed_cache_and_parses_results(tmp_path: Path) -> None:
    specs = make_synthetic_specs()
    adapter = RegistryToolAdapter(specs=specs)
    fake_exec = FakeStepExecutor(
        scorer=lambda step_id, _tool, params, _split: {
            "metrics": {"raw_score": float(params.get("tol_ppm", 10.0)) if step_id == "search" else 1.0},
        },
    )

    class _FakeParser:
        def parse(self, _path: Path, *, context=None) -> ParsedResult:
            return ParsedResult(metrics={"parsed_bonus": 7.0})

    parsers = ResultParserRegistry()
    parsers.register("fake_search_qc", _FakeParser())
    cache = ArtifactCache()
    executor = DeclarativePipelineExecutor(adapter=adapter, step_executor=fake_exec, cache=cache, parsers=parsers)

    pipeline = PipelineSpec(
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

    out1 = await executor.execute(
        pipeline,
        config={"prep": {"snr_cutoff": 2.0}, "search": {"tol_ppm": 10.0}},
        inputs=("sample.raw",),
        split="selection",
        work_dir=tmp_path / "t0",
    )
    out2 = await executor.execute(
        pipeline,
        config={"prep": {"snr_cutoff": 2.0}, "search": {"tol_ppm": 5.0}},
        inputs=("sample.raw",),
        split="selection",
        work_dir=tmp_path / "t1",
    )
    assert out1.cache_hits == 0
    assert out2.cache_hits == 1
    assert len(out1.step_outcomes) == 2
    assert len(fake_exec.calls) == 3
    assert out2.metrics["parsed_bonus"] == 7.0


def test_adapter_discovers_builtin_registry_tools_declaratively() -> None:
    adapter = RegistryToolAdapter()
    deconv = adapter.find_tools(capabilities=("deconvolution",))
    search = adapter.find_tools(capabilities=("psm_search",))
    assert len(deconv) >= 1
    assert len(search) >= 1

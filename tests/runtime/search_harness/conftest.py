"""Shared synthetic tool specs and deterministic fakes for search harness tests."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.service.models import ParamDef
from topdown_agent.service.specs import ToolSpec
from topdown_agent.service.tooldefs.fields import Analyzer, FileParam


def _noop_cmd(_params: dict[str, Any], _inputs: tuple[Path, ...], _out: Path) -> list[str]:
    return ["noop"]


def _alpha_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="alpha-prep",
            default_binary="/bin/true",
            version="1.0",
            supported_input_extensions=(".raw",),
            param_defs={
                "snr_cutoff": ParamDef(
                    name="snr_cutoff", type="float", default=2.0, min_value=0.5, max_value=10.0, effect="result",
                ),
                "mode": ParamDef(
                    name="mode", type="enum", default="fast", enum_values=("fast", "accurate"), effect="result",
                ),
                "threads": ParamDef(
                    name="threads", type="int", default=4, min_value=1, max_value=32, effect="resource",
                ),
                "config_file": ParamDef(name="config_file", type="str", default=""),
            },
            expected_output_patterns=("*.prep",),
            build_command=_noop_cmd,
            family=("family-alpha", "preprocess"),
            capabilities=("deconvolution",),
            file_params=(FileParam(param="config_file", format="text"),),
            analyzers=(Analyzer(analyzer="fake_prep_qc", files=(".prep",)),),
        ),
        ToolSpec(
            name="alpha-search",
            default_binary="/bin/true",
            version="1.0",
            supported_input_extensions=(".prep",),
            param_defs={
                "tol_ppm": ParamDef(
                    name="tol_ppm", type="float", default=10.0, min_value=1.0, max_value=50.0,
                    exclusive_min=False, effect="result",
                ),
                "max_mods": ParamDef(
                    name="max_mods", type="int", default=1, min_value=0, max_value=4, effect="result",
                ),
                "use_decoy": ParamDef(name="use_decoy", type="bool", default=True, effect="result"),
            },
            expected_output_patterns=("*.tsv",),
            build_command=_noop_cmd,
            family=("family-alpha", "search"),
            capabilities=("psm_search",),
            analyzers=(Analyzer(analyzer="fake_search_qc", files=(".tsv",)),),
        ),
    ]


def _beta_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="beta-search",
            default_binary="/bin/true",
            version="2.0",
            supported_input_extensions=(".mzml",),
            param_defs={
                "mass_window": ParamDef(
                    name="mass_window", type="float", default=20.0, min_value=2.0, max_value=40.0,
                    exclusive_min=True, effect="result",
                ),
                "enzyme": ParamDef(
                    name="enzyme", type="enum", default="trypsin", enum_values=("trypsin", "chymotrypsin"),
                    effect="result",
                ),
            },
            expected_output_patterns=("*.pin",),
            build_command=_noop_cmd,
            family=("family-beta", "search"),
            capabilities=("psm_search",),
        ),
        ToolSpec(
            name="beta-validate",
            default_binary="/bin/true",
            version="2.0",
            supported_input_extensions=(".pin",),
            param_defs={
                "fdr_cutoff": ParamDef(
                    name="fdr_cutoff", type="float", default=0.01, min_value=0.001, max_value=0.1, effect="result",
                ),
                "rescore": ParamDef(name="rescore", type="bool", default=False, effect="result"),
            },
            expected_output_patterns=("*.validated.tsv",),
            build_command=_noop_cmd,
            family=("family-beta", "validation"),
            capabilities=("psm_validation",),
        ),
    ]


def make_synthetic_specs() -> dict[str, ToolSpec]:
    """Build two completely distinct synthetic tool families for decoupling tests."""
    return {spec.name: spec for spec in (*_alpha_specs(), *_beta_specs())}


class FakeClock:
    """Deterministic monotonic clock for testing budget guards without sleeps."""

    def __init__(self, start: float = 0.0, step: float = 0.0) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> float:
        current = self.now
        self.now += self.step
        return current

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class RecordedCall:
    """One recorded step invocation from FakeStepExecutor."""

    step_id: str
    tool_name: str
    params: dict[str, Any]
    split: str


class FakeStepExecutor:
    """Deterministic async StepExecutor for testing pipelines and caching."""

    def __init__(
        self,
        scorer: Callable[[str, str, Mapping[str, Any], str], dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[RecordedCall] = []
        self._scorer = scorer

    async def execute_step(self, request: Any) -> Any:
        from topdown_agent.runtime.search_harness.protocols import StepExecutionOutcome

        self.calls.append(
            RecordedCall(
                step_id=request.step_id,
                tool_name=request.tool_name,
                params=dict(request.params),
                split=request.split,
            )
        )
        scored = (
            self._scorer(request.step_id, request.tool_name, request.params, request.split)
            if self._scorer is not None
            else {}
        )
        out_name = f"{request.step_id}_{request.split}.tsv"
        metrics = dict(scored.get("metrics", {}))
        paired_keys = {k: tuple(v) for k, v in scored.get("paired_keys", {}).items()}
        evidence = tuple(scored.get("evidence", ()))
        status = scored.get("status", "ok")
        error = scored.get("error")
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status=status,
            output_files=(out_name,),
            metrics=metrics,
            paired_keys=paired_keys,
            evidence=evidence,
            elapsed_s=float(scored.get("elapsed_s", 0.05)),
            error=error,
        )

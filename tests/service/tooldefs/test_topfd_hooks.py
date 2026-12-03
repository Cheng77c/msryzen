"""Tests for topfd hooks: mzML/mzXML input validation, merged-run preflight, and import boundary."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.service.tooldefs.graph import GraphView, StepView

HOOKS = hooks_module("topfd")
FORBIDDEN_IMPORTS = (
    "topdown_agent.runtime",
    "topdown_agent.agent",
    "topdown_agent.api",
    "topdown_agent.service.runner",
    "topdown_agent.service.store",
    "topdown_agent.service.job_manager",
)


def _graph(
    *,
    merge_val: object = True,
    blocked_by: tuple[str, ...] = ("merge",),
    converter_caps: tuple[str, ...] = ("format_converter",),
    spectra: tuple[str, ...] = ("a.raw", "b.raw"),
    topfd_reused: bool = False,
    edges: tuple[tuple[str, str], ...] = (("convert", "topfd"),),
) -> tuple[StepView, GraphView]:
    convert = StepView(
        step_id="convert",
        params={"merge": merge_val},
        effective={"merge": merge_val},
        capabilities=converter_caps,
        inputs=(),
        reused=False,
        fanout_blocked_by=blocked_by,
    )
    topfd = StepView(
        step_id="topfd",
        params={},
        effective={},
        capabilities=("deconvolution",),
        inputs=(),
        reused=topfd_reused,
    )
    graph = GraphView(
        steps={"convert": convert, "topfd": topfd},
        edges=edges,
        spectra=spectra,
    )
    return topfd, graph


@pytest.mark.parametrize("suffix", [".mzML", ".mzxml"])
def test_validate_inputs_accepts_nonempty_mzml_or_mzxml(tmp_path: Path, suffix: str) -> None:
    inp = tmp_path / f"sample{suffix}"
    inp.write_text("<mzML/>", encoding="utf-8")
    HOOKS.validate_inputs((inp,), {})


def test_validate_inputs_rejects_bad_count_missing_empty_or_extension(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mzML"
    empty.write_text("", encoding="utf-8")
    raw = tmp_path / "sample.raw"
    raw.write_text("data", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one input file"):
        HOOKS.validate_inputs((), {})
    with pytest.raises(ValueError, match="does not exist"):
        HOOKS.validate_inputs((tmp_path / "missing.mzML",), {})
    with pytest.raises(ValueError, match="empty"):
        HOOKS.validate_inputs((empty,), {})
    with pytest.raises(ValueError, match=r"\.mzML/\.mzXML"):
        HOOKS.validate_inputs((raw,), {})


@pytest.mark.parametrize("merge_val", [True, "true", "1", 1])
def test_preflight_flags_merged_upstream_converter_with_multiple_spectra(merge_val: object) -> None:
    step, graph = _graph(merge_val=merge_val)
    issues = HOOKS.preflight(step, graph)
    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert issues[0].code == "TOPFD_MERGED_RUNS"
    assert issues[0].field == "steps.convert.params.merge"


def test_preflight_ignores_reused_single_spectrum_unmerged_or_unrelated_steps() -> None:
    for kwargs in (
        {"topfd_reused": True},
        {"spectra": ("a.raw",)},
        {"merge_val": False},
        {"converter_caps": ("other",)},
        {"edges": ()},
    ):
        step, graph = _graph(**kwargs)
        assert HOOKS.preflight(step, graph) == []


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [
        f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert [mod for mod in imported if mod.startswith(FORBIDDEN_IMPORTS)] == []

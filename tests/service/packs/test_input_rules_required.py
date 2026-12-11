"""Required-group derivation, load-time requirement coverage and path_params containment for input_rules."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks
from topdown_agent.service.input_rules_checks import declared_required_groups
from topdown_agent.service.models import ParamError
from topdown_agent.service.toolpacks import ToolpackError

_TWO_OPTIONAL = [
    {"role": "spectra", "type": "pbf", "extensions": [".pbf"], "required": False},
    {"role": "spectra_mzml", "type": "mzml", "extensions": [".mzML"], "required": False},
]


def test_declared_required_groups_reads_input_rules_groups_including_single_base_roles(tmp_path: Path) -> None:
    """With input_rules, required groups come from groups entries (group or single-base roles form) with min >= 1."""
    spec = load_synth(
        tmp_path,
        tool_id="demo-req-roles",
        inputs=[
            *_TWO_OPTIONAL,
            {"role": "database", "type": "fasta", "extensions": [".fasta"], "required": False},
        ],
        extra={
            "positional_roles": ["spectra"],
            "input_rules": {
                "groups": [
                    {"roles": ["spectra", "spectra_mzml"], "count": {"min": 1}},
                    {"group": "database", "count": {"max": 1}},
                ],
            },
        },
    )
    assert declared_required_groups(spec) == ("spectra",)


def test_declared_required_groups_uses_legacy_list_without_input_rules(tmp_path: Path) -> None:
    """Packs without input_rules keep their required_groups list as the only source."""
    spec = load_synth(
        tmp_path,
        tool_id="demo-req-legacy",
        inputs=_TWO_OPTIONAL,
        extra={"required_groups": ["spectra"]},
    )
    assert declared_required_groups(spec) == ("spectra",)


def test_roles_group_spanning_bases_cannot_be_required(tmp_path: Path) -> None:
    """A required roles entry across several bases cannot be expressed to binding, so it fails at load time."""
    with pytest.raises(ToolpackError, match="one input group"):
        load_synth(
            tmp_path,
            tool_id="demo-req-span",
            inputs=[
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False},
                {"role": "database", "type": "fasta", "extensions": [".fasta"], "required": False},
            ],
            extra={"input_rules": {"groups": [{"roles": ["spectra", "database"], "count": {"min": 1}}]}},
        )


def test_positional_base_without_any_requirement_rejected_at_load_time(tmp_path: Path) -> None:
    """input_rules packs must state a requirement for every positional base; otherwise zero inputs pass silently."""
    with pytest.raises(ToolpackError, match="positional_roles"):
        load_synth(
            tmp_path,
            tool_id="demo-req-silent",
            inputs=_TWO_OPTIONAL,
            extra={"positional_roles": ["spectra"], "input_rules": {"reject_unmatched": True}},
        )


@pytest.mark.parametrize(
    "extra_rules",
    [
        {"groups": [{"group": "spectra", "count": {"min": 1}}]},
        {"count": {"exact": 1}},
    ],
)
def test_positional_base_covered_by_group_or_top_count_loads(tmp_path: Path, extra_rules: dict[str, Any]) -> None:
    """A groups entry or a top-level count with min/exact >= 1 satisfies the positional requirement."""
    spec = load_synth(
        tmp_path,
        tool_id="demo-req-ok",
        inputs=_TWO_OPTIONAL,
        extra={"positional_roles": ["spectra"], "input_rules": {"reject_unmatched": True, **extra_rules}},
    )
    with pytest.raises(Exception, match="step 'demo-req-ok'"):
        checks.validate_inputs(spec, (), {})


def _ws_spec(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack",
        tool_id="demo-ws",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "annotation", "type": "str", "default": "", "core": True}],
        extra={"input_rules": {"path_params": [{"param": "annotation", "mode": "file", "base": "workspace"}]}},
    )


@pytest.mark.parametrize("value", ["../outside.txt", "sub/../../outside.txt", "OUTSIDE_ABS", "\\\\outside.txt"])
def test_workspace_path_params_refuse_values_outside_the_workspace(tmp_path: Path, value: str) -> None:
    """base: workspace is containment, not only existence: escapes and rooted values outside are refused."""
    spec = _ws_spec(tmp_path)
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    raw = str(outside) if value == "OUTSIDE_ABS" else value
    with pytest.raises(ParamError) as exc_info:
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": raw, "_workspace_root": str(ws)})
    assert "outside the workspace" in unwrap_body(str(exc_info.value), "demo-ws")


def test_workspace_path_params_refuse_without_workspace_root(tmp_path: Path) -> None:
    """Without a workspace root a relative workspace-based value cannot be resolved (no cwd fallback)."""
    spec = _ws_spec(tmp_path)
    (tmp_path / "annot.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ParamError) as exc_info:
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": "annot.txt"})
    assert "no workspace root" in unwrap_body(str(exc_info.value), "demo-ws")


def test_workspace_path_params_absolute_follows_host_read_policy_without_workspace_root(tmp_path: Path) -> None:
    """Absolute values without a workspace root follow host read policy (allow regular paths, refuse /etc & links)."""
    spec = _ws_spec(tmp_path)
    ann = tmp_path / "annot.txt"
    ann.write_text("x", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(ann)
    checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": str(ann)})
    with pytest.raises(ParamError, match="symlink"):
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": str(link)})
    with pytest.raises(ParamError, match="path refused"):
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": "/etc/passwd"})


def test_path_params_relative_message_is_not_a_key(tmp_path: Path) -> None:
    """Wording differences between relative and absolute values belong in one message template."""
    with pytest.raises(ToolpackError, match="relative_message"):
        load_synth(
            tmp_path,
            tool_id="demo-ws-rel",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            params=[{"name": "annotation", "type": "str", "default": "", "core": True}],
            extra={"input_rules": {"path_params": [{"param": "annotation", "relative_message": "x"}]}},
        )

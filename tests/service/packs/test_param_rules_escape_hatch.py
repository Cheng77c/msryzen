"""Values an argv escape hatch sets through declared aliases count as explicit params."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs
from topdown_agent.service.packs import param_rules

_SUITE = {
    "pack_schema": 1, "id": "hatch-rules", "version": "1.0.0", "pack_rev": 1,
    "license": {"spdx": "MIT", "redistributable": True},
    "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
    "requires_types": ["_formats>=1"],
}

_PARAMS = [
    {"name": "decoy", "type": "bool", "default": False, "core": True},
    {"name": "cutoff_type", "type": "enum", "core": True, "enum_values": ["EVALUE", "FDR"],
     "default_when": {"decoy": True, "value": "FDR"}},
    {"name": "cutoff", "type": "float", "core": True,
     "default_when": {"decoy": True, "value": 0.01}},
    {"name": "extra_cmdline", "type": "str", "default": "", "description": "Native options"},
]


_HATCH = {"param": "extra_cmdline", "style": "argv",
          "value_options": ["--cutoff-type", "--cutoff", "--plex"],
          "aliases": {"--cutoff-type": "cutoff_type", "--cutoff": "cutoff", "--plex": "plex"}}


@pytest.fixture
def spec(tmp_path: Path) -> Any:
    return _load(tmp_path, _HATCH)


def _load(tmp_path: Path, hatch: dict[str, Any], plex_default: str | None = None) -> Any:
    plex = {"name": "plex", "type": "str", "description": "Label plex"}
    if plex_default is not None:
        plex["default"] = plex_default
    meta = {
        "id": "hatch-rules-tool", "label": "Hatch Rules", "summary": "Synthetic pack for hatch alias rules",
        "family": ["convert"], "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [*_PARAMS, plex],
        "param_rules": {"constraints": [{
            "param": "cutoff", "gt": 0, "lte": 0.1, "code": "CUTOFF_RANGE",
            "message": "cutoff must be in (0, 0.1], got {value}"}]},
        "run": {"form": "command", "kind": "argv", "argv": {
            "param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
            "output": {"name": "out.tsv"}}},
        "extra": hatch,
    }
    suite_dir = tmp_path / "hatch-rules" / "1.0.0"
    tool_dir = suite_dir / "tools" / "hatch-rules-tool"
    tool_dir.mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_SUITE), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_builtin(tmp_path, platform="linux-64")["hatch-rules-tool"]


def test_hatch_alias_value_skips_default_when_and_is_effective(spec: Any) -> None:
    resolved = param_rules.apply_default_when(spec, {"decoy": True, "extra_cmdline": "--cutoff-type EVALUE"})
    assert resolved.applied == {"cutoff": 0.01}
    assert resolved.effective["cutoff_type"] == "EVALUE"
    assert "cutoff_type" not in resolved.params   # the hatch carries it on the command line


def test_hatch_alias_value_is_checked_against_constraints(spec: Any) -> None:
    violations = param_rules.evaluate_param_rules(
        spec, {"decoy": True, "extra_cmdline": "--cutoff=5"}, step="s1")
    assert [v.message for v in violations] == ["step 's1' [CUTOFF_RANGE]: cutoff must be in (0, 0.1], got 5"]
    assert violations[0].field == "cutoff"


def test_hatch_alias_value_inside_range_passes(spec: Any) -> None:
    assert param_rules.evaluate_param_rules(spec, {"decoy": True, "extra_cmdline": "--cutoff 0.05"}) == []


def test_hatch_without_aliased_options_keeps_default_when(spec: Any) -> None:
    resolved = param_rules.apply_default_when(spec, {"decoy": True, "extra_cmdline": "--other 1"})
    assert resolved.applied == {"cutoff_type": "FDR", "cutoff": 0.01}


def test_explicit_value_wins_over_hatch_alias_and_is_still_checked(spec: Any) -> None:
    params = {"decoy": True, "cutoff": 5, "extra_cmdline": "--cutoff 0.05"}
    assert param_rules.apply_default_when(spec, params).effective["cutoff"] == 5
    codes = [v.code for v in param_rules.evaluate_param_rules(spec, params, step="s1")]
    assert "CUTOFF_RANGE" in codes


def test_param_set_both_explicitly_and_through_hatch_is_refused(spec: Any) -> None:
    params = {"decoy": True, "cutoff": 0.05, "extra_cmdline": "--cutoff 0.05"}
    violations = param_rules.hatch_alias_conflicts(spec, params, step="s1")
    assert [(v.code, v.field) for v in violations] == [("HATCH_ALIAS_CONFLICT", "cutoff")]
    assert violations[0].message == (
        "step 's1' [HATCH_ALIAS_CONFLICT]: cutoff is set both as a parameter and through "
        "extra_cmdline (--cutoff); set it in one place")


def test_alias_that_is_not_a_value_option_is_refused_at_load(tmp_path: Path) -> None:
    from topdown_agent.service.toolpacks import ToolpackError
    with pytest.raises(ToolpackError, match="aliases must be value_options"):
        _load(tmp_path, {"param": "extra_cmdline", "style": "argv", "value_options": ["--cutoff"],
                         "aliases": {"--cutoff": "cutoff", "--cutoff-type": "cutoff_type"}})


def test_steps_resolution_keeps_the_explicit_value_over_the_hatch(spec: Any) -> None:
    from topdown_agent.service.executors import steps
    _, effective = steps._resolve_params(spec, {"decoy": True, "cutoff": 5, "extra_cmdline": "--cutoff 0.05"})
    assert effective["cutoff"] == 5
    _, hatch_only = steps._resolve_params(spec, {"decoy": True, "extra_cmdline": "--cutoff=0.05"})
    assert "cutoff" not in hatch_only   # the hatch carries it; steps do not render it twice


def _service_validate(spec: Any, params: dict[str, Any], tmp_path: Path,
                      monkeypatch: pytest.MonkeyPatch) -> Any:
    from types import SimpleNamespace

    from topdown_agent.service import tool_status
    from topdown_agent.service.service import ToolService
    svc = ToolService(verify_binaries=False)
    monkeypatch.setattr(svc, "_resolve_tool", lambda *_a, **_k: SimpleNamespace(
        spec=spec, binary_cfg=None, tool_info=SimpleNamespace(version="1"), binary="/bin/true", launcher=None))
    monkeypatch.setattr(tool_status, "status", lambda *_a: SimpleNamespace(state="present", blocks_submit=False))
    mzml = tmp_path / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    return asyncio.run(svc.validate("hatch-rules-tool", [str(mzml)], params))


def test_service_accepts_hatch_alias_for_a_param_with_a_filled_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defaults are filled before rules run; only the caller's own params can conflict."""
    spec = _load(tmp_path, _HATCH, plex_default="")
    result = _service_validate(spec, {"extra_cmdline": "--plex 10"}, tmp_path, monkeypatch)
    assert not [e for e in result.errors if "HATCH_ALIAS_CONFLICT" in f"{e.code} {e.message}"], result.errors


def test_service_refuses_a_param_the_caller_sets_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _load(tmp_path, _HATCH, plex_default="")
    result = _service_validate(spec, {"plex": "10", "extra_cmdline": "--plex 10"}, tmp_path, monkeypatch)
    assert [e.field for e in result.errors if e.code == "HATCH_ALIAS_CONFLICT"] == ["plex"]

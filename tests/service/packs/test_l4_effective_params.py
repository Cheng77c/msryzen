"""Tests for declarative L4 checks[].effective_params propagation into params_used and TOOL_ADJUSTED."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import yaml

from topdown_agent.runtime import param_record as pr
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import packs, runner, toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import L4EffectiveParamBinding
from topdown_agent.service.toolpacks import ToolpackError

_VALID_MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML id="s1"><binaryDataArray/></mzML>\n'


def _build_pack(
    packs_root: Path,
    *,
    checks: list[Any],
    check_files: dict[str, str] | None = None,
) -> Any:
    suite_dir = packs_root / "eff-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / "eff-tool"
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1, "id": "eff-suite", "version": "1.0.0", "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    meta_doc = {
        "id": "eff-tool", "label": "Effective Params Demo",
        "summary": "Synthetic tool for L4 checks[].effective_params tests",
        "family": ["convert"], "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 4, "core": True, "min": 1},
            {"name": "mode", "type": "str", "default": "default_mode", "report": True},
        ],
        "checks": checks,
        "run": {
            "form": "command", "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.mzML"},
            },
        },
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    for rel, content in (check_files or {}).items():
        path = suite_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return packs.load_suite(
        suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root,
    )["eff-tool"]


@pytest.mark.parametrize("checks", [
    [{"id": "ep_short", "kind": "script", "script": "checks/ep.py", "advisory": True, "effective_params": ["mode"]}],
    [{
        "id": "ep_map", "kind": "script", "script": "checks/ep.py", "advisory": True,
        "effective_params": [{"fact_key": "effective_mode", "param": "mode"}],
    }],
    [{
        "id": "ep_log", "kind": "log_regex", "pattern": "mode=(?P<v>\\w+)", "fact_key": "effective_mode",
        "effective_params": [{"fact_key": "effective_mode", "param": "mode"}],
    }],
])
def test_valid_effective_params_declarations_accepted(tmp_path: Path, checks: list[Any]) -> None:
    spec = _build_pack(tmp_path, checks=checks, check_files={"checks/ep.py": "print('{\"status\":\"passed\"}')\n"})
    assert len(l4.effective_param_bindings(spec)) == 1


@pytest.mark.parametrize("bad_checks", [
    [{"id": "empty_ep", "kind": "script", "script": "checks/ep.py", "effective_params": []}],
    [{"id": "undeclared_ep", "kind": "script", "script": "checks/ep.py", "effective_params": ["ghost_param"]}],
    [{"id": "reserved_fk", "kind": "script", "script": "checks/ep.py",
      "effective_params": [{"fact_key": "database", "param": "mode"}]}],
    [{"id": "dup_ep", "kind": "script", "script": "checks/ep.py",
      "effective_params": ["mode", {"fact_key": "other", "param": "mode"}]}],
    [{"id": "mismatch_log", "kind": "log_regex", "pattern": "OK", "fact_key": "a_fact",
      "effective_params": [{"fact_key": "other_fact", "param": "mode"}]}],
    [{"id": "no_fk_log", "kind": "log_regex", "pattern": "OK", "effective_params": ["mode"]}],
])
def test_invalid_effective_params_declarations_rejected(tmp_path: Path, bad_checks: list[Any]) -> None:
    with pytest.raises(ToolpackError):
        _build_pack(tmp_path, checks=bad_checks, check_files={"checks/ep.py": "print('{\"status\":\"passed\"}')\n"})


@pytest.mark.asyncio
async def test_run_tool_process_overlays_l4_effective_params_into_params_used_and_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import json\n"
        "print(json.dumps({'status': 'passed', 'facts': {'effective_mode': 'runtime_adjusted'}}))\n"
    )
    spec = _build_pack(
        tmp_path / "packs",
        checks=[{
            "id": "ep_script", "kind": "script", "script": "checks/ep.py", "advisory": True,
            "effective_params": [{"fact_key": "effective_mode", "param": "mode"}],
        }],
        check_files={"checks/ep.py": script},
    )
    in_file = tmp_path / "in.mzML"
    in_file.write_text(_VALID_MZML, encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    fake_bin = tmp_path / "demo-bin.sh"
    argv_log = tmp_path / "seen_argv.json"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        f"(pathlib.Path({str(out_dir)!r}) / 'out.mzML').write_text("
        "'<?xml version=\"1.0\"?><mzML id=\"s1\"><binaryDataArray/></mzML>\\n')\n",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)
    eff = pr.effective(spec, graph={"mode": "default_mode"}, params={"mode": "default_mode"}, total=8)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": str(fake_bin), "run_id": "ep-1", "_workspace_root": str(tmp_path), **eff.run_params},
        cfg,
    )
    assert res.status == "completed", res.error_message
    seen_argv = json.loads(argv_log.read_text(encoding="utf-8"))
    assert "runtime_adjusted" not in seen_argv
    assert "runtime_adjusted" not in res.metadata["execution"]["argv"]
    assert res.params_used["mode"] == "runtime_adjusted"
    assert res.metadata["execution"]["params_effective"]["mode"] == "runtime_adjusted"
    adj = pr.tool_adjustments(eff.values, res.params_used, declared=spec.param_defs, overrides=eff.trace)
    assert adj == [{"k": "mode", "from": "default_mode", "to": "runtime_adjusted",
                    "reason": "TOOL_ADJUSTED", "by": "system"}]


def test_cross_check_duplicate_effective_params_and_undeclared_mapping_rejected_statically(tmp_path: Path) -> None:
    noop = "print('{\"status\":\"passed\"}')\n"
    with pytest.raises(ToolpackError, match="duplicate effective_params target"):
        _build_pack(
            tmp_path / "inline_dup",
            checks=[
                {"id": "c1", "kind": "script", "script": "checks/a.py", "advisory": True,
                 "effective_params": [{"fact_key": "eff_a", "param": "mode"}]},
                {"id": "c2", "kind": "script", "script": "checks/b.py", "advisory": True,
                 "effective_params": [{"fact_key": "eff_b", "param": "mode"}]},
            ],
            check_files={"checks/a.py": noop, "checks/b.py": noop},
        )
    file_check = yaml.safe_dump({
        "id": "c_file", "kind": "script", "script": "checks/a.py", "advisory": True,
        "effective_params": ["mode"],
    }, sort_keys=False)
    with pytest.raises(ToolpackError, match="duplicate effective_params target"):
        _build_pack(
            tmp_path / "file_dup",
            checks=[
                "checks/c_file.yml",
                {"id": "c2", "kind": "script", "script": "checks/b.py", "advisory": True,
                 "effective_params": [{"fact_key": "eff_b", "param": "mode"}]},
            ],
            check_files={"checks/c_file.yml": file_check, "checks/a.py": noop, "checks/b.py": noop},
        )
    with pytest.raises(ToolpackError, match="undeclared param"):
        _build_pack(
            tmp_path / "undecl_map",
            checks=[
                {"id": "c1", "kind": "script", "script": "checks/a.py", "advisory": True,
                 "effective_params": [{"fact_key": "eff_ghost", "param": "ghost_param"}]},
            ],
            check_files={"checks/a.py": noop},
        )


def _make_fake_tool_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    in_file = tmp_path / "in.mzML"
    in_file.write_text(_VALID_MZML, encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    fake_bin = tmp_path / "demo-bin.sh"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib\n"
        f"(pathlib.Path({str(out_dir)!r}) / 'out.mzML').write_text("
        "'<?xml version=\"1.0\"?><mzML id=\"s1\"><binaryDataArray/></mzML>\\n')\n",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)
    return in_file, out_dir, fake_bin


@pytest.mark.asyncio
async def test_runtime_advisory_cross_check_same_fact_key_conflict_fails_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two advisory checks reporting different values for an effective_params key fail the run."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script_a = "import json\nprint(json.dumps({'status': 'passed', 'facts': {'effective_mode': 'val_a'}}))\n"
    script_b = "import json\nprint(json.dumps({'status': 'passed', 'facts': {'effective_mode': 'val_b'}}))\n"
    spec = _build_pack(
        tmp_path / "packs",
        checks=[
            {"id": "check_a", "kind": "script", "script": "checks/a.py", "advisory": True,
             "effective_params": [{"fact_key": "effective_mode", "param": "mode"}]},
            {"id": "check_b", "kind": "script", "script": "checks/b.py", "advisory": True},
        ],
        check_files={"checks/a.py": script_a, "checks/b.py": script_b},
    )
    in_file, out_dir, fake_bin = _make_fake_tool_inputs(tmp_path)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": str(fake_bin), "run_id": "ep-conflict-1", "_workspace_root": str(tmp_path),
         "mode": "default_mode"},
        cfg,
    )
    assert res.status == "failed"
    assert res.error_code == "OUTPUT_VALIDATION_FAILED"
    assert "conflicting effective_params" in (res.error_message or "")
    assert "mode" in (res.error_message or "")
    assert "val_a" in (res.error_message or "") and "val_b" in (res.error_message or "")
    assert res.params_used["mode"] == "default_mode"


@pytest.mark.asyncio
async def test_runtime_bypassed_two_checks_binding_same_param_different_values_fails_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if static load checks are bypassed, conflicting values for the same param fail at runtime."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script_a = "import json\nprint(json.dumps({'status': 'passed', 'facts': {'eff_a': 'val_a'}}))\n"
    script_b = "import json\nprint(json.dumps({'status': 'passed', 'facts': {'eff_b': 'val_b'}}))\n"
    base_spec = _build_pack(
        tmp_path / "packs",
        checks=[
            {"id": "check_a", "kind": "script", "script": "checks/a.py", "advisory": True,
             "effective_params": [{"fact_key": "eff_a", "param": "mode"}]},
        ],
        check_files={"checks/a.py": script_a, "checks/b.py": script_b},
    )
    meta_mut = dict(base_spec.pack.meta)
    meta_mut["checks"] = [
        {"id": "check_a", "kind": "script", "script": "checks/a.py", "advisory": True,
         "effective_params": [{"fact_key": "eff_a", "param": "mode"}]},
        {"id": "check_b", "kind": "script", "script": "checks/b.py", "advisory": True,
         "effective_params": [{"fact_key": "eff_b", "param": "mode"}]},
    ]
    spec = replace(
        base_spec,
        pack=replace(
            base_spec.pack,
            meta=MappingProxyType(meta_mut),
            l4_effective_params=(
                L4EffectiveParamBinding(fact_key="eff_a", param="mode"),
                L4EffectiveParamBinding(fact_key="eff_b", param="mode"),
            ),
        ),
    )
    in_file, out_dir, fake_bin = _make_fake_tool_inputs(tmp_path)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await runner.run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": str(fake_bin), "run_id": "ep-conflict-2", "_workspace_root": str(tmp_path),
         "mode": "default_mode"},
        cfg,
    )
    assert res.status == "failed"
    assert res.error_code == "OUTPUT_VALIDATION_FAILED"
    assert "conflicting effective_params" in (res.error_message or "")
    assert "val_a" in (res.error_message or "") and "val_b" in (res.error_message or "")
    assert res.params_used["mode"] == "default_mode"


def test_apply_l4_effective_params_raises_on_conflicting_values_and_ignores_undeclared(tmp_path: Path) -> None:
    base_spec = _build_pack(
        tmp_path,
        checks=[{
            "id": "ep_script", "kind": "script", "script": "checks/ep.py", "advisory": True,
            "effective_params": [{"fact_key": "effective_mode", "param": "mode"}],
        }],
        check_files={"checks/ep.py": "print('{\"status\":\"passed\"}')\n"},
    )
    assert l4.apply_l4_effective_params(base_spec, {"mode": "default_mode"}, {"effective_mode": {"nested": 1}}) == {}
    assert l4.apply_l4_effective_params(base_spec, {"mode": "default_mode"}, {"effective_mode": None}) == {}
    got = l4.apply_l4_effective_params(base_spec, {"mode": "default_mode"}, {"effective_mode": "ok_mode"})
    assert got == {"mode": "ok_mode"}

    conflicting_spec = replace(
        base_spec,
        pack=replace(
            base_spec.pack,
            l4_effective_params=(
                L4EffectiveParamBinding(fact_key="eff_a", param="mode"),
                L4EffectiveParamBinding(fact_key="eff_b", param="mode"),
                L4EffectiveParamBinding(fact_key="eff_ghost", param="ghost_param"),
            ),
        ),
    )
    assert l4.apply_l4_effective_params(
        conflicting_spec, {"mode": "default_mode"}, {"eff_ghost": "x"},
    ) == {}
    with pytest.raises(l4.L4EffectiveParamConflictError, match="mode"):
        l4.apply_l4_effective_params(
            conflicting_spec, {"mode": "default_mode"}, {"eff_a": "val_a", "eff_b": "val_b"},
        )

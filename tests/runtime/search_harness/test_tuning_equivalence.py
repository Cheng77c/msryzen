"""Equivalence tests between master hardcoded tuning rules and pack tuning.yml, plus v1 binary resolution."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.service.packs.test_pack_loader import _meta_doc, _suite_doc, _write_pack
from topdown_agent.runtime.experimentalist import binary_resolve
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.execute import SubprocessToppicRunner
from topdown_agent.runtime.search_harness.contracts import PipelineSpec, PipelineStepSpec
from topdown_agent.runtime.search_harness.llm_proposer import _build_user_payload
from topdown_agent.runtime.search_harness.pipeline_builder import _enforce_comparability_locks
from topdown_agent.runtime.search_harness.tool_adapter import (
    ParameterValidationError,
    RegistryToolAdapter,
    _spec_non_tunable_params,
    _spec_path_like_params,
    comparability_locks_for_spec,
)
from topdown_agent.service.models import ParamDef
from topdown_agent.service.packs import loader, schema
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

# Verbatim constants and logic copied from `git show master:topdown_agent/runtime/search_harness/tool_adapter.py`.
_MASTER_NON_TUNABLE_EFFECTS = frozenset({"resource", "output_format"})
_MASTER_COMP_SUBSTRINGS = ("decoy", "qvalue", "qval", "fdr")
_MASTER_EXEC_PARAM_SUFFIXES = ("_bin", "_jar", "_exe", "_binary", "binary_path", "launcher_path")
_MASTER_PATH_PARAM_SUFFIXES = (
    "_file",
    "_path",
    "_paths",
    "_dir",
    "_log",
    *_MASTER_EXEC_PARAM_SUFFIXES,
    "_xml",
    "_fasta",
    "_reference",
    "_weights",
    "_output",
    "_lib",
)
_MASTER_PATH_PARAM_NAMES = frozenset({
    "filelist",
    "contact_info",
    "mod_file",
    "param_file",
    "scans_file",
    "ini_file",
    "config_file",
    "glycodatabase",
    "add_sequences",
    "combined_protein",
    "annotation_by_group",
})


def _master_classify_comparability(pname: str, pdef: Any) -> tuple[bool, bool, Any]:
    low = pname.lower()
    if low == "decoy":
        return True, pdef.type == "bool", True
    if low == "tda":
        return True, pdef.type == "int", 1
    if low.endswith("_cutoff_type"):
        return True, bool(pdef.enum_values and "FDR" in pdef.enum_values), "FDR"
    if low.endswith("_cutoff_value"):
        return True, pdef.type in ("int", "float"), 0.01
    if any(tok in low for tok in _MASTER_COMP_SUBSTRINGS):
        return True, False, None
    return False, False, None


def _master_comparability_locks(spec: Any) -> tuple[dict[str, Any], tuple[str, ...]]:
    base: dict[str, Any] = {}
    locked: list[str] = []
    for pname, pdef in getattr(spec, "param_defs", {}).items():
        is_locked, has_default, default_val = _master_classify_comparability(pname, pdef)
        if not is_locked:
            continue
        locked.append(pname)
        if has_default:
            base[pname] = default_val
    return base, tuple(locked)


def _master_hard_locked(spec: Any) -> set[str]:
    locked: set[str] = {eh.param for eh in getattr(spec, "escape_hatches", ())}
    locked.update((getattr(spec, "resource_params", None) or {}).keys())
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:") and getattr(inp, "type", "") != "fasta":
            locked.add(as_val.split(":", 1)[1])
    for pname, pdef in spec.param_defs.items():
        if pdef.effect in _MASTER_NON_TUNABLE_EFFECTS:
            locked.add(pname)
    return locked


def _master_path_like(spec: Any) -> set[str]:
    out: set[str] = {fp.param for fp in getattr(spec, "file_params", ())}
    out.update(getattr(spec, "reuse_blocked_by_params", ()))
    out.update((getattr(spec, "resource_params", None) or {}).keys())
    mods = getattr(spec, "modifications", None)
    if mods is not None:
        out.update(getattr(mods, "files", ()) or ())
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:"):
            out.add(as_val.split(":", 1)[1])
    for pname, pdef in getattr(spec, "param_defs", {}).items():
        low = pname.lower()
        if pdef.type in ("str", "str_list") and (
            low in _MASTER_PATH_PARAM_NAMES or low.endswith(_MASTER_PATH_PARAM_SUFFIXES)
        ):
            out.add(pname)
    return out


def _master_non_tunable(spec: Any) -> set[str]:
    return _master_hard_locked(spec) | _master_path_like(spec)


@pytest.mark.parametrize("tool_name", sorted(TOOL_SPECS))
def test_tuning_yml_matches_master_comparability_and_path_locks_for_every_tool(tool_name: str) -> None:
    spec = TOOL_SPECS[tool_name]
    master_base, master_locked = _master_comparability_locks(spec)
    master_path = _master_path_like(spec)
    master_nt = _master_non_tunable(spec)

    actual_base, actual_locked = comparability_locks_for_spec(spec)
    assert actual_base == master_base, f"{tool_name} comparability defaults drifted"
    assert actual_locked == master_locked, f"{tool_name} comparability locks drifted"
    assert _spec_path_like_params(spec) == master_path, f"{tool_name} path_like params drifted"
    assert _spec_non_tunable_params(spec) == master_nt, f"{tool_name} non_tunable params drifted"

    if master_locked or master_base or tool_name == "topfd":
        assert spec.pack is not None
        assert spec.pack.tuning is not None, f"{tool_name} must load tuning data from tuning.yml"


def test_tuning_yml_keeps_llm_proposer_unlocked_axes_payload_identical() -> None:
    adapter = RegistryToolAdapter()
    for tool_name in ("topfd", "toppic", "mspathfindert", "sage", "diann", "ionquant"):
        spec = TOOL_SPECS[tool_name]
        pipe = PipelineSpec(
            pipeline_id=f"eq-{tool_name}",
            steps=(PipelineStepSpec(step_id="s1", tool_name=tool_name),),
        )
        locked_pipe = _enforce_comparability_locks(pipe, adapter)
        axes = adapter.discover_axes(locked_pipe)

        master_base, master_comp = _master_comparability_locks(spec)
        master_locked_all = set(master_comp) | _master_non_tunable(spec)
        unlocked_actual = [a for a in axes if not a.locked]
        unlocked_expected = [
            a for a in axes
            if a.name not in master_locked_all
        ]
        assert unlocked_actual == unlocked_expected
        assert _build_user_payload({"cycle": 1}, unlocked_actual, None, 2) == _build_user_payload(
            {"cycle": 1}, unlocked_expected, None, 2,
        )
        for k, v in master_base.items():
            assert locked_pipe.steps[0].base_params[k] == v


def test_discover_axes_applies_validated_overrides_from_tuning_yml(tmp_path: Path) -> None:
    meta = _meta_doc(
        "tuned-tool",
        extra={
            "params": [
                {
                    "name": "tol_ppm",
                    "type": "float",
                    "default": 10.0,
                    "core": True,
                    "min": 1.0,
                    "max": 50.0,
                    "description": "Mass tolerance",
                },
                {
                    "name": "mode",
                    "type": "enum",
                    "default": "fast",
                    "enum_values": ["fast", "balanced", "accurate"],
                    "description": "Search mode",
                },
                {
                    "name": "internal_flag",
                    "type": "bool",
                    "default": False,
                    "description": "Internal flag",
                },
                {
                    "name": "psm_fdr",
                    "type": "float",
                    "default": 0.01,
                    "min": 0.0,
                    "max": 1.0,
                    "description": "PSM FDR",
                },
            ],
        },
    )
    suite_dir = _write_pack(tmp_path, _suite_doc("tuned-suite", "1.0.0"), {"tuned-tool": meta})
    tuning_doc = {
        "pack_schema": 1,
        "tools": {
            "tuned-tool": {
                "comparability_locks": {"locked": ["psm_fdr"]},
                "non_tunable": ["internal_flag"],
                "axes": {
                    "tol_ppm": {"min": 2.0, "max": 25.0, "default": 8.0},
                    "mode": {"values": ["fast", "accurate"]},
                },
            },
        },
    }
    (suite_dir / schema.TUNING_FILENAME).write_text(
        yaml.safe_dump(tuning_doc, sort_keys=False),
        encoding="utf-8",
    )
    specs = loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
    adapter = RegistryToolAdapter(specs=specs)
    pipe = _enforce_comparability_locks(
        PipelineSpec("p", (PipelineStepSpec(step_id="s1", tool_name="tuned-tool"),)),
        adapter,
    )
    by_name = {a.name: a for a in adapter.discover_axes(pipe)}
    assert by_name["tol_ppm"].min_value == 2.0
    assert by_name["tol_ppm"].max_value == 25.0
    assert by_name["tol_ppm"].default == 8.0
    assert by_name["tol_ppm"].locked is False
    assert by_name["mode"].enum_values == ("fast", "accurate")
    assert by_name["internal_flag"].locked is True
    assert by_name["psm_fdr"].locked is True


def test_v1_resolve_registered_binary_prefers_installed_tool_service_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "toppic-installed"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    class _FakeInfo:
        binary = str(fake_bin)

    class _FakeService:
        def introspect(self, tool_id: str) -> _FakeInfo:
            assert tool_id == "toppic"
            return _FakeInfo()

    monkeypatch.setattr("topdown_agent.service.service.ToolService.auto", classmethod(lambda cls: _FakeService()))
    monkeypatch.setattr(binary_resolve.shutil, "which", lambda _: None)

    assert binary_resolve.resolve_registered_binary("toppic") == str(fake_bin)
    runner = SubprocessToppicRunner(tool_id="toppic")
    assert runner._binary == str(fake_bin)


def test_v1_uninstalled_tool_falls_back_to_spec_default_and_raises_same_enoent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _MissingInfo:
        binary = str(tmp_path / "does-not-exist" / "toppic")

    class _FakeService:
        def introspect(self, _tool_id: str) -> _MissingInfo:
            return _MissingInfo()

    monkeypatch.setattr("topdown_agent.service.service.ToolService.auto", classmethod(lambda cls: _FakeService()))
    monkeypatch.setattr(binary_resolve.shutil, "which", lambda _: None)

    assert binary_resolve.resolve_registered_binary("toppic") == TOOL_SPECS["toppic"].default_binary
    assert binary_resolve.resolve_registered_binary("topfd") == TOOL_SPECS["topfd"].default_binary

    stages = make_stages(
        fasta_path=tmp_path / "db.fasta",
        msalign_path=None,
        mzml_path=tmp_path / "in.mzML",
        work_root=tmp_path,
        scratch=ScratchPad(tmp_path, "r-missing"),
        mode="joint",
    )
    exec_stage = stages[4]
    assert exec_stage.runner._binary == TOOL_SPECS["toppic"].default_binary
    assert exec_stage.topfd_runner is not None
    assert exec_stage.topfd_runner._binary == TOOL_SPECS["topfd"].default_binary

    from topdown_agent.platform_layer import proc

    empty_env = {"PATH": ""}
    direct_runner = SubprocessToppicRunner(binary="toppic", env=empty_env)
    with pytest.raises(proc.SpawnFailed) as direct_exc:
        direct_runner.run(["toppic", "--help"], cwd=tmp_path, timeout=5)

    registry_runner = SubprocessToppicRunner(tool_id="toppic", env=empty_env)
    with pytest.raises(proc.SpawnFailed) as reg_exc:
        registry_runner.run(["toppic", "--help"], cwd=tmp_path, timeout=5)

    assert type(reg_exc.value) is type(direct_exc.value)
    assert str(reg_exc.value) == str(direct_exc.value)


def test_user_tool_without_tuning_yml_locks_default_path_param_names() -> None:
    path_names = (
        "filelist",
        "contact_info",
        "glycodatabase",
        "add_sequences",
        "combined_protein",
        "annotation_by_group",
    )
    param_defs = {
        "tol_ppm": ParamDef(name="tol_ppm", type="float", default=10.0, min_value=1.0, max_value=50.0),
        "filelist": ParamDef(name="filelist", type="str", default=""),
        "contact_info": ParamDef(name="contact_info", type="str", default=""),
        "glycodatabase": ParamDef(name="glycodatabase", type="str", default=""),
        "add_sequences": ParamDef(name="add_sequences", type="str", default=""),
        "combined_protein": ParamDef(name="combined_protein", type="str", default=""),
        "annotation_by_group": ParamDef(name="annotation_by_group", type="str_list", default=[]),
    }
    user_spec = ToolSpec(
        name="custom-user-tool",
        default_binary="custom-user-tool",
        version="1.0.0",
        supported_input_extensions=(".mzML",),
        param_defs=param_defs,
        expected_output_patterns=("*.tsv",),
        build_command=lambda _p, _i, _o: ["custom-user-tool"],
        origin="user",
        pack=None,
    )
    adapter = RegistryToolAdapter(specs={"custom-user-tool": user_spec})
    pipe = PipelineSpec("user-pipe", (PipelineStepSpec(step_id="s1", tool_name="custom-user-tool"),))
    by_name = {a.name: a for a in adapter.discover_axes(pipe)}

    assert by_name["tol_ppm"].locked is False
    for pname in path_names:
        assert pname in _spec_path_like_params(user_spec)
        assert pname in _spec_non_tunable_params(user_spec)
        assert by_name[pname].locked is True, f"{pname} must remain locked without tuning.yml"

    with pytest.raises(ParameterValidationError, match="locked"):
        adapter.validate_params("custom-user-tool", {"glycodatabase": "/etc/passwd"})
    with pytest.raises(ParameterValidationError, match="locked"):
        adapter.validate_params("custom-user-tool", {"annotation_by_group": ["g1=/etc/passwd"]})

"""Fix 1 red/green tests: static binding integrity & invocation disambiguation."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from tests.helpers.state import make_job_store
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.approval import build_run_workflow_approval
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.agent.tools.toolpack import check_draft
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import executors, registry, toolpacks, user_packs
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.workspace import Workspace


def _write_suite(
    root: Path,
    name: str,
    manifest: dict,
    files: dict[str, str] | None = None,
) -> Path:
    return write_pack_from_legacy(root, {**manifest, "name": name}, suite=name, tool_files=files)


def _write_pack(
    root: Path,
    name: str,
    manifest: dict,
    files: dict[str, str] | None = None,
) -> Path:
    suite_dir = write_pack_from_legacy(
        root / "suites", {**manifest, "name": name}, suite=name, tool_files=files, fill_empty_params=False,
    )
    return suite_dir / "tools" / name


def _load_pack(tool_dir: Path, *, origin: str = "user", strict: bool = False):
    suite_dir = tool_dir.parents[1]
    specs = pack_loader.load_suite(suite_dir, origin=origin, strict=strict)
    spec = next(iter(specs.values()))
    return spec.name, spec, tuple(n for n, p in spec.param_defs.items() if p.primary)


def _kv_manifest(name: str = "range-tool", *, params: list[dict], fields: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "1.0",
        "label": "Range Tool",
        "summary": "generic synthetic test tool",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt"],
        "expected_output_patterns": ["*.out"],
        "params": params,
        "command": {
            "param_style": "gnu",
            "inputs": [{"role": "items", "extensions": [".txt"], "config_only": True}],
            "output": {"name": "{stem}.out", "flag": "-o"},
            "config": {
                "filename": "tool.cfg",
                "format": "keyvalue",
                "template": "tool.cfg",
                "flag": "-c",
                "fields": fields,
            },
        },
    }


KV_TEMPLATE = (
    "input_path = \n"
    "bound_low = -20.0   # lower bound\n"
    "bound_high = 20.0   # upper bound\n"
    "shared_a = 0.0\n"
    "shared_b = 0.0\n"
)


# ── 1a: bound-collapse & duplicate params: ───────────────────────────────────


def test_1a_shared_param_collapsing_distinct_kv_bounds_is_refused(tmp_path: Path) -> None:
    manifest = _kv_manifest(
        params=[{"name": "tol", "type": "float", "default": 20.0, "primary": True,
                 "description": "window"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "bound_low", "from": "param:tol"},
            {"key": "bound_high", "from": "param:tol"},
        ],
    )
    pack_dir = _write_pack(tmp_path, "range-tool", manifest, {"tool.cfg": KV_TEMPLATE})
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks(
            "config_file", pack_dir, "range-tool", manifest["command"], validate=True,
        )
    msg = str(exc.value)
    assert "tol" in msg
    assert "bound_low" in msg and "bound_high" in msg
    assert "-20.0" in msg and "20.0" in msg


def test_1a_shared_param_collapsing_distinct_json_bounds_is_refused(tmp_path: Path) -> None:
    manifest = _kv_manifest(
        name="json-range-tool",
        params=[{"name": "win", "type": "float", "default": 10.0, "primary": True,
                 "description": "window"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "limits.min", "from": "param:win"},
            {"key": "limits.max", "from": "param:win"},
        ],
    )
    manifest["command"]["config"]["format"] = "json"
    manifest["command"]["config"]["filename"] = "tool.json"
    manifest["command"]["config"]["template"] = "tool.json"
    tpl = json.dumps({"input_path": "", "limits": {"min": -5, "max": 5}})
    pack_dir = _write_pack(tmp_path, "json-range-tool", manifest, {"tool.json": tpl})
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks(
            "config_file", pack_dir, "json-range-tool", manifest["command"], validate=True,
        )
    msg = str(exc.value)
    assert "win" in msg
    assert "limits.min" in msg and "limits.max" in msg


def test_1a_duplicate_param_inside_params_list_is_refused(tmp_path: Path) -> None:
    manifest = _kv_manifest(
        name="pair-tool",
        params=[{"name": "tol", "type": "float", "default": 20.0, "primary": True,
                 "description": "window"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "window", "from": "params:tol,tol"},
        ],
    )
    manifest["command"]["config"]["format"] = "json"
    manifest["command"]["config"]["filename"] = "tool.json"
    manifest["command"]["config"].pop("template")
    pack_dir = _write_pack(tmp_path, "pair-tool", manifest)
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks(
            "config_file", pack_dir, "pair-tool", manifest["command"], validate=True,
        )
    msg = str(exc.value)
    assert "tol" in msg and "window" in msg
    assert "allow_shared_param" in msg


def test_1a_p2_1_params_array_equal_template_and_opt_in_allowed(tmp_path: Path) -> None:
    base = _kv_manifest(
        name="pair-eq-tpl",
        params=[{"name": "tol", "type": "float", "default": 15.0, "primary": True,
                 "description": "sym window"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "window", "from": "params:tol,tol"},
        ],
    )
    base["command"]["config"]["format"] = "json"
    base["command"]["config"]["filename"] = "tool.json"
    base["command"]["config"]["template"] = "tool.json"
    d_eq = _write_pack(
        tmp_path, "pair-eq-tpl", base,
        {"tool.json": json.dumps({"input_path": "", "window": [15.0, 15.0]})},
    )
    assert executors.build_callbacks(
        "config_file", d_eq, "pair-eq-tpl", base["command"], validate=True,
    )

    d_diff = _write_pack(
        tmp_path, "pair-diff-tpl", base,
        {"tool.json": json.dumps({"input_path": "", "window": [-15.0, 15.0]})},
    )
    with pytest.raises(DeclarationError, match="tol.*allow_shared_param|allow_shared_param.*tol"):
        executors.build_callbacks(
            "config_file", d_diff, "pair-diff-tpl", base["command"], validate=True,
        )

    opt_in = _kv_manifest(
        name="pair-opt-in",
        params=[{"name": "tol", "type": "float", "default": 15.0, "primary": True,
                 "description": "sym window"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "window", "from": "params:tol,tol", "allow_shared_param": True},
        ],
    )
    opt_in["command"]["config"]["format"] = "json"
    opt_in["command"]["config"]["filename"] = "tool.json"
    opt_in["command"]["config"].pop("template")
    d_opt = _write_pack(tmp_path, "pair-opt-in", opt_in)
    assert executors.build_callbacks(
        "config_file", d_opt, "pair-opt-in", opt_in["command"], validate=True,
    )


def test_1a_separate_bounds_and_identical_or_opted_in_shared_params_pass(tmp_path: Path) -> None:
    split_manifest = _kv_manifest(
        name="split-range",
        params=[
            {"name": "tol_lo", "type": "float", "default": -20.0, "primary": True, "description": "lo"},
            {"name": "tol_hi", "type": "float", "default": 20.0, "primary": True, "description": "hi"},
        ],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "bound_low", "from": "param:tol_lo"},
            {"key": "bound_high", "from": "param:tol_hi"},
        ],
    )
    equal_manifest = _kv_manifest(
        name="equal-defaults",
        params=[{"name": "pad", "type": "float", "default": 0.0, "primary": True, "description": "pad"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "shared_a", "from": "param:pad"},
            {"key": "shared_b", "from": "param:pad"},
        ],
    )
    opt_in_manifest = _kv_manifest(
        name="opt-in-shared",
        params=[{"name": "sym", "type": "float", "default": 10.0, "primary": True, "description": "sym"}],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "bound_low", "from": "param:sym", "allow_shared_param": True},
            {"key": "bound_high", "from": "param:sym", "allow_shared_param": True},
        ],
    )
    for m in (split_manifest, equal_manifest, opt_in_manifest):
        d = _write_pack(tmp_path, m["name"], m, {"tool.cfg": KV_TEMPLATE})
        assert executors.build_callbacks(
            "config_file", d, m["name"], m["command"], validate=True,
        )


# ── 1b: adjacent duplicate switch & repeated binding in steps ────────────────


@pytest.mark.parametrize("bad_pair", [
    ["const:-k", "flag:-k=int:kval"],
    ["const:-k", "opt:-k=int:kval"],
])
def test_1b_steps_adjacent_const_and_switch_piece_is_refused(bad_pair: list[str]) -> None:
    adapter = {
        "kind": "steps",
        "inputs": {"items": {"suffixes": [".txt"]}},
        "steps": [{"args": ["binary", "input:items", *bad_pair, "output_dir"]}],
    }
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks("steps", None, "pipe-tool", adapter, validate=True)
    msg = str(exc.value)
    assert "steps[0]" in msg
    assert bad_pair[0] in msg and bad_pair[1] in msg


def test_1b_p2_2_steps_counting_const_and_switch_is_allowed() -> None:
    adapter = {
        "kind": "steps",
        "inputs": {"items": {"suffixes": [".txt"]}},
        "steps": [{"args": [
            "binary", "input:items", "const:-v", "switch:-v=debug", "output_dir",
        ]}],
    }
    assert executors.build_callbacks("steps", None, "count-flag-tool", adapter, validate=True)


def test_1b_steps_duplicate_switch_param_in_single_step_is_refused() -> None:
    adapter = {
        "kind": "steps",
        "inputs": {"items": {"suffixes": [".txt"]}},
        "steps": [{"args": ["binary", "flag:-k=int:kval", "opt:-k=int:kval", "input:items"]}],
    }
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks("steps", None, "dup-step", adapter, validate=True)
    msg = str(exc.value)
    assert "steps[0]" in msg and "kval" in msg and "-k" in msg


def test_1b_steps_manual_const_with_param_and_cross_step_switches_pass() -> None:
    single = {
        "kind": "steps",
        "inputs": {"items": {"suffixes": [".txt"]}},
        "steps": [{"args": ["binary", "const:-k", "param:kval", "const:--mode", "input:items"]}],
    }
    chained = {
        "kind": "steps",
        "inputs": {"items": {"suffixes": [".txt"]}},
        "steps": [
            {"args": ["binary", "flag:-t=int:threads", "input:items"]},
            {"args": ["binary", "flag:-t=int:threads", "output_dir"]},
        ],
        "chain": "bash",
    }
    assert executors.build_callbacks("steps", None, "manual-pair", single, validate=True)
    assert executors.build_callbacks("steps", None, "chained-steps", chained, validate=True)


# ── 1c: dangling params / inputs & config_only unbound slot ──────────────────


def test_1c_config_only_input_never_referenced_in_fields_is_refused(tmp_path: Path) -> None:
    cmd = {
        "inputs": [
            {"role": "spectra", "extensions": [".txt"]},
            {"role": "aux", "extensions": [".dat"], "config_only": True},
        ],
        "output": {"name": "{stem}.out", "flag": "-o"},
        "config": {
            "filename": "tool.cfg",
            "format": "json",
            "fields": [{"key": "inp", "from": "input:spectra"}],
        },
    }
    with pytest.raises(DeclarationError) as exc:
        executors.build_callbacks("config_file", tmp_path, "unbound-slot", cmd, validate=True)
    assert "aux" in str(exc.value)


def _dangling_steps_manifest(name: str = "dangling-step-draft") -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "1.0",
        "label": "Dangling Step",
        "summary": "draft with unused param and input",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt", ".dat"],
        "expected_output_patterns": ["*.out"],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "used"},
            {"name": "ghost_param", "type": "int", "default": 5, "primary": False, "description": "unused"},
        ],
        "adapter": {
            "kind": "steps",
            "inputs": {
                "primary": {"suffixes": [".txt"]},
                "ghost_input": {"suffixes": [".dat"], "required": False},
            },
            "steps": [{"args": ["binary", "flag:-t=int:threads", "input:primary", "output_dir"]}],
        },
    }


def _clean_steps_manifest(name: str = "clean-step-draft") -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "1.0",
        "label": "Clean Step",
        "summary": "draft with every param and input wired",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt", ".dat"],
        "expected_output_patterns": ["*.out"],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "threads"},
            {"name": "limit", "type": "int", "default": 10, "primary": False, "description": "limit"},
            {"name": "flag_v", "type": "bool", "default": False, "primary": False, "description": "v"},
        ],
        "adapter": {
            "kind": "steps",
            "inputs": {
                "primary": {"suffixes": [".txt"]},
                "aux": {"suffixes": [".dat"], "required": False},
            },
            "prepare": [{"stage": "aux"}],
            "steps": [{"args": [
                "binary", "flag:-t=int:threads", "opt:-l=int:limit",
                "switch:-v=flag_v", "input:primary", "output_dir",
            ]}],
        },
    }


def test_1c_dangling_declarations_helper_and_load_toolpack_flag(tmp_path: Path) -> None:
    bad_dir = _write_pack(tmp_path, "dangling-step-draft", _dangling_steps_manifest())
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load_pack(bad_dir, strict=True)
    msg = str(exc.value)
    assert "ghost_param" in msg and "ghost_input" in msg

    cmd_bad = _kv_manifest(
        name="dangling-cmd-draft",
        params=[
            {"name": "used_p", "type": "float", "default": 1.0, "primary": True, "description": "used"},
            {"name": "dead_p", "type": "float", "default": 2.0, "primary": False, "description": "dead"},
        ],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "shared_a", "from": "param:used_p"},
        ],
    )
    cmd_bad_dir = _write_pack(tmp_path, "dangling-cmd-draft", cmd_bad, {"tool.cfg": KV_TEMPLATE})
    with pytest.raises(toolpacks.ToolpackError) as exc2:
        _load_pack(cmd_bad_dir, strict=True)
    assert "dead_p" in str(exc2.value)

    good_dir = _write_pack(tmp_path, "clean-step-draft", _clean_steps_manifest())
    assert _load_pack(good_dir, strict=True)


def test_deprecated_param_exempt_from_dangling_declarations_and_emits_no_argv(tmp_path: Path) -> None:
    """A param marked deprecated: true needs no argv/steps binding and emits no tokens; others still fail."""
    dep_manifest = _clean_steps_manifest("deprecated-step-draft")
    dep_manifest["params"].append({
        "name": "legacy_flag",
        "type": "bool",
        "default": False,
        "deprecated": True,
        "description": "Deprecated no-op kept for graph compatibility",
    })
    assert toolpacks.dangling_declarations(tmp_path / "m.yaml", dep_manifest) == ([], [])
    dep_dir = _write_pack(tmp_path, "deprecated-step-draft", dep_manifest)
    _, spec, _ = _load_pack(dep_dir, strict=True)
    inp = tmp_path / "in.txt"
    inp.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    base_argv = spec.build_command({"binary_path": "/bin/tool", "threads": 2}, (inp,), out)
    with_dep = spec.build_command({"binary_path": "/bin/tool", "threads": 2, "legacy_flag": True}, (inp,), out)
    assert with_dep == base_argv

    dep_manifest["params"][-1]["deprecated"] = False
    assert toolpacks.dangling_declarations(tmp_path / "m.yaml", dep_manifest) == (["legacy_flag"], [])


@pytest.mark.asyncio
async def test_1c_find_tools_and_register_toolpack_refuse_dangling_workspace_draft(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    bad_dir = _write_suite(ws / ".msryzen" / "toolpacks", "dangling-step-draft", _dangling_steps_manifest())
    good_dir = _write_suite(ws / ".msryzen" / "toolpacks", "clean-step-draft", _clean_steps_manifest())

    adapter = SimpleNamespace(
        _workspace_root=ws,
        _svc=SimpleNamespace(locate=lambda spec: (spec.default_binary, spec.launcher)),
        get_workspace_for_thread=AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        list_workflow_templates=lambda **kw: [],
    )
    (find_tools,) = build_find_tools(adapter)
    cfg = {"configurable": {"thread_id": "t-val"}}

    searched = json.loads(await find_tools.ainvoke({"op": "search", "query": "step-draft"}, cfg))
    listed = {t["name"] for t in searched["data"]["tools"]}
    invalid = {it["name"]: it["reason"] for it in searched["data"].get("invalid", [])}
    assert "clean-step-draft" in listed
    assert "dangling-step-draft" not in listed
    assert "dangling-step-draft" in invalid
    assert "ghost_param" in invalid["dangling-step-draft"]
    assert "ghost_input" in invalid["dangling-step-draft"]

    described = json.loads(await find_tools.ainvoke(
        {"op": "describe", "tool": "dangling-step-draft"}, cfg))
    assert described["ok"] is False
    assert "ghost_param" in described["message"]

    refused = await check_draft(adapter, cfg, str(bad_dir))
    assert isinstance(refused, dict) and refused["ok"] is False
    assert refused["error_code"] == "TOOLPACK_INVALID"
    joined = "\n".join(refused["data"]["errors"])
    assert "ghost_param" in joined and "ghost_input" in joined

    ok_res = await check_draft(adapter, cfg, str(good_dir))
    assert isinstance(ok_res, tuple) and ok_res[0] == good_dir.resolve()


def test_user_packs_inspect_reports_path_and_dangling_errors_together(tmp_path: Path) -> None:
    ws_draft = _write_suite(tmp_path / "drafts", "draft-with-path-and-dangling", {
        **_dangling_steps_manifest("draft-with-path-and-dangling"),
    })
    # Point default_binary into the draft directory so _absolute_path_problems fires.
    manifest = {
        **_dangling_steps_manifest("draft-with-path-and-dangling"),
        "default_binary": str((ws_draft / "tools" / "draft-with-path-and-dangling" / "bin" / "tool").resolve()),
    }
    ws_draft = _write_suite(tmp_path / "drafts", "draft-with-path-and-dangling", manifest)
    inspected = user_packs.inspect(
        str(ws_draft),
        lambda spec: (spec.default_binary, spec.launcher),
        root=tmp_path / "reg",
    )
    assert inspected.report["ok"] is False
    assert any("default_binary" in err for err in inspected.errors_en)
    assert any("ghost_param" in e for e in inspected.errors_en)   # an error, as in the draft check


# ── invocation disambiguation ────────────────────────────────────────────────


def test_invocation_formats_steps_switch_opt_flag_readably(tmp_path: Path) -> None:
    manifest = {
        "schema_version": 1,
        "name": "inv-tool",
        "version": "1.0",
        "label": "Inv Tool",
        "summary": "checks readable invocation",
        "family": ["utility"],
        "default_binary": "python3",
        "supported_input_extensions": [".txt"],
        "expected_output_patterns": ["*.out"],
        "params": [
            {"name": "max_k", "type": "int", "default": 5, "primary": True, "description": "k"},
            {"name": "threads", "type": "int", "default": 2, "primary": False, "description": "t"},
            {"name": "verbose", "type": "bool", "default": False, "primary": False, "description": "v"},
        ],
        "adapter": {
            "kind": "steps",
            "inputs": {"items": {"suffixes": [".txt"]}},
            "steps": [{"args": [
                "binary", "script:scripts/run.py", "flag:-k=int:max_k",
                "opt:-t=int:threads", "switch:-v=verbose", "input:items", "output_dir",
            ]}],
        },
    }
    d = _write_pack(tmp_path, "inv-tool", manifest, {"scripts/run.py": "pass\n"})
    _, spec, _ = _load_pack(d)
    assert spec.invocation[:2] == ("python3", "script:scripts/run.py")
    assert spec.invocation[2:] == (
        "-k <max_k:int>",
        "[-t <threads:int>]",
        "[-v?verbose]",
        "input:items",
        "output_dir",
    )


# ── P1-1: implicit sidecars & registered/execution path equivalence ───────────


def test_1c_p1_1_implicit_sidecars_not_flagged_as_dangling(tmp_path: Path) -> None:
    cmd_stage_all = {
        "schema_version": 1,
        "name": "sidecar-all",
        "version": "1.0",
        "label": "Sidecar All",
        "summary": "stages sidecar files without naming them on CLI or config",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt", ".idx"],
        "expected_output_patterns": ["*.out"],
        "copy_reason": "writes_beside_inputs",
        "params": [{"name": "threads", "type": "int", "default": 2, "primary": True, "description": "t"}],
        "command": {
            "param_style": "gnu",
            "inputs": [
                {"role": "primary", "extensions": [".txt"], "config_only": True},
                {"role": "index_sidecar", "extensions": [".idx"], "config_only": True},
            ],
            "output": {"name": "{stem}.out", "flag": "-o"},
            "config": {
                "filename": "tool.cfg",
                "format": "json",
                "fields": [
                    {"key": "inp", "from": "input:primary"},
                    {"key": "threads", "from": "param:threads"},
                ],
            },
        },
    }
    d1 = _write_pack(tmp_path, "sidecar-all", cmd_stage_all)
    assert toolpacks.dangling_declarations(d1 / "manifest.yaml", cmd_stage_all) == ([], [])
    assert _load_pack(d1, strict=True)

    cmd_stage_as = {
        **cmd_stage_all,
        "name": "sidecar-as",
    }
    cmd_stage_as.pop("copy_reason")
    cmd_stage_as["inputs"] = [
        {"role": "primary", "extensions": [".txt"]},
        {"role": "index_sidecar", "extensions": [".idx"], "stage_as": "input.idx"},
    ]
    d2 = _write_pack(tmp_path, "sidecar-as", cmd_stage_as)
    assert toolpacks.dangling_declarations(d2 / "manifest.yaml", cmd_stage_as) == ([], [])
    assert _load_pack(d2, strict=True)

    cmd_staged_idx = {
        **cmd_stage_all,
        "name": "sidecar-idx",
    }
    cmd_staged_idx.pop("copy_reason")
    cmd_staged_idx["staged_input_indexes"] = [0, 1]
    d3 = _write_pack(tmp_path, "sidecar-idx", cmd_staged_idx)
    assert toolpacks.dangling_declarations(d3 / "manifest.yaml", cmd_staged_idx) == ([], [])
    assert _load_pack(d3, strict=True)

    steps_sidecar = {
        "schema_version": 1,
        "name": "steps-sidecar",
        "version": "1.0",
        "label": "Steps Sidecar",
        "summary": "steps pack with writes_beside_inputs",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt", ".idx"],
        "expected_output_patterns": ["*.out"],
        "copy_reason": "writes_beside_inputs",
        "params": [{"name": "threads", "type": "int", "default": 2, "primary": True, "description": "t"}],
        "adapter": {
            "kind": "steps",
            "inputs": {
                "primary": {"suffixes": [".txt"]},
                "lib": {"suffixes": [".idx"], "required": False},
            },
            "steps": [{"args": ["binary", "flag:-t=int:threads", "input:primary", "output_dir"]}],
        },
    }
    d4 = _write_pack(tmp_path, "steps-sidecar", steps_sidecar)
    assert toolpacks.dangling_declarations(d4 / "manifest.yaml", steps_sidecar) == ([], [])
    assert _load_pack(d4, strict=True)

    steps_staged_idx = {
        **steps_sidecar,
        "name": "steps-staged-idx",
    }
    steps_staged_idx.pop("copy_reason")
    steps_staged_idx["staged_input_indexes"] = [1]
    d4b = _write_pack(tmp_path, "steps-staged-idx", steps_staged_idx)
    assert toolpacks.dangling_declarations(d4b / "manifest.yaml", steps_staged_idx) == ([], [])
    assert _load_pack(d4b, strict=True)

    # Non-staged unreferenced input still caught even with staged neighbor
    truly_dangling = {
        **steps_staged_idx,
        "name": "still-dangling",
        "supported_input_extensions": [".txt", ".idx", ".bin"],
        "adapter": {
            "kind": "steps",
            "inputs": {
                "primary": {"suffixes": [".txt"]},
                "lib": {"suffixes": [".idx"], "required": False},
                "orphan_in": {"suffixes": [".bin"], "required": False},
            },
            "steps": [{"args": ["binary", "flag:-t=int:threads", "input:primary", "output_dir"]}],
        },
    }
    d5 = _write_pack(tmp_path, "still-dangling", truly_dangling)
    assert toolpacks.dangling_declarations(d5 / "manifest.yaml", truly_dangling) == ([], ["orphan_in"])


def test_p1_1_registered_and_execution_paths_skip_new_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registered user toolpacks and default executor loading behave identically to baseline."""
    legacy_kv = _kv_manifest(
        name="legacy-user-kv",
        params=[
            {"name": "tol", "type": "float", "default": 20.0, "primary": True, "description": "tol"},
            {"name": "legacy_unused", "type": "int", "default": 1, "primary": False, "description": "old"},
        ],
        fields=[
            {"key": "input_path", "from": "input:items"},
            {"key": "bound_low", "from": "param:tol"},
            {"key": "bound_high", "from": "param:tol"},
        ],
    )
    legacy_steps = {
        "schema_version": 1,
        "name": "legacy-user-steps",
        "version": "1.0",
        "label": "Legacy Steps",
        "summary": "registered pack with legacy duplicate flag",
        "family": ["utility"],
        "default_binary": "/bin/true",
        "supported_input_extensions": [".txt"],
        "expected_output_patterns": ["*.out"],
        "params": [
            {"name": "kval", "type": "int", "default": 3, "primary": True, "description": "k"},
            {"name": "unused_p", "type": "int", "default": 1, "primary": False, "description": "unused"},
        ],
        "adapter": {
            "kind": "steps",
            "inputs": {"items": {"suffixes": [".txt"]}},
            "steps": [{"args": ["binary", "input:items", "const:-k", "flag:-k=int:kval", "output_dir"]}],
        },
    }
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    reg_root = tmp_path / ".msryzen/state/registry" / "toolpacks"
    d_kv = _write_suite(reg_root, "legacy-user-kv", legacy_kv, {"tool.cfg": KV_TEMPLATE})
    d_st = _write_suite(reg_root, "legacy-user-steps", legacy_steps)

    # Registered loading & default executor callbacks do NOT reject legacy packs.
    assert pack_loader.load_suite(d_kv, origin="user", strict=False)
    assert pack_loader.load_suite(d_st, origin="user", strict=False)
    assert executors.build_callbacks(
        "config_file", d_kv / "tools" / "legacy-user-kv", "legacy-user-kv", legacy_kv["command"],
    )
    assert executors.build_callbacks("steps", None, "legacy-user-steps", legacy_steps["adapter"])

    reg_view = registry.view(None)
    assert "legacy-user-kv" in reg_view.tools and "legacy-user-kv" not in reg_view.invalid
    assert "legacy-user-steps" in reg_view.tools and "legacy-user-steps" not in reg_view.invalid

    # Draft / registration inspection DOES catch them.
    locate = lambda spec: (spec.default_binary, getattr(spec, "launcher", None))
    assert user_packs.inspect(str(d_kv), locate).report["ok"] is False
    assert user_packs.inspect(str(d_st), locate).report["ok"] is False
    with pytest.raises(toolpacks.ToolpackError):
        pack_loader.load_suite(d_kv, origin="user", strict=True)
    with pytest.raises(toolpacks.ToolpackError):
        pack_loader.load_suite(d_st, origin="user", strict=True)


# ── P2-3: consistent workspace draft validation across agent/runtime entrypoints


class _DummySvc:
    async def submit(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec) -> tuple[str, str | None]:
        return spec.default_binary, getattr(spec, "launcher", None)


@pytest.mark.asyncio
async def test_p2_3_workspace_draft_validation_consistent_across_entrypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    _write_suite(ws / ".msryzen" / "toolpacks", "dangling-step-draft", _dangling_steps_manifest())
    _write_suite(ws / ".msryzen" / "toolpacks", "mutating-step-draft",
                 _clean_steps_manifest("mutating-step-draft"))

    store = await make_job_store(ws)
    try:
        jm = JobManager(service=_DummySvc(), workspace_root=ws, store=store, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _DummySvc(), ws)
        monkeypatch.setattr(
            adapter, "get_workspace_for_thread",
            AsyncMock(return_value=Workspace(workspace_root=str(ws))),
        )
        tools = {t.name: t for t in build_agent_tools(adapter)}
        cfg = {"configurable": {"thread_id": "t-p2-3"}}

        # 1. registry.draft_view marks invalid draft consistently
        draft = registry.draft_view(ws)
        assert "dangling-step-draft" not in draft.tools
        assert "dangling-step-draft" in draft.invalid

        # 2. edit_workflow refuses adding invalid draft with specific validation reason
        bad_add = json.loads(await tools["edit_workflow"].ainvoke({
            "ops": [{"op": "add_step", "step_id": "s1", "tool": "dangling-step-draft"}],
        }, cfg))
        assert bad_add["ok"] is False
        assert "ghost_param" in bad_add["message"] or "ghost_input" in bad_add["message"]

        # 3. Create valid tab first, then mutate draft on disk to inject a dangling declaration
        good_add = json.loads(await tools["edit_workflow"].ainvoke({
            "ops": [{"op": "add_step", "step_id": "s1", "tool": "mutating-step-draft"}],
        }, cfg))
        assert good_add["ok"] is True
        tab_id = good_add["data"]["tab_id"]

        bad_mut = _dangling_steps_manifest("mutating-step-draft")
        _write_suite(ws / ".msryzen" / "toolpacks", "mutating-step-draft", bad_mut)

        # 4. Approval preflight & run_workflow / plan_run refuse the now-invalid draft
        pending, err = await build_run_workflow_approval(
            adapter, {"action": "start", "tab_id": tab_id, "scope": "all"}, "t-p2-3", "tc-1",
        )
        assert pending is None and err is not None
        assert "ghost_param" in json.dumps(err)

        ran = json.loads(await tools["run_workflow"].ainvoke(
            {"action": "start", "tab_id": tab_id, "scope": "all", "wait": True}, cfg,
        ))
        assert ran["ok"] is False
        assert "ghost_param" in json.dumps(ran)
    finally:
        await store.close()


def test_steps_pack_credits_preflight_referenced_params_in_strict_load(tmp_path: Path) -> None:
    """Params consumed only by pack input checks/rules (e.g. sample_param) are not dangling."""
    suite_dir = tmp_path / "preflight-suite" / "1.0.0"
    tdir = suite_dir / "tools" / "preflight-tool"
    tdir.mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump({
            "pack_schema": 1,
            "id": "preflight-suite",
            "version": "1.0.0",
            "pack_rev": 1,
            "license": {"spdx": "MIT", "redistributable": True},
            "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
            "requires_types": ["_formats>=1"],
        }, sort_keys=False),
        encoding="utf-8",
    )
    meta = {
        "id": "preflight-tool",
        "label": "Preflight Tool",
        "summary": "Steps pack with preflight-only param",
        "family": ["top-down", "search-engine"],
        "binary": {"program": "tool"},
        "supported_input_extensions": [".msalign"],
        "inputs": [{
            "role": "spectra",
            "type": "msalign.ms2",
            "extensions": [".msalign"],
            "checks": [{"id": "msalign.ion_blocks", "sample_param": "sample_blocks"}],
        }],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 2, "core": True},
            {"name": "sample_blocks", "type": "int", "default": 10},
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"spectra": {"suffixes": [".msalign"], "required": True}},
                "steps": [{"args": ["binary", "flag:-u=int:threads", "input:spectra"]}],
                "chain": "none",
            },
        },
    }
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    loaded = pack_loader.load_builtin(tmp_path, platform="linux-64")
    assert "preflight-tool" in loaded

    # Unreferenced params still fail strict dangling checks.
    meta["params"].append({"name": "truly_unused", "type": "int", "default": 1})
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    with pytest.raises(toolpacks.ToolpackError, match="truly_unused"):
        pack_loader.load_builtin(tmp_path, platform="linux-64")


def test_steps_pack_rejects_param_referenced_only_in_constraints_or_input_rules(tmp_path: Path) -> None:
    """Params mentioned only in param_rules or input_rules (not run.steps) must remain dangling."""
    suite_dir = tmp_path / "constraint-suite" / "1.0.0"
    tdir = suite_dir / "tools" / "constraint-tool"
    tdir.mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump({
            "pack_schema": 1,
            "id": "constraint-suite",
            "version": "1.0.0",
            "pack_rev": 1,
            "license": {"spdx": "MIT", "redistributable": True},
            "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
            "requires_types": ["_formats>=1"],
        }, sort_keys=False),
        encoding="utf-8",
    )
    meta = {
        "id": "constraint-tool",
        "label": "Constraint Tool",
        "summary": "Steps pack with param only in param_rules",
        "family": ["top-down", "search-engine"],
        "binary": {"program": "tool"},
        "supported_input_extensions": [".msalign"],
        "inputs": [{
            "role": "spectra",
            "type": "msalign.ms2",
            "extensions": [".msalign"],
            "checks": [{"id": "msalign.ion_blocks", "sample_param": "sample_blocks"}],
        }],
        "input_rules": {
            "sibling_files": [{
                "from_role": "spectra",
                "suffix": ".feature",
                "when": {"no_feat": False},
            }],
            "ptm_params": [{"params": ["fixed_mod"]}],
        },
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 2, "core": True},
            {"name": "sample_blocks", "type": "int", "default": 10},
            {"name": "tol", "type": "float"},
            {"name": "no_feat", "type": "bool", "default": False},
            {"name": "fixed_mod", "type": "str", "file_format": "ptm_table"},
        ],
        "param_rules": {
            "constraints": [{
                "param": "tol",
                "in": [5.0, 10.0, 15.0],
                "code": "BAD_TOL",
                "message": "bad tol {tol}",
            }],
        },
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"spectra": {"suffixes": [".msalign"], "required": True}},
                "steps": [{"args": ["binary", "flag:-u=int:threads", "input:spectra"]}],
                "chain": "none",
            },
        },
    }
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    with pytest.raises(toolpacks.ToolpackError) as exc:
        pack_loader.load_builtin(tmp_path, platform="linux-64")
    msg = str(exc.value)
    assert "tol" in msg and "no_feat" in msg and "fixed_mod" in msg
    assert "sample_blocks" not in msg

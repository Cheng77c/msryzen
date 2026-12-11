"""Synthetic-pack tests for MJ steps completion (J1-J6) and hooks input_rules exemption."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks, hookkit, limits, roots, staging, stepplan, toolsandbox
from topdown_agent.service.models import InputError, ParamError, ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.toolpacks import ToolpackError

PY = sys.executable
GIB = 1024**3


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _synth_meta(
    tool_id: str,
    *,
    steps_decl: dict[str, Any] | None = None,
    params: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]] | None = None,
    binary: dict[str, Any] | None = None,
    requires: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    input_rules: dict[str, Any] | None = None,
    supported_exts: list[str] | None = None,
    run: dict[str, Any] | None = None,
    hooks: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for MJ mechanism tests",
        "family": ["convert"],
        "binary": binary or {"program": tool_id},
        "supported_input_extensions": supported_exts or [".dat"],
        "inputs": inputs,
        "outputs": outputs or [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params,
        "run": run or {"form": "steps", "kind": "steps", "steps": steps_decl or {}},
    }
    if requires is not None:
        meta["requires"] = requires
    if resources is not None:
        meta["resources"] = resources
    if input_rules is not None:
        meta["input_rules"] = input_rules
    if hooks is not None:
        meta["hooks"] = hooks
    if extra is not None:
        meta["extra"] = extra
    return meta


def _load_synth(
    tmp_path: Path,
    tool_id: str,
    meta_doc: dict[str, Any],
    *,
    suite_extra: dict[str, Any] | None = None,
    hooks_py: str | None = None,
    origin: str = "builtin",
) -> Any:
    suite_dir = tmp_path / "packs" / f"{tool_id}-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc: dict[str, Any] = {
        "pack_schema": 1,
        "id": f"{tool_id}-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
        **(suite_extra or {}),
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    if hooks_py is not None:
        (tool_dir / "hooks.py").write_text(hooks_py, encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64")[tool_id]


@pytest.fixture
def _pin_host_mem(monkeypatch: pytest.MonkeyPatch) -> Any:
    limits._jvm_sections.cache_clear()
    limits._LEASES.clear()
    monkeypatch.setattr(limits, "discover_config_path", lambda: None)
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 10**13)
    monkeypatch.setattr(limits, "_leased_bytes", lambda: 0)
    yield
    limits._LEASES.clear()
    limits._jvm_sections.cache_clear()


# ── J1: launcher:default fallback ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("binary", "suite_extra", "expected_fallback"),
    [
        ({"under": {"root": "tools", "path": "app.jar"}, "launcher": "java"}, None, "java"),
        ({"under": {"root": "tools", "path": "app.jar"}, "java_launched": True}, None, "java"),
        ({"under": {"root": "tools", "path": "app.jar"}}, {"runtime": ["java>=21"]}, "java"),
        ({"under": {"root": "tools", "path": "app.dll"}}, {"runtime": ["dotnet>=8"]}, "dotnet"),
    ],
)
def test_j1_launcher_default_falls_back_to_declared_interpreter_and_prefers_launcher_path(
    tmp_path: Path,
    binary: dict[str, Any],
    suite_extra: dict[str, Any] | None,
    expected_fallback: str,
) -> None:
    meta = _synth_meta(
        "synth-j1",
        binary=binary,
        params=[{"name": "flag", "type": "bool", "default": True, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["launcher:default", "const:-jar", "binary", "flag:--on=bool_int:flag", "input:raw"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j1", meta, suite_extra=suite_extra)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"

    cmd_default = spec.build_command({"binary_path": "/opt/app.jar", "flag": True}, (raw,), out)
    assert cmd_default == [expected_fallback, "-jar", "/opt/app.jar", "--on", "1", str(raw)]

    cmd_override = spec.build_command(
        {"binary_path": "/opt/app.jar", "launcher_path": "/custom/jre/bin/java", "flag": False},
        (raw,),
        out,
    )
    assert cmd_override == ["/custom/jre/bin/java", "-jar", "/opt/app.jar", "--on", "0", str(raw)]


def test_j1_launcher_default_without_declared_interpreter_or_bad_target_fails_closed(tmp_path: Path) -> None:
    meta_missing = _synth_meta(
        "synth-j1-none",
        binary={"under": {"root": "tools", "path": "app.jar"}},
        params=[{"name": "threads", "type": "int", "default": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["launcher:default", "binary", "flag:-t=int:threads", "input:raw"]}],
            "chain": "none",
        },
    )
    with pytest.raises(ToolpackError, match="launcher:default"):
        _load_synth(tmp_path / "m", "synth-j1-none", meta_missing)

    meta_bad = _synth_meta(
        "synth-j1-bad",
        binary={"under": {"root": "tools", "path": "app.jar"}, "launcher": "java"},
        params=[{"name": "threads", "type": "int", "default": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["launcher:bogus", "binary", "flag:-t=int:threads", "input:raw"]}],
            "chain": "none",
        },
    )
    with pytest.raises(ToolpackError, match="launcher"):
        _load_synth(tmp_path / "b", "synth-j1-bad", meta_bad)


def test_j1_bash_rules_handles_launcher_default_piece(tmp_path: Path) -> None:
    from topdown_agent.agent.bash_platform_tools import build_platform_tool_rules

    meta = _synth_meta(
        "synth-j1-bash",
        binary={"under": {"root": "tools", "path": "engine-1.0.jar"}, "java_launched": True},
        params=[{"name": "threads", "type": "int", "default": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "launcher:default", "const:-cp", "binary",
                        "const:org.example.RunnerMain", "flag:-t=int:threads", "input:raw",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j1-bash", meta)
    rules = build_platform_tool_rules({"synth-j1-bash": spec}, justification="test")
    java_rule = next(r for r in rules if r["id"] == "platform-analysis-tool-java-class")
    assert "org.example.RunnerMain" in java_rule["pattern"][1]


# ── J2: join_pathsep, root_ref, and attached fallback_root_ref ───────────────


@pytest.mark.parametrize("sep", [":", ";"])
def test_j2_join_pathsep_and_attached_fallback_root_ref_cross_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sep: str,
) -> None:
    monkeypatch.setattr(os, "pathsep", sep)
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"suite_root": "/opt/suite"})
    meta = _synth_meta(
        "synth-j2",
        binary={"under": {"root": "suite_root", "path": "lib/main.jar"}, "java_launched": True},
        params=[
            {"name": "main_jar", "type": "file", "default": {"root": "suite_root", "path": "lib/main.jar"}},
            {"name": "dep_jar", "type": "file", "default": {"root": "suite_root", "path": "lib/dep.jar"}},
            {"name": "ext_dir", "type": "file", "default": {"root": "suite_root", "path": "ext/native"}, "core": True},
        ],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "launcher:default",
                        {
                            "flag": "-Dnative.dir=",
                            "attached": True,
                            "param": "ext_dir",
                            "fallback_root_ref": {"root": "suite_root", "path": "ext/native"},
                        },
                        {
                            "flag": "-cp",
                            "join_pathsep": [
                                {
                                    "param": "main_jar",
                                    "fallback_root_ref": {"root": "suite_root", "path": "lib/main.jar"},
                                },
                                {
                                    "param": "dep_jar",
                                    "fallback_root_ref": {"root": "suite_root", "path": "lib/dep.jar"},
                                },
                                {"root_ref": {"root": "suite_root", "path": "lib/extra.jar"}},
                            ],
                        },
                        "const:org.example.Main",
                        "input:raw",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j2", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"

    cmd_fallback = spec.build_command({"main_jar": "", "dep_jar": None, "ext_dir": ""}, (raw,), out)
    assert cmd_fallback == [
        "java",
        "-Dnative.dir=/opt/suite/ext/native",
        "-cp",
        sep.join(["/opt/suite/lib/main.jar", "/opt/suite/lib/dep.jar", "/opt/suite/lib/extra.jar"]),
        "org.example.Main",
        str(raw),
    ]

    cmd_custom = spec.build_command(
        {"main_jar": "/custom/a.jar", "dep_jar": "/custom/b.jar", "ext_dir": "/custom/ext"},
        (raw,),
        out,
    )
    assert cmd_custom[1] == "-Dnative.dir=/custom/ext"
    assert cmd_custom[3] == sep.join(["/custom/a.jar", "/custom/b.jar", "/opt/suite/lib/extra.jar"])


@pytest.mark.parametrize(
    "bad_item",
    [
        {"join_pathsep": [], "flag": "-cp"},
        {"join_pathsep": ["binary"], "flag": "-cp", "bogus": 1},
        {
            "join_pathsep": [
                {"param": "main_jar", "flag": "-x", "fallback_root_ref": {"root": "suite_root", "path": "a.jar"}},
            ],
        },
        {"join_pathsep": [{"root_ref": {"root": "undeclared_root", "path": "a.jar"}}]},
        {"join_pathsep": ["flag:-x=str:main_jar"]},
        {"attached": True, "param": "main_jar", "fallback_root_ref": {"root": "suite_root", "path": "a.jar"}},
    ],
)
def test_j2_invalid_join_pathsep_or_root_ref_fails_closed(tmp_path: Path, bad_item: dict[str, Any]) -> None:
    meta = _synth_meta(
        "synth-j2-bad",
        binary={"under": {"root": "suite_root", "path": "lib/main.jar"}},
        params=[
            {
                "name": "main_jar",
                "type": "file",
                "default": {"root": "suite_root", "path": "lib/main.jar"},
                "core": True,
            },
        ],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", bad_item, "input:raw"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin"), f"expected rejection for {bad_item!r}"


# ── J3: prepare render_config (key = value, extra_params, beneath no-follow) ─


def _j3_meta() -> dict[str, Any]:
    return _synth_meta(
        "synth-j3",
        binary={"under": {"root": "suite_root", "path": "tool.jar"}, "java_launched": True},
        params=[
            {"name": "threads", "type": "int", "default": None, "core": True},
            {"name": "use_rt", "type": "bool", "default": True, "core": True},
            {"name": "helper_bin", "type": "file", "default": {"root": "suite_root", "path": "bin/helper"}},
            {"name": "url", "type": "str", "default": ""},
            {"name": "mode", "type": "str", "default": "auto"},
            {"name": "ppm", "type": "float"},
            {"name": "instrument", "type": "str", "default": ""},
            {"name": "extra_params", "type": "str", "default": ""},
        ],
        inputs=[
            {"role": "pin", "type": "file", "extensions": [".pin"]},
            {"role": "spectra", "type": "file", "extensions": [".mzML"], "multiple": True},
        ],
        supported_exts=[".pin", ".mzML"],
        extra={"param": "extra_params", "style": "key_value"},
        steps_decl={
            "inputs": {
                "pin": {"suffixes": [".pin"]},
                "spectra": {"suffixes": [".mzml"]},
            },
            "prepare": [
                {"stage": {"group": "pin"}},
                {"gather_dir": {"group": "spectra", "dir": "spectra"}},
                {
                    "render_config": {
                        "filename": "tool_params.txt",
                        "format": "keyvalue",
                        "extra_param": "extra_params",
                        "fields": [
                            {"key": "numThreads", "value": "param:int:threads|8"},
                            {"key": "useRT", "value": "param:bool_lower:use_rt|true"},
                            {
                                "key": "helper",
                                "value": {
                                    "param": "helper_bin",
                                    "fallback_root_ref": {"root": "suite_root", "path": "bin/helper"},
                                },
                            },
                            {"key": "fixedFlag", "value": "const:1"},
                            {"key": "URL", "value": "param:str:url|"},
                            {"key": "Mode", "value": "param:str:mode|auto", "default_if_blank": "auto"},
                            {"key": "spectraDir", "value": "staged_dir:spectra"},
                            {"key": "pinPath", "value": "staged_input:pin"},
                            {"key": "ppmTolerance", "value": "param:float:ppm", "omit": "none"},
                            {"key": "instrument", "value": "param:str:instrument", "strip": True, "omit": "blank"},
                        ],
                    },
                },
            ],
            "steps": [
                {
                    "args": [
                        "launcher:default", "const:-jar", "binary",
                        "const:--params", "output_file:tool_params.txt",
                    ],
                },
            ],
            "chain": "none",
        },
    )


def test_j3_render_config_fixed_order_extra_merge_preview_and_beneath_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"suite_root": "/opt/suite"})
    spec = _load_synth(tmp_path, "synth-j3", _j3_meta())
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    pin = in_dir / "r1.pin"
    mz = in_dir / "r1.mzML"
    pin.write_text("p\n", encoding="utf-8")
    mz.write_text("<mzML/>\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    # Preview validates and returns plan without writing to disk.
    with hookkit.preview():
        spec.build_command({"binary_path": "/opt/tool.jar", "extra_params": "useRT = false"}, (pin, mz), out)
    assert not (out / "tool_params.txt").exists()

    # Real build writes fixed-order key=value file with extra_params merged in place + appended.
    plan = spec.build_command(
        {
            "binary_path": "/opt/tool.jar",
            "threads": None,
            "use_rt": True,
            "helper_bin": "",
            "url": "",
            "mode": "",
            "ppm": 0.0,
            "instrument": " LUMOS ",
            "extra_params": "numThreads = 2\nnewKey = hello world\n# comment\n;useRT = false",
        },
        (pin, mz),
        out,
    )
    assert isinstance(plan, stepplan.StepPlan)
    written = (out / "tool_params.txt").read_text(encoding="utf-8").splitlines()
    assert written == [
        "numThreads = 2",
        "useRT = false",
        "helper = /opt/suite/bin/helper",
        "fixedFlag = 1",
        "URL = ",
        "Mode = auto",
        f"spectraDir = {in_dir}",
        f"pinPath = {out / 'r1.pin'}",
        "ppmTolerance = 0.0",
        "instrument = LUMOS",
        "newKey = hello world",
    ]

    # Blank instrument and None ppm are omitted; malformed extra_params raises ParamError.
    spec.build_command({"binary_path": "/opt/tool.jar", "ppm": None, "instrument": "   "}, (pin, mz), out)
    lines_omitted = (out / "tool_params.txt").read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith(("ppmTolerance", "instrument")) for line in lines_omitted)
    with pytest.raises(ParamError, match="extra_params"):
        spec.build_command({"binary_path": "/opt/tool.jar", "extra_params": "no_equals"}, (pin, mz), out)

    # Newline injection refused; symlinked target refused (beneath no-follow).
    with pytest.raises(ParamError, match="line break"):
        spec.build_command({"binary_path": "/opt/tool.jar", "url": "ok\ninjected = 1"}, (pin, mz), out)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n", encoding="utf-8")
    sym_out = tmp_path / "sym_out"
    sym_out.mkdir()
    (sym_out / "tool_params.txt").symlink_to(victim)
    with pytest.raises(InputError):
        spec.build_command({"binary_path": "/opt/tool.jar"}, (pin, mz), sym_out)
    assert victim.read_text(encoding="utf-8") == "keep\n"


def test_j3_render_config_rejects_unknown_keys_and_bad_filename(tmp_path: Path) -> None:
    bad_meta = _j3_meta()
    bad_meta["run"]["steps"]["prepare"][2]["render_config"]["unknown_key"] = True
    assert pack_schema.meta_problems(bad_meta, origin="builtin")

    bad_path = _j3_meta()
    bad_path["run"]["steps"]["prepare"][2]["render_config"]["filename"] = "../escape.txt"
    assert pack_schema.meta_problems(bad_path, origin="builtin")


# ── J4: conditional staging through platform staging + ledger ────────────────


async def test_j4_conditional_stage_when_gates_staging_and_writes_platform_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'ok.out').write_text(sys.argv[2] + '\\n', encoding='utf-8')"
    )
    meta = _synth_meta(
        "synth-j4",
        params=[
            {"name": "stage_pin", "type": "bool", "default": True, "core": True},
            {"name": "code", "type": "str", "default": script},
        ],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"], "place": "path"}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [{"stage": {"group": "pin", "when": {"stage_pin": True}}}],
            "steps": [{"args": ["binary", "const:-c", "param:str:code", "output_dir", "staged_input:pin"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j4", meta)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    pin = src_dir / "sample.pin"
    pin.write_text("SpecId\n1\n", encoding="utf-8")

    # Condition false -> no Link step, staged_input stays at original path.
    out_false = tmp_path / "out_false"
    out_false.mkdir()
    cmd_false = spec.build_command({"binary_path": PY, "stage_pin": False, "code": script}, (pin,), out_false)
    assert isinstance(cmd_false, list)
    assert cmd_false[-1] == str(pin)

    # Condition true + input already in output_dir -> no redundant self-link.
    in_out_pin = out_false / "sample.pin"
    in_out_pin.write_text("SpecId\n1\n", encoding="utf-8")
    cmd_in_place = spec.build_command({"binary_path": PY, "stage_pin": True, "code": script}, (in_out_pin,), out_false)
    assert isinstance(cmd_in_place, list)
    assert cmd_in_place[-1] == str(in_out_pin)

    # Condition true + input outside output_dir -> Link step executes through platform staging + ledger.
    out_true = tmp_path / "out_true"
    out_true.mkdir()
    plan_true = spec.build_command({"binary_path": PY, "stage_pin": True, "code": script}, (pin,), out_true)
    assert isinstance(plan_true, stepplan.StepPlan)
    assert any(isinstance(s, stepplan.Link) and Path(s.dst) == out_true / "sample.pin" for s in plan_true.steps)

    res = await run_tool_process(
        spec,
        (InputSpec(path=str(pin), input_type=InputType.PRIMARY, name=pin.name),),
        out_true,
        {"binary_path": PY, "stage_pin": True, "code": script, "run_id": "j4-run"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out_true / "ok.out").read_text(encoding="utf-8").strip() == str(out_true / "sample.pin")
    ledger = staging.created_manifest(out_true)
    assert "sample.pin" in ledger
    assert ledger["sample.pin"]["source"] == str(pin)


def test_j4_conditional_stage_rejects_unknown_keys_and_undeclared_param(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-j4-bad",
        params=[{"name": "flag", "type": "bool", "default": True, "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"], "place": "path"}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [{"stage": {"group": "pin", "when": {"undeclared_param": True}}}],
            "steps": [{"args": ["binary", "switch:--f=flag", "staged_input:pin"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin")

    meta_unknown = _synth_meta(
        "synth-j4-unk",
        params=[{"name": "flag", "type": "bool", "default": True, "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"], "place": "path"}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [{"stage": {"group": "pin", "bad_key": 1}}],
            "steps": [{"args": ["binary", "switch:--f=flag", "staged_input:pin"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta_unknown, origin="builtin")


# ── J5: {MSRYZEN_HEAP_GB} substitution on direct build_command / preview ─────


async def test_j5_build_command_and_preview_resolve_heap_gb_while_runner_still_squeezes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pin_host_mem: Any,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'ok.out').write_text(sys.argv[2] + '\\n', encoding='utf-8')"
    )
    meta = _synth_meta(
        "synth-j5",
        params=[
            {"name": "ram_gb", "type": "int", "min": 1, "core": True},
            {"name": "code", "type": "str", "default": script},
        ],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={
            "jvm_heap": {
                "base_mb": 0,
                "floor_mb": 16384,
                "min_mb": 8192,
                "scale_with_host": True,
                "round_to_gb": True,
                "param": "ram_gb",
                "param_unit": "gb",
            },
        },
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "binary", "const:-c", "param:str:code", "output_dir",
                        "const:-Xmx{MSRYZEN_HEAP_GB}G", "input:raw",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j5", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"

    # Direct build_command (golden path) resolves {MSRYZEN_HEAP_GB} to exact GB matching pinned host / param.
    cmd_default = spec.build_command({"binary_path": PY, "code": script}, (raw,), out)
    assert "-Xmx44G" in cmd_default
    assert "{MSRYZEN_HEAP_GB}" not in " ".join(cmd_default)

    cmd_explicit = spec.build_command({"binary_path": PY, "code": script, "ram_gb": 16}, (raw,), out)
    assert "-Xmx16G" in cmd_explicit

    # Preview path also resolves deterministically.
    with hookkit.preview():
        cmd_preview = spec.build_command({"binary_path": PY, "code": script, "ram_gb": 8}, (raw,), out)
    assert "-Xmx8G" in cmd_preview

    # Runner path still defers substitution to live lease so low available memory squeezes 32G -> 17G.
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 20 * GIB)
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(raw), input_type=InputType.PRIMARY, name=raw.name),),
        out,
        {"binary_path": PY, "code": script, "ram_gb": 32, "run_id": "j5-squeeze"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out / "ok.out").read_text(encoding="utf-8").strip() == "-Xmx17G"


# ── J6: input_rules order: per_input reports reject_unmatched before slot cardinality ─


def test_j6_per_input_reports_reject_unmatched_without_setting_slot_required_false(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-j6",
        params=[{"name": "threads", "type": "int", "default": 1, "core": True}],
        inputs=[
            {
                "role": "spectra",
                "type": "file",
                "extensions": [".d"],
                "exists": {
                    "mode": "dir",
                    "missing_message": ".d directory does not exist: {path}",
                    "wrong_kind_message": ".d must be a directory, got {path}",
                },
                "allow_empty": True,
            },
        ],
        supported_exts=[".d"],
        input_rules={
            "order": "per_input",
            "count": {"exact": 1, "message": "synth-j6 takes exactly 1 .d input, got {count}"},
            "reject_unmatched": {"message": "synth-j6 input must be .d directory, got {name}"},
        },
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".d"]}},
            "steps": [{"args": ["binary", "flag:-t=int:threads", "input:spectra"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j6", meta)
    good_d = tmp_path / "run.d"
    good_d.mkdir()
    wrong_ext = tmp_path / "run.mzML"
    wrong_ext.write_text("<mzML/>\n", encoding="utf-8")
    file_d = tmp_path / "fake.d"
    file_d.write_text("not a dir\n", encoding="utf-8")
    missing_d = tmp_path / "ghost.d"

    checks.validate_inputs(spec, (good_d,), {})

    with pytest.raises(InputError, match=r"synth-j6 takes exactly 1 \.d input, got 0"):
        checks.validate_inputs(spec, (), {})
    with pytest.raises(InputError, match=r"synth-j6 takes exactly 1 \.d input, got 2"):
        checks.validate_inputs(spec, (good_d, wrong_ext), {})
    with pytest.raises(InputError, match=r"synth-j6 input must be \.d directory, got run\.mzML"):
        checks.validate_inputs(spec, (wrong_ext,), {})
    with pytest.raises(InputError, match=r"\.d directory does not exist:"):
        checks.validate_inputs(spec, (missing_d,), {})
    with pytest.raises(InputError, match=r"\.d must be a directory, got"):
        checks.validate_inputs(spec, (file_d,), {})


def test_mj_schema_json_stays_synced_with_published_meta_schema() -> None:
    skill_schema = json.loads(
        (Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/schema.json").read_text(
            encoding="utf-8",
        ),
    )
    assert skill_schema["meta"] == pack_schema.published_meta_json_schema()


# ── R1 review fixes: J2/J3/J4 edge cases & security ─────────────────────────


def test_j4_false_later_conditional_stage_preserves_prior_staged_paths(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-j4-multi",
        params=[{"name": "mode", "type": "str", "default": "a", "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"]}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [
                {"stage_as": {"group": "pin", "name": "branch_a.pin", "when": {"mode": "a"}}},
                {"stage_as": {"group": "pin", "name": "branch_b.pin", "when": {"mode": "b"}}},
            ],
            "steps": [{"args": ["binary", "staged_input:pin"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path / "p1", "synth-j4-multi", meta)
    src = tmp_path / "src" / "sample.pin"
    src.parent.mkdir()
    src.write_text("ok\n", encoding="utf-8")
    out = tmp_path / "out1"
    out.mkdir()
    plan = spec.build_command({"binary_path": "/bin/echo", "mode": "a"}, (src,), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert list(plan.steps[-1].argv) == ["/bin/echo", str(out / "branch_a.pin")]

    meta2 = _synth_meta(
        "synth-j4-multi-stage",
        params=[{"name": "mode", "type": "str", "default": "a", "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"]}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [
                {"stage": {"group": "pin", "when": {"mode": "a"}}},
                {"stage": {"group": "pin", "when": {"mode": "b"}}},
            ],
            "steps": [{"args": ["binary", "staged_input:pin"]}],
            "chain": "none",
        },
    )
    spec2 = _load_synth(tmp_path / "p2", "synth-j4-multi-stage", meta2)
    out2 = tmp_path / "out2"
    out2.mkdir()
    plan2 = spec2.build_command({"binary_path": "/bin/echo", "mode": "a"}, (src,), out2)
    assert isinstance(plan2, stepplan.StepPlan)
    assert list(plan2.steps[-1].argv) == ["/bin/echo", str(out2 / "sample.pin")]


def test_j3_render_config_extra_param_splits_cr_and_blocks_raw_cr_injection(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-j3-cr",
        params=[
            {"name": "threads", "type": "int", "default": 1, "core": True},
            {"name": "extra_params", "type": "str", "default": "", "core": False},
        ],
        extra={"param": "extra_params", "style": "key_value"},
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"]}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [
                {
                    "render_config": {
                        "filename": "cfg.params",
                        "format": "keyvalue",
                        "extra_param": "extra_params",
                        "fields": [
                            {"key": "injected", "value": "const:safe"},
                            {"key": "threads", "value": "param:int:threads"},
                        ],
                    },
                },
            ],
            "steps": [{"args": ["binary", "output_file:cfg.params", "input:pin"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j3-cr", meta)
    src = tmp_path / "a.pin"
    src.write_text("ok\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    spec.build_command({"binary_path": "/bin/echo", "extra_params": "k = v\rinjected = evil"}, (src,), out)
    raw_bytes = (out / "cfg.params").read_bytes()
    assert b"\r" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert text.splitlines() == ["injected = evil", "threads = 1", "k = v"]

    with pytest.raises(ParamError, match="key = value"):
        spec.build_command({"binary_path": "/bin/echo", "extra_params": "k = v\rnot_a_kv"}, (src,), out)


def test_j2_root_ref_and_fallback_root_ref_reject_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "suite_root"
    (root_dir / "ext").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.jar"
    secret.write_text("secret\n", encoding="utf-8")
    (root_dir / "ext" / "escape.jar").symlink_to(secret)
    (root_dir / "linked_ext").symlink_to(outside)
    good = root_dir / "ext" / "ok.jar"
    good.write_text("ok\n", encoding="utf-8")
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"suite_root": str(root_dir)})

    def _make(arg_item: dict[str, Any], name: str, *, with_opt_param: bool = False):
        params = [{"name": "threads", "type": "int", "default": 1, "core": True}]
        if with_opt_param:
            params.append({"name": "opt_jar", "type": "str", "default": "", "core": False})
        meta = _synth_meta(
            name,
            binary={"under": {"root": "suite_root", "path": "ext/ok.jar"}, "java_launched": True},
            params=params,
            inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
            supported_exts=[".dat"],
            steps_decl={
                "inputs": {"raw": {"suffixes": [".dat"]}},
                "steps": [{"args": ["launcher:default", arg_item, "flag:-t=int:threads", "input:raw"]}],
                "chain": "none",
            },
        )
        return _load_synth(tmp_path / name, name, meta)

    src = tmp_path / "a.dat"
    src.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    spec_leaf = _make({"flag": "-jar", "root_ref": {"root": "suite_root", "path": "ext/escape.jar"}}, "s-leaf")
    with pytest.raises(InputError, match="outside"):
        spec_leaf.build_command({}, (src,), out)

    spec_mid = _make({"flag": "-jar", "root_ref": {"root": "suite_root", "path": "linked_ext/secret.jar"}}, "s-mid")
    with pytest.raises(InputError, match="outside"):
        spec_mid.build_command({}, (src,), out)

    spec_fb = _make(
        {"flag": "-jar", "param": "opt_jar", "fallback_root_ref": {"root": "suite_root", "path": "ext/escape.jar"}},
        "s-fb",
        with_opt_param=True,
    )
    with pytest.raises(InputError, match="outside"):
        spec_fb.build_command({}, (src,), out)

    spec_ok = _make({"flag": "-jar", "root_ref": {"root": "suite_root", "path": "ext/ok.jar"}}, "s-ok")
    assert spec_ok.build_command({}, (src,), out) == ["java", "-jar", str(good), "-t", "1", str(src)]


@pytest.mark.parametrize("piece", ["inputs:pin", "staged_inputs:pin", "input_dirs:pin"])
def test_j3_value_only_forbids_multi_value_input_pieces(tmp_path: Path, piece: str) -> None:
    meta = _synth_meta(
        "synth-j3-multi",
        params=[{"name": "threads", "type": "int", "default": 1, "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"], "multiple": True}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [
                {
                    "render_config": {
                        "filename": "cfg.params",
                        "format": "keyvalue",
                        "fields": [
                            {"key": "threads", "value": "param:int:threads"},
                            {"key": "files", "value": piece},
                        ],
                    },
                },
            ],
            "steps": [{"args": ["binary", "output_file:cfg.params"]}],
            "chain": "none",
        },
    )
    with pytest.raises(ToolpackError, match="not allowed"):
        _load_synth(tmp_path, "synth-j3-multi", meta)


def test_j3_render_config_distinguishes_input_error_from_param_error(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-j3-errkind",
        params=[{"name": "note", "type": "str", "default": "ok", "core": True}],
        inputs=[{"role": "pin", "type": "file", "extensions": [".pin"]}],
        supported_exts=[".pin"],
        steps_decl={
            "inputs": {"pin": {"suffixes": [".pin"]}},
            "prepare": [
                {
                    "render_config": {
                        "filename": "cfg.params",
                        "format": "keyvalue",
                        "fields": [
                            {"key": "pinFile", "value": "input:pin"},
                            {"key": "note", "value": "param:str:note"},
                        ],
                    },
                },
            ],
            "steps": [{"args": ["binary", "output_file:cfg.params"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-j3-errkind", meta)
    out = tmp_path / "out"
    out.mkdir()
    good = tmp_path / "good.pin"
    good.write_text("ok\n", encoding="utf-8")
    bad_name = tmp_path / "bad\ninjected.pin"
    bad_name.write_text("ok\n", encoding="utf-8")

    with pytest.raises(InputError, match="line break"):
        spec.build_command({"binary_path": "/bin/echo"}, (bad_name,), out)
    with pytest.raises(ParamError, match="line break"):
        spec.build_command({"binary_path": "/bin/echo", "note": "a\nb"}, (good,), out)

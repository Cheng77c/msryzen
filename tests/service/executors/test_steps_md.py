"""Synthetic-pack and red/green tests for MD steps/command vocabulary (C1-C5)."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import beneath_io, checks, hookkit, limits, sandbox, seccomp, stepplan, toolsandbox
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.execution import build as exec_build
from topdown_agent.service.executors import steps
from topdown_agent.service.models import InputError, ParamError, ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import param_rules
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
    steps_decl: dict[str, Any],
    params: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]] | None = None,
    resources: dict[str, Any] | None = None,
    supported_exts: list[str] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for MD steps vocabulary tests",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": supported_exts or [".dat"],
        "inputs": inputs,
        "outputs": outputs or [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params,
        "run": {"form": "steps", "kind": "steps", "steps": steps_decl},
    }
    if resources is not None:
        meta["resources"] = resources
    return meta


def _load_synth_pack(tmp_path: Path, tool_id: str, meta_doc: dict[str, Any]) -> Any:
    suite_dir = tmp_path / "packs" / f"{tool_id}-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": f"{tool_id}-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")[tool_id]


@pytest.fixture
def _pin_host_mem(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Mirror scripts/golden/_sections.py host memory pinning (64 GiB usable, ample free)."""
    limits._jvm_sections.cache_clear()
    limits._LEASES.clear()
    monkeypatch.setattr(limits, "discover_config_path", lambda: None)
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 10**13)
    monkeypatch.setattr(limits, "_leased_bytes", lambda: 0)
    yield
    limits._LEASES.clear()
    limits._jvm_sections.cache_clear()


# ── C1: {MSRYZEN_HEAP_GB} token for argv/steps ───────────────────────────────


@pytest.mark.parametrize(
    ("ram_gb", "avail_gib", "expected_xmx"),
    [
        (None, 10_000, "-Xmx44G"),  # 64 GiB pinned host -> scaled floor 44 GiB
        (16, 10_000, "-Xmx16G"),
        (8, 10_000, "-Xmx8G"),
        (32, 20, "-Xmx17G"),  # squeezed by available memory to 17 GiB
    ],
)
async def test_c1_steps_heap_gb_token_matches_jvm_lease_and_xmx_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _pin_host_mem: Any,
    ram_gb: int | None,
    avail_gib: int,
    expected_xmx: str,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: avail_gib * GIB)
    script = (
        "import os, pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'ok.out').write_text("
        "f\"{sys.argv[2]}\\t{os.environ.get('MSRYZEN_HEAP_GB', '')}\\t{os.environ.get('MSRYZEN_HEAP_MB', '')}\\n\")"
    )
    meta = _synth_meta(
        "synth-jvm-steps",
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
                        "binary",
                        "const:-c",
                        "param:str:code",
                        "output_dir",
                        "const:-Xmx{MSRYZEN_HEAP_GB}G",
                        "input:raw",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-jvm-steps", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    run_params: dict[str, Any] = {"binary_path": PY, "code": script, "run_id": f"c1-{ram_gb}-{avail_gib}"}
    if ram_gb is not None:
        run_params["ram_gb"] = ram_gb

    res = await run_tool_process(
        spec, (InputSpec(path=str(dat), input_type=InputType.PRIMARY, name="raw"),), out, run_params, _cfg(),
    )
    assert res.status == "completed", res.error_message
    arg_xmx, env_gb, env_mb = (out / "ok.out").read_text(encoding="utf-8").strip().split("\t")
    assert arg_xmx == expected_xmx
    expected_gb = expected_xmx.removeprefix("-Xmx").removesuffix("G")
    assert env_gb == expected_gb
    assert env_mb == str(int(expected_gb) * 1024)
    assert expected_xmx in res.metadata["execution"]["argv"]
    assert "{MSRYZEN_HEAP_GB}" not in " ".join(res.metadata["execution"]["argv"])


def test_c1_inject_heap_into_argv_substitutes_gb_and_mb_in_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_which = toolsandbox.shutil.which
    monkeypatch.setattr(
        toolsandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name),
    )
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    wrapped = toolsandbox.build_argv(
        ["/bin/true", "-Xmx{MSRYZEN_HEAP_GB}G", "--mb={MSRYZEN_HEAP_MB}"], output_root=out_dir,
    )
    updated = exec_build.inject_heap_into_argv(wrapped, "MSRYZEN_HEAP_MB", 16384)
    detached = seccomp.detach(updated)
    sep = detached.index("--")
    assert detached[sep - 3 : sep] == ["--setenv", "MSRYZEN_HEAP_MB", "16384"]
    assert detached[sep - 6 : sep - 3] == ["--setenv", "MSRYZEN_HEAP_GB", "16"]
    assert detached[sep + 2 : sep + 4] == ["-Xmx16G", "--mb=16384"]
    toolsandbox.verify_launch_mounts(updated)

    # Non-multiple MiB floors safely so -Xmx never exceeds leased memory; <1024 floors to 1 GB.
    assert exec_build.inject_heap_into_argv(["java", "-Xmx{MSRYZEN_HEAP_GB}G"], "MSRYZEN_HEAP_MB", 2500) == [
        "java", "-Xmx2G",
    ]
    assert exec_build.inject_heap_into_argv(["java", "-Xmx{MSRYZEN_HEAP_GB}G"], "MSRYZEN_HEAP_MB", 512) == [
        "java", "-Xmx1G",
    ]


def test_c1_red_heap_gb_token_without_jvm_heap_resource_is_refused(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-missing-heap",
        params=[{"name": "threads", "type": "int", "default": 2}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "const:-Xmx{MSRYZEN_HEAP_GB}G", "input:raw"]}],
            "chain": "none",
        },
    )
    problems = pack_schema.meta_problems(meta, origin="builtin")
    assert any("jvm_heap" in p for p in problems), problems
    with pytest.raises(ToolpackError, match="jvm_heap"):
        _load_synth_pack(tmp_path, "synth-missing-heap", meta)


async def test_c1_command_form_receives_heap_gb_token_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pin_host_mem: Any,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    meta: dict[str, Any] = {
        "id": "synth-cmd-heap",
        "label": "Synth Cmd Heap",
        "summary": "Command-form pack with {MSRYZEN_HEAP_GB}",
        "family": ["convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "raw", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "ok.out", "type": "file", "required": True}],
        "params": [{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        "resources": {
            "jvm_heap": {
                "base_mb": 0,
                "floor_mb": 16384,
                "min_mb": 8192,
                "round_to_gb": True,
                "param": "ram_gb",
                "param_unit": "gb",
            },
        },
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "raw", "extensions": [".dat"]}],
                "output": {"name": "ok.out"},
            },
        },
    }
    spec = _load_synth_pack(tmp_path, "synth-cmd-heap", meta)
    code = (
        "import os, pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'ok.out').write_text("
        "f\"{sys.argv[2]}\\t{os.environ.get('MSRYZEN_HEAP_GB', '')}\\n\")"
    )
    cmd_spec = replace(spec, build_command=lambda _p, _i, out: [PY, "-c", code, str(out), "-Xmx{MSRYZEN_HEAP_GB}G"])
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    res = await run_tool_process(
        cmd_spec,
        (InputSpec(path=str(dat), input_type=InputType.PRIMARY, name="raw"),),
        out,
        {"binary_path": PY, "ram_gb": 16, "run_id": "c1-cmd-16"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out / "ok.out").read_text(encoding="utf-8").strip() == "-Xmx16G\t16"


# ── C2: input_count, ascii_name, output_file {param:...}, ensure_prefix ──────


def _msconvert_like_meta() -> dict[str, Any]:
    return _synth_meta(
        "synth-conv",
        supported_exts=[".raw", ".mzML", ".mzXML"],
        params=[
            {
                "name": "output_format", "type": "enum", "default": "mzML",
                "core": True, "enum_values": ["mzML", "mzXML", "mgf"],
            },
            {"name": "extension", "type": "str", "default": ""},
            {"name": "outfile", "type": "str", "default": ""},
            {"name": "merge", "type": "bool", "default": False},
            {"name": "gzip", "type": "bool", "default": False},
        ],
        inputs=[
            {"role": "spectra", "type": "file", "extensions": [".raw", ".mzML", ".mzXML"], "multiple": True},
        ],
        steps_decl={
            "inputs": {
                "spectra": {"suffixes": [".raw", ".mzML", ".mzXML"]},
                "open_spectra": {"suffixes": [".mzML", ".mzXML"], "required": False},
            },
            "steps": [
                {
                    "args": [
                        "binary",
                        "inputs:spectra",
                        {"ensure_prefix": "--", "param": "output_format"},
                        "const:-o",
                        "output_dir",
                        {"ensure_prefix": ".", "flag": "-e", "param": "extension"},
                        "opt:--outfile=str:outfile",
                        {
                            "when": {
                                "outfile": {"truthy": False},
                                "output_format": {"in": ["mzML", "mzXML"]},
                                "input_count": {"exact": 1},
                                "has_input": "open_spectra",
                                "ascii_name": "open_spectra",
                                "merge": {"truthy": False},
                                "extension": {"truthy": False},
                                "gzip": {"truthy": False},
                            },
                            "args": [
                                "const:--outfile",
                                "output_file_rel:open_spectra:{stem}.{param:output_format}",
                            ],
                        },
                    ],
                },
            ],
            "chain": "none",
        },
    )


def test_c2_input_count_ascii_name_output_pattern_and_ensure_prefix(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-conv", _msconvert_like_meta())
    nonascii_dir = tmp_path / "数据 ünï"
    nonascii_dir.mkdir()
    out = tmp_path / "out"
    out.mkdir()

    mzml = nonascii_dir / "sampleA.mzML"
    mzml.write_text("<mzML/>\n", encoding="utf-8")
    nonascii_file = tmp_path / "样本.mzML"
    nonascii_file.write_text("<mzML/>\n", encoding="utf-8")
    raw = tmp_path / "vendor.raw"
    raw.write_text("raw\n", encoding="utf-8")

    # Single ASCII-named mzML inside non-ASCII parent dir emits --outfile sampleA.mzML.
    argv = spec.build_command({"binary_path": "conv", "output_format": "mzML"}, (mzml,), out)
    assert argv == ["conv", str(mzml), "--mzML", "-o", str(out), "--outfile", "sampleA.mzML"]

    # Switching output_format to mzXML switches both flag and {stem}.{param:output_format}.
    argv_xml = spec.build_command({"binary_path": "conv", "output_format": "mzXML"}, (mzml,), out)
    assert argv_xml == ["conv", str(mzml), "--mzXML", "-o", str(out), "--outfile", "sampleA.mzXML"]

    # Non-ASCII filename skips --outfile.
    argv_nonascii = spec.build_command({"binary_path": "conv", "output_format": "mzML"}, (nonascii_file,), out)
    assert "--outfile" not in argv_nonascii

    # Multiple inputs (even if only 1 open_spectra) fail input_count exact:1 -> no --outfile.
    argv_multi = spec.build_command({"binary_path": "conv", "output_format": "mzML"}, (mzml, raw), out)
    assert "--outfile" not in argv_multi

    # Vendor .raw skips --outfile.
    argv_raw = spec.build_command({"binary_path": "conv", "output_format": "mzML"}, (raw,), out)
    assert "--outfile" not in argv_raw

    # ensure_prefix prepends '.' idempotently and suppresses auto --outfile when extension is set.
    assert spec.build_command(
        {"binary_path": "conv", "output_format": "mgf", "extension": "mgf"}, (mzml,), out,
    ) == ["conv", str(mzml), "--mgf", "-o", str(out), "-e", ".mgf"]
    assert spec.build_command(
        {"binary_path": "conv", "output_format": "mgf", "extension": "..mgf"}, (mzml,), out,
    ) == ["conv", str(mzml), "--mgf", "-o", str(out), "-e", ".mgf"]
    assert spec.build_command(
        {"binary_path": "conv", "output_format": "mgf", "extension": ""}, (mzml,), out,
    ) == ["conv", str(mzml), "--mgf", "-o", str(out)]


def test_c2_step_level_input_count_and_ascii_name_object_form(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-step-when",
        params=[{"name": "tag", "type": "str", "default": "ok", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"], "multiple": True}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "when": {
                        "input_count": {"group": "data", "min": 2},
                        "ascii_name": {"group": "data", "match": True},
                    },
                    "args": ["binary", "opt:--tag=str:tag", "const:--batch", "inputs:data"],
                },
                {
                    "when": {"ascii_name": {"group": "data", "match": False}},
                    "args": ["binary", "opt:--tag=str:tag", "const:--nonascii", "inputs:data"],
                },
            ],
            "chain": "bash",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-step-when", meta)
    f1, f2 = tmp_path / "a.dat", tmp_path / "b.dat"
    f_cn = tmp_path / "数据.dat"
    for p in (f1, f2, f_cn):
        p.write_text("x\n", encoding="utf-8")

    assert spec.build_command({"binary_path": "bin"}, (f1, f2), tmp_path) == [
        "bin", "--tag", "ok", "--batch", str(f1), str(f2),
    ]
    assert spec.build_command({"binary_path": "bin"}, (f_cn,), tmp_path) == [
        "bin", "--tag", "ok", "--nonascii", str(f_cn),
    ]


@pytest.mark.parametrize(
    "bad_when",
    [
        {"input_count": {}},
        {"input_count": {"exact": -1}},
        {"input_count": {"min": 3, "max": 1}},
        {"input_count": {"group": "ghost", "exact": 1}},
        {"ascii_name": "ghost"},
        {"ascii_name": {"group": "data", "bad": True}},
    ],
)
def test_c2_red_rejects_invalid_input_count_and_ascii_name(bad_when: dict[str, Any]) -> None:
    meta = _synth_meta(
        "synth-bad-c2",
        params=[{"name": "fmt", "type": "str", "default": "out"}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", {"when": bad_when, "args": ["const:--x"]}, "input:data"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin")


def test_c2_red_rejects_bad_output_file_param_and_runtime_traversal(tmp_path: Path) -> None:
    bad_undeclared = _synth_meta(
        "synth-bad-outparam",
        params=[{"name": "fmt", "type": "str", "default": "mzML"}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "output_file_rel:data:{stem}.{param:ghost}"]}],
            "chain": "none",
        },
    )
    assert any("ghost" in e for e in pack_schema.meta_problems(bad_undeclared, origin="builtin"))

    with pytest.raises(DeclarationError):
        steps.build_callbacks(
            None,
            "bad-placeholder",
            {
                "kind": "steps",
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [{"args": ["binary", "output_file_rel:data:{stem}.{unknown}"]}],
            },
        )

    good = _synth_meta(
        "synth-safe-outparam",
        params=[{"name": "fmt", "type": "str", "default": "mzML", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "output_file_rel:data:{stem}.{param:fmt}"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-safe-outparam", good)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ParamError):
        spec.build_command({"binary_path": "bin", "fmt": "../escape"}, (dat,), out)


def test_c2_red_ensure_prefix_rejects_undeclared_param_and_duplicate_binding() -> None:
    meta = _synth_meta(
        "synth-bad-ep",
        params=[{"name": "ext", "type": "str", "default": ""}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", {"ensure_prefix": ".", "flag": "-e", "param": "ghost"}, "input:data"]}],
            "chain": "none",
        },
    )
    assert any("ghost" in e for e in pack_schema.meta_problems(meta, origin="builtin"))

    with pytest.raises(DeclarationError, match="more than once"):
        steps.build_callbacks(
            None,
            "dup-ep",
            {
                "kind": "steps",
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [
                    {
                        "args": [
                            "binary",
                            "opt:-e=str:ext",
                            {"ensure_prefix": ".", "flag": "-e", "param": "ext"},
                        ],
                    },
                ],
            },
            validate=True,
        )


# ── C3: prepare stage_ascii (beneath_io) ─────────────────────────────────────


def test_c3_stage_ascii_relinks_only_nonascii_paths_and_runs_with_beneath_io(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-ascii",
        params=[{"name": "prefix", "type": "str", "default": "rev_", "core": True}],
        inputs=[{"role": "database", "type": "file", "extensions": [".fasta"]}],
        steps_decl={
            "inputs": {"database": {"suffixes": [".fasta"]}},
            "prepare": [{"stage_ascii": {"group": "database", "fallback": "database"}}],
            "steps": [{"args": ["binary", "flag:--prefix=str:prefix", "const:--db", "staged_input:database"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-ascii", meta)
    out = tmp_path / "out"
    out.mkdir()

    # 1. Pure ASCII path -> no Link step, returns plain argv with original path.
    ascii_fa = tmp_path / "clean.fasta"
    ascii_fa.write_text(">P1\nAAAA\n", encoding="utf-8")
    res_ascii = spec.build_command({"binary_path": "bin"}, (ascii_fa,), out)
    assert res_ascii == ["bin", "--prefix", "rev_", "--db", str(ascii_fa)]

    # 2. Non-ASCII parent dir, ASCII filename -> Link to out/db.fasta.
    cn_dir = tmp_path / "数据 ünï"
    cn_dir.mkdir()
    fa_in_cn = cn_dir / "db.fasta"
    fa_in_cn.write_text(">P1\nAAAA\n", encoding="utf-8")
    plan_dir = spec.build_command({"binary_path": "bin"}, (fa_in_cn,), out)
    assert isinstance(plan_dir, stepplan.StepPlan)
    assert plan_dir.steps[0] == stepplan.Link(str(fa_in_cn), str(out / "db.fasta"))
    assert list(plan_dir.main[0].argv) == ["bin", "--prefix", "rev_", "--db", str(out / "db.fasta")]
    assert not (out / "db.fasta").exists()  # build_command touches nothing

    # Execute local step -> link created safely under out.
    stepplan.do_local(plan_dir.steps[0], output_root=out)
    assert (out / "db.fasta").read_text(encoding="utf-8") == ">P1\nAAAA\n"

    # 3. Non-ASCII filename -> Link to out/database.fasta (fallback + suffix).
    cn_name = tmp_path / "数据库.fasta"
    cn_name.write_text(">P2\nCCCC\n", encoding="utf-8")
    plan_name = spec.build_command({"binary_path": "bin"}, (cn_name,), out)
    assert isinstance(plan_name, stepplan.StepPlan)
    assert plan_name.steps[0] == stepplan.Link(str(cn_name), str(out / "database.fasta"))
    assert list(plan_name.main[0].argv) == ["bin", "--prefix", "rev_", "--db", str(out / "database.fasta")]


def test_c3_red_stage_ascii_refuses_symlink_output_dir_and_bad_fallback(tmp_path: Path) -> None:
    for bad_spec in (
        {"group": "ghost"},
        {"group": "database", "fallback": "数据库"},
        {"group": "database", "fallback": "../escape"},
        {"group": "database", "fallback": "sub/name"},
    ):
        meta = _synth_meta(
            "synth-bad-ascii",
            params=[{"name": "p", "type": "str", "default": "x", "core": True}],
            inputs=[{"role": "database", "type": "file", "extensions": [".fasta"]}],
            steps_decl={
                "inputs": {"database": {"suffixes": [".fasta"]}},
                "prepare": [{"stage_ascii": bad_spec}],
                "steps": [{"args": ["binary", "opt:--p=str:p", "staged_input:database"]}],
                "chain": "none",
            },
        )
        with pytest.raises((ToolpackError, DeclarationError)):
            _load_synth_pack(tmp_path / f"bad-{abs(hash(str(bad_spec)))}", "synth-bad-ascii", meta)

    meta_ok = _synth_meta(
        "synth-ascii-sym",
        params=[{"name": "p", "type": "str", "default": "x", "core": True}],
        inputs=[{"role": "database", "type": "file", "extensions": [".fasta"]}],
        steps_decl={
            "inputs": {"database": {"suffixes": [".fasta"]}},
            "prepare": [{"stage_ascii": {"group": "database", "fallback": "database"}}],
            "steps": [{"args": ["binary", "opt:--p=str:p", "staged_input:database"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-ascii-sym", meta_ok)
    outside = tmp_path / "outside"
    outside.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(outside)
    cn_fa = tmp_path / "数据库.fasta"
    cn_fa.write_text(">P\nA\n", encoding="utf-8")

    # Symlinked output_dir is refused fail-closed via beneath_io.
    with pytest.raises((beneath_io.BeneathPathError, InputError)):
        spec.build_command({"binary_path": "bin"}, (cn_fa,), sym_out)

    # Even a pre-built Link step targeting a symlinked output_root is refused by do_local.
    with pytest.raises(beneath_io.BeneathPathError):
        stepplan.do_local(stepplan.Link(str(cn_fa), str(sym_out / "database.fasta")), output_root=sym_out)


# ── C4: default_when with input_head recorded in params_used ─────────────────


def _toppic_like_meta(script: str) -> dict[str, Any]:
    return _synth_meta(
        "synth-toppic",
        supported_exts=[".msalign"],
        params=[
            {"name": "code", "type": "str", "default": script, "core": True},
            {
                "name": "no_topfd_feature",
                "type": "bool",
                "default": False,
                "default_when": {
                    "input_head": {"role": "spectra", "contains": "FLASHDeconv", "first_line": True},
                    "override": True,
                    "value": True,
                },
            },
            {
                "name": "auto_mode",
                "type": "str",
                "default_when": {
                    "input_head": {"role": "spectra", "contains": "FLASHDeconv", "first_line": True},
                    "value": "fd",
                },
            },
        ],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".msalign"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".msalign"]}},
            "steps": [
                {
                    "args": [
                        "binary",
                        "const:-c",
                        "param:str:code",
                        "output_dir",
                        "switch:-x=no_topfd_feature",
                        "opt:--mode=str:auto_mode",
                        "input_rel:spectra",
                    ],
                },
            ],
            "chain": "none",
        },
    )


async def test_c4_default_when_input_head_sets_flag_and_records_params_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'res.out').write_text(' '.join(sys.argv[2:]) + '\\n')"
    )
    spec = _load_synth_pack(tmp_path, "synth-toppic", _toppic_like_meta(script))

    fd_file = tmp_path / "fd.msalign"
    fd_file.write_text("#FLASHDeconv generated msalign file\nBEGIN IONS\nEND IONS\n", encoding="utf-8")
    line2_file = tmp_path / "line2.msalign"
    line2_file.write_text("#TopFD\n#FLASHDeconv on line 2\nBEGIN IONS\nEND IONS\n", encoding="utf-8")

    # FLASHDeconv marker on line 1 -> sets no_topfd_feature=True and auto_mode="fd" in argv AND params_used.
    out_fd = tmp_path / "out-fd"
    res_fd = await run_tool_process(
        spec,
        (InputSpec(path=str(fd_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_fd,
        {"binary_path": PY, "code": script, "no_topfd_feature": False, "run_id": "c4-fd"},
        _cfg(),
    )
    assert res_fd.status == "completed", res_fd.error_message
    assert res_fd.params_used["no_topfd_feature"] is True
    assert res_fd.params_used["auto_mode"] == "fd"
    assert "-x --mode fd" in (out_fd / "res.out").read_text(encoding="utf-8")

    # Explicit non-override auto_mode is preserved even when input_head matches.
    out_exp = tmp_path / "out-exp"
    res_exp = await run_tool_process(
        spec,
        (InputSpec(path=str(fd_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_exp,
        {"binary_path": PY, "code": script, "auto_mode": "manual", "run_id": "c4-exp"},
        _cfg(),
    )
    assert res_exp.status == "completed", res_exp.error_message
    assert res_exp.params_used["auto_mode"] == "manual"
    assert res_exp.params_used["no_topfd_feature"] is True

    # Marker only on line 2 with first_line=True -> does NOT flip no_topfd_feature.
    out_l2 = tmp_path / "out-l2"
    res_l2 = await run_tool_process(
        spec,
        (InputSpec(path=str(line2_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_l2,
        {"binary_path": PY, "code": script, "no_topfd_feature": False, "run_id": "c4-l2"},
        _cfg(),
    )
    assert res_l2.status == "completed", res_l2.error_message
    assert res_l2.params_used["no_topfd_feature"] is False
    assert "auto_mode" not in res_l2.params_used
    assert "-x" not in (out_l2 / "res.out").read_text(encoding="utf-8")


def test_c4_red_default_when_input_head_rejects_invalid_declarations() -> None:
    for bad_dw in (
        {"input_head": {"role": "ghost", "contains": "X"}, "value": True},
        {"input_head": {"role": "spectra", "contains": ""}, "value": True},
        {"input_head": {"role": "spectra", "contains": "X", "max_bytes": 0}, "value": True},
        {"override": True, "value": True},  # no condition
    ):
        meta = _synth_meta(
            "synth-bad-c4",
            params=[{"name": "flag", "type": "bool", "default": False, "default_when": bad_dw}],
            inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
            steps_decl={
                "inputs": {"spectra": {"suffixes": [".dat"]}},
                "steps": [{"args": ["binary", "switch:-x=flag", "input:spectra"]}],
                "chain": "none",
            },
        )
        assert pack_schema.meta_problems(meta, origin="builtin"), f"expected rejection for {bad_dw!r}"


def test_c4_fifo_input_does_not_block_default_when_input_head(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO not supported on this platform")
    fifo = tmp_path / "pipe.dat"
    os.mkfifo(fifo)
    meta = _synth_meta(
        "synth-fifo-c4",
        params=[
            {
                "name": "flag",
                "type": "bool",
                "default": False,
                "core": True,
                "default_when": {
                    "input_head": {"role": "spectra", "contains": "MAGIC"},
                    "override": True,
                    "value": True,
                },
            },
        ],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "switch:-x=flag", "input:spectra"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-fifo-c4", meta)
    resolved = param_rules.apply_default_when(spec, {"flag": False}, inputs=(fifo,))
    assert resolved.applied == {}


def test_c4_validate_inputs_applies_default_when_input_head(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-val-head",
        params=[
            {
                "name": "auto_flag",
                "type": "bool",
                "default": False,
                "core": True,
                "default_when": {
                    "input_head": {"role": "spectra", "contains": "TRIGGER", "first_line": True},
                    "override": True,
                    "value": True,
                },
            },
            {"name": "must_set", "type": "str", "default": ""},
        ],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "switch:-x=auto_flag", "opt:--m=str:must_set", "input:spectra"]}],
            "chain": "none",
        },
    )
    meta["param_rules"] = {
        "requires": [
            {
                "params": ["must_set"],
                "when": {"auto_flag": True},
                "code": "NEED_MUST",
                "message": "must_set required when auto_flag triggers",
            },
        ],
    }
    spec = _load_synth_pack(tmp_path, "synth-val-head", meta)
    hit = tmp_path / "hit.dat"
    hit.write_text("TRIGGER line 1\n", encoding="utf-8")
    miss = tmp_path / "miss.dat"
    miss.write_text("line 1\nTRIGGER line 2\n", encoding="utf-8")

    checks.validate_inputs(spec, (miss,), {"auto_flag": False, "must_set": ""})
    with pytest.raises(ParamError, match="NEED_MUST"):
        checks.validate_inputs(spec, (hit,), {"auto_flag": False, "must_set": ""})


# ── C5: prepare gather_dir + staged_dir ──────────────────────────────────────


def test_c5_gather_dir_single_dir_stays_and_multi_dir_gathers_cleanly(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-gather",
        supported_exts=[".mzML"],
        params=[{"name": "threads", "type": "int", "default": 4, "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".mzML"], "multiple": True}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".mzML"]}},
            "prepare": [{"gather_dir": {"group": "spectra", "dir": "spectra"}}],
            "steps": [{"args": ["binary", "flag:-t=int:threads", "const:--dir", "staged_dir:spectra"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-gather", meta)
    out = tmp_path / "out"
    out.mkdir()
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    r1 = dir_a / "r1.mzML"
    r2_same = dir_a / "r2.mzML"
    r2_other = dir_b / "r2.mzML"
    r1_dup = dir_b / "R1.mzML"
    for p, content in ((r1, "1"), (r2_same, "2a"), (r2_other, "2b"), (r1_dup, "dup")):
        p.write_text(content, encoding="utf-8")

    # Single-dir inputs -> no prepare steps, returns plain argv pointing at dir_a.
    single = spec.build_command({"binary_path": "bin"}, (r1, r2_same), out)
    assert single == ["bin", "-t", "4", "--dir", str(dir_a)]

    # Multi-dir inputs -> MakeDir + Links under out/spectra, argv points at out/spectra.
    with hookkit.preview():
        preview_plan = spec.build_command({"binary_path": "bin"}, (r1, r2_other), out)
    assert isinstance(preview_plan, stepplan.StepPlan)
    assert not (out / "spectra").exists()

    plan = spec.build_command({"binary_path": "bin"}, (r1, r2_other), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert plan.steps[0] == stepplan.MakeDir(str(out / "spectra"))
    assert plan.steps[1] == stepplan.Link(str(r1), str(out / "spectra" / "r1.mzML"))
    assert plan.steps[2] == stepplan.Link(str(r2_other), str(out / "spectra" / "r2.mzML"))
    assert list(plan.main[0].argv) == ["bin", "-t", "4", "--dir", str(out / "spectra")]

    for st in plan.steps:
        if not isinstance(st, stepplan.Run):
            stepplan.do_local(st, output_root=out)
    assert (out / "spectra" / "r1.mzML").read_text(encoding="utf-8") == "1"
    assert (out / "spectra" / "r2.mzML").read_text(encoding="utf-8") == "2b"

    # Case-insensitive name collision across dirs is refused.
    with pytest.raises(InputError, match="share the name"):
        spec.build_command({"binary_path": "bin"}, (r1, r1_dup), out)

    # Same file hardlinked in two dirs is deduplicated without error.
    r1_hardlink = dir_b / "r1.mzML"
    os.link(r1, r1_hardlink)
    dedup_plan = spec.build_command({"binary_path": "bin"}, (r1, r1_hardlink), out)
    assert isinstance(dedup_plan, stepplan.StepPlan)
    links = [s for s in dedup_plan.steps if isinstance(s, stepplan.Link)]
    assert len(links) == 1

    # input_roles marks gather_dir group multiple=True and referenced_declarations credits it.
    roles = steps.input_roles(meta["run"]["steps"])
    assert roles[0].multiple is True
    _, used_inputs = steps.referenced_declarations(meta["run"]["steps"])
    assert "spectra" in used_inputs


def test_c5_red_gather_dir_refuses_escape_and_symlink_root(tmp_path: Path) -> None:
    for bad_gd in (
        {"group": "ghost", "dir": "spectra"},
        {"group": "spectra", "dir": "../escape"},
        {"group": "spectra", "dir": "/abs"},
        {"group": "spectra", "dir": "spec*"},
    ):
        meta = _synth_meta(
            "synth-bad-gd",
            params=[{"name": "p", "type": "str", "default": "x", "core": True}],
            inputs=[{"role": "spectra", "type": "file", "extensions": [".mzML"], "multiple": True}],
            steps_decl={
                "inputs": {"spectra": {"suffixes": [".mzML"]}},
                "prepare": [{"gather_dir": bad_gd}],
                "steps": [{"args": ["binary", "opt:--p=str:p", "staged_dir:spectra"]}],
                "chain": "none",
            },
        )
        with pytest.raises((ToolpackError, DeclarationError)):
            _load_synth_pack(tmp_path / f"gd-{abs(hash(str(bad_gd)))}", "synth-bad-gd", meta)

    meta_ok = _synth_meta(
        "synth-gd-sym",
        params=[{"name": "p", "type": "str", "default": "x", "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".mzML"], "multiple": True}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".mzML"]}},
            "prepare": [{"gather_dir": {"group": "spectra", "dir": "spectra"}}],
            "steps": [{"args": ["binary", "opt:--p=str:p", "staged_dir:spectra"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-gd-sym", meta_ok)
    dir_a, dir_b, outside = tmp_path / "a", tmp_path / "b", tmp_path / "outside"
    for d in (dir_a, dir_b, outside):
        d.mkdir()
    r1, r2 = dir_a / "r1.mzML", dir_b / "r2.mzML"
    r1.write_text("1", encoding="utf-8")
    r2.write_text("2", encoding="utf-8")
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(outside)

    with pytest.raises((beneath_io.BeneathPathError, InputError)):
        spec.build_command({"binary_path": "bin"}, (r1, r2), sym_out)

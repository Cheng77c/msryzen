"""Tests for elastic min_gb/max_gb JVM heap lease semantics across wrapper and steps paths."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import jvm_heap, limits, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

GIB = 1024**3
HOST_64 = 64 * GIB
BUDGET_64 = int(HOST_64 * 0.8)  # 51.2 GiB -> ceiling 46 GiB


def _base_meta(jvm_decl: dict[str, Any], *, extra_params: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    params = [
        {"name": "ram_gb", "type": "int", "core": False, "min": 1, "description": "Heap GiB"},
        *(extra_params or []),
    ]
    return {
        "id": "elastic-jvm-tool",
        "label": "Elastic JVM Tool",
        "summary": "Synthetic pack for elastic min_gb/max_gb JVM heap lease tests",
        "family": ["convert"],
        "binary": {"program": "java"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "file", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.txt", "type": "file", "required": True}],
        "params": params,
        "resources": {"jvm_heap": jvm_decl},
        "run": {"form": "steps", "steps": {"steps": [{"args": ["-Xmx{MSRYZEN_HEAP_GB}G"]}]}},
    }


def test_schema_accepts_elastic_min_gb_and_max_gb() -> None:
    for decl in (
        {"base_mb": 0, "floor_mb": 16384, "min_mb": 8192, "scale_with_host": True, "round_to_gb": True,
         "min_gb": {"param": "ram_gb"}},
        {"base_mb": 0, "min_gb": 8, "max_gb": 32, "round_to_gb": True},
        {"base_mb": 0, "min_gb": {"param": "ram_gb"}, "max_gb": {"param": "max_ram_gb"}, "round_to_gb": True},
    ):
        extra = [{"name": "max_ram_gb", "type": "int", "core": False, "min": 1, "description": "Max GiB"}]
        problems = pack_schema.meta_problems(_base_meta(decl, extra_params=extra), origin="builtin")
        assert problems == [], f"decl={decl}: {problems}"


@pytest.mark.parametrize(
    "bad_decl",
    [
        {"base_mb": 0, "min_gb": 32, "max_gb": 16},
        {"base_mb": 0, "min_gb": {"param": "undeclared_ram"}},
        {"base_mb": 0, "max_gb": {"param": "undeclared_max"}},
        {"base_mb": 0, "param": "ram_gb", "min_gb": {"param": "ram_gb"}},
        {"base_mb": 0, "min_gb": 0},
    ],
)
def test_schema_rejects_invalid_elastic_bounds(bad_decl: dict[str, Any]) -> None:
    problems = pack_schema.meta_problems(_base_meta(bad_decl), origin="builtin")
    assert problems, f"expected schema problems for {bad_decl}"


def test_evaluate_elastic_jvm_heap_bounds_on_64gib_host() -> None:
    decl = {
        "base_mb": 0,
        "floor_mb": 16384,
        "min_mb": 8192,
        "scale_with_host": True,
        "round_to_gb": True,
        "min_gb": {"param": "ram_gb"},
    }
    plan_default = jvm_heap.evaluate_jvm_heap(
        decl, jvm_heap.JvmHeapInputs(tool="msf", params={}, inputs=(), total_mem_bytes=HOST_64, budget_bytes=BUDGET_64),
    )
    assert plan_default.planned_mb == 44 * 1024
    assert plan_default.max_planned_mb == 46 * 1024
    assert plan_default.clamped_to_host is False

    plan_ram8 = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="msf", params={"ram_gb": 8}, inputs=(), total_mem_bytes=HOST_64, budget_bytes=BUDGET_64,
        ),
    )
    assert plan_ram8.planned_mb == 8 * 1024
    assert plan_ram8.max_planned_mb == 46 * 1024
    assert plan_ram8.clamped_to_host is False

    plan_ram200 = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="msf", params={"ram_gb": 200}, inputs=(), total_mem_bytes=HOST_64, budget_bytes=BUDGET_64,
        ),
    )
    assert plan_ram200.planned_mb == 46 * 1024
    assert plan_ram200.max_planned_mb == 46 * 1024
    assert plan_ram200.clamped_to_host is True


def test_evaluate_elastic_max_gb_and_linear_terms_expansion() -> None:
    decl = {
        "base_mb": 2048,
        "round_to_gb": True,
        "min_gb": {"param": "ram_gb"},
        "max_gb": 32,
        "terms": [{"source": "param", "param": "load_gb", "per_unit_mb": 1024}],
    }
    expanded = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="step-jvm", params={"ram_gb": 8, "load_gb": 20}, inputs=(),
            total_mem_bytes=HOST_64, budget_bytes=BUDGET_64,
        ),
    )
    assert expanded.planned_mb == 22 * 1024
    assert expanded.max_planned_mb == 32 * 1024

    capped = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="step-jvm", params={"ram_gb": 8, "load_gb": 50}, inputs=(),
            total_mem_bytes=HOST_64, budget_bytes=BUDGET_64,
        ),
    )
    assert capped.planned_mb == 32 * 1024
    assert capped.max_planned_mb == 32 * 1024


@pytest.mark.asyncio
async def test_elastic_lease_reserves_upper_bound_and_clamps_under_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits._LEASES.clear()
    decl = {
        "base_mb": 0,
        "floor_mb": 16384,
        "min_mb": 8192,
        "scale_with_host": True,
        "round_to_gb": True,
        "min_gb": {"param": "ram_gb"},
    }
    plan = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="msf", params={"ram_gb": 8}, inputs=(), total_mem_bytes=HOST_64, budget_bytes=BUDGET_64,
        ),
    )
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: HOST_64)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 60 * GIB)
    lease = await resource_gate.GATE.lease_jvm_heap(plan)
    assert lease is not None
    try:
        assert lease.granted_mb == 8 * 1024
        assert lease.granted_max_mb == 46 * 1024
    finally:
        lease.release()

    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 20 * GIB)
    tight = await resource_gate.GATE.lease_jvm_heap(plan)
    assert tight is not None
    try:
        assert tight.granted_mb == 8 * 1024
        assert tight.granted_max_mb is not None and tight.granted_max_mb <= 17 * 1024
    finally:
        tight.release()


@pytest.mark.asyncio
async def test_steps_path_delivers_elastic_heap_tokens_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roomy_host_memory: None,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: HOST_64)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 60 * GIB)
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: BUDGET_64)

    suite_dir = tmp_path / "packs" / "synth-elastic" / "1.0.0"
    tool_dir = suite_dir / "tools" / "synth-step-jvm"
    tool_dir.mkdir(parents=True)
    suite = {
        "pack_schema": 1, "id": "synth-elastic", "version": "1.0.0", "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta = {
        "id": "synth-step-jvm",
        "label": "Synth Step JVM",
        "summary": "Steps pack verifying elastic JVM heap placeholders",
        "family": ["convert"],
        "binary": {"program": "python"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "file", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.json", "type": "file", "required": True}],
        "params": [{"name": "ram_gb", "type": "int", "core": True, "min": 1, "description": "Heap GiB"}],
        "resources": {
            "jvm_heap": {
                "base_mb": 0, "floor_mb": 16384, "min_mb": 8192,
                "scale_with_host": True, "round_to_gb": True, "min_gb": {"param": "ram_gb"},
            },
        },
        "run": {
            "form": "steps",
            "steps": {
                "steps": [{
                    "args": [
                        "binary",
                        "const:-c",
                        (
                            "const:import json, os, pathlib, sys; "
                            "pathlib.Path('out.json').write_text(json.dumps("
                            "{'argv': sys.argv[1:], 'mb': os.environ.get('MSRYZEN_HEAP_MB'), "
                            "'max_mb': os.environ.get('MSRYZEN_HEAP_MAX_MB'), "
                            "'max_gb': os.environ.get('MSRYZEN_HEAP_MAX_GB')}))"
                        ),
                        "const:-Xmx{MSRYZEN_HEAP_GB}G",
                        "const:--max={MSRYZEN_HEAP_MAX_GB}G",
                    ],
                }],
            },
        },
    }
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    loaded = pack_loader.load_suite(suite_dir, origin="builtin", strict=True)
    spec = loaded["synth-step-jvm"]

    # Direct build_command path resolves both baseline and elastic max placeholders.
    direct = spec.build_command({"binary_path": sys.executable, "ram_gb": 8}, (tmp_path / "a.mzML",), tmp_path)
    assert "-Xmx8G" in direct and "--max=46G" in direct

    # Live run_tool_process path delivers live leased baseline and elastic max via env & argv.
    mz = tmp_path / "in" / "a.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>", encoding="utf-8")
    out = tmp_path / "out"
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        spec, (InputSpec(path=str(mz), input_type=InputType.PRIMARY, name="spectra"),),
        out, {"binary_path": sys.executable, "ram_gb": 8, "run_id": "step-el"}, cfg,
    )
    assert res.status == "completed", res.error_message
    got = json.loads((out / "out.json").read_text(encoding="utf-8"))
    assert got["argv"] == ["-Xmx8G", "--max=46G"]
    assert got["mb"] == str(8 * 1024)
    assert got["max_mb"] == str(46 * 1024)
    assert got["max_gb"] == "46"


def test_msfragger_wrapper_expands_ram8_to_22g_and_splits_big_at_46g(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: HOST_64)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 60 * GIB)
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: BUDGET_64)

    spec = TOOL_SPECS["msfragger-closed"]
    assert spec.pack is not None
    jvm_decl = spec.pack.meta["resources"]["jvm_heap"]
    assert "min_gb" in jvm_decl and "param" not in jvm_decl

    # 1. Explicit ram_gb=24 on a small DB stays at -Xmx24G.
    src = tmp_path / "src"
    src.mkdir()
    mz = src / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    small_db = src / "small.fasta"
    small_db.write_text(">sp|P1|A\nMKAAGLLKR\n>rev_sp|P1|A\nRKLLGAAKM\n", encoding="utf-8")
    base_params = {
        n: p.default for n, p in spec.param_defs.items() if p.default is not None
    }
    out_small = tmp_path / "out_small"
    out_small.mkdir()
    res_small = wrapper_exec.dry_run(
        spec,
        {**base_params, "binary_path": "/opt/MSFragger-4.4.jar", "database_path": str(small_db),
         "ram_gb": 24, "_workspace_root": str(tmp_path)},
        (mz,),
        out_small,
    )
    assert res_small.inner_argv[1] == "-Xmx24G"

    # 2. ram_gb=8 with mid DB under heavy settings expands elastically to 22G unsplit, calibrate_mass=2.
    mid_seq = "K" + "ACDEFGHILMNQSTVWY" * 10 + "R"
    mid_db = src / "mid.fasta"
    mid_db.write_text(
        "".join(f">sp|P{i}|T\n{mid_seq}\n>rev_sp|P{i}|T\n{mid_seq}\n" for i in range(400)),
        encoding="utf-8",
    )
    heavy = {
        "num_enzyme_termini": 0,
        "digest_min_length": 7,
        "digest_max_length": 50,
        "variable_mods": "15.9949 M 3; 42.0106 [^ 1; 79.96633 STY 3",
        "max_variable_mods_per_peptide": 4,
    }
    out_mid = tmp_path / "out_mid"
    out_mid.mkdir()
    res_mid = wrapper_exec.dry_run(
        spec,
        {**base_params, **heavy, "binary_path": "/opt/MSFragger-4.4.jar", "database_path": str(mid_db),
         "ram_gb": 8, "_workspace_root": str(tmp_path)},
        (mz,),
        out_mid,
    )
    assert res_mid.inner_argv[0] == "java"
    heap_gb = int(res_mid.inner_argv[1].removeprefix("-Xmx").removesuffix("G"))
    assert 8 < heap_gb <= 46, res_mid.inner_argv
    assert "calibrate_mass = 2" in res_mid.files["fragger.params"]

    # Sanity check: load failure on bad elastic meta raises ToolpackError.
    with pytest.raises(ToolpackError):
        bad_suite = tmp_path / "bad_packs" / "s" / "1.0.0"
        (bad_suite / "tools" / "elastic-jvm-tool").mkdir(parents=True)
        (bad_suite / "suite.yml").write_text(
            yaml.safe_dump({"pack_schema": 1, "id": "s", "version": "1.0.0", "pack_rev": 1,
                            "license": {"spdx": "MIT", "redistributable": True},
                            "platforms": {"linux-64": {"source": "link"}}}, sort_keys=False),
            encoding="utf-8",
        )
        (bad_suite / "tools" / "elastic-jvm-tool" / "meta.yml").write_text(
            yaml.safe_dump(_base_meta({"base_mb": 0, "min_gb": 32, "max_gb": 16}), sort_keys=False),
            encoding="utf-8",
        )
        pack_loader.load_suite(bad_suite, origin="builtin", strict=True)

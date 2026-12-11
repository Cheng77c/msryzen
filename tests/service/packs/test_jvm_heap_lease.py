"""Tests for declarative ``resources.jvm_heap`` host pre-lease and MSRYZEN_HEAP_MB delivery."""
from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import jvm_heap, limits, packs, sandbox, seccomp, toolsandbox
from topdown_agent.service import msfragger_memory as mm
from topdown_agent.service.execution import build as exec_build
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec
from topdown_agent.service.toolpacks import ToolpackError

PY = sys.executable
GIB = 1024**3
MIB = 1024**2
CAP_48 = int(48 * GIB * 0.8)  # 38.37 GiB -> ceiling 34 GiB


@pytest.fixture(autouse=True)
def _clean_leases(monkeypatch: pytest.MonkeyPatch) -> Any:
    limits._jvm_sections.cache_clear()
    limits._LEASES.clear()
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 64 * GIB)
    yield
    limits._LEASES.clear()
    limits._jvm_sections.cache_clear()


def _suite_doc(suite_id: str = "jvm-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _jvm_meta(
    tool_id: str = "jvm-tool",
    *,
    jvm_heap_decl: Any,
    run_block: dict[str, Any] | None = None,
    extra_params: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    params: list[dict[str, Any]] = [
        {"name": "threads", "type": "int", "default": 4, "core": True, "min": 1, "description": "Threads"},
        {"name": "ram_gb", "type": "int", "core": True, "min": 1, "description": "Optional RAM override"},
    ]
    if extra_params:
        params.extend(extra_params)
    run_cfg = run_block or {
        "form": "wrapper",
        "script": "scripts/run.py",
        "args": ["{output_dir}", "{MSRYZEN_HEAP_MB}"],
    }
    return {
        "id": tool_id,
        "label": "JVM Tool",
        "summary": "Synthetic JVM tool for heap pre-lease tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".mzML", ".fasta"],
        "inputs": [
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
            {"role": "database", "type": "fasta", "extensions": [".fasta"], "optional": True},
        ],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": params,
        "resources": {"jvm_heap": jvm_heap_decl},
        "run": run_cfg,
    }


def _write_jvm_pack(
    packs_root: Path,
    *,
    jvm_heap_decl: dict[str, Any],
    script_body: str,
    tool_id: str = "jvm-tool",
    args: list[str] | None = None,
    extra_params: list[dict[str, Any]] | None = None,
) -> Any:
    suite = _suite_doc()
    run_block = {
        "form": "wrapper",
        "script": "scripts/run.py",
        "args": args if args is not None else ["{output_dir}", "{MSRYZEN_HEAP_MB}"],
    }
    meta = _jvm_meta(tool_id=tool_id, jvm_heap_decl=jvm_heap_decl, run_block=run_block, extra_params=extra_params)
    suite_dir = packs_root / "jvm-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    script_path = tool_dir / "scripts" / "run.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_body, encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root)
    return loaded[tool_id]


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


# ── schema validation & load-time rejection ──────────────────────────────────


def test_schema_accepts_closed_jvm_heap_declaration() -> None:
    decl = {
        "base_mb": 2048,
        "min_mb": 2048,
        "floor_mb": 16384,
        "max_mb": 65536,
        "safety_factor": 1.25,
        "scale_with_host": True,
        "round_to_gb": True,
        "param": "ram_gb",
        "param_unit": "gb",
        "env": "MSRYZEN_HEAP_MB",
        "terms": [
            {"source": "input_mb", "role": "database", "per_unit_mb": 4.0},
            {"source": "threads", "per_unit_mb": 256.0},
            {"source": "param", "param": "peptides", "per_unit_bytes": 60.0},
        ],
    }
    meta = _jvm_meta(jvm_heap_decl=decl)
    assert pack_schema.meta_problems(meta, origin="builtin") == []


@pytest.mark.parametrize(
    "bad_heap",
    [
        "max(2048, fasta_mb * 4)",
        {"formula": "max(2048, fasta_mb * 4)", "env": "MSRYZEN_HEAP_MB"},
        {"unknown_key": 1024, "base_mb": 1024},
        {"base_mb": -1},
        {"base_mb": 1024, "terms": [{"source": "eval_expr", "per_unit_mb": 1}]},
        {"base_mb": 1024, "terms": [{"source": "param", "per_unit_mb": 1}]},
        {"base_mb": 1024, "terms": [{"source": "threads"}]},
        {"base_mb": 1024, "env": "invalid-env-name"},
        {"base_mb": 1024, "env": "PATH"},
        {"base_mb": 1024, "env": "LD_PRELOAD"},
        {"base_mb": 1024, "env": "HEAP_MB"},
        {"base_mb": 1024, "env": "MSRYZEN_"},
        {"base_mb": 2048, "min_mb": 8192, "max_mb": 4096},
        {"base_mb": 512, "round_to_gb": True, "max_mb": 512},
    ],
)
def test_schema_rejects_invalid_jvm_heap_and_unsatisfiable_bounds(bad_heap: Any) -> None:
    meta = _jvm_meta(jvm_heap_decl=bad_heap)
    assert pack_schema.meta_problems(meta, origin="builtin"), f"expected schema rejection for {bad_heap!r}"


@pytest.mark.parametrize(
    ("bad_decl", "match"),
    [
        ({"base_mb": 1024, "env": "LD_PRELOAD"}, "env"),
        ({"base_mb": 1024, "env": "PATH"}, "env"),
        ({"base_mb": 2048, "min_mb": 8192, "max_mb": 4096}, "min_mb"),
        ({"base_mb": 512, "round_to_gb": True, "max_mb": 512}, "round_to_gb"),
    ],
)
def test_pack_loader_rejects_bad_jvm_heap_env_and_bounds(
    tmp_path: Path, bad_decl: dict[str, Any], match: str,
) -> None:
    with pytest.raises(ToolpackError, match=match):
        _write_jvm_pack(tmp_path / "packs", jvm_heap_decl=bad_decl, script_body="print('ok')\n")


# ── pure formula evaluation ──────────────────────────────────────────────────


def test_formula_evaluates_input_size_threads_and_safety(tmp_path: Path) -> None:
    db = tmp_path / "db.fasta"
    db.write_bytes(b"A" * (10 * MIB))  # 10 MiB
    decl = {
        "base_mb": 1024,
        "safety_factor": 1.5,
        "terms": [
            {"source": "input_mb", "role": "database", "per_unit_mb": 100.0},
            {"source": "threads", "per_unit_mb": 128.0},
        ],
    }
    plan = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(
            tool="jvm-tool",
            params={"threads": 4},
            inputs=(db,),
            input_roles={"database": (db,)},
            budget_bytes=CAP_48,
        ),
    )
    # 1024 + 1.5 * (10 * 100 + 4 * 128) = 1024 + 1.5 * 1512 = 3292 MiB
    assert plan.wanted_mb == 3292
    assert plan.planned_mb == 3292
    assert plan.clamped_to_host is False
    assert plan.env_var == "MSRYZEN_HEAP_MB"


def test_formula_clamps_to_host_cap_and_records_note() -> None:
    decl = {
        "base_mb": 2048,
        "terms": [{"source": "threads", "per_unit_mb": 8192.0}],
    }
    plan = jvm_heap.evaluate_jvm_heap(
        decl,
        jvm_heap.JvmHeapInputs(tool="jvm-tool", params={"threads": 16}, inputs=(), budget_bytes=CAP_48),
    )
    assert plan.wanted_mb == 2048 + 16 * 8192
    assert plan.planned_mb == 34 * 1024
    assert plan.clamped_to_host is True
    assert "34" in plan.note


# ── end-to-end delivery via MSRYZEN_HEAP_MB & argv template ──────────────────


async def test_jvm_heap_delivered_via_env_and_argv_to_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 40 * GIB)

    body = (
        "import os, pathlib, sys\n"
        "out_dir, arg_heap = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "env_heap = os.environ.get('MSRYZEN_HEAP_MB', '')\n"
        "(out_dir / 'out.tsv').write_text(f'{env_heap}\\t{arg_heap}\\n', encoding='utf-8')\n"
    )
    spec = _write_jvm_pack(
        tmp_path / "packs",
        jvm_heap_decl={"base_mb": 4096, "min_mb": 2048, "terms": [{"source": "threads", "per_unit_mb": 512.0}]},
        script_body=body,
        args=["{output_dir}", "{MSRYZEN_HEAP_MB}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "threads": 4, "run_id": "heap-env"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    env_heap, arg_heap = (out_dir / "out.tsv").read_text(encoding="utf-8").strip().split("\t")
    assert env_heap == "6144"
    assert arg_heap == "6144"
    assert limits._LEASES == {}


async def test_jvm_heap_clamped_to_host_cap_is_recorded_and_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 40 * GIB)

    body = (
        "import os, pathlib, sys\n"
        "(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text(os.environ['MSRYZEN_HEAP_MB'], encoding='utf-8')\n"
    )
    spec = _write_jvm_pack(
        tmp_path / "packs",
        jvm_heap_decl={"base_mb": 2048, "min_mb": 2048, "terms": [{"source": "threads", "per_unit_mb": 8192.0}]},
        script_body=body,
        args=["{output_dir}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "threads": 16, "run_id": "heap-clamp"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out_dir / "out.tsv").read_text(encoding="utf-8").strip() == str(34 * 1024)
    heap_rec = res.metadata["execution"]["heap"][0]
    assert heap_rec["wanted_mb"] == 2048 + 16 * 8192
    assert heap_rec["granted_mb"] == 34 * 1024
    assert heap_rec["clamped_to_host"] is True


async def test_jvm_heap_refused_when_insufficient_never_starts_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 5 * GIB)

    marker = tmp_path / "should_not_start.marker"
    body = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('STARTED')\n"
    spec = _write_jvm_pack(
        tmp_path / "packs",
        jvm_heap_decl={"base_mb": 16384, "min_mb": 12288},
        script_body=body,
        args=["{output_dir}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": "heap-refused"},
        _cfg(),
    )
    assert res.status == "failed"
    assert res.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert res.metadata.get("limit_dimension") == "MEM"
    assert not marker.exists(), "process must not start when JVM heap pre-lease is refused"
    assert limits._LEASES == {}


async def test_jvm_heap_concurrent_pre_leases_serialize_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 30 * GIB)

    body = (
        "import os, pathlib, sys, time\n"
        "t0 = time.time(); time.sleep(0.6); t1 = time.time()\n"
        "(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text("
        "f\"{os.environ['MSRYZEN_HEAP_MB']} {t0} {t1}\\n\", encoding='utf-8')\n"
    )
    spec = _write_jvm_pack(
        tmp_path / "packs",
        jvm_heap_decl={"base_mb": 25 * 1024, "min_mb": 12 * 1024},
        script_body=body,
        args=["{output_dir}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    inp = (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),)

    r1, r2 = await asyncio.gather(
        run_tool_process(spec, inp, tmp_path / "out-1", {"binary_path": PY, "run_id": "c1"}, _cfg()),
        run_tool_process(spec, inp, tmp_path / "out-2", {"binary_path": PY, "run_id": "c2"}, _cfg()),
    )
    assert r1.status == "completed" and r2.status == "completed", (r1.error_message, r2.error_message)
    spans = []
    for d in (tmp_path / "out-1", tmp_path / "out-2"):
        heap_mb, s, e = (d / "out.tsv").read_text(encoding="utf-8").split()
        assert heap_mb == str(25 * 1024)
        spans.append((float(s), float(e)))
    (_, e1), (s2, _) = sorted(spans)
    assert s2 >= e1, f"concurrent 25 GiB leases overlapped on a 30 GiB host: {spans}"
    assert limits._LEASES == {}


async def test_jvm_heap_cancel_while_waiting_leaves_no_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 30 * GIB)
    holder = limits.HeapLease(25)
    limits._LEASES[holder.id] = holder
    plan = jvm_heap.evaluate_jvm_heap(
        {"base_mb": 25 * 1024, "min_mb": 12 * 1024},
        jvm_heap.JvmHeapInputs(tool="jvm-tool", params={}, inputs=(), budget_bytes=CAP_48),
    )
    cancel = asyncio.Event()
    waiter = asyncio.create_task(resource_gate.GATE.lease_jvm_heap(plan, cancel_requested=cancel))
    await asyncio.sleep(0.2)
    assert not waiter.done()
    cancel.set()
    got = await asyncio.wait_for(waiter, timeout=5.0)
    holder.release()
    assert got is None
    assert limits._LEASES == {}


def test_bwrap_argv_receives_setenv_msryzen_heap_mb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_which = toolsandbox.shutil.which
    monkeypatch.setattr(
        toolsandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name),
    )
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    wrapped = toolsandbox.build_argv(["/bin/true", "{MSRYZEN_HEAP_MB}"], output_root=out_dir)
    updated = exec_build.inject_heap_into_argv(wrapped, "MSRYZEN_HEAP_MB", 16384)
    detached = seccomp.detach(updated)
    sep = detached.index("--")
    assert detached[sep - 3 : sep] == ["--setenv", "MSRYZEN_HEAP_MB", "16384"]
    assert detached[sep + 2] == "16384"
    toolsandbox.verify_launch_mounts(updated)


# ── equivalence with MSFragger memory planning (>= 3 input scales) ───────────


@pytest.mark.parametrize(
    ("peptides", "modified_peptides", "requested_gb", "avail_gib"),
    [
        (1_000_000, 5_000_000, None, 40),       # small DB: host-scaled floor (33 GiB)
        (50_000_000, 350_000_000, 16, 40),      # medium DB: index estimate raises above requested 16 GiB -> 22 GiB
        (155_000_000, 770_000_000, 96, 40),     # large DB: exceeds host cap -> clamped to 34 GiB
        (10_000_000, 50_000_000, 30, 20),       # free-memory constrained -> squeezed to 17 GiB
    ],
)
async def test_jvm_heap_declaration_matches_msfragger_xmx_across_input_scales(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    peptides: int,
    modified_peptides: int,
    requested_gb: int | None,
    avail_gib: int,
) -> None:
    """Declarative jvm_heap pre-lease grants the exact same heap size as MSFragger's -Xmx rewrite."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 48 * GIB)
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: avail_gib * GIB)

    floor_gb = limits.default_ram_gb(16, tool="msfragger-closed", total_mem_bytes=48 * GIB)
    est = mm.IndexEstimate(peptides=peptides, modified_peptides=modified_peptides, sampled_peptides=1000)
    legacy_plan = mm.plan_memory(
        requested_gb=requested_gb,
        floor_gb=floor_gb,
        budget_bytes=CAP_48,
        estimate=est,
        split_available=True,
    )
    assert legacy_plan.feasible
    legacy_dec = limits.HeapDecision(
        "msfragger-closed", legacy_plan.heap_gb, legacy_plan.min_gb or 8, requested_gb,
    )
    legacy_granted_gb, legacy_lease = limits.lease_heap(legacy_dec)
    legacy_lease.release()

    msf_decl = {
        "base_mb": int(mm.HEAP_BASE_GIB * 1024),
        "floor_mb": 16 * 1024,
        "scale_with_host": True,
        "param": "ram_gb",
        "param_unit": "gb",
        "safety_factor": mm.ESTIMATE_SAFETY,
        "round_to_gb": True,
        "env": "MSRYZEN_HEAP_MB",
        "terms": [
            {"source": "param", "param": "peptides", "per_unit_bytes": mm.HEAP_BYTES_PER_PEPTIDE},
            {"source": "param", "param": "modified_peptides", "per_unit_bytes": mm.HEAP_BYTES_PER_MODIFIED_PEPTIDE},
        ],
    }
    body = (
        "import os, pathlib, sys\n"
        "(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text(os.environ['MSRYZEN_HEAP_MB'], encoding='utf-8')\n"
    )
    spec = _write_jvm_pack(
        tmp_path / "packs",
        jvm_heap_decl=msf_decl,
        script_body=body,
        args=["{output_dir}"],
        extra_params=[
            {"name": "peptides", "type": "int", "default": 0, "description": "Peptide count"},
            {"name": "modified_peptides", "type": "int", "default": 0, "description": "Modified peptide count"},
        ],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    run_params: dict[str, Any] = {
        "binary_path": PY,
        "peptides": peptides,
        "modified_peptides": modified_peptides,
        "run_id": f"eq-{peptides}",
    }
    if requested_gb is not None:
        run_params["ram_gb"] = requested_gb

    inp = (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),)
    res = await run_tool_process(spec, inp, out_dir, run_params, _cfg())
    assert res.status == "completed", res.error_message
    granted_mb = int((out_dir / "out.tsv").read_text(encoding="utf-8").strip())
    assert granted_mb == legacy_granted_gb * 1024


async def test_jvm_heap_delivered_to_command_form_env_and_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Command-form pack with resources.jvm_heap gets MSRYZEN_HEAP_MB in env and argv."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 40 * GIB)

    meta = _jvm_meta(
        tool_id="cmd-jvm-tool",
        jvm_heap_decl={"base_mb": 3072, "min_mb": 1024, "terms": [{"source": "threads", "per_unit_mb": 256.0}]},
        run_block={
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    )
    packs_root = tmp_path / "packs"
    suite_dir = packs_root / "jvm-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / "cmd-jvm-tool"
    tool_dir.mkdir(parents=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(), sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    spec = packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root)[
        "cmd-jvm-tool"
    ]
    code = (
        "import os, pathlib, sys\n"
        "(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text("
        "f\"{os.environ.get('MSRYZEN_HEAP_MB', '')}\\t{sys.argv[2]}\\n\", encoding='utf-8')\n"
    )
    cmd_spec = replace(
        spec,
        build_command=lambda _p, _i, out: [PY, "-c", code, str(out), "{MSRYZEN_HEAP_MB}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        cmd_spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "threads": 4, "run_id": "cmd-heap"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    env_val, argv_val = (out_dir / "out.tsv").read_text(encoding="utf-8").strip().split("\t")
    assert env_val == "4096"
    assert argv_val == "4096"


async def test_legacy_xmx_rewrite_preserved_for_tools_without_jvm_heap_decl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy tools without pack resources.jvm_heap still rewrite -Xmx in argv."""
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 20 * GIB)
    show = "import sys; print(sys.argv[1])"

    def _build(_p: dict[str, Any], _i: tuple[Path, ...], _out: Path) -> list[str]:
        limits.note_decision(limits.HeapDecision("legacy-jvm", 25, 4))
        return [PY, "-c", show, "-Xmx25G"]

    argv_spec = ToolSpec(
        name="legacy-jvm",
        default_binary=PY,
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=_build,
    )
    res = await run_tool_process(
        argv_spec, (), tmp_path / "out", {"binary_path": PY, "run_id": "legacy-xmx"}, _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert Path(res.log_file).read_text(encoding="utf-8").strip() == "-Xmx17G"

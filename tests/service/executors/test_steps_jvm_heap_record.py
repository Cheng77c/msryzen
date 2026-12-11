"""Tests for shared jvm_heap recording across steps (argv + render_config) and wrapper."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.executors.test_steps_mj import GIB, PY, _cfg, _load_synth, _synth_meta
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import hookkit, jvm_heap, limits, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.runner import run_tool_process

_JVM_HEAP_DECL: dict[str, Any] = {
    "base_mb": 0,
    "floor_mb": 16384,
    "min_mb": 8192,
    "scale_with_host": True,
    "round_to_gb": True,
    "param": "ram_gb",
    "param_unit": "gb",
}


@pytest.fixture
def _pin_host_mem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "safe_usable_mem_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(limits, "discover_config_path", lambda: None)
    monkeypatch.setattr(limits, "_leased_bytes", lambda: 0)
    limits.take_decision()
    if hasattr(jvm_heap, "take_heap_env"):
        jvm_heap.take_heap_env()


def test_steps_argv_heap_token_records_heap_decision_and_env(tmp_path: Path, _pin_host_mem: None) -> None:
    meta = _synth_meta(
        "synth-heap-argv",
        params=[{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "const:-Xmx{MSRYZEN_HEAP_GB}G", "input:raw"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-heap-argv", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"

    cmd_default = spec.build_command({"binary_path": PY}, (raw,), out)
    assert "-Xmx44G" in cmd_default
    dec_default = limits.take_decision()
    assert dec_default is not None
    assert (
        dec_default.tool, dec_default.heap_gb, dec_default.min_gb,
        dec_default.requested_gb, dec_default.wanted_gb,
    ) == ("synth-heap-argv", 44, 8, None, None)
    assert jvm_heap.take_heap_env() == {"MSRYZEN_HEAP_MB": "45056"}

    cmd_explicit = spec.build_command({"binary_path": PY, "ram_gb": 8}, (raw,), out)
    assert "-Xmx8G" in cmd_explicit
    dec_explicit = limits.take_decision()
    assert dec_explicit is not None
    assert (
        dec_explicit.tool, dec_explicit.heap_gb, dec_explicit.min_gb,
        dec_explicit.requested_gb, dec_explicit.wanted_gb,
    ) == ("synth-heap-argv", 8, 8, 8, None)
    assert jvm_heap.take_heap_env() == {"MSRYZEN_HEAP_MB": "8192"}


def test_steps_preview_substitutes_heap_without_leaking_thread_state(tmp_path: Path, _pin_host_mem: None) -> None:
    meta = _synth_meta(
        "synth-heap-preview",
        params=[{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "const:-Xmx{MSRYZEN_HEAP_GB}G", "input:raw"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-heap-preview", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")

    with hookkit.preview():
        cmd = spec.build_command({"binary_path": PY, "ram_gb": 12}, (raw,), tmp_path / "out")
    assert "-Xmx12G" in cmd
    assert limits.take_decision() is None
    assert jvm_heap.take_heap_env() is None


async def test_steps_render_config_heap_token_substitutes_and_records_direct_and_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pin_host_mem: None,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "cfg = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'); "
        "(pathlib.Path(sys.argv[1]) / 'ok.out').write_text(cfg, encoding='utf-8')"
    )
    meta = _synth_meta(
        "synth-heap-cfg",
        params=[
            {"name": "ram_gb", "type": "int", "min": 1, "core": True},
            {"name": "code", "type": "str", "default": script},
        ],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "prepare": [
                {
                    "render_config": {
                        "filename": "tool.params",
                        "format": "keyvalue",
                        "fields": [
                            {"key": "heap_gb", "value": "const:{MSRYZEN_HEAP_GB}"},
                            {"key": "heap_mb", "value": "const:{MSRYZEN_HEAP_MB}"},
                        ],
                    },
                },
            ],
            "steps": [{
                "args": [
                    "binary", "const:-c", "param:str:code",
                    "output_dir", "output_file:tool.params", "input:raw",
                ],
            }],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-heap-cfg", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")

    out_direct = tmp_path / "out_direct"
    out_direct.mkdir()
    spec.build_command({"binary_path": PY, "code": script, "ram_gb": 10}, (raw,), out_direct)
    assert (out_direct / "tool.params").read_text(encoding="utf-8") == "heap_gb = 10\nheap_mb = 10240\n"
    dec = limits.take_decision()
    assert dec is not None and (dec.tool, dec.heap_gb, dec.requested_gb) == ("synth-heap-cfg", 10, 10)
    assert jvm_heap.take_heap_env() == {"MSRYZEN_HEAP_MB": "10240"}

    # Live run defers config substitution until lease so low available memory squeezes 32G -> 17G.
    out_live = tmp_path / "out_live"
    out_live.mkdir()
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 20 * GIB)
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(raw), input_type=InputType.PRIMARY, name=raw.name),),
        out_live,
        {"binary_path": PY, "code": script, "ram_gb": 32, "run_id": "cfg-squeeze"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out_live / "ok.out").read_text(encoding="utf-8") == "heap_gb = 17\nheap_mb = 17408\n"
    claimed_names = {Path(p).name for p in res.output_files}
    assert "ok.out" in claimed_names
    assert "tool.params" not in claimed_names


def test_steps_without_heap_tokens_skips_heap_recording(tmp_path: Path, _pin_host_mem: None) -> None:
    meta = _synth_meta(
        "synth-no-token",
        params=[{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "input:raw"]}],
            "chain": "none",
        },
    )
    spec = _load_synth(tmp_path, "synth-no-token", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    spec.build_command({"binary_path": PY, "ram_gb": 8}, (raw,), tmp_path / "out")
    assert limits.take_decision() is None
    assert jvm_heap.take_heap_env() is None


def test_steps_and_wrapper_share_jvm_heap_env_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pin_host_mem: None,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    steps_meta = _synth_meta(
        "synth-share-steps",
        params=[{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "const:-Xmx{MSRYZEN_HEAP_GB}G", "input:raw"]}],
            "chain": "none",
        },
    )
    steps_spec = _load_synth(tmp_path / "s", "synth-share-steps", steps_meta)

    wrap_script_dir = (
        tmp_path / "w" / "packs" / "synth-share-wrap-suite" / "1.0.0"
        / "tools" / "synth-share-wrap" / "scripts"
    )
    wrap_script_dir.mkdir(parents=True, exist_ok=True)
    (wrap_script_dir / "run.py").write_text(
        "import json, os, sys\n"
        "idx = sys.argv.index('--dry-run')\n"
        "payload = {'inner_argv': ['java', f\"-Xmx{os.environ['MSRYZEN_HEAP_GB']}G\"]}\n"
        "open(sys.argv[idx + 1], 'w').write(json.dumps(payload))\n",
        encoding="utf-8",
    )
    wrap_meta = _synth_meta(
        "synth-share-wrap",
        params=[{"name": "ram_gb", "type": "int", "min": 1, "core": True}],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        run={"form": "wrapper", "script": "scripts/run.py"},
    )
    wrap_spec = _load_synth(tmp_path / "w", "synth-share-wrap", wrap_meta)

    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out_w = tmp_path / "out_w"
    out_w.mkdir()
    dry = wrapper_exec.dry_run(wrap_spec, {"binary_path": PY, "ram_gb": 16}, (raw,), out_w)
    steps_spec.build_command({"binary_path": PY, "ram_gb": 16}, (raw,), tmp_path / "out_s")
    assert jvm_heap.take_heap_env() == dry.env == {"MSRYZEN_HEAP_MB": "16384"}


async def test_multistep_render_config_rerenders_from_template_when_step1_squeezes_heap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _pin_host_mem: None,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "cfg = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'); "
        "(pathlib.Path(sys.argv[1]) / sys.argv[3]).write_text(cfg, encoding='utf-8')"
    )
    meta = _synth_meta(
        "synth-multi-cfg",
        params=[
            {"name": "ram_gb", "type": "int", "min": 1, "core": True},
            {"name": "code", "type": "str", "default": script},
        ],
        inputs=[{"role": "raw", "type": "file", "extensions": [".dat"]}],
        outputs=[{"pattern": "*.out", "type": "file", "required": True}],
        resources={"jvm_heap": dict(_JVM_HEAP_DECL)},
        steps_decl={
            "inputs": {"raw": {"suffixes": [".dat"]}},
            "prepare": [
                {
                    "render_config": {
                        "filename": "tool.params",
                        "format": "keyvalue",
                        "fields": [
                            {"key": "heap_gb", "value": "const:{MSRYZEN_HEAP_GB}"},
                            {"key": "heap_mb", "value": "const:{MSRYZEN_HEAP_MB}"},
                        ],
                    },
                },
            ],
            "steps": [
                {
                    "args": [
                        "binary", "const:-c", "param:str:code",
                        "output_dir", "output_file:tool.params", "const:step0.out", "input:raw",
                    ],
                },
                {
                    "args": [
                        "binary", "const:-c", "param:str:code",
                        "output_dir", "output_file:tool.params", "const:step1.out", "input:raw",
                    ],
                },
            ],
            "chain": "bash",
        },
    )
    spec = _load_synth(tmp_path, "synth-multi-cfg", meta)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    # Step 0 sees 64 GiB free (24G granted); step 1 sees 15 GiB free (squeezed to 12G).
    avail_readings = iter([64 * GIB, 15 * GIB])
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: next(avail_readings, 15 * GIB))
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(raw), input_type=InputType.PRIMARY, name=raw.name),),
        out,
        {"binary_path": PY, "code": script, "ram_gb": 24, "run_id": "multi-cfg-squeeze"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out / "step0.out").read_text(encoding="utf-8") == "heap_gb = 24\nheap_mb = 24576\n"
    assert (out / "step1.out").read_text(encoding="utf-8") == "heap_gb = 12\nheap_mb = 12288\n"


def test_heap_env_values_with_msryzen_heap_gb_records_and_passes_gib() -> None:
    recorded, proc = jvm_heap.heap_env_values(jvm_heap.DEFAULT_JVM_HEAP_GB_ENV, 16384)
    assert recorded == {"MSRYZEN_HEAP_GB": "16"}
    assert proc == {"MSRYZEN_HEAP_GB": "16"}

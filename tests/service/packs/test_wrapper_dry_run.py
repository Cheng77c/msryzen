"""Tests for the ``run.form: wrapper`` dry-run interface and golden check-wrapper wiring."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent import platform_layer
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import (
    checks,
    hookkit,
    jvm_heap,
    limits,
    packs,
    roots,
    sandbox,
    seccomp,
    specs,
    toolsandbox,
    trust,
)
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ExecutionError, InputError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.service import ToolService

PY = sys.executable
GIB = 1024**3
MIB = 1024**2
REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_GOLDEN_DIR = REPO_ROOT / "scripts" / "golden"


def _load_golden_module(name: str) -> Any:
    path = SCRIPTS_GOLDEN_DIR / f"{name}.py"
    if str(SCRIPTS_GOLDEN_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_GOLDEN_DIR))
    mod_spec = importlib.util.spec_from_file_location(name, path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[name] = mod
    mod_spec.loader.exec_module(mod)
    return mod


def _suite_doc(suite_id: str = "dryrun-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _write_synthetic_wrapper_pack(
    packs_root: Path,
    *,
    script_body: str,
    suite_id: str = "dryrun-suite",
    tool_id: str = "synthetic-wrap",
    script_rel: str = "scripts/wrap.py",
    args: list[str] | None = None,
    origin: str = "builtin",
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Any]:
    suite = _suite_doc(suite_id=suite_id)
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": "Synthetic Wrapper",
        "summary": "Synthetic wrapper pack for dry-run tests",
        "family": ["convert"],
        "binary": {"program": "synthetic-inner"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "result.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 2, "core": True, "min": 1, "description": "Threads"},
        ],
        "run": {
            "form": "wrapper",
            "script": script_rel,
            "args": args if args is not None else ["{binary}", "{output_dir}", "{param:threads}", "{input:spectra}"],
        },
    }
    if extra_meta:
        meta.update(extra_meta)
    suite_dir = packs_root / suite_id / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    script_path = tool_dir / script_rel
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_body, encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=packs_root)
    return suite_dir, loaded[tool_id]


def _apply_unavailable_sandbox(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    if mode == "windows":
        monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    elif mode == "desktop":
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    elif mode == "disabled_env":
        monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    elif mode == "missing_bwrap":
        orig_which = toolsandbox.shutil.which
        monkeypatch.setattr(toolsandbox.shutil, "which", lambda name: None if name == "bwrap" else orig_which(name))
    elif mode == "broken_bwrap":
        monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (False, "bubblewrap cannot create namespace"))


def _make_marker_inner_binary(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "inner_binary_executed.marker"
    inner = tmp_path / "synthetic-inner.sh"
    inner.write_text(f"#!/bin/sh\necho RAN > '{marker}'\n", encoding="utf-8")
    inner.chmod(0o755)
    return inner, marker


def _standard_wrapper_script(*, flag_suffix: str = "") -> str:
    return (
        "import argparse, json, pathlib, subprocess, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('binary')\n"
        "ap.add_argument('output_dir')\n"
        "ap.add_argument('threads')\n"
        "ap.add_argument('spectrum')\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ns = ap.parse_args()\n"
        "out = pathlib.Path(ns.output_dir)\n"
        "cfg = f'<cfg threads=\"{ns.threads}\" input=\"{ns.spectrum}\"/>\\n'\n"
        f"argv = [ns.binary, '--cfg', str(out / 'config.xml'), '--threads', ns.threads"
        f"{', ' + repr(flag_suffix) if flag_suffix else ''}]\n"
        "if ns.dry_run:\n"
        "    payload = {\n"
        "        'inner_argv': argv,\n"
        "        'env': {'WRAPPER_MODE': 'dry', 'THREADS_HINT': ns.threads},\n"
        "        'files': {'config.xml': cfg},\n"
        "        'layout': ['workspace/raw'],\n"
        "    }\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "(out / 'config.xml').write_text(cfg, encoding='utf-8')\n"
        "subprocess.run(argv, check=True)\n"
    )


def test_dry_run_does_not_launch_inner_binary_and_returns_plan(tmp_path: Path) -> None:
    """Dry-run computes inner_argv, env, files, and layout without invoking the inner binary."""
    inner_bin, inner_marker = _make_marker_inner_binary(tmp_path)
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs",
        script_body=_standard_wrapper_script(),
        script_rel="scripts/unique_dryrun_mod_7a1c.py",
        origin="builtin",
    )
    in_file = tmp_path / "inputs" / "sample.mzML"
    in_file.parent.mkdir()
    in_file.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"

    res = wrapper_exec.dry_run(
        spec,
        {"binary_path": str(inner_bin), "threads": 4},
        (in_file,),
        out_dir,
    )

    assert not inner_marker.exists()
    assert "unique_dryrun_mod_7a1c" not in sys.modules
    assert res.inner_argv == (str(inner_bin), "--cfg", str(out_dir / "config.xml"), "--threads", "4")
    assert res.env == {"THREADS_HINT": "4", "WRAPPER_MODE": "dry"}
    assert res.files["config.xml"] == f'<cfg threads="4" input="{in_file}"/>\n'
    assert res.files["workspace/raw/"] == "<dir>"
    assert "workspace/raw/" in res.layout
    assert res.steps == ({"run": list(res.inner_argv)},)
    assert not list(out_dir.glob(".msryzen-dryrun-*.json"))


def test_dry_run_computes_jvm_heap_env_from_available_mem_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dry-run evaluates resources.jvm_heap with caller-provided available_mem_bytes."""
    monkeypatch.setattr(limits, "discover_config_path", lambda: None)
    body = (
        "import argparse, json, os, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('output_dir')\n"
        "ap.add_argument('heap_arg')\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "heap_env = os.environ.get('MSRYZEN_HEAP_MB', '')\n"
        "payload = {\n"
        "    'inner_argv': ['java', f'-Xmx{heap_env}m', f'--arg={ns.heap_arg}'],\n"
        "    'env': {'INNER_FLAG': '1'},\n"
        "    'files': {},\n"
        "}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    jvm_decl = {
        "base_mb": 2048,
        "safety_factor": 1.0,
        "terms": [{"source": "input_mb", "role": "database", "per_unit_mb": 500.0}],
        "env": "MSRYZEN_HEAP_MB",
    }
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs",
        script_body=body,
        args=["{output_dir}", "{MSRYZEN_HEAP_MB}"],
        extra_meta={
            "supported_input_extensions": [".mzML", ".fasta"],
            "inputs": [
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {"role": "database", "type": "fasta", "extensions": [".fasta"], "optional": True},
            ],
            "resources": {"jvm_heap": jvm_decl},
        },
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    spec_file = in_dir / "a.mzML"
    spec_file.write_text("<mzML/>", encoding="utf-8")
    db_file = in_dir / "db.fasta"
    db_file.write_bytes(b"A" * (10 * MIB))  # 10 MiB -> base 2048 + 5000 = 7048 MiB

    res_large = wrapper_exec.dry_run(
        spec, {"binary_path": "java", "threads": 2}, (spec_file, db_file), tmp_path / "out_large",
        available_mem_bytes=64 * GIB,
    )
    expected_large = jvm_heap.evaluate_jvm_heap(
        jvm_decl,
        jvm_heap.JvmHeapInputs(
            tool=spec.name, params={"binary_path": "java", "threads": 2},
            inputs=(spec_file, db_file), input_roles=jvm_heap.inputs_by_role(spec, (spec_file, db_file)),
            total_mem_bytes=64 * GIB,
        ),
    )
    assert res_large.env == {"INNER_FLAG": "1", "MSRYZEN_HEAP_MB": str(expected_large.planned_mb)}
    assert res_large.inner_argv == ("java", f"-Xmx{expected_large.planned_mb}m", f"--arg={expected_large.planned_mb}")

    res_tight = wrapper_exec.dry_run(
        spec, {"binary_path": "java", "threads": 2}, (spec_file, db_file), tmp_path / "out_tight",
        available_mem_bytes=6 * GIB,
    )
    expected_tight = jvm_heap.evaluate_jvm_heap(
        jvm_decl,
        jvm_heap.JvmHeapInputs(
            tool=spec.name, params={"binary_path": "java", "threads": 2},
            inputs=(spec_file, db_file), input_roles=jvm_heap.inputs_by_role(spec, (spec_file, db_file)),
            total_mem_bytes=6 * GIB,
        ),
    )
    assert expected_tight.planned_mb < expected_large.planned_mb
    assert res_tight.env["MSRYZEN_HEAP_MB"] == str(expected_tight.planned_mb)
    assert res_tight.inner_argv == ("java", f"-Xmx{expected_tight.planned_mb}m", f"--arg={expected_tight.planned_mb}")


def test_dry_run_timeout_raises_error_and_cleans_temp_file(tmp_path: Path) -> None:
    """Dry-run enforces timeout_seconds, kills the child process, and removes temp JSON."""
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs",
        script_body="import time\ntime.sleep(30)\n",
        args=["{output_dir}"],
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"

    with pytest.raises((TimeoutError, ExecutionError), match="timed out"):
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), out_dir, timeout_seconds=0.3)

    assert not list(out_dir.glob(".msryzen-dryrun-*.json"))


@pytest.mark.parametrize("origin", ["user", "workspace"])
@pytest.mark.parametrize("mode", ["windows", "desktop", "disabled_env", "missing_bwrap", "broken_bwrap"])
def test_dry_run_refuses_non_builtin_pack_without_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, mode: str,
) -> None:
    """User and workspace wrapper packs fail closed in dry-run when the sandbox is unavailable."""
    marker = tmp_path / "script_ran.marker"
    body = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('RAN', encoding='utf-8')\n"
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs", script_body=body, args=["{output_dir}"], origin=origin,
    )
    _apply_unavailable_sandbox(monkeypatch, mode)
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")

    with pytest.raises(toolsandbox.SandboxUnavailable):
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), tmp_path / "out")

    assert not marker.exists()


def test_dry_run_allows_builtin_pack_without_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Official builtin wrapper packs can dry-run directly when bwrap is disabled."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    inner_bin, inner_marker = _make_marker_inner_binary(tmp_path)
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs", script_body=_standard_wrapper_script(), origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"

    res = wrapper_exec.dry_run(spec, {"binary_path": str(inner_bin), "threads": 3}, (in_file,), out_dir)
    assert not inner_marker.exists()
    assert res.inner_argv[-2:] == ("--threads", "3")


def test_dry_run_live_sandbox_blocks_network_and_input_writes(tmp_path: Path) -> None:
    """Under live bwrap, dry-run wrapper script cannot reach network or mutate inputs."""
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    body = (
        "import argparse, json, pathlib, socket\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('output_dir')\n"
        "ap.add_argument('spectrum')\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "def probe(fn):\n"
        "    try:\n"
        "        fn()\n"
        "        return 'ALLOWED'\n"
        "    except OSError as exc:\n"
        "        return f'DENIED:{type(exc).__name__}'\n"
        "net = probe(lambda: socket.create_connection(('1.1.1.1', 80), timeout=1).close())\n"
        "wr = probe(lambda: pathlib.Path(ns.spectrum).write_text('MUTATED', encoding='utf-8'))\n"
        "payload = {'inner_argv': ['inner-bin'], 'files': {'probe.json': json.dumps({'net': net, 'wr': wr})}}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    _, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs", script_body=body, args=["{output_dir}", "{input:spectra}"], origin="builtin",
    )
    in_file = tmp_path / "in" / "sample.mzML"
    in_file.parent.mkdir()
    in_file.write_text("IMMUTABLE", encoding="utf-8")

    res = wrapper_exec.dry_run(spec, {"binary_path": "inner-bin"}, (in_file,), tmp_path / "out")
    probe = json.loads(res.files["probe.json"])
    assert probe["net"].startswith("DENIED:")
    assert probe["wr"].startswith("DENIED:")
    assert in_file.read_text(encoding="utf-8") == "IMMUTABLE"


def test_dry_run_rejects_unsafe_paths_and_non_wrapper_spec(tmp_path: Path) -> None:
    """Dry-run fails closed on path traversal in output JSON and on non-wrapper specs."""
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('output_dir')\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "pathlib.Path(ns.dry_run).write_text(\n"
        "    json.dumps({'inner_argv': ['bin'], 'files': {'../escape.txt': 'x'}}), encoding='utf-8',\n"
        ")\n"
    )
    _, spec = _write_synthetic_wrapper_pack(tmp_path / "packs", script_body=body, args=["{output_dir}"])
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")

    with pytest.raises(ExecutionError, match="relative"):
        wrapper_exec.dry_run(spec, {"binary_path": "bin"}, (in_file,), tmp_path / "out")

    non_wrapper = next(s for s in specs.TOOL_SPECS.values() if not toolsandbox.is_wrapper_pack(s))
    with pytest.raises(DeclarationError):
        wrapper_exec.dry_run(non_wrapper, {}, (), tmp_path / "out2")


def test_dry_run_supports_multistep_and_disk_generated_layout(tmp_path: Path) -> None:
    """Dry-run supports multi-step plans and merges files/dirs written to output_dir."""
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('output_dir')\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "out = pathlib.Path(ns.output_dir)\n"
        "(out / 'sub' / 'nested').mkdir(parents=True, exist_ok=True)\n"
        "(out / 'sub' / 'generated.cfg').write_text('k=v\\n', encoding='utf-8')\n"
        "payload = {\n"
        "    'kind': 'plan',\n"
        "    'steps': [{'run': ['step1', '--init']}, {'run': ['step2', str(out / 'sub' / 'generated.cfg')]}],\n"
        "    'env': {'STEP_ENV': 'ok'},\n"
        "}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    _, spec = _write_synthetic_wrapper_pack(tmp_path / "packs", script_body=body, args=["{output_dir}"])
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"

    res = wrapper_exec.dry_run(spec, {"binary_path": "step1"}, (in_file,), out_dir)
    assert res.kind == "plan"
    assert res.inner_argv == ("step1", "--init")
    assert len(res.steps) == 2
    assert res.files["sub/generated.cfg"] == "k=v\n"
    assert res.files["sub/"] == "<dir>"
    assert res.files["sub/nested/"] == "<dir>"
    assert "sub/" in res.layout and "sub/nested/" in res.layout


def test_golden_check_wrapper_integration_parity_and_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Real wrapper dry-run integrates with scripts/golden check-wrapper (0 diff and DIFF)."""
    sections_mod = _load_golden_module("_sections")
    fx_mod = _load_golden_module("_fx")
    ct = _load_golden_module("capture_tooldefs")

    tool_name = "synthetic-wrap"
    suite_dir, spec = _write_synthetic_wrapper_pack(
        tmp_path / "packs",
        tool_id=tool_name,
        script_body=_standard_wrapper_script(),
        origin="builtin",
    )
    monkeypatch.setitem(specs.TOOL_SPECS, tool_name, spec)

    fake_tool_mod = types.ModuleType(f"tools.{tool_name}")
    fake_tool_mod.VARIANTS = {
        "main": fx_mod.V(files={"in/a.mzML": fx_mod.MZML}, inputs=["in/a.mzML"]),
    }
    monkeypatch.setitem(sys.modules, f"tools.{tool_name}", fake_tool_mod)

    ok_doc = sections_mod.tool_section(tool_name, REPO_ROOT)
    base_case = next(c for c in ok_doc["cases"] if c["id"] == "base")
    assert base_case["result"] == {
        "kind": "list",
        "steps": [{
            "run": [
                "/opt/golden/bin/synthetic-inner", "--cfg", "<ROOT>/case/out/config.xml", "--threads", "2",
            ],
        }],
    }
    assert base_case["env"] == {"THREADS_HINT": "2", "WRAPPER_MODE": "dry"}
    assert base_case["files_written"]["out/config.xml"] == '<cfg threads="2" input="<ROOT>/case/in/a.mzML"/>\n'
    assert base_case["files_written"]["out/workspace/raw/"] == "<dir>"

    golden_dir = tmp_path / "golden"
    (golden_dir / "tools").mkdir(parents=True)
    (golden_dir / "tools" / f"{tool_name}.json").write_text(json.dumps(ok_doc) + "\n", encoding="utf-8")

    capsys.readouterr()
    assert ct.check_wrapper(golden_dir, REPO_ROOT, tool_name, now_doc=ok_doc) == 0
    assert f"0 differing cases for wrapper {tool_name}" in capsys.readouterr().out

    # Introduce an artificial diff in the wrapper script and verify check-wrapper reports DIFF.
    script_path = suite_dir / "tools" / tool_name / "scripts" / "wrap.py"
    script_path.write_text(_standard_wrapper_script(flag_suffix="--extra-flag"), encoding="utf-8")
    diff_doc = sections_mod.tool_section(tool_name, REPO_ROOT)

    capsys.readouterr()
    assert ct.check_wrapper(golden_dir, REPO_ROOT, tool_name, now_doc=diff_doc) == 1
    diff_out = capsys.readouterr().out
    assert f"DIFF wrapper {tool_name}:" in diff_out
    assert "DIFF base.result:" in diff_out
    rules_mod = _load_golden_module("_golden_rules")
    assert any("--extra-flag" in d for d in rules_mod.compare_wrapper_cases(ok_doc, diff_doc))


# ── B.1–B.4: structured --context, {launcher}, shared validation, progress ────


def _write_context_wrapper_pack(
    packs_root: Path,
    *,
    script_body: str,
    run_block: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Any]:
    suite = _suite_doc(suite_id="ctx-suite")
    meta: dict[str, Any] = {
        "id": "ctx-wrap",
        "label": "Context Wrapper",
        "summary": "Synthetic wrapper pack testing structured context and validation",
        "family": ["convert"],
        "binary": {"program": "synth-inner"},
        "supported_input_extensions": [".mzML", ".d"],
        "inputs": [
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False, "multiple": True},
            {"role": "spectra_bruker_d", "type": "bruker_d", "extensions": [".d"], "required": False, "multiple": True},
            {"role": "database", "type": "fasta", "extensions": [], "as": "param:fasta_path"},
        ],
        "required_groups": ["spectra"],
        "outputs": [{"pattern": "out.json", "type": "json", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": None, "core": True, "min": 1, "description": "Threads"},
            {"name": "tags", "type": "str_list", "default": ["a", "b"], "description": "List param"},
            {"name": "fasta_path", "type": "str", "default": None, "description": "Fasta path"},
        ],
        "run": run_block or {"form": "wrapper", "script": "scripts/run.py"},
    }
    if extra_meta:
        meta.update(extra_meta)
    suite_dir = packs_root / "ctx-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / "ctx-wrap"
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    script_path = tool_dir / "scripts" / "run.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_body, encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root)
    return suite_dir, loaded["ctx-wrap"]


async def test_wrapper_context_json_unified_between_run_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapper passes identical --context JSON (None params, lists, slotted inputs, launcher, mounted roots)."""
    jars_dir = tmp_path / "opt_jars"
    jars_dir.mkdir()
    (jars_dir / "lib.jar").write_text("JAR", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(jars_dir)]))
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r or {"shared_jars": str(jars_dir), "unrelated_root": "/opt/unrelated-secret"}),
    )
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "if ns.dry_run:\n"
        "    payload = {\n"
        "        'inner_argv': [ctx['launcher'] or '', ctx['binary']],\n"
        "        'files': {'seen_ctx.json': json.dumps(ctx, sort_keys=True)},\n"
        "    }\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    out = pathlib.Path(ctx['output_dir']) / 'out.json'\n"
        "    out.write_text(json.dumps(ctx, sort_keys=True), encoding='utf-8')\n"
    )
    mount_run = {
        "form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "shared_jars", "path": "lib.jar"}],
    }
    _, spec = _write_context_wrapper_pack(tmp_path / "packs", script_body=body, extra_meta={"run": mount_run})
    in_file = tmp_path / "in" / "s1.mzML"
    in_file.parent.mkdir()
    in_file.write_text("<mzML/>", encoding="utf-8")

    dry_out = tmp_path / "dry_out"
    dry_res = wrapper_exec.dry_run(
        spec,
        {"binary_path": "/opt/bin/inner.dll", "launcher_path": "/opt/dotnet/dotnet", "tags": ["x", "y"]},
        (in_file,),
        dry_out,
    )
    dry_ctx = json.loads(dry_res.files["seen_ctx.json"])
    assert dry_ctx["params"]["threads"] is None
    assert dry_ctx["params"]["tags"] == ["x", "y"]
    assert dry_ctx["params"]["fasta_path"] is None
    assert dry_ctx["inputs"] == {"spectra": [str(in_file)], "spectra_bruker_d": []}
    assert dry_ctx["all_inputs"] == [str(in_file)]
    assert dry_ctx["binary"] == "/opt/bin/inner.dll"
    assert dry_ctx["launcher"] == "/opt/dotnet/dotnet"
    assert dry_ctx["roots"] == {"shared_jars": str(jars_dir)}
    assert "unrelated_root" not in dry_ctx["roots"]
    assert not list(dry_out.glob(".msryzen-context-*.json"))

    # Formal run with launcher omitted verifies launcher=None and identical context contract.
    run_out = tmp_path / "run_out"
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    run_res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        run_out,
        {"binary_path": PY, "tags": ["x", "y"], "run_id": "ctx-formal"},
        cfg,
    )
    assert run_res.status == "completed", run_res.error_message
    run_ctx = json.loads((run_out / "out.json").read_text(encoding="utf-8"))
    assert run_ctx["params"]["threads"] is None
    assert run_ctx["params"]["tags"] == ["x", "y"]
    assert run_ctx["launcher"] is None
    assert run_ctx["roots"] == {"shared_jars": str(jars_dir)}
    assert "unrelated_root" not in run_ctx["roots"]
    assert run_ctx["inputs"]["spectra_bruker_d"] == []
    assert len(run_ctx["inputs"]["spectra"]) == 1


def test_wrapper_launcher_placeholder_and_sandbox_request_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """{launcher} renders launcher_path or empty string, and ScriptSandboxRequest forwards launcher."""
    _, spec = _write_context_wrapper_pack(
        tmp_path / "packs",
        script_body="print('ok')\n",
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "args": ["--context", "{context}", "--launcher={launcher}", "{binary}"],
        },
    )
    in_file = tmp_path / "s1.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"

    cmd_with = spec.build_command(
        {"binary_path": "/opt/tool/app.dll", "launcher_path": "/opt/rt/dotnet"}, (in_file,), out_dir,
    )
    assert "--launcher=/opt/rt/dotnet" in cmd_with
    assert "--context" in cmd_with

    cmd_without = spec.build_command({"binary_path": "/opt/tool/app.dll"}, (in_file,), out_dir)
    assert "--launcher=" in cmd_without

    # Verify ScriptSandboxRequest forwards launcher to toolsandbox.build_argv.
    fake_launcher = tmp_path / "opt_rt" / "dotnet"
    fake_launcher.parent.mkdir()
    fake_launcher.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_launcher.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(fake_launcher.parent)]))
    orig_which = toolsandbox.shutil.which
    monkeypatch.setattr(
        toolsandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name),
    )
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)

    plan = toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=[PY, str(tmp_path / "packs" / "ctx-suite" / "1.0.0" / "tools" / "ctx-wrap" / "scripts" / "run.py")],
            origin="builtin",
            output_root=out_dir,
            pack_root=(tmp_path / "packs" / "ctx-suite" / "1.0.0").resolve(),
            binary=PY,
            launcher=str(fake_launcher),
            use_picked_pack_scope=True,
        ),
    )
    assert plan.sandboxed and plan.argv is not None
    bwrap_argv = seccomp.detach(plan.argv)
    ro_binds = [(bwrap_argv[i + 1], bwrap_argv[i + 2]) for i, tok in enumerate(bwrap_argv) if tok == "--ro-bind"]
    assert (str(fake_launcher.parent.resolve()), str(fake_launcher.parent.resolve())) in ro_binds


def test_wrapper_shared_input_validation_groups_dirs_param_slots_and_empty_exts(tmp_path: Path) -> None:
    """Shared validation skips as:param:*, enforces required_groups, allows declared dir slots, rejects empty exts."""
    _, spec = _write_context_wrapper_pack(tmp_path / "packs", script_body="print('ok')\n")

    # 1. Empty inputs -> fails on required_groups=['spectra'], NOT on as:param:fasta_path 'database'.
    with pytest.raises(InputError, match="spectra") as exc_empty:
        checks.validate_inputs(spec, (), {})
    assert "database" not in str(exc_empty.value)

    # 2. Unrelated file must NOT match database (extensions: []) and must fail required_groups=['spectra'].
    notes = tmp_path / "notes.txt"
    notes.write_text("unrelated", encoding="utf-8")
    with pytest.raises(InputError, match="spectra"):
        checks.validate_inputs(spec, (notes,), {})

    # 3. Directory-typed slot (type: bruker_d) accepts a real directory and rejects a plain file.
    d_dir = tmp_path / "sample.d"
    d_dir.mkdir()
    (d_dir / "analysis.tdf").write_bytes(b"data")
    checks.validate_inputs(spec, (d_dir,), {})

    d_file = tmp_path / "not_a_dir.d"
    d_file.write_text("file", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        checks.validate_inputs(spec, (d_file,), {})

    # 4. File-typed slot (type: mzml) still rejects a directory (proves check uses slot declaration, not extension).
    mzml_dir = tmp_path / "fake.mzML"
    mzml_dir.mkdir()
    with pytest.raises(InputError, match="not a file"):
        checks.validate_inputs(spec, (mzml_dir,), {})


def test_wrapper_pack_reuses_progress_patterns_via_checks_parse_progress(tmp_path: Path) -> None:
    """Wrapper pack declaring resources.progress.patterns routes through checks.parse_progress."""
    _, spec = _write_context_wrapper_pack(
        tmp_path / "packs",
        script_body="print('ok')\n",
        extra_meta={
            "resources": {
                "progress": {
                    "patterns": [{"regex": r"Step (?P<current>\d+)/(?P<total>\d+)"}],
                },
            },
        },
    )
    assert spec.progress_patterns
    assert checks.parse_progress(spec, "unrelated log line", {}, "2026-01-01T00:00:00Z", 1.0) is None
    prog = checks.parse_progress(spec, "Step 2/4", {}, "2026-01-01T00:00:00Z", 2.5)
    assert prog is not None
    assert prog.current == 2 and prog.total == 4 and prog.percent == 50.0


def test_golden_wrapper_dryrun_module_uses_real_packmeta_without_mapping_fallback(tmp_path: Path) -> None:
    """_wrapper_dryrun recognizes PackMeta directly and rejects dict pack mocks."""
    import dataclasses

    wrapper_mod = _load_golden_module("_wrapper_dryrun")
    _, spec = _write_context_wrapper_pack(tmp_path / "packs", script_body="print('ok')\n")
    assert wrapper_mod.is_wrapper_tool(spec) is True
    assert wrapper_mod.resolve_dry_run() is wrapper_exec.dry_run

    dict_pack_spec = dataclasses.replace(spec, pack={"meta": {"run": {"form": "wrapper", "script": "scripts/run.py"}}})
    assert wrapper_mod.is_wrapper_tool(dict_pack_spec) is False


def _make_launcher_and_resource_fixture(tmp_path: Path) -> tuple[list[str], Path, Path, Path, Path]:
    launcher_dir = tmp_path / "opt_launcher"
    bin_dir = tmp_path / "opt_bin"
    res_dir = tmp_path / "opt_res"
    launcher_dir.mkdir()
    bin_dir.mkdir()
    res_dir.mkdir()
    fake_launcher = launcher_dir / "fake_launcher.sh"
    fake_launcher.write_text(
        "#!/bin/sh\n"
        "inner=\"$1\"\n"
        "out=\"$2\"\n"
        "printf 'LAUNCHER:%s' \"$inner\" > \"$out/launcher_ran.marker\"\n"
        "exec \"$inner\" \"$out\"\n",
        encoding="utf-8",
    )
    fake_launcher.chmod(0o755)
    inner_bin = bin_dir / "fake_inner.sh"
    inner_bin.write_text("#!/bin/sh\nprintf 'INNER_OK' > \"$1/inner_ran.marker\"\n", encoding="utf-8")
    inner_bin.chmod(0o755)
    res_file = res_dir / "helper.dat"
    res_file.write_text("RESOURCE_PAYLOAD", encoding="utf-8")
    return [str(launcher_dir), str(bin_dir), str(res_dir)], res_dir, fake_launcher, inner_bin, res_file


async def test_wrapper_formal_run_forwards_launcher_and_resources_matching_dry_run_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formal run forwards launcher and run.mount_roots into sandbox and emits same --context as dry-run."""
    exec_prefixes, res_dir, fake_launcher, inner_bin, res_file = _make_launcher_and_resource_fixture(tmp_path)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps(exec_prefixes))
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"shared_res": str(res_dir)}))

    body = (
        "import argparse, json, pathlib, subprocess\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "res_text = (pathlib.Path(ctx['roots']['shared_res']) / 'helper.dat').read_text(encoding='utf-8')\n"
        "out = pathlib.Path(ctx['output_dir'])\n"
        "if ns.dry_run:\n"
        "    payload = {\n"
        "        'inner_argv': [ctx['launcher'], ctx['binary'], str(out)],\n"
        "        'files': {'seen_ctx.json': json.dumps(ctx, sort_keys=True), 'res_read.txt': res_text},\n"
        "    }\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    (out / 'out.json').write_text(json.dumps(ctx, sort_keys=True), encoding='utf-8')\n"
        "    (out / 'res_read.txt').write_text(res_text, encoding='utf-8')\n"
        "    subprocess.run([ctx['launcher'], ctx['binary'], str(out)], check=True)\n"
    )
    _, spec = _write_context_wrapper_pack(
        tmp_path / "packs",
        script_body=body,
        extra_meta={
            "run": {
                "form": "wrapper",
                "script": "scripts/run.py",
                "mount_roots": [{"root": "shared_res", "path": "helper.dat"}],
            },
        },
    )
    in_file = tmp_path / "inputs" / "s1.mzML"
    in_file.parent.mkdir()
    in_file.write_text("<mzML/>", encoding="utf-8")

    assert toolsandbox.resolve_wrapper_launcher(spec, {"launcher_path": str(fake_launcher)}) == str(fake_launcher)
    assert str(res_file.resolve()) in toolsandbox.wrapper_resource_mounts(spec)

    dry_out = tmp_path / "dry_out"
    call_params = {"binary_path": str(inner_bin), "launcher_path": str(fake_launcher), "tags": ["p", "q"]}
    dry_res = wrapper_exec.dry_run(spec, call_params, (in_file,), dry_out)
    assert not (dry_out / "launcher_ran.marker").exists()
    assert not (dry_out / "inner_ran.marker").exists()
    assert dry_res.files["res_read.txt"] == "RESOURCE_PAYLOAD"
    dry_ctx = json.loads(dry_res.files["seen_ctx.json"])

    run_out = tmp_path / "run_out"
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    run_res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        run_out,
        {**call_params, "run_id": "formal-launcher-res"},
        cfg,
    )
    assert run_res.status == "completed", run_res.error_message
    assert (run_out / "launcher_ran.marker").read_text(encoding="utf-8") == f"LAUNCHER:{inner_bin}"
    assert (run_out / "inner_ran.marker").read_text(encoding="utf-8") == "INNER_OK"
    assert (run_out / "res_read.txt").read_text(encoding="utf-8") == "RESOURCE_PAYLOAD"

    run_ctx = json.loads((run_out / "out.json").read_text(encoding="utf-8"))
    assert run_ctx["launcher"] == str(fake_launcher)
    for key in ("tool_id", "params", "binary", "launcher", "roots"):
        assert run_ctx[key] == dry_ctx[key]
    assert [Path(p).name for p in run_ctx["inputs"]["spectra"]] == [Path(p).name for p in dry_ctx["inputs"]["spectra"]]
    assert run_ctx["inputs"]["spectra_bruker_d"] == dry_ctx["inputs"]["spectra_bruker_d"] == []


async def test_wrapper_service_validate_preview_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default --context wrapper pack passes service.validate without creating preview dirs/files."""
    _, spec = _write_context_wrapper_pack(
        tmp_path / "packs",
        script_body="print('ok')\n",
        extra_meta={"binary": {"program": "python3"}},
    )
    monkeypatch.setitem(specs.TOOL_SPECS, spec.name, spec)
    in_file = tmp_path / "in.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")

    # Direct preview() guard must not create output_dir or context JSON.
    preview_root = tmp_path / "never_created" / "nested"
    with hookkit.preview():
        cmd = spec.build_command({"binary_path": PY}, (in_file,), preview_root)
    assert "--context" in cmd
    assert str(preview_root / ".msryzen-wrapper-context.json") in cmd
    assert not (tmp_path / "never_created").exists()

    # Full service.validate() path succeeds and creates nothing under /__td_preview__.
    existed_root_preview = Path(os.sep, "__td_preview__").exists()
    svc = ToolService(ToolServiceConfig())
    val = await svc.validate(spec.name, [str(in_file)], {})
    assert val.valid, val.errors
    assert "--context" in val.command_preview
    assert any(tok.endswith(".msryzen-wrapper-context.json") for tok in val.command_preview)
    if not existed_root_preview:
        assert not Path(os.sep, "__td_preview__").exists()


def test_dry_run_rejects_symlink_and_oversized_json_and_skips_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dry-run refuses symlinked/oversized JSON outputs and skips FIFOs in output_dir snapshots."""
    secret = tmp_path / "host_secret.json"
    secret.write_text('{"inner_argv": ["leaked"]}', encoding="utf-8")
    symlink_body = (
        "import argparse, os, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "p = pathlib.Path(ns.dry_run)\n"
        "p.unlink()\n"
        f"os.symlink({str(secret)!r}, p)\n"
    )
    _, sym_spec = _write_context_wrapper_pack(tmp_path / "packs_sym", script_body=symlink_body)
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    with pytest.raises(ExecutionError, match="symlink"):
        wrapper_exec.dry_run(sym_spec, {"binary_path": PY}, (in_file,), tmp_path / "out_sym")

    big_body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps({'inner_argv': ['x' * 512]}), encoding='utf-8')\n"
    )
    _, big_spec = _write_context_wrapper_pack(tmp_path / "packs_big", script_body=big_body)
    monkeypatch.setattr(wrapper_exec, "_MAX_DRY_RUN_JSON_BYTES", 256)
    with pytest.raises(ExecutionError, match="exceeds"):
        wrapper_exec.dry_run(big_spec, {"binary_path": PY}, (in_file,), tmp_path / "out_big")

    if hasattr(os, "mkfifo"):
        fifo_body = (
            "import argparse, json, os, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--context', required=True)\n"
            "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
            "ns = ap.parse_args()\n"
            "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
            "os.mkfifo(pathlib.Path(ctx['output_dir']) / 'trap.fifo')\n"
            "pathlib.Path(ns.dry_run).write_text(json.dumps({'inner_argv': ['ok']}), encoding='utf-8')\n"
        )
        _, fifo_spec = _write_context_wrapper_pack(tmp_path / "packs_fifo", script_body=fifo_body)
        res = wrapper_exec.dry_run(fifo_spec, {"binary_path": PY}, (in_file,), tmp_path / "out_fifo")
        assert res.inner_argv == ("ok",)
        assert "trap.fifo" not in res.files


def test_dry_run_non_builtin_pack_uses_trust_pack_dir_for_matching_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-builtin wrapper dry-run resolves pack_root via trust.pack_dir_for (same as formal launch)."""
    marker = tmp_path / "untrusted_ran.marker"
    body = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('RAN', encoding='utf-8')\n"
    _, user_spec = _write_synthetic_wrapper_pack(
        tmp_path / "untrusted_packs",
        script_body=body,
        args=["{output_dir}"],
        origin="user",
    )
    pack_root, _extra_ro, use_picked = toolsandbox.resolve_wrapper_sandbox_scope(user_spec, None)
    assert pack_root == trust.pack_dir_for(user_spec, None)
    assert use_picked is False

    # Under bwrap, a user pack outside trust.pack_dir_for is never mounted (no picked_pack_scope bypass).
    orig_which = toolsandbox.shutil.which
    monkeypatch.setattr(
        toolsandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name),
    )
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)
    in_file = tmp_path / "a.mzML"
    in_file.write_text("<mzML/>", encoding="utf-8")
    with pytest.raises((toolsandbox.ProgramLocationRefused, ExecutionError)):
        wrapper_exec.dry_run(user_spec, {"binary_path": PY, "threads": 2}, (in_file,), tmp_path / "out_user")
    assert not marker.exists()

"""Red/green tests for MD r1 dual-track review findings (4 P1 + 2 P2)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.state import make_thread_store, seed_thread, state_env
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks, jvm_heap, limits, toolsandbox
from topdown_agent.service.execution import build as exec_build
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import steps_pieces
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import param_rules
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process

PY = sys.executable
GIB = 1024**3


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _load_synth(tmp_path: Path, tool_id: str, meta_doc: dict[str, Any], *, script_body: str | None = None) -> Any:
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
    if script_body is not None:
        sp = tool_dir / "scripts" / "run.py"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(script_body, encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")[tool_id]


# ── P1 Security: read_regular_head O_NOFOLLOW + beneath + workspace boundary ─


def test_r1_p1_read_regular_head_refuses_symlinks_fifo_and_outside_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.dat"
    secret.write_text("SECRET_MARKER\n", encoding="utf-8")
    legit = ws / "ok.dat"
    legit.write_text("WS_MARKER\n", encoding="utf-8")

    leaf_link = ws / "leaf.dat"
    leaf_link.symlink_to(secret)
    dir_link = ws / "sublink"
    dir_link.symlink_to(outside)
    parent_linked_file = dir_link / "secret.dat"

    # Regular file inside workspace succeeds.
    assert "WS_MARKER" in param_rules.read_regular_head(legit, 64, workspace_root=ws)

    # Terminal symlink, parent-dir symlink, and outside-workspace path are all refused.
    for bad in (leaf_link, parent_linked_file, secret):
        with pytest.raises(OSError):
            param_rules.read_regular_head(bad, 64, workspace_root=ws)

    # Without workspace_root, any symlink segment (terminal or parent) is still refused.
    for bad in (leaf_link, parent_linked_file):
        with pytest.raises(OSError):
            param_rules.read_regular_head(bad, 64)

    # FIFO is refused without blocking.
    if hasattr(os, "mkfifo"):
        fifo = ws / "pipe.dat"
        os.mkfifo(fifo)
        with pytest.raises(OSError):
            param_rules.read_regular_head(fifo, 64, workspace_root=ws)


def test_r1_p1_default_when_input_head_cannot_read_symlink_or_outside_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    secret = outside / "secret.dat"
    secret.write_text("ORACLE_SECRET\n", encoding="utf-8")
    leaf_link = ws / "probe.dat"
    leaf_link.symlink_to(secret)
    dir_link = ws / "dirlink"
    dir_link.symlink_to(outside)

    meta = {
        "id": "synth-oracle",
        "label": "Synth Oracle",
        "summary": "Tests workspace read boundary on default_when.input_head",
        "family": ["convert"],
        "binary": {"program": "synth-oracle"},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "data", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": [
            {
                "name": "leaked",
                "type": "bool",
                "default": False,
                "core": True,
                "default_when": {
                    "input_head": {"role": "data", "contains": "ORACLE_SECRET"},
                    "override": True,
                    "value": True,
                },
            },
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [{"args": ["binary", "switch:-x=leaked", "input:data"]}],
                "chain": "none",
            },
        },
    }
    spec = _load_synth(tmp_path, "synth-oracle", meta)
    for bad in (leaf_link, dir_link / "secret.dat", secret):
        res = param_rules.apply_default_when(spec, {"_workspace_root": str(ws), "leaked": False}, inputs=(bad,))
        assert res.applied == {}, f"symlink/outside read oracle leaked for {bad}"


# ── P1: build.py respects run.steps.keep_null on explicit None ───────────────


async def test_r1_p1_build_respects_keep_null_with_default_when(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    script = (
        "import pathlib, sys; "
        "(pathlib.Path(sys.argv[1]) / 'res.out').write_text(' '.join(sys.argv[2:]) + '\\n')"
    )
    meta = {
        "id": "synth-kn-dw",
        "label": "Synth KeepNull DefaultWhen",
        "summary": "Tests keep_null interaction with default_when in execution/build.py",
        "family": ["convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "data", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "res.out", "type": "file", "required": True}],
        "params": [
            {"name": "code", "type": "str", "default": script, "core": True},
            {"name": "trigger", "type": "bool", "default": True},
            {
                "name": "auto_tag",
                "type": "str",
                "default_when": {"trigger": True, "value": "derived"},
            },
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "keep_null": ["auto_tag"],
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [
                    {
                        "args": [
                            "binary",
                            "const:-c",
                            "param:str:code",
                            "output_dir",
                            "switch:--trig=trigger",
                            "opt:--tag=str:auto_tag",
                            "input:data",
                        ],
                    },
                ],
                "chain": "none",
            },
        },
    }
    spec = _load_synth(tmp_path, "synth-kn-dw", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    inp = (InputSpec(path=str(dat), input_type=InputType.PRIMARY, name="data"),)

    # Explicit None on a keep_null param must stay None in argv and params_used.
    out_null = tmp_path / "out-null"
    res_null = await run_tool_process(
        spec, inp, out_null, {"binary_path": PY, "code": script, "trigger": True, "auto_tag": None, "run_id": "kn-1"},
        _cfg(),
    )
    assert res_null.status == "completed", res_null.error_message
    assert res_null.params_used["auto_tag"] is None
    assert "--tag" not in (out_null / "res.out").read_text(encoding="utf-8")

    # Omitting the key still applies default_when.
    out_omit = tmp_path / "out-omit"
    res_omit = await run_tool_process(
        spec, inp, out_omit, {"binary_path": PY, "code": script, "trigger": True, "run_id": "kn-2"},
        _cfg(),
    )
    assert res_omit.status == "completed", res_omit.error_message
    assert res_omit.params_used["auto_tag"] == "derived"
    assert "--tag derived" in (out_omit / "res.out").read_text(encoding="utf-8")


# ── P1 D2: param_rules slot matching shares input_rules semantics ────────────


def test_r1_p1_default_when_input_head_matches_input_rules_slot_semantics(tmp_path: Path) -> None:
    meta = {
        "id": "synth-slot-parity",
        "label": "Synth Slot Parity",
        "summary": "Tests slot matching parity between default_when.input_head and input_rules",
        "family": ["convert"],
        "binary": {"program": "synth-slot-parity"},
        "supported_input_extensions": [".msalign", ".txt", ".cfg"],
        "inputs": [
            {"role": "spectra", "type": "file", "extensions": [".msalign"], "match_extensions": [".txt"]},
            {"role": "param_slot", "type": "file", "extensions": [".cfg"], "as": "param:cfg_path", "required": False},
            {"role": "empty_slot", "type": "file", "required": False},
        ],
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": [
            {"name": "cfg_path", "type": "file", "core": True},
            {
                "name": "hit_ext_union",
                "type": "bool",
                "default": False,
                "default_when": {
                    "input_head": {"role": "spectra", "contains": "MAGIC"},
                    "override": True,
                    "value": True,
                },
            },
            {
                "name": "hit_param_slot",
                "type": "bool",
                "default": False,
                "default_when": {
                    "input_head": {"role": "param_slot", "contains": "MAGIC"},
                    "override": True,
                    "value": True,
                },
            },
            {
                "name": "hit_empty_slot",
                "type": "bool",
                "default": False,
                "default_when": {
                    "input_head": {"role": "empty_slot", "contains": "MAGIC"},
                    "override": True,
                    "value": True,
                },
            },
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"spectra": {"suffixes": [".msalign", ".txt"]}},
                "steps": [
                    {
                        "args": [
                            "binary",
                            "opt:--cfg=str:cfg_path",
                            "switch:-a=hit_ext_union",
                            "switch:-b=hit_param_slot",
                            "switch:-c=hit_empty_slot",
                            "inputs:spectra",
                        ],
                    },
                ],
                "chain": "none",
            },
        },
    }
    spec = _load_synth(tmp_path, "synth-slot-parity", meta)
    msalign = tmp_path / "run.msalign"
    msalign.write_text("MAGIC\n", encoding="utf-8")
    cfg = tmp_path / "extra.cfg"
    cfg.write_text("MAGIC\n", encoding="utf-8")

    # 1. Union of extensions (.msalign) + match_extensions (.txt) matches run.msalign.
    # 2. as: param:* slot is skipped for positional inputs.
    # 3. Empty matcher slot returns no matches (does not match everything).
    res = param_rules.apply_default_when(spec, {}, inputs=(msalign, cfg))
    assert res.applied == {"hit_ext_union": True}


# ── P1 D11: heap_mb and env_var validation ───────────────────────────────────


@pytest.mark.parametrize("bad_mb", [-4096, 0, True, False, 1.5, "16384"])
def test_r1_p1_heap_helpers_reject_invalid_heap_mb(bad_mb: Any) -> None:
    with pytest.raises(ValueError, match="heap_mb"):
        jvm_heap.heap_mb_to_gb(bad_mb)
    with pytest.raises(ValueError, match="heap_mb"):
        exec_build.substitute_heap_tokens(["-Xmx{MSRYZEN_HEAP_GB}G"], "MSRYZEN_HEAP_MB", bad_mb)
    with pytest.raises(ValueError, match="heap_mb"):
        exec_build.inject_heap_into_argv(["java", "-Xmx{MSRYZEN_HEAP_GB}G"], "MSRYZEN_HEAP_MB", bad_mb)


@pytest.mark.parametrize("bad_env", ["LD_PRELOAD", "PATH", "MSRYZEN_", "heap_mb", "", "MSRYZEN_bad"])
def test_r1_p1_heap_helpers_reject_invalid_env_var(bad_env: str) -> None:
    with pytest.raises(ValueError, match="env_var"):
        exec_build.substitute_heap_tokens(["-Xmx{MSRYZEN_HEAP_GB}G"], bad_env, 16384)
    with pytest.raises(ValueError, match="env_var"):
        exec_build.inject_heap_into_argv(["java", "-Xmx{MSRYZEN_HEAP_GB}G"], bad_env, 16384)


# ── P2: wrapper dry-run syncs MSRYZEN_HEAP_GB and {MSRYZEN_HEAP_GB} ──────────


def test_r1_p2_wrapper_dry_run_syncs_heap_gb_env_and_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setattr(limits, "discover_config_path", lambda: None)
    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 64 * GIB)
    body = (
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "out_json = pathlib.Path(args[args.index('--dry-run') + 1])\n"
        "xmx_arg = args[0]\n"
        "gb_env = os.environ.get('MSRYZEN_HEAP_GB', '')\n"
        "mb_env = os.environ.get('MSRYZEN_HEAP_MB', '')\n"
        "out_json.write_text(json.dumps({'inner_argv': ['java', xmx_arg, gb_env, mb_env]}), encoding='utf-8')\n"
    )
    meta = {
        "id": "synth-wrap-gb",
        "label": "Synth Wrapper GB",
        "summary": "Wrapper dry-run MSRYZEN_HEAP_GB parity test",
        "family": ["convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "raw", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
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
            "form": "wrapper",
            "script": "scripts/run.py",
            "args": ["-Xmx{MSRYZEN_HEAP_GB}G"],
        },
    }
    spec = _load_synth(tmp_path, "synth-wrap-gb", meta, script_body=body)
    raw = tmp_path / "a.dat"
    raw.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    dry = wrapper_exec.dry_run(spec, {"ram_gb": 16}, (raw,), out)
    assert dry.inner_argv == ("java", "-Xmx16G", "16", "16384")
    # Recorded dry.env preserves MSRYZEN_HEAP_MB without polluting existing wrapper goldens.
    assert dry.env == {"MSRYZEN_HEAP_MB": "16384"}


# ── P2 D12: stage_ascii wildcard check & removal of pass-through re-exports ─


@pytest.mark.parametrize("bad_fb", ["bad*name", "bad?name", "../escape", "sub/a"])
def test_r1_p2_stage_ascii_meta_problems_rejects_wildcards_and_bad_names(bad_fb: str) -> None:
    meta = {
        "id": "synth-fb-wild",
        "label": "Synth Fallback Wildcard",
        "summary": "Tests stage_ascii fallback wildcard rejection in meta_problems",
        "family": ["convert"],
        "binary": {"program": "synth-fb-wild"},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "data", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": [{"name": "p", "type": "str", "default": "x", "core": True}],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"data": {"suffixes": [".dat"]}},
                "prepare": [{"stage_ascii": {"group": "data", "fallback": bad_fb}}],
                "steps": [{"args": ["binary", "opt:--p=str:p", "staged_input:data"]}],
                "chain": "none",
            },
        },
    }
    assert pack_schema.meta_problems(meta, origin="builtin"), f"expected rejection for fallback={bad_fb!r}"


def test_r1_p2_steps_pieces_has_no_passthrough_reexports() -> None:
    for sym in ("STEPS_ARG_ITEM_DEF", "meta_run_steps_schema", "meta_steps_problems", "_STEP_WHEN_KEYS"):
        assert not hasattr(steps_pieces, sym), f"steps_pieces should not re-export {sym}"


# ── r2 P1: staged symlinks in run_tool_process + registered external data roots ─


def _r2_steps_head_meta(tool_id: str, *, with_guard: bool = True) -> dict[str, Any]:
    steps_sec: dict[str, Any] = {
        "inputs": {"data": {"suffixes": [".dat"]}},
        "steps": [
            {
                "args": [
                    "binary",
                    "const:-c",
                    "const:import sys; print('OK')",
                    {
                        "when": {"input_head": {"group": "data", "contains": "ENABLE_FLAG"}},
                        "args": ["const:--matched"],
                    },
                    "opt:--mode=str:mode",
                    "input:data",
                ],
            },
        ],
        "chain": "none",
    }
    if with_guard:
        steps_sec["build_guards"] = [
            {
                "id": "FORBID_BAD_HEAD",
                "when": {"input_head": {"group": "data", "contains": "FORBIDDEN_MARKER"}},
                "error": "input",
                "message": "forbidden header marker",
            },
        ]
    return {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Tests steps input_head across default staging and external data roots",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "data", "type": "file", "extensions": [".dat"], "place": "link"}],
        "outputs": [{"pattern": "*.out", "type": "file", "required": False}],
        "params": [
            {
                "name": "mode",
                "type": "str",
                "default": "base",
                "core": True,
                "default_when": {
                    "input_head": {"role": "data", "contains": "ENABLE_FLAG"},
                    "value": "auto",
                },
            },
        ],
        "resources": {"staging": {"staged_input_indexes": [0]}},
        "run": {"form": "steps", "kind": "steps", "steps": steps_sec},
    }


@pytest.mark.asyncio
async def test_r2_run_tool_process_default_staging_input_head_guard_and_when(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    ws = tmp_path / "ws"
    data_dir = ws / "data"
    data_dir.mkdir(parents=True)
    ok_file = data_dir / "sample.dat"
    ok_file.write_text("ENABLE_FLAG\nbody\n", encoding="utf-8")
    bad_file = data_dir / "bad.dat"
    bad_file.write_text("FORBIDDEN_MARKER\nbody\n", encoding="utf-8")

    spec_guard = _load_synth(tmp_path, "synth-r2-guard", _r2_steps_head_meta("synth-r2-guard", with_guard=True))
    out_ok = ws / "out-ok"
    out_ok.mkdir()
    res_ok = await run_tool_process(
        spec_guard,
        (InputSpec(path=str(ok_file), input_type=InputType.PRIMARY, name=ok_file.name),),
        out_ok,
        {"binary_path": PY, "run_id": "r2-ok", "_workspace_root": str(ws)},
        _cfg(),
    )
    assert res_ok.status == "completed", res_ok.error_message
    argv_ok = res_ok.metadata["execution"]["argv"]
    assert str(out_ok / "sample.dat") in argv_ok
    assert "--matched" in argv_ok
    assert res_ok.params_used["mode"] == "auto"

    # Without build_guards, when.input_head must still match staged symlink inputs (not silently drop --matched).
    spec_when = _load_synth(tmp_path, "synth-r2-when", _r2_steps_head_meta("synth-r2-when", with_guard=False))
    out_when = ws / "out-when"
    out_when.mkdir()
    res_when = await run_tool_process(
        spec_when,
        (InputSpec(path=str(ok_file), input_type=InputType.PRIMARY, name=ok_file.name),),
        out_when,
        {"binary_path": PY, "run_id": "r2-when", "_workspace_root": str(ws)},
        _cfg(),
    )
    assert res_when.status == "completed", res_when.error_message
    argv_when = res_when.metadata["execution"]["argv"]
    assert str(out_when / "sample.dat") in argv_when
    assert "--matched" in argv_when

    # Guard must still fire its declared InputError (not an O_NOFOLLOW staging refusal) on forbidden content.
    out_bad = ws / "out-bad"
    out_bad.mkdir()
    res_bad = await run_tool_process(
        spec_guard,
        (InputSpec(path=str(bad_file), input_type=InputType.PRIMARY, name=bad_file.name),),
        out_bad,
        {"binary_path": PY, "run_id": "r2-bad", "_workspace_root": str(ws)},
        _cfg(),
    )
    assert res_bad.status == "failed"
    assert "forbidden header marker" in (res_bad.error_message or "")


@pytest.mark.asyncio
async def test_r2_input_head_allows_registered_external_data_root_and_refuses_unregistered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    reg_dir = tmp_path / "reg_data"
    reg_dir.mkdir()
    reg_file = reg_dir / "ext.dat"
    reg_file.write_text("ENABLE_FLAG\n", encoding="utf-8")
    unreg_dir = tmp_path / "unreg_data"
    unreg_dir.mkdir()
    unreg_file = unreg_dir / "secret.dat"
    unreg_file.write_text("ENABLE_FLAG\n", encoding="utf-8")

    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-r2-ext", ws)
        await store.add_data_roots("t-r2-ext", [str(reg_dir.resolve())])
    finally:
        await store.close()

    # Registered external data root is readable; unregistered external path is still refused.
    assert "ENABLE_FLAG" in param_rules.read_regular_head(reg_file, workspace_root=ws)
    with pytest.raises(OSError):
        param_rules.read_regular_head(unreg_file, workspace_root=ws)

    # User symlinks and FIFOs remain refused even when targeting a registered data root.
    sym_in_ws = ws / "link_to_reg.dat"
    sym_in_ws.symlink_to(reg_file)
    sym_in_reg = reg_dir / "sym_inside_reg.dat"
    sym_in_reg.symlink_to(reg_file)
    with pytest.raises(OSError):
        param_rules.read_regular_head(sym_in_ws, workspace_root=ws)
    with pytest.raises(OSError):
        param_rules.read_regular_head(sym_in_reg, workspace_root=ws)
    if hasattr(os, "mkfifo"):
        fifo = reg_dir / "pipe.dat"
        os.mkfifo(fifo)
        with pytest.raises(OSError):
            param_rules.read_regular_head(fifo, workspace_root=ws)

    # End-to-end run_tool_process with default link staging from the registered external data root.
    spec = _load_synth(tmp_path, "synth-r2-ext", _r2_steps_head_meta("synth-r2-ext", with_guard=True))
    checks.validate_inputs(spec, (reg_file,), {"_workspace_root": str(ws)})
    out = ws / "out-ext"
    out.mkdir()
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(reg_file), input_type=InputType.PRIMARY, name=reg_file.name),),
        out,
        {"binary_path": PY, "run_id": "r2-ext", "_workspace_root": str(ws)},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    argv_ext = res.metadata["execution"]["argv"]
    assert str(out / "ext.dat") in argv_ext
    assert "--matched" in argv_ext
    assert res.params_used["mode"] == "auto"


@pytest.mark.asyncio
async def test_r2_user_symlink_still_refused_by_validate_and_steps_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "real.dat"
    target.write_text("ENABLE_FLAG\n", encoding="utf-8")
    user_link = ws / "user_sym.dat"
    user_link.symlink_to(target)

    spec = _load_synth(tmp_path, "synth-r2-sym", _r2_steps_head_meta("synth-r2-sym", with_guard=True))
    # Direct validate/default_when must ignore user symlink (no oracle leak).
    resolved = param_rules.apply_default_when(spec, {"_workspace_root": str(ws)}, inputs=(user_link,))
    assert resolved.applied == {}
    # Staging a user symlink and running build_guard must still refuse reading the user symlink.
    out = ws / "out-sym"
    out.mkdir()
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(user_link), input_type=InputType.PRIMARY, name=user_link.name),),
        out,
        {"binary_path": PY, "run_id": "r2-sym", "_workspace_root": str(ws)},
        _cfg(),
    )
    assert res.status == "failed"
    assert "input_head cannot read" in (res.error_message or "")

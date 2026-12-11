"""Tests for the ``run.form: wrapper`` pack execution form and unified sandbox enforcement."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent import platform_layer
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import executors, packs, sandbox, seccomp, toolpacks, toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.result_checks import CheckStatus
from topdown_agent.service.result_checks.l4 import L4Input, run_l4_checks
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.toolpacks import ToolpackError

PY = sys.executable


def _suite_doc(suite_id: str = "wrapper-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
        "requires_types": ["_formats>=1"],
    }


def _wrapper_meta(
    tool_id: str = "wrapper-tool",
    *,
    script_rel: str = "scripts/run.py",
    args: list[str] | None = None,
    interpreter: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_block: dict[str, Any] = {
        "form": "wrapper",
        "script": script_rel,
    }
    if interpreter is not None:
        run_block["interpreter"] = interpreter
    if args is not None:
        run_block["args"] = args
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "Wrapper Tool",
        "summary": "Synthetic wrapper-script tool for pack tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Threads"},
        ],
        "run": run_block,
    }
    if extra:
        doc.update(extra)
    return doc


def _write_wrapper_pack(
    packs_root: Path,
    *,
    suite_id: str = "wrapper-suite",
    tool_id: str = "wrapper-tool",
    script_body: str | bytes,
    script_rel: str = "scripts/run.py",
    args: list[str] | None = None,
    interpreter: str | None = None,
    origin: str = "builtin",
    extra_meta: dict[str, Any] | None = None,
    check_files: dict[str, str] | None = None,
) -> tuple[Path, Any]:
    suite = _suite_doc(suite_id=suite_id)
    meta = _wrapper_meta(
        tool_id=tool_id,
        script_rel=script_rel,
        args=args,
        interpreter=interpreter,
        extra=extra_meta,
    )
    suite_dir = packs_root / suite_id / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    script_path = tool_dir / script_rel
    script_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(script_body, bytes):
        script_path.write_bytes(script_body)
    else:
        script_path.write_text(script_body, encoding="utf-8")
    for rel, body in (check_files or {}).items():
        cpath = suite_dir / rel
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(body, encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=packs_root)
    return suite_dir, loaded[tool_id]


def _cfg(*, wall_seconds: int | None = None) -> ToolServiceConfig:
    limits_default: dict[str, Any] = {}
    if wall_seconds is not None:
        limits_default["wall_seconds"] = wall_seconds
    return ToolServiceConfig(
        heartbeat_interval=0.05,
        log_flush_interval=0.05,
        kill_grace_seconds=1.0,
        limits_default=limits_default,
    )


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


# ── schema validation & executor registry ────────────────────────────────────


def test_schema_accepts_pure_wrapper_form_and_rejects_fifth_script_form() -> None:
    meta = _wrapper_meta(
        interpreter="python3",
        args=["{output_dir}", "{inputs}", "--threads", "{param:threads}"],
    )
    assert pack_schema.meta_problems(meta, origin="user") == []
    assert pack_schema.meta_problems(meta, origin="builtin") == []

    bad = _wrapper_meta(args=["{output_dir}"])
    bad["run"]["form"] = "script"
    problems = pack_schema.meta_problems(bad, origin="builtin")
    assert any("form" in msg for msg in problems), problems


def test_wrapper_executor_is_registered_in_executors() -> None:
    assert "wrapper" in executors.EXECUTORS


def test_schema_rejects_wrapper_form_without_script_path() -> None:
    meta = _wrapper_meta()
    del meta["run"]["script"]
    problems = pack_schema.meta_problems(meta, origin="user")
    assert any("script" in msg for msg in problems), problems


@pytest.mark.parametrize("bad_path", ["../escape.py", "/tmp/abs.py", "scripts/../../etc/passwd", ""])
def test_schema_rejects_unsafe_script_paths(bad_path: str) -> None:
    meta = _wrapper_meta(script_rel=bad_path)
    problems = pack_schema.meta_problems(meta, origin="user")
    assert problems, f"expected schema error for script path {bad_path!r}"


def test_schema_rejects_unknown_interpreter() -> None:
    meta = _wrapper_meta(interpreter="ruby")
    problems = pack_schema.meta_problems(meta, origin="user")
    assert any("interpreter" in msg for msg in problems), problems


@pytest.mark.parametrize("interp", ["sh", "bash"])
def test_shell_wrapper_script_with_crlf_is_rejected_at_load_time(tmp_path: Path, interp: str) -> None:
    with pytest.raises(ToolpackError, match="CRLF"):
        _write_wrapper_pack(
            tmp_path / "packs",
            script_body=b"#!/bin/sh\r\necho hi\r\n",
            script_rel="scripts/run.sh",
            interpreter=interp,
            args=["{output_dir}"],
            origin="builtin",
        )
    _, ok_spec = _write_wrapper_pack(
        tmp_path / "packs_lf",
        script_body=b"#!/bin/sh\necho hi\n",
        script_rel="scripts/run.sh",
        interpreter=interp,
        args=["{output_dir}"],
        origin="builtin",
    )
    assert ok_spec.name == "wrapper-tool"


# ── subprocess execution (never imported into platform process) ──────────────


async def test_wrapper_form_runs_in_subprocess_and_is_never_imported(tmp_path: Path) -> None:
    body = (
        "import os, pathlib, sys\n"
        "out_dir = pathlib.Path(sys.argv[1])\n"
        "threads = sys.argv[2]\n"
        "inp = pathlib.Path(sys.argv[3])\n"
        "(out_dir / 'out.tsv').write_text(f'{os.getpid()}\\t{threads}\\t{inp.read_text()}\\n', encoding='utf-8')\n"
    )
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=body,
        script_rel="scripts/unique_wrapper_mod_9f8e.py",
        args=["{output_dir}", "{param:threads}", "{input:spectra}"],
        origin="builtin",
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    sample = in_dir / "sample.mzML"
    sample.write_text("SPECTRUM_PAYLOAD", encoding="utf-8")
    out_dir = tmp_path / "out"

    res = await run_tool_process(
        spec,
        (InputSpec(path=str(sample), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "threads": 3, "run_id": "wrapper-subproc"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert "unique_wrapper_mod_9f8e" not in sys.modules
    parts = (out_dir / "out.tsv").read_text(encoding="utf-8").strip().split("\t")
    assert int(parts[0]) != os.getpid()
    assert parts[1] == "3"
    assert parts[2] == "SPECTRUM_PAYLOAD"


async def test_wrapper_symlink_escape_outside_pack_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("print('SHOULD_NOT_RUN')\n", encoding="utf-8")
    suite_dir, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="print('placeholder')\n",
        script_rel="scripts/run.py",
        args=["{output_dir}"],
        origin="builtin",
    )
    script_path = suite_dir / "tools" / "wrapper-tool" / "scripts" / "run.py"
    script_path.unlink()
    script_path.symlink_to(outside)

    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": "sym-escape"},
        _cfg(),
    )
    assert res.status == "failed"
    assert "SHOULD_NOT_RUN" not in (res.log_tail or "")


# ── unified fail-closed policy across wrapper form and L4 check scripts ──────


@pytest.mark.parametrize("origin", ["user", "workspace"])
@pytest.mark.parametrize("mode", ["windows", "desktop", "disabled_env", "missing_bwrap", "broken_bwrap"])
async def test_wrapper_and_l4_refuse_consistently_when_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, mode: str,
) -> None:
    wrapper_marker = tmp_path / "wrapper_ran.marker"
    l4_marker = tmp_path / "l4_ran.marker"
    wrapper_body = f"import pathlib\npathlib.Path({str(wrapper_marker)!r}).write_text('RAN', encoding='utf-8')\n"
    l4_body = (
        "import json, pathlib\n"
        f"pathlib.Path({str(l4_marker)!r}).write_text('RAN', encoding='utf-8')\n"
        "print(json.dumps({'status': 'passed'}))\n"
    )
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=wrapper_body,
        args=["{output_dir}"],
        origin=origin,
        extra_meta={"checks": [{"id": "c_script", "kind": "script", "script": "checks/check.py"}]},
        check_files={"checks/check.py": l4_body},
    )
    _apply_unavailable_sandbox(monkeypatch, mode)

    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "run_id": f"refuse-{origin}-{mode}"},
        _cfg(),
    )
    assert res.status == "failed"
    assert res.error_code == "SANDBOX_UNAVAILABLE"
    assert res.error_message == toolsandbox.script_sandbox_unavailable_message("script")
    assert not wrapper_marker.exists()

    out_dir.mkdir(exist_ok=True)
    l4_out = run_l4_checks(L4Input(spec=spec, output_root=out_dir))
    assert len(l4_out.results) == 1
    assert l4_out.results[0].status is CheckStatus.FAILED
    assert l4_out.results[0].reason == toolsandbox.script_sandbox_unavailable_message("check script")
    assert not l4_marker.exists()


async def test_builtin_pack_wrapper_runs_even_when_sandbox_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    body = (
        "import pathlib, sys\n"
        "(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text('OFFICIAL_OK\\n', encoding='utf-8')\n"
    )
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=body,
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "run_id": "official-no-sandbox"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert (out_dir / "out.tsv").read_text(encoding="utf-8").strip() == "OFFICIAL_OK"


async def test_program_location_refused_returns_structured_failure_not_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home_dir = tmp_path / "home"
    home_bin = home_dir / "venv" / "bin" / "python3"
    home_bin.parent.mkdir(parents=True)
    home_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    home_bin.chmod(0o755)

    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setattr(toolsandbox, "script_sandbox_status", lambda: (True, "bwrap"))
    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)
    monkeypatch.setattr(toolpacks, "resolve_bare_program", lambda _prog: str(home_bin))

    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="print('should not start')\n",
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": str(home_bin), "run_id": "home-interp-refused"},
        _cfg(),
    )
    assert res.status == "failed"
    assert res.error_code == "TOOL_LOCATION_REFUSED"
    assert res.error_message and "沙箱" in res.error_message


@pytest.mark.parametrize("interp", ["sh", "bash"])
async def test_windows_missing_shell_interpreter_fails_structurally_without_bin_sh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interp: str,
) -> None:
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(toolpacks, "resolve_bare_program", lambda _prog: None)

    exe, err = toolsandbox.resolve_script_interpreter(interp)
    assert exe is None
    assert err and "/bin/sh" not in err and "/bin/bash" not in err

    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=b"#!/bin/sh\necho hi\n",
        script_rel="scripts/run.sh",
        interpreter=interp,
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": f"win-missing-{interp}"},
        _cfg(),
    )
    assert res.status == "failed"
    assert res.error_code == "EXECUTION_ERROR"
    assert res.error_message and interp in res.error_message


# ── sandbox argv contract & live sandbox attack tests ────────────────────────


def test_wrapper_sandbox_argv_enforces_no_network_and_readonly_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_which = toolsandbox.shutil.which
    monkeypatch.setattr(
        toolsandbox.shutil, "which", lambda name: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name),
    )
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(sandbox, "fresh_proc_mountable", lambda _b: False)
    monkeypatch.setenv(toolsandbox.ENV_ALLOW_NETWORK, "1")

    suite_dir, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="print('ok')\n",
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "inputs" / "a.mzML"
    in_file.parent.mkdir()
    in_file.write_text("data", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    raw_cmd = spec.build_command({"binary_path": PY}, (in_file,), out_dir)
    plan = toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=raw_cmd,
            origin="builtin",
            output_root=out_dir,
            inputs=(in_file,),
            pack_root=suite_dir.resolve(),
            use_picked_pack_scope=True,
        ),
    )
    assert plan.sandboxed and plan.argv is not None
    bwrap_argv = seccomp.detach(plan.argv)
    assert bwrap_argv[0] == "bwrap"
    assert "--unshare-net" in bwrap_argv
    assert "--clearenv" in bwrap_argv
    ro_binds = [(bwrap_argv[i + 1], bwrap_argv[i + 2]) for i, tok in enumerate(bwrap_argv) if tok == "--ro-bind"]
    rw_binds = [(bwrap_argv[i + 1], bwrap_argv[i + 2]) for i, tok in enumerate(bwrap_argv) if tok == "--bind"]
    assert (str(in_file.resolve()), str(in_file.resolve())) in ro_binds
    assert (str(suite_dir.resolve()), str(suite_dir.resolve())) in ro_binds
    assert rw_binds == [(str(out_dir.resolve()), str(out_dir.resolve()))]


def _sandbox_attack_script(in_bundle: Path, in_dir: Path, secret: Path) -> str:
    return (
        "import json, pathlib, socket, sys\n"
        "out_dir, in_file = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
        f"in_bundle = pathlib.Path({str(in_bundle)!r})\n"
        f"in_dir_host = pathlib.Path({str(in_dir)!r})\n"
        f"secret = pathlib.Path({str(secret)!r})\n"
        "report = {}\n"
        "def probe(key, fn):\n"
        "    try:\n"
        "        fn()\n"
        "        report[key] = 'ALLOWED'\n"
        "    except OSError as exc:\n"
        "        report[key] = f'DENIED:{type(exc).__name__}'\n"
        "probe('net', lambda: socket.create_connection(('1.1.1.1', 80), timeout=1).close())\n"
        "probe('write_input', lambda: in_file.write_text('MUTATED', encoding='utf-8'))\n"
        "probe('write_input_dir', lambda: (in_bundle / 'injected.txt').write_text('X', encoding='utf-8'))\n"
        "pack_dir = pathlib.Path(__file__).parent\n"
        "probe('write_pack', lambda: (pack_dir / 'tamper.txt').write_text('X', encoding='utf-8'))\n"
        "probe('read_secret', lambda: secret.read_text(encoding='utf-8'))\n"
        "try:\n"
        "    (in_dir_host / 'host_injected.txt').write_text('X', encoding='utf-8')\n"
        "except OSError:\n"
        "    pass\n"
        "(out_dir / 'out.tsv').write_text(json.dumps(report), encoding='utf-8')\n"
    )


async def test_live_sandbox_blocks_network_input_writes_and_host_reads(tmp_path: Path) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    in_file = in_dir / "sample.mzML"
    in_file.write_text("IMMUTABLE", encoding="utf-8")
    in_bundle = in_dir / "sample.d"
    in_bundle.mkdir()
    (in_bundle / "data.bin").write_text("BUNDLE", encoding="utf-8")

    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=_sandbox_attack_script(in_bundle, in_dir, secret),
        args=["{output_dir}", "{input:spectra}"],
        origin="builtin",
        extra_meta={
            "supported_input_extensions": [".mzML", ".d"],
            "inputs": [
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {"role": "bundle", "type": "bruker_d", "extensions": [".d"], "optional": True},
            ],
        },
    )
    out_dir = tmp_path / "out"
    res = await run_tool_process(
        spec,
        (
            InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),
            InputSpec(path=str(in_bundle), input_type=InputType.PRIMARY, name="bundle"),
        ),
        out_dir,
        {"binary_path": PY, "run_id": "live-sandbox-attack"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert res.metadata["execution"]["sandbox"] == "bwrap"
    assert res.metadata["execution"]["network"] == "off"
    report = json.loads((out_dir / "out.tsv").read_text(encoding="utf-8"))
    assert report["net"].startswith("DENIED:")
    assert report["write_input"].startswith("DENIED:")
    assert report["write_input_dir"].startswith("DENIED:")
    assert report["write_pack"].startswith("DENIED:")
    assert report["read_secret"].startswith("DENIED:")
    assert in_file.read_text(encoding="utf-8") == "IMMUTABLE"
    assert not (in_bundle / "injected.txt").exists()
    assert not (in_dir / "host_injected.txt").exists()


# ── timeout, killed, and cancel terminal attribution ─────────────────────────


async def test_wrapper_wall_timeout_uses_existing_terminal_attribution(tmp_path: Path) -> None:
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="import time\ntime.sleep(30)\n",
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": "wrapper-timeout"},
        _cfg(wall_seconds=1),
    )
    assert res.status == "failed"
    assert res.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert res.metadata.get("limit_dimension") == "WALL"


async def test_wrapper_killed_by_signal_uses_existing_terminal_attribution(tmp_path: Path) -> None:
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": "wrapper-killed"},
        _cfg(),
    )
    assert res.status == "failed"
    expected_code = 128 + signal.SIGKILL if res.metadata["execution"]["sandbox"] == "bwrap" else -signal.SIGKILL
    assert res.exit_code == expected_code


async def test_wrapper_cancelled_uses_existing_terminal_attribution(tmp_path: Path) -> None:
    _, spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body="import time\ntime.sleep(30)\n",
        args=["{output_dir}"],
        origin="builtin",
    )
    in_file = tmp_path / "a.mzML"
    in_file.write_text("x", encoding="utf-8")
    cancel = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.sleep(0.3)
        cancel.set()

    task = asyncio.create_task(_trigger_cancel())
    try:
        res = await run_tool_process(
            spec,
            (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
            tmp_path / "out",
            {"binary_path": PY, "run_id": "wrapper-cancel"},
            _cfg(),
            cancel_requested=cancel,
        )
    finally:
        await task
    assert res.status == "cancelled"
    assert res.error_code == "CANCELLED"


# ── equivalence with hook-based input preparation wrapper ────────────────────


async def test_wrapper_form_matches_hook_based_input_pairing_wrapper(tmp_path: Path) -> None:
    """Declarative wrapper form reproduces a hook-based wrapper's output without hooks.py."""
    body = (
        "import pathlib, sys\n"
        "out_dir = pathlib.Path(sys.argv[1])\n"
        "threads = sys.argv[2]\n"
        "inputs = sorted(pathlib.Path(p).name for p in sys.argv[3:])\n"
        "joined = ','.join(inputs)\n"
        "(out_dir / 'out.tsv').write_text(f'threads={threads};inputs={joined}\\n', encoding='utf-8')\n"
    )
    _, wrapper_spec = _write_wrapper_pack(
        tmp_path / "packs",
        script_body=body,
        args=["{output_dir}", "{param:threads}", "{inputs}"],
        origin="builtin",
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    f1, f2 = in_dir / "b.mzML", in_dir / "a.mzML"
    f1.write_text("1", encoding="utf-8")
    f2.write_text("2", encoding="utf-8")
    inputs = (
        InputSpec(path=str(f1), input_type=InputType.PRIMARY, name="spectra"),
        InputSpec(path=str(f2), input_type=InputType.PRIMARY, name="spectra"),
    )

    out_wrapper = tmp_path / "out-wrapper"
    res_wrapper = await run_tool_process(
        wrapper_spec, inputs, out_wrapper, {"binary_path": PY, "threads": 4, "run_id": "eq-wrapper"}, _cfg(),
    )
    assert res_wrapper.status == "completed", res_wrapper.error_message

    def _hook_build(params: dict[str, Any], prepared: tuple[Path, ...], output_dir: Path) -> list[str]:
        names = ",".join(sorted(p.name for p in prepared))
        th = params["threads"]
        code = (
            "import pathlib, sys\n"
            f"(pathlib.Path(sys.argv[1]) / 'out.tsv').write_text('threads={th};inputs={names}\\n')\n"
        )
        return [PY, "-c", code, str(output_dir)]

    hook_spec = replace(wrapper_spec, pack=None, build_command=_hook_build)
    out_hook = tmp_path / "out-hook"
    res_hook = await run_tool_process(
        hook_spec, inputs, out_hook, {"binary_path": PY, "threads": 4, "run_id": "eq-hook"}, _cfg(),
    )
    assert res_hook.status == "completed", res_hook.error_message
    assert (out_wrapper / "out.tsv").read_text(encoding="utf-8") == (out_hook / "out.tsv").read_text(encoding="utf-8")
    assert [Path(p).name for p in res_wrapper.output_files] == [Path(p).name for p in res_hook.output_files]

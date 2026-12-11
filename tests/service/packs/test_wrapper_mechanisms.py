"""Tests for Card C wrapper mechanisms: C1 structured errors, C2 validate entry, C3 context/mounts."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.service.preview_spy import forbid_side_effects
from topdown_agent import platform_layer
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks, hookkit, packs, staging, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ExecutionError, InputError, ParamError, ToolServiceConfig
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process

PY = sys.executable


def _suite_doc(suite_id: str = "mf5c-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(
    tool_id: str = "mf5c-tool",
    *,
    run_block: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "MF5C Wrapper",
        "summary": "Synthetic wrapper pack for Card C tests",
        "family": ["convert"],
        "binary": {"program": "synth-bin"},
        "supported_input_extensions": [".mzML", ".tsv"],
        "inputs": [
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
            {"role": "table", "type": "tsv", "extensions": [".tsv"], "optional": True, "multiple": True},
            {"role": "param_only", "type": "fasta", "extensions": [], "as": "param:db_path"},
        ],
        "outputs": [{"pattern": "out.json", "type": "json", "required": True}],
        "params": [
            {"name": "mode", "type": "str", "default": "auto", "core": True, "description": "Mode"},
            {"name": "db_path", "type": "str", "default": None, "description": "Optional db path"},
        ],
        "run": run_block or {"form": "wrapper", "script": "scripts/run.py"},
    }
    if extra_meta:
        doc.update(extra_meta)
    return doc


def _write_pack(
    packs_root: Path,
    *,
    script_body: str,
    suite_id: str = "mf5c-suite",
    tool_id: str = "mf5c-tool",
    run_block: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    origin: str = "builtin",
) -> tuple[Path, Any]:
    suite_dir = packs_root / suite_id / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(suite_id), sort_keys=False), encoding="utf-8")
    meta = _meta_doc(tool_id=tool_id, run_block=run_block, extra_meta=extra_meta)
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    script_path = tool_dir / "scripts" / "run.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(script_body, encoding="utf-8")
    loaded = packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=packs_root)
    return suite_dir, loaded[tool_id]


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _mk_mzml(parent: Path, name: str = "sample.mzML") -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / name
    path.write_text("<mzML/>", encoding="utf-8")
    return path


# ── schema validation for run.validate & run.mount_siblings ──────────────────


def test_schema_accepts_wrapper_validate_and_mount_siblings() -> None:
    meta = _meta_doc(
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "validate": True,
            "mount_siblings": {"table": ["sidecar_a.tsv", "sidecar_b.txt"]},
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin") == []
    assert pack_schema.meta_problems(meta, origin="user") == []


@pytest.mark.parametrize(
    "bad_run",
    [
        {"form": "wrapper", "script": "scripts/run.py", "validate": "yes"},
        {"form": "command", "argv": ["synth-bin"], "validate": True},
        {"form": "command", "argv": ["synth-bin"], "mount_siblings": {"table": ["a.tsv"]}},
        {"form": "wrapper", "script": "scripts/run.py", "unknown_key": True},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": []}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": ["../escape.tsv"]}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": ["sub/file.tsv"]}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": [".."]}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": ["a.tsv", "a.tsv"]}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"undeclared": ["a.tsv"]}},
        {"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"param_only": ["a.tsv"]}},
    ],
)
def test_schema_rejects_invalid_wrapper_validate_and_mount_siblings(bad_run: dict[str, Any]) -> None:
    meta = _meta_doc(run_block=bad_run)
    problems = pack_schema.meta_problems(meta, origin="builtin")
    assert problems, f"expected schema error for run={bad_run!r}"


# ── C1: structured wrapper errors (stderr last line JSON + exit code 2) ──────


@pytest.mark.parametrize(
    ("err_type", "expected_cls", "message"),
    [
        ("InputError", InputError, "inputs are not paired"),
        ("ParamError", ParamError, "mode='bad' is not supported"),
    ],
)
def test_c1_dry_run_maps_exit_2_stderr_json_to_typed_error_unchanged(
    tmp_path: Path, err_type: str, expected_cls: type[Exception], message: str,
) -> None:
    body = (
        "import json, sys\n"
        "print('diagnostic note', file=sys.stderr)\n"
        f"print(json.dumps({{'error': {{'type': {err_type!r}, 'message': {message!r}}}}}), file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    in_file = _mk_mzml(tmp_path / "in")

    with pytest.raises(expected_cls) as exc_info:
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), tmp_path / "out")
    assert str(exc_info.value) == message


@pytest.mark.parametrize(
    ("label", "script_body"),
    [
        (
            "stdout_json_ignored",
            (
                "import json, sys\n"
                "print(json.dumps({'error': {'type': 'InputError', 'message': 'from stdout'}}))\n"
                "sys.exit(2)\n"
            ),
        ),
        (
            "wrong_exit_code",
            (
                "import json, sys\n"
                "print(json.dumps({'error': {'type': 'InputError', 'message': 'exit one'}}), file=sys.stderr)\n"
                "sys.exit(1)\n"
            ),
        ),
        (
            "disallowed_error_type",
            (
                "import json, sys\n"
                "print(json.dumps({'error': {'type': 'ValueError', 'message': 'nope'}}), file=sys.stderr)\n"
                "sys.exit(2)\n"
            ),
        ),
        (
            "trailing_text_after_json",
            (
                "import json, sys\n"
                "print(json.dumps({'error': {'type': 'ParamError', 'message': 'hidden'}}), file=sys.stderr)\n"
                "print('trailing noise', file=sys.stderr)\n"
                "sys.exit(2)\n"
            ),
        ),
    ],
)
def test_c1_dry_run_non_protocol_failures_stay_execution_error(
    tmp_path: Path, label: str, script_body: str,
) -> None:
    _, spec = _write_pack(tmp_path / f"packs_{label}", script_body=script_body)
    in_file = _mk_mzml(tmp_path / "in")

    with pytest.raises(ExecutionError):
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), tmp_path / f"out_{label}")


@pytest.mark.parametrize(
    ("err_type", "expected_code", "message"),
    [
        ("InputError", "INPUT_ERROR", "unpaired spectrum set"),
        ("ParamError", "PARAM_ERROR", "invalid threshold combination"),
    ],
)
async def test_c1_real_run_maps_exit_2_stderr_json_preserving_message(
    tmp_path: Path, err_type: str, expected_code: str, message: str,
) -> None:
    body = (
        "import json, sys\n"
        "print('normal stdout progress line')\n"
        "print('stderr prelude line', file=sys.stderr)\n"
        f"print(json.dumps({{'error': {{'type': {err_type!r}, 'message': {message!r}}}}}), file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    in_file = _mk_mzml(tmp_path / "in")
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out",
        {"binary_path": PY, "run_id": f"c1-real-{err_type}"},
        _cfg(),
    )
    assert res.status == "failed"
    assert res.exit_code == 2
    assert res.error_code == expected_code
    assert res.error_message == message
    assert res.metadata.get("wrapper_error") == {"type": err_type, "message": message}


async def test_c1_real_run_ignores_stdout_json_and_non_2_exit_code(tmp_path: Path) -> None:
    stdout_only_body = (
        "import json, sys\n"
        "print(json.dumps({'error': {'type': 'InputError', 'message': 'stdout must not map'}}))\n"
        "sys.exit(2)\n"
    )
    _, spec_stdout = _write_pack(tmp_path / "packs_stdout", script_body=stdout_only_body)
    in_file = _mk_mzml(tmp_path / "in")
    res_stdout = await run_tool_process(
        spec_stdout,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out_stdout",
        {"binary_path": PY, "run_id": "c1-stdout-only"},
        _cfg(),
    )
    assert res_stdout.status == "failed"
    assert res_stdout.error_code == "NON_ZERO_EXIT"
    assert "wrapper_error" not in res_stdout.metadata

    exit1_body = (
        "import json, sys\n"
        "print(json.dumps({'error': {'type': 'ParamError', 'message': 'exit 1 must not map'}}), file=sys.stderr)\n"
        "sys.exit(1)\n"
    )
    _, spec_exit1 = _write_pack(tmp_path / "packs_exit1", script_body=exit1_body)
    res_exit1 = await run_tool_process(
        spec_exit1,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        tmp_path / "out_exit1",
        {"binary_path": PY, "run_id": "c1-exit1"},
        _cfg(),
    )
    assert res_exit1.status == "failed"
    assert res_exit1.error_code == "NON_ZERO_EXIT"
    # stderr is read apart from stdout but still reaches the run log.
    assert "exit 1 must not map" in (res_exit1.log_tail or "")


# ── C2: wrapper validate entry (run.validate: true) ──────────────────────────


_RAW_MESSAGE = "first\nsecond\t\x1b[31mred\x07\x85\x7fend " + "y" * 600
_CLEAN_MESSAGE = ("first second [31mredend " + "y" * 600)[:400]


def _error_script(err_type: str, message: str, *, only_validate: bool = False) -> str:
    """Wrapper that refuses with the structured protocol (in --validate only, or always)."""
    refuse = (
        f"    print(json.dumps({{'error': {{'type': {err_type!r}, 'message': {message!r}}}}}), file=sys.stderr)\n"
        "    sys.exit(2)\n"
    )
    cond = "'--validate' in sys.argv" if only_validate else "True"
    return (
        "import json, pathlib, sys\n"
        f"if {cond}:\n"
        + refuse
        + "ctx = json.loads(pathlib.Path(sys.argv[sys.argv.index('--context') + 1]).read_text(encoding='utf-8'))\n"
        "(pathlib.Path(ctx['output_dir']) / 'out.json').write_text('[]', encoding='utf-8')\n"
    )


async def _run(spec: Any, in_file: Path, out_dir: Path, params: dict[str, Any] | None = None) -> Any:
    return await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": PY, "run_id": out_dir.name, **(params or {})},
        _cfg(),
    )


def test_c1_dry_run_message_is_sanitized_and_capped(tmp_path: Path) -> None:
    _, spec = _write_pack(tmp_path / "packs", script_body=_error_script("InputError", _RAW_MESSAGE))
    with pytest.raises(InputError) as exc_info:
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (_mk_mzml(tmp_path / "in"),), tmp_path / "out")
    assert str(exc_info.value) == _CLEAN_MESSAGE


@pytest.mark.parametrize("only_validate", [False, True])
async def test_c1_real_run_and_validate_messages_are_sanitized_and_capped(
    tmp_path: Path, only_validate: bool,
) -> None:
    run_block = {"form": "wrapper", "script": "scripts/run.py", "validate": only_validate}
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=_error_script("ParamError", _RAW_MESSAGE, only_validate=only_validate),
        run_block=run_block,
    )
    res = await _run(spec, _mk_mzml(tmp_path / "in"), tmp_path / "out")
    assert res.status == "failed"
    assert res.error_code == "PARAM_ERROR"
    assert res.error_message == _CLEAN_MESSAGE
    assert res.metadata["wrapper_error"] == {"type": "ParamError", "message": _CLEAN_MESSAGE}


def test_c2_preview_checks_never_spawn_the_wrapper(tmp_path: Path) -> None:
    marker = tmp_path / "spawned.marker"
    body = (
        f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('RAN', encoding='utf-8')\n"
        "print('{\"error\": {\"type\": \"InputError\", \"message\": \"refused\"}}', file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )
    in_file = _mk_mzml(tmp_path / "in")
    with forbid_side_effects() as events, hookkit.preview():
        checks.validate_inputs(spec, (in_file,), {})
    assert events == []
    assert not marker.exists()


@pytest.mark.parametrize(
    ("err_type", "expected_code"), [("InputError", "INPUT_ERROR"), ("ParamError", "PARAM_ERROR")],
)
async def test_c2_run_validates_before_the_first_step_and_maps_errors(
    tmp_path: Path, err_type: str, expected_code: str,
) -> None:
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=_error_script(err_type, "bad experiment map", only_validate=True),
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )
    out_dir = tmp_path / "out"
    res = await _run(spec, _mk_mzml(tmp_path / "in"), out_dir)
    assert res.status == "failed"
    assert res.error_code == expected_code
    assert res.error_message == "bad experiment map"
    assert not (out_dir / "out.json").exists()


async def test_c2_run_validate_non_protocol_failure_stops_the_run(tmp_path: Path) -> None:
    body = (
        "import json, pathlib, sys\n"
        "if '--validate' in sys.argv:\n"
        "    print(json.dumps({'error': {'type': 'InputError', 'message': 'stdout ignored'}}))\n"
        "    sys.exit(2)\n"
        "ctx = json.loads(pathlib.Path(sys.argv[sys.argv.index('--context') + 1]).read_text(encoding='utf-8'))\n"
        "(pathlib.Path(ctx['output_dir']) / 'out.json').write_text('[]', encoding='utf-8')\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )
    out_dir = tmp_path / "out"
    res = await _run(spec, _mk_mzml(tmp_path / "in"), out_dir)
    assert res.status == "failed"
    assert res.error_code not in ("INPUT_ERROR", "PARAM_ERROR")
    assert not (out_dir / "out.json").exists()


async def test_c2_run_validate_runs_alongside_input_rules(tmp_path: Path) -> None:
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=_error_script("InputError", "custom wrapper refusal", only_validate=True),
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
        extra_meta={"input_rules": {"reject_unmatched": {"message": "unexpected file {name}"}}},
    )
    res = await _run(spec, _mk_mzml(tmp_path / "in"), tmp_path / "out")
    assert (res.error_code, res.error_message) == ("INPUT_ERROR", "custom wrapper refusal")


async def test_c2_run_skips_validate_when_false_or_omitted(tmp_path: Path) -> None:
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=_error_script("InputError", "must not run", only_validate=True),
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": False},
    )
    res = await _run(spec, _mk_mzml(tmp_path / "in"), tmp_path / "out")
    assert res.status == "completed", res.error_message


def test_c2_wrapper_validate_fails_closed_for_non_builtin_without_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "validate_ran.marker"
    body = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('RAN', encoding='utf-8')\n"
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
        origin="user",
    )
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    in_file = _mk_mzml(tmp_path / "in")

    with pytest.raises(toolsandbox.SandboxUnavailable):
        wrapper_exec.validate_wrapper_inputs(spec, (in_file,), {})
    assert not marker.exists()


# ── C3: workspace_root, staged_sources, mount_siblings, binary_path dir, symlink output_dir ──


def test_c3_context_exposes_workspace_root_and_staged_sources(tmp_path: Path) -> None:
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "payload = {'inner_argv': ['synth-bin'], 'files': {'ctx.json': json.dumps(ctx, sort_keys=True)}}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    ws = tmp_path / "ws"
    src_dir = ws / "upstream"
    src_file = _mk_mzml(src_dir, "raw1.mzML")
    out_dir = ws / "node_out"
    out_dir.mkdir(parents=True)

    staged_file = out_dir / "raw1.mzML"
    with staging.run_scope(out_dir, [str(src_file)], "run-c3", {}):
        staging.link_or_copy(src_file, staged_file, mode="copy")

    res = wrapper_exec.dry_run(
        spec,
        {"binary_path": PY, "_workspace_root": str(ws)},
        (staged_file,),
        out_dir,
    )
    ctx = json.loads(res.files["ctx.json"])
    assert ctx["workspace_root"] == str(ws)
    assert ctx["staged_sources"] == {str(staged_file): str(src_file)}

    # Unstaged run without _workspace_root sets workspace_root=None and staged_sources={}.
    res_plain = wrapper_exec.dry_run(spec, {"binary_path": PY}, (src_file,), tmp_path / "out_plain")
    ctx_plain = json.loads(res_plain.files["ctx.json"])
    assert ctx_plain["workspace_root"] is None
    assert ctx_plain["staged_sources"] == {}


def _sibling_probe_script() -> str:
    return (
        "import argparse, json, pathlib, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--validate', action='store_true')\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "tbl = ctx['inputs']['table'][0]\n"
        "orig = pathlib.Path(ctx['staged_sources'].get(tbl, tbl))\n"
        "sib_a = orig.parent / 'sidecar_a.tsv'\n"
        "sib_secret = orig.parent / 'unlisted_secret.tsv'\n"
        "if ns.validate:\n"
        "    if sib_a.read_text(encoding='utf-8').strip() != 'SIB_A_DATA':\n"
        "        print(json.dumps({'error': {'type': 'InputError', 'message': 'missing sib'}}), file=sys.stderr)\n"
        "        sys.exit(2)\n"
        "    if sib_secret.exists():\n"
        "        print(json.dumps({'error': {'type': 'InputError', 'message': 'secret leaked'}}), file=sys.stderr)\n"
        "        sys.exit(2)\n"
        "    sys.exit(0)\n"
        "write_denied = False\n"
        "try:\n"
        "    sib_a.write_text('MUTATED', encoding='utf-8')\n"
        "except OSError:\n"
        "    write_denied = True\n"
        "report = {\n"
        "    'sib_a': sib_a.read_text(encoding='utf-8').strip(),\n"
        "    'secret_visible': sib_secret.exists(),\n"
        "    'write_denied': write_denied,\n"
        "    'has_staged_source': tbl in ctx['staged_sources'],\n"
        "}\n"
        "if ns.dry_run:\n"
        "    payload = {'inner_argv': ['synth-bin'], 'files': {'report.json': json.dumps(report)}}\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    (pathlib.Path(ctx['output_dir']) / 'out.json').write_text(json.dumps(report), encoding='utf-8')\n"
    )


async def test_c3_mount_siblings_binds_named_files_readonly_in_dry_run_validate_and_formal_run(
    tmp_path: Path,
) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=_sibling_probe_script(),
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "validate": True,
            "mount_siblings": {"table": ["sidecar_a.tsv", "missing_optional.txt"]},
        },
        extra_meta={
            "inputs": [
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
                {
                    "role": "table", "type": "tsv", "extensions": [".tsv"],
                    "optional": True, "multiple": True, "place": "copy",
                },
            ],
        },
    )
    in_dir = tmp_path / "upstream"
    mz = _mk_mzml(in_dir, "s1.mzML")
    tbl = in_dir / "main.tsv"
    tbl.write_text("col\n1\n", encoding="utf-8")
    sib_a = in_dir / "sidecar_a.tsv"
    sib_a.write_text("SIB_A_DATA\n", encoding="utf-8")
    (in_dir / "unlisted_secret.tsv").write_text("TOP_SECRET\n", encoding="utf-8")

    # 1. --validate sees declared sibling and not unlisted sibling.
    wrapper_exec.validate_wrapper_inputs(spec, (mz, tbl), {})

    # 2. dry_run sees declared sibling read-only and not unlisted sibling.
    dry_res = wrapper_exec.dry_run(spec, {"binary_path": PY}, (mz, tbl), tmp_path / "dry_out")
    dry_report = json.loads(dry_res.files["report.json"])
    assert dry_report["sib_a"] == "SIB_A_DATA"
    assert dry_report["secret_visible"] is False
    assert dry_report["write_denied"] is True

    # 3. Formal run stages main.tsv as copy into output_dir, exposes staged_sources, and binds upstream sibling RO.
    run_out = tmp_path / "run_out"
    run_res = await run_tool_process(
        spec,
        (
            InputSpec(path=str(mz), input_type=InputType.PRIMARY, name="spectra"),
            InputSpec(path=str(tbl), input_type=InputType.PRIMARY, name="table"),
        ),
        run_out,
        {"binary_path": PY, "run_id": "c3-siblings-formal"},
        _cfg(),
    )
    assert run_res.status == "completed", run_res.error_message
    formal_report = json.loads((run_out / "out.json").read_text(encoding="utf-8"))
    assert formal_report["sib_a"] == "SIB_A_DATA"
    assert formal_report["secret_visible"] is False
    assert formal_report["write_denied"] is True
    assert formal_report["has_staged_source"] is True
    assert sib_a.read_text(encoding="utf-8").strip() == "SIB_A_DATA"


def test_c3_binary_path_directory_is_bound_for_wrapper_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "bin_dir = pathlib.Path(ctx['binary']).parent\n"
        "helpers = sorted(p.name for p in bin_dir.glob('helper-*.jar'))\n"
        "payload = {'inner_argv': [ctx['binary'], *helpers]}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    jar_dir = tmp_path / "jars"
    jar_dir.mkdir()
    main_jar = jar_dir / "tool.jar"
    main_jar.write_text("MAIN", encoding="utf-8")
    (jar_dir / "helper-1.0.jar").write_text("HELPER", encoding="utf-8")
    in_file = _mk_mzml(tmp_path / "in")

    # Outside an allowed program location the directory stays unbound; the preview still runs.
    refused = wrapper_exec.dry_run(spec, {"binary_path": str(main_jar)}, (in_file,), tmp_path / "out_refused")
    assert refused.inner_argv == (str(main_jar),)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(jar_dir)]))
    res = wrapper_exec.dry_run(spec, {"binary_path": str(main_jar)}, (in_file,), tmp_path / "out")
    assert res.inner_argv == (str(main_jar), "helper-1.0.jar")


def test_c3_symlinked_output_dir_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps({'inner_argv': ['ok']}), encoding='utf-8')\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    in_file = _mk_mzml(tmp_path / "in")
    victim = tmp_path / "victim_dir"
    victim.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(victim)

    # Refused under default (sandboxed) mode and when sandbox is disabled.
    for disable_sbx in (False, True):
        if disable_sbx:
            monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), sym_out)
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            spec.build_command({"binary_path": PY}, (in_file,), sym_out)
        assert list(victim.iterdir()) == []

    # Symlinked parent component is also refused.
    nested_sym = sym_out / "child"
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), nested_sym)
    assert list(victim.iterdir()) == []


def test_c3_unusable_siblings_are_skipped_not_fatal(tmp_path: Path) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    body = (
        "import json, pathlib, sys\n"
        "ns_out = pathlib.Path(sys.argv[sys.argv.index('--dry-run') + 1])\n"
        "ctx = json.loads(pathlib.Path(sys.argv[sys.argv.index('--context') + 1]).read_text(encoding='utf-8'))\n"
        "parent = pathlib.Path(ctx['inputs']['table'][0]).parent\n"
        "seen = {n: (parent / n).is_file() and (parent / n).stat().st_size > 0 for n in\n"
        "        ('to_passwd.tsv', 'broken.tsv', 'a_dir', 'good.tsv')}\n"
        "ns_out.write_text(json.dumps({'inner_argv': ['x'], 'files': {'seen.json': json.dumps(seen)}}))\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "mount_siblings": {"table": ["to_passwd.tsv", "broken.tsv", "a_dir", "good.tsv"]},
        },
    )
    in_dir = tmp_path / "upstream"
    mz = _mk_mzml(in_dir, "s1.mzML")
    tbl = in_dir / "main.tsv"
    tbl.write_text("col\n1\n", encoding="utf-8")
    (in_dir / "to_passwd.tsv").symlink_to("/etc/passwd")
    (in_dir / "broken.tsv").symlink_to(in_dir / "missing.tsv")
    (in_dir / "a_dir").mkdir()
    (in_dir / "good.tsv").write_text("ok\n", encoding="utf-8")

    res = wrapper_exec.dry_run(spec, {"binary_path": PY}, (mz, tbl), tmp_path / "out")
    assert json.loads(res.files["seen.json"]) == {
        "to_passwd.tsv": False, "broken.tsv": False, "a_dir": False, "good.tsv": True,
    }


async def test_c3_binary_path_directory_is_bound_in_formal_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")

    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "bin_dir = pathlib.Path(ctx['binary']).parent\n"
        "helpers = sorted(p.name for p in bin_dir.glob('helper-*.jar'))\n"
        "(pathlib.Path(ctx['output_dir']) / 'out.json').write_text(json.dumps(helpers), encoding='utf-8')\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    jar_dir = tmp_path / "opt_jars"
    jar_dir.mkdir()
    main_jar = jar_dir / "tool.jar"
    main_jar.write_text("MAIN", encoding="utf-8")
    (jar_dir / "helper-2.0.jar").write_text("HELPER", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(jar_dir)]))
    in_file = _mk_mzml(tmp_path / "in")
    out_dir = tmp_path / "out"

    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {"binary_path": str(main_jar), "run_id": "c3-bin-dir-formal"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert json.loads((out_dir / "out.json").read_text(encoding="utf-8")) == ["helper-2.0.jar"]


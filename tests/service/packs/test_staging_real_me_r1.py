"""R1 dual-track review red tests for ME (inputs[].place: real)."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import fs
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import _beneath_win, beneath_io, staging, toolsandbox
from topdown_agent.service.execution.staging_io import StagedNameClash, _clean_staged, _prepare_inputs
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.runner import run_tool_process

_FAST_CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
_NEEDS_BWRAP = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
_POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")


def _write_file(path: Path, text: str = "payload\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _inp(path: Path) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name)


def _make_pack(
    root: Path,
    *,
    inputs: list[dict[str, Any]],
    params: list[dict[str, Any]] | None = None,
    script_body: str | None = None,
    origin: str = "builtin",
) -> Any:
    suite_dir = root / "synth-r1" / "1.0.0"
    tool_dir = suite_dir / "tools" / "r1-real-tool"
    scripts_dir = tool_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "pack_schema": 1,
        "id": "synth-r1",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta: dict[str, Any] = {
        "id": "r1-real-tool",
        "label": "R1 Real Test",
        "summary": "Synthetic wrapper pack for ME r1 tests",
        "family": ["convert"],
        "binary": {"program": "python"},
        "supported_input_extensions": [".dat", ".d"],
        "inputs": inputs,
        "outputs": [{"pattern": "report.json", "type": "file", "required": True}],
        "params": params
        or [{"name": "db_path", "type": "str", "required": False, "core": True, "description": "db"}],
        "run": {"form": "wrapper", "script": "scripts/run.py"},
    }
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    default_script = (
        "import json, pathlib, sys\n"
        "ctx = json.loads(pathlib.Path(sys.argv[sys.argv.index('--context') + 1]).read_text('utf-8'))\n"
        "out = pathlib.Path(ctx['output_dir'])\n"
        "(out / 'report.json').write_text(json.dumps({'db': ctx['params'].get('db_path')}), 'utf-8')\n"
    )
    (scripts_dir / "run.py").write_text(script_body or default_script, encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin=origin, strict=True)["r1-real-tool"]


def _forbid_dir_fd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd_helpers, "use_dir_fd", lambda: False)
    monkeypatch.setattr(beneath_io, "_O_DIRECTORY", 0)
    monkeypatch.setattr(_beneath_win, "_O_DIRECTORY", 0)
    if os.name == "nt":
        return

    def _sim_open_dir(path: str | os.PathLike[str]) -> int:
        raw = os.fspath(path)
        if not os.path.lexists(raw):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)
        if os.path.islink(raw):
            raise OSError(errno.ELOOP, "Refusing symlink", raw)
        if not os.path.isdir(raw):
            raise OSError(errno.ENOTDIR, "Not a directory", raw)
        return os.open(raw, os.O_RDONLY)

    monkeypatch.setattr(fd_helpers, "open_dir_handle_windows", _sim_open_dir, raising=False)
    monkeypatch.setattr(shutil, "_use_fd_functions", False, raising=False)
    for name in ("open", "stat", "unlink", "mkdir", "rmdir", "rename", "link"):
        orig = getattr(os, name)

        def _guard(*args: Any, _orig: Any = orig, _name: str = name, **kwargs: Any) -> Any:
            if any(kwargs.get(k) is not None for k in ("dir_fd", "src_dir_fd", "dst_dir_fd")):
                raise NotImplementedError(f"os.{_name} received dir_fd in non-dir_fd mode")
            return _orig(*args, **kwargs)

        monkeypatch.setattr(os, name, _guard)


# ---- [P0 I01] bwrap real sandbox: mutating place: real must not corrupt original inputs ----


@_NEEDS_BWRAP
def test_r1_p0_bwrap_wrapper_mutating_place_real_leaves_original_inputs_immutable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(tempfile.mkdtemp(dir="/var/tmp", prefix="td-me-bwrap-"))
    try:
        monkeypatch.delenv("STUDIO_TOOL_SANDBOX_DISABLED", raising=False)
        monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
        monkeypatch.setenv("STUDIO_STATE_DIR", str(root / "state"))
        monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
        sessions = root / "sessions"
        ws = sessions / "sess1"
        ws.mkdir(parents=True)
        monkeypatch.setenv("STUDIO_WORKSPACE", str(sessions))
        s1 = _write_file(ws / "raw" / "run1.dat", "ORIGINAL_SPECTRA")
        db = _write_file(ws / "db" / "ref.fasta", "ORIGINAL_DB")
        out = ws / ".msryzen" / "runs" / "bwrap-i01"
        out.mkdir(parents=True)

        mutating_script = (
            "import json, pathlib, sys\n"
            "ctx = json.loads(pathlib.Path(sys.argv[sys.argv.index('--context') + 1]).read_text('utf-8'))\n"
            "spec_p = pathlib.Path(ctx['inputs']['spectra'][0])\n"
            "db_p = pathlib.Path(ctx['params']['db_path'])\n"
            "assert not spec_p.is_symlink() and not db_p.is_symlink()\n"
            "spec_p.write_text('MUTATED_IN_BWRAP', encoding='utf-8')\n"
            "db_p.write_text('MUTATED_DB_IN_BWRAP', encoding='utf-8')\n"
            "(pathlib.Path(ctx['output_dir']) / 'report.json').write_text('{\"ok\": true}', encoding='utf-8')\n"
        )
        spec = _make_pack(
            ws / ".msryzen" / "toolpacks",
            inputs=[
                {"role": "spectra", "type": "file", "extensions": [".dat"], "multiple": True, "place": "real"},
                {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
            ],
            script_body=mutating_script,
            origin="workspace",
        )
        res = asyncio.run(
            run_tool_process(
                spec,
                (_inp(s1),),
                out,
                {"binary_path": sys.executable, "run_id": "r1-bwrap", "_workspace_root": str(ws), "db_path": str(db)},
                _FAST_CFG,
            ),
        )
        assert res.status == "completed", res.error_message
        assert s1.read_text(encoding="utf-8") == "ORIGINAL_SPECTRA"
        assert db.read_text(encoding="utf-8") == "ORIGINAL_DB"
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- [P0 boundary] param slot boundary: refuse outside workspace, .., and symlinks (no-follow) ----


@_POSIX_ONLY
def test_r1_p0_param_slot_refuses_outside_workspace_absolute_dotdot_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    s1 = _write_file(ws / "in" / "s1.dat", "SPEC")
    real_db = _write_file(ws / "db" / "real.fasta", ">ok\nAAA\n")
    ws_link = ws / "db" / "link.fasta"
    ws_link.symlink_to(real_db)
    outside = _write_file(tmp_path / "secret.key", "TOP_SECRET")
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
            {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
        ],
    )

    for idx, bad_param in enumerate([str(outside), f"{ws}/db/../../secret.key", str(ws_link)]):
        out = ws / ".msryzen" / "runs" / f"esc-{idx}"
        out.mkdir(parents=True)
        with pytest.raises(staging.RemovalRefused) as ei:
            _prepare_inputs(
                spec, (_inp(s1),), out, run_id=f"r-esc-{idx}",
                workspace_root=ws, runtime_params={"db_path": bad_param},
            )
        assert "secret.key" not in str(ei.value)
        assert [p for p in out.iterdir() if p.name != ".run"] == []


# ---- [P1 D11] in-place and place:path positional inputs claim names against param slot ----


def test_r1_p1_inplace_and_place_path_positional_inputs_block_param_slot_name_clash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

    for mode in ("real", "path"):
        out = ws / ".msryzen" / "runs" / f"clash-{mode}"
        out.mkdir(parents=True)
        in_out = _write_file(out / "s1.dat", "ORIGINAL_IN_OUT")
        other = _write_file(ws / "other" / "s1.dat", "PARAM_OTHER")
        spec = _make_pack(
            tmp_path / f"packs-{mode}",
            inputs=[
                {"role": "spectra", "type": "file", "extensions": [".dat"], "place": mode},
                {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
            ],
        )
        with pytest.raises(StagedNameClash):
            _prepare_inputs(
                spec, (_inp(in_out),), out, run_id=f"r-{mode}",
                workspace_root=ws, runtime_params={"db_path": str(other)},
            )
        assert in_out.read_text(encoding="utf-8") == "ORIGINAL_IN_OUT"
        assert not (out / ".staging-legacy").exists()


# ---- [P1] param slot place:real must never reuse a positional symlink ----


@_POSIX_ONLY
def test_r1_p1_param_slot_place_real_never_reuses_positional_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    shared = _write_file(ws / "data" / "shared.dat", "SHARED")
    out = ws / ".msryzen" / "runs" / "sym-reuse"
    out.mkdir(parents=True)
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "link"},
            {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
        ],
    )
    with pytest.raises(staging.RemovalRefused, match="(?i)symlink"):
        _prepare_inputs(
            spec, (_inp(shared),), out, run_id="r-sym-reuse",
            workspace_root=ws, runtime_params={"db_path": str(shared)},
        )


# ---- [P1] Windows use_dir_fd() == False path coverage ----


def test_r1_p1_place_real_windows_non_dir_fd_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    s1 = _write_file(ws / "in" / "s1.dat", "WIN_DATA")
    d1 = ws / "in" / "run.d"
    _write_file(d1 / "sub" / "a.bin", "DIR_BIN")
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat", ".d"], "multiple": True, "place": "real"}],
    )
    out = ws / ".msryzen" / "runs" / "win-mode"
    out.mkdir(parents=True)
    _forbid_dir_fd(monkeypatch)

    prepared, staged = _prepare_inputs(spec, (_inp(s1), _inp(d1)), out, run_id="r-win", workspace_root=ws)
    assert prepared[0].read_text(encoding="utf-8") == "WIN_DATA"
    assert (prepared[1] / "sub" / "a.bin").read_text(encoding="utf-8") == "DIR_BIN"
    _clean_staged(staged)
    assert [p for p in out.iterdir() if p.name != ".run"] == []


# ---- [P2] original param preserved in runtime_params / params_used / params_effective ----


def test_r1_p2_runtime_params_and_result_params_used_keep_original_param_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    s1 = _write_file(ws / "raw" / "s1.dat", "SPEC")
    db = _write_file(ws / "db" / "ref.fasta", ">p\nM\n")
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
            {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
        ],
    )
    out1 = ws / ".msryzen" / "runs" / "direct"
    out1.mkdir(parents=True)
    rparams: dict[str, Any] = {"db_path": str(db)}
    _prep, staged = _prepare_inputs(
        spec, (_inp(s1),), out1, run_id="r-direct", workspace_root=ws, runtime_params=rparams,
    )
    assert rparams["db_path"] == str(db)
    assert staged.param_overrides == {"db_path": str(out1 / "ref.fasta")}

    out2 = ws / ".msryzen" / "runs" / "runner"
    out2.mkdir(parents=True)
    res = asyncio.run(
        run_tool_process(
            spec,
            (_inp(s1),),
            out2,
            {"binary_path": sys.executable, "run_id": "r-p2", "_workspace_root": str(ws), "db_path": str(db)},
            _FAST_CFG,
        ),
    )
    assert res.status == "completed", res.error_message
    report = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
    assert report["db"] == str(out2 / "ref.fasta")
    assert res.params_used["db_path"] == str(db)
    assert res.metadata["execution"]["params_effective"]["db_path"] == str(db)


# ---- [P2] param-slot stage_as with relative subdir creates parents no-follow ----


@_POSIX_ONLY
def test_r1_p2_param_slot_stage_as_subdir_creates_parents_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    s1 = _write_file(ws / "in" / "s1.dat", "SPEC")
    db = _write_file(ws / "db" / "ref.fasta", ">p\nM\n")
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
            {
                "role": "database", "type": "file", "extensions": [],
                "as": "param:db_path", "place": "real", "stage_as": "db/ref.fasta",
            },
        ],
    )
    out = ws / ".msryzen" / "runs" / "subdir-ok"
    out.mkdir(parents=True)
    _prep, staged = _prepare_inputs(
        spec, (_inp(s1),), out, run_id="r-sub", workspace_root=ws, runtime_params={"db_path": str(db)},
    )
    assert (out / "db" / "ref.fasta").read_text(encoding="utf-8") == ">p\nM\n"
    assert staged.param_overrides["db_path"] == str(out / "db" / "ref.fasta")

    outside = tmp_path / "outside_dir"
    outside.mkdir()
    out_bad = ws / ".msryzen" / "runs" / "subdir-sym"
    out_bad.mkdir(parents=True)
    (out_bad / "db").symlink_to(outside)
    with pytest.raises(staging.RemovalRefused, match="(?i)symlink"):
        _prepare_inputs(
            spec, (_inp(s1),), out_bad, run_id="r-sub-bad", workspace_root=ws, runtime_params={"db_path": str(db)},
        )
    assert list(outside.iterdir()) == []


# ---- [P2] directory staging anchored on parent_fd without shutil.copytree ----


def test_r1_p2_directory_staging_uses_parent_fd_nofollow_not_copytree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    monkeypatch.setattr(shutil, "copytree", lambda *_a, **_k: pytest.fail("must not call path-based shutil.copytree"))
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    d1 = ws / "in" / "sample.d"
    _write_file(d1 / "analysis.tdf", "TDF")
    _write_file(d1 / "nested" / "meta.txt", "META")
    spec = _make_pack(
        tmp_path / "packs",
        inputs=[{"role": "spectra", "type": "file", "extensions": [".d"], "place": "real"}],
    )
    out = ws / ".msryzen" / "runs" / "dir-fd"
    out.mkdir(parents=True)
    prepared, staged = _prepare_inputs(spec, (_inp(d1),), out, run_id="r-dirfd", workspace_root=ws)
    assert (prepared[0] / "analysis.tdf").read_text(encoding="utf-8") == "TDF"
    assert (prepared[0] / "nested" / "meta.txt").read_text(encoding="utf-8") == "META"
    _clean_staged(staged)
    assert not prepared[0].exists()
    assert (d1 / "analysis.tdf").read_text(encoding="utf-8") == "TDF"

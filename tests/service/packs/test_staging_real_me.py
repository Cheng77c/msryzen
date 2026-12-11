"""Tests for ME (W1): platform real-file staging (inputs[].place: real) for positional and param slots."""
from __future__ import annotations

import asyncio
import errno
import json
import os
import sys
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.platform_layer import fs
from topdown_agent.runtime import run_records
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import staging
from topdown_agent.service.execution import stage
from topdown_agent.service.execution.staging_io import StagedNameClash, _clean_staged, _prepare_inputs, preview_inputs
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.toolpacks import ToolpackError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks, hardlinks, and FIFOs")

_FAST_CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
_Usage = namedtuple("usage", "total used free")


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    return ws


def _write_file(path: Path, text: str = "payload\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _inp(path: Path, staged_as: str | None = None) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name, staged_as=staged_as)


def _build_synthetic_pack(
    root: Path,
    *,
    tool_id: str = "real-stage-tool",
    inputs: list[dict[str, Any]] | None = None,
    params: list[dict[str, Any]] | None = None,
    resources: dict[str, Any] | None = None,
    binary_program: str | None = None,
    script_body: str | None = None,
) -> Path:
    suite_dir = root / "synth-real" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    scripts_dir = tool_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "pack_schema": 1,
        "id": "synth-real",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    default_inputs = [
        {"role": "spectra", "type": "file", "extensions": [".dat", ".d"], "multiple": True, "place": "real"},
        {"role": "database", "type": "file", "extensions": [], "as": "param:db_path", "place": "real"},
    ]
    default_params = [
        {"name": "db_path", "type": "str", "required": False, "core": True, "description": "Database path"},
    ]
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": "Real Stage Test",
        "summary": "Synthetic wrapper pack for place: real staging tests",
        "family": ["convert"],
        "binary": {"program": binary_program or "python"},
        "supported_input_extensions": [".dat", ".d"],
        "inputs": inputs if inputs is not None else default_inputs,
        "outputs": [{"pattern": "report.json", "type": "file", "required": True}],
        "params": params if params is not None else default_params,
        "run": {"form": "wrapper", "script": "scripts/run.py"},
    }
    if resources is not None:
        meta["resources"] = resources
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    default_script = (
        "import json, os, pathlib, sys\n"
        "ctx_path = sys.argv[sys.argv.index('--context') + 1]\n"
        "ctx = json.loads(pathlib.Path(ctx_path).read_text(encoding='utf-8'))\n"
        "out_dir = pathlib.Path(ctx['output_dir'])\n"
        "spectra = [pathlib.Path(p) for p in ctx['inputs'].get('spectra', [])]\n"
        "db = ctx['params'].get('db_path')\n"
        "db_p = pathlib.Path(db) if db else None\n"
        "info = {\n"
        "    'spectra': [{'path': str(p), 'is_symlink': p.is_symlink(), 'is_file': p.is_file(),\n"
        "                 'text': p.read_text(encoding='utf-8')} for p in spectra],\n"
        "    'db': None if db_p is None else {\n"
        "        'path': str(db_p), 'is_symlink': db_p.is_symlink(), 'is_file': db_p.is_file(),\n"
        "        'text': db_p.read_text(encoding='utf-8'),\n"
        "    },\n"
        "    'staged_sources': ctx.get('staged_sources', {}),\n"
        "}\n"
        "if spectra:\n"
        "    (spectra[0].parent / (spectra[0].name + '.sidecar')).write_text('side\\n', encoding='utf-8')\n"
        "if db_p is not None:\n"
        "    (db_p.parent / (db_p.name + '.idx')).write_text('idx\\n', encoding='utf-8')\n"
        "(out_dir / 'report.json').write_text(json.dumps(info), encoding='utf-8')\n"
    )
    (scripts_dir / "run.py").write_text(script_body or default_script, encoding="utf-8")
    return suite_dir


def _load_spec(suite_dir: Path, tool_id: str = "real-stage-tool", *, origin: str = "workspace"):
    loaded = pack_loader.load_suite(suite_dir, origin=origin, strict=True)
    return loaded[tool_id]


def _ledger(out: Path) -> dict[str, Any]:
    return json.loads((run_records.run_dir(out) / "staging-created.json").read_text(encoding="utf-8"))


def _staged_manifest(out: Path, run_id: str) -> list[dict[str, Any]]:
    return json.loads((run_records.run_dir(out) / f"staged-{run_id}.json").read_text(encoding="utf-8"))["entries"]


# ---- 1. Schema & load-time validation -------------------------------------------------------


def test_schema_accepts_place_real_and_syncs_skill_schema(tmp_path: Path) -> None:
    meta_props = pack_schema.published_meta_json_schema()["properties"]
    place_enum = meta_props["inputs"]["items"]["properties"]["place"]["enum"]
    assert "real" in place_enum
    suite_dir = _build_synthetic_pack(tmp_path / "packs")
    spec = _load_spec(suite_dir)
    by_role = {slot.role: slot for slot in spec.inputs}
    assert by_role["spectra"].place == "real"
    assert by_role["database"].place == "real"
    assert by_role["database"].as_ == "param:db_path"


@pytest.mark.parametrize(
    ("inputs", "resources", "match"),
    [
        (
            [
                {
                    "role": "spectra", "type": "file", "extensions": [".dat"],
                    "place": "real", "copy_reason": "modifies_inputs",
                },
            ],
            None,
            "modifies_inputs",
        ),
        (
            [
                {
                    "role": "spectra", "type": "file", "extensions": [".dat"],
                    "place": "real", "copy_reason": "resolves_links",
                },
            ],
            None,
            "resolves_links",
        ),
        (
            [{"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"}],
            {"staging": {"copy_reason": "modifies_inputs"}},
            "modifies_inputs",
        ),
        (
            [{"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"}],
            {"staging": {"modifies_inputs": True}},
            "modifies_inputs",
        ),
        (
            [{"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"}],
            {"staging": {"keeps_input_directories": True}},
            "keeps_input_directories",
        ),
        (
            [
                {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
                {"role": "database", "type": "file", "extensions": [], "as": "param:missing_param", "place": "real"},
            ],
            None,
            "missing_param",
        ),
        (
            [
                {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
                {"role": "database", "type": "file", "extensions": [], "as": "param:count_param", "place": "real"},
            ],
            None,
            "count_param",
        ),
        (
            [
                {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
                {
                    "role": "database", "type": "file", "extensions": [],
                    "as": "param:db_list", "multiple": True, "place": "real", "stage_as": "one.fasta",
                },
            ],
            None,
            "stage_as",
        ),
        (
            [
                {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
                {
                    "role": "database", "type": "file", "extensions": [],
                    "as": "param:db_path", "place": "real", "stage_as": "{stem:spectra}.fasta",
                },
            ],
            None,
            "stage_as",
        ),
    ],
)
def test_schema_refuses_invalid_place_real_combinations(
    tmp_path: Path, inputs: list[dict[str, Any]], resources: dict[str, Any] | None, match: str,
) -> None:
    params = [
        {"name": "db_path", "type": "str", "required": False, "core": True, "description": "db"},
        {"name": "count_param", "type": "int", "default": 1, "core": False, "description": "num"},
        {"name": "db_list", "type": "str_list", "default": [], "core": False, "description": "dbs"},
    ]
    suite_dir = _build_synthetic_pack(tmp_path / "packs", inputs=inputs, params=params, resources=resources)
    with pytest.raises(ToolpackError, match=match):
        _load_spec(suite_dir)


# ---- 2. Placement order: clone -> hardlink -> copy + ledger ---------------------------------


def test_place_real_uses_clone_first_and_records_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_clone_fd(src_fd: int, dst_fd: int) -> bool:
        calls.append("clone")
        os.lseek(src_fd, 0, os.SEEK_SET)
        os.write(dst_fd, os.read(src_fd, 1024 * 1024))
        return True

    def forbid_link(*_a: Any, **_kw: Any) -> None:
        calls.append("hardlink")
        raise AssertionError("hardlink must not run after clone succeeds")

    monkeypatch.setattr(fs, "clone_fd", fake_clone_fd)
    monkeypatch.setattr(os, "link", forbid_link)

    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "CLONE_DATA")
    out = tmp_path / "out"
    out.mkdir()
    prepared, staged = _prepare_inputs(spec, (_inp(src),), out, run_id="r-cow")
    dst = prepared[0]

    assert calls == ["clone"]
    assert dst == out / "s1.dat"
    assert not dst.is_symlink() and dst.is_file()
    assert dst.read_text(encoding="utf-8") == "CLONE_DATA"
    assert dst.lstat().st_ino != src.lstat().st_ino
    assert _ledger(out)["s1.dat"]["kind"] == "cow"
    assert _ledger(out)["s1.dat"]["source"] == str(src)
    assert staging.staged_source(out, dst) == src
    entries = _staged_manifest(out, "r-cow")
    assert entries[0]["staging"] == "real" and entries[0]["method"] == "cow"
    assert dst in staged


def test_place_real_falls_back_from_clone_to_independent_copy_never_hardlink_or_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def no_clone(_s: int, _d: int) -> bool:
        calls.append("clone")
        return False

    monkeypatch.setattr(fs, "clone_fd", no_clone)
    monkeypatch.setattr(os, "link", lambda *_a, **_k: pytest.fail("place: real must never hardlink (I01)"))
    monkeypatch.setattr(os, "symlink", lambda *_a, **_k: pytest.fail("place: real must never create a symlink"))

    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "COPY_DATA")
    out = tmp_path / "out"
    out.mkdir()
    prepared, _ = _prepare_inputs(spec, (_inp(src),), out, run_id="r-cp")
    dst = prepared[0]

    assert calls == ["clone"]
    assert not dst.is_symlink() and dst.is_file()
    assert dst.read_text(encoding="utf-8") == "COPY_DATA"
    assert dst.lstat().st_ino != src.lstat().st_ino and dst.lstat().st_nlink == 1
    assert _ledger(out)["s1.dat"]["kind"] == "copy"
    entries = _staged_manifest(out, "r-cp")
    assert entries[0]["staging"] == "real" and entries[0]["method"] == "copy"


def test_place_real_stages_directory_input_as_real_directory(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src_dir = tmp_path / "in" / "sample.d"
    _write_file(src_dir / "analysis.tdf", "BIN")
    out = tmp_path / "out"
    out.mkdir()
    prepared, staged = _prepare_inputs(spec, (_inp(src_dir),), out, run_id="r-dir")
    dst = prepared[0]

    assert dst == out / "sample.d"
    assert not dst.is_symlink() and dst.is_dir()
    assert (dst / "analysis.tdf").read_text(encoding="utf-8") == "BIN"
    assert _ledger(out)["sample.d"]["kind"] == "copy"
    assert "children" in _ledger(out)["sample.d"]
    assert dst in staged


def test_place_real_resolves_allowed_source_symlink_to_real_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    real_file = _write_file(ws / "data" / "actual.dat", "REAL_CONTENT")
    src_link = ws / "links" / "alias.dat"
    src_link.parent.mkdir(parents=True, exist_ok=True)
    src_link.symlink_to(real_file)

    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    out = ws / ".msryzen" / "runs" / "r-src-link"
    out.mkdir(parents=True)
    prepared, _ = _prepare_inputs(spec, (_inp(src_link),), out, run_id="r-sl", workspace_root=ws)
    dst = prepared[0]

    assert not dst.is_symlink() and dst.is_file()
    assert dst.read_text(encoding="utf-8") == "REAL_CONTENT"
    assert staging.staged_source(out, dst) == src_link


# ---- 3. Fail-closed errors: pre-existing symlink, escape, cross-device, no-space ------------


def test_place_real_refuses_preexisting_target_symlink_fail_closed(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "NEW")
    victim = _write_file(tmp_path / "victim.txt", "SENSITIVE")
    out = tmp_path / "out"
    out.mkdir()
    pre_link = out / "s1.dat"
    pre_link.symlink_to(victim)

    with pytest.raises(staging.RemovalRefused) as exc_info:
        _prepare_inputs(spec, (_inp(src),), out, run_id="r-prelink")
    msg = str(exc_info.value).lower()
    assert "symlink" in msg
    assert pre_link.is_symlink() and os.readlink(pre_link) == str(victim)
    assert victim.read_text(encoding="utf-8") == "SENSITIVE"


def test_place_real_refuses_preexisting_dangling_target_symlink_fail_closed(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "NEW")
    out = tmp_path / "out"
    out.mkdir()
    pre_link = out / "s1.dat"
    pre_link.symlink_to(tmp_path / "nonexistent_target")

    with pytest.raises(staging.RemovalRefused, match="(?i)symlink"):
        _prepare_inputs(spec, (_inp(src),), out, run_id="r-dangle")
    assert pre_link.is_symlink()


def test_place_real_refuses_preexisting_parent_symlink_fail_closed(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    a = _write_file(tmp_path / "d1" / "dup.dat", "A")
    b = _write_file(tmp_path / "d2" / "dup.dat", "B")
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / ".staging-inputs").symlink_to(outside)

    with pytest.raises(staging.RemovalRefused):
        _prepare_inputs(spec, (_inp(a), _inp(b)), out, run_id="r-parent-link")
    assert list(outside.iterdir()) == []


def test_place_real_refuses_exdev_when_disk_has_no_space_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    monkeypatch.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EXDEV, "Cross-device")))
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda _p: _Usage(10**9, 10**9, 1024))
    monkeypatch.setattr(os, "symlink", lambda *_a, **_k: pytest.fail("must never fall back to symlink"))

    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "x" * 4096)
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(staging.StagingNoSpace) as exc_info:
        _prepare_inputs(spec, (_inp(src),), out, run_id="r-nospace")
    msg = str(exc_info.value)
    assert "可用" in msg or "space" in msg.lower()
    assert [p for p in out.iterdir() if p.name != ".run"] == []


def test_place_real_refuses_exdev_when_copy_also_fails_with_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    monkeypatch.setattr(
        fs, "rename_noreplace",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EXDEV, "Cross-device rename")),
    )
    monkeypatch.setattr(os, "symlink", lambda *_a, **_k: pytest.fail("must never fall back to symlink"))

    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "DATA")
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(OSError) as exc_info:
        _prepare_inputs(spec, (_inp(src),), out, run_id="r-exdev-fail")
    assert exc_info.value.errno == errno.EXDEV
    msg = str(exc_info.value).lower()
    assert "cross-device" in msg or "volume" in msg
    assert [p for p in out.iterdir() if p.name != ".run"] == []


def test_place_real_refuses_fifo_source_fail_closed(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    fifo = tmp_path / "in" / "pipe.dat"
    fifo.parent.mkdir(parents=True)
    os.mkfifo(fifo)
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(staging.RemovalRefused, match="(?i)regular file"):
        _prepare_inputs(spec, (_inp(fifo),), out, run_id="r-fifo")
    assert [p for p in out.iterdir() if p.name != ".run"] == []


# ---- 4. as: param:* slots with place: real & end-to-end wrapper + ledger cleanup ------------


def test_place_real_stages_param_slot_updates_runtime_params_and_rolls_back_on_clash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    s1 = _write_file(tmp_path / "in" / "s1.dat", "SPEC")
    db = _write_file(tmp_path / "db" / "ref.fasta", ">p1\nMPEPTIDE\n")
    out = tmp_path / "out"
    out.mkdir()
    rparams: dict[str, Any] = {"db_path": str(db)}

    prepared, staged = _prepare_inputs(spec, (_inp(s1),), out, run_id="r-param", runtime_params=rparams)
    assert prepared[0] == out / "s1.dat"
    assert rparams["db_path"] == str(db)
    assert staged.param_overrides["db_path"] == str(out / "ref.fasta")
    assert not (out / "ref.fasta").is_symlink() and (out / "ref.fasta").lstat().st_ino != db.lstat().st_ino
    assert (out / "ref.fasta") in staged
    assert _ledger(out)["ref.fasta"]["kind"] == "copy"
    assert _ledger(out)["ref.fasta"]["source"] == str(db)

    # Clash between positional and param-slot different files rolls back both staged files and runtime_params.
    out2 = tmp_path / "out2"
    out2.mkdir()
    clash_db = _write_file(tmp_path / "db2" / "s1.dat", "OTHER")
    rparams2: dict[str, Any] = {"db_path": str(clash_db)}
    with pytest.raises(StagedNameClash):
        _prepare_inputs(spec, (_inp(s1),), out2, run_id="r-clash", runtime_params=rparams2)
    assert rparams2["db_path"] == str(clash_db)
    assert [p for p in out2.iterdir() if p.name != ".run"] == []


def test_place_real_param_slot_refuses_relative_without_workspace_and_resolves_inside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    db = _write_file(ws / "dbs" / "ref.fasta", ">p1\nAAA\n")
    s1 = _write_file(ws / "in" / "s1.dat", "SPEC")
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))

    out_no_ws = tmp_path / "out_nows"
    out_no_ws.mkdir()
    with pytest.raises(staging.RemovalRefused, match="(?i)workspace"):
        _prepare_inputs(spec, (_inp(s1),), out_no_ws, runtime_params={"db_path": "dbs/ref.fasta"})

    out_ws = ws / ".msryzen" / "runs" / "r-rel"
    out_ws.mkdir(parents=True)
    rparams: dict[str, Any] = {"db_path": "dbs/ref.fasta"}
    _prep, staged = _prepare_inputs(
        spec, (_inp(s1),), out_ws, run_id="r-rel", workspace_root=ws, runtime_params=rparams,
    )
    assert rparams["db_path"] == "dbs/ref.fasta"
    assert staged.param_overrides["db_path"] == str(out_ws / "ref.fasta")
    assert (out_ws / "ref.fasta").read_text(encoding="utf-8") == ">p1\nAAA\n"
    assert staging.staged_source(out_ws, out_ws / "ref.fasta") == db


def test_place_real_cleanup_deletes_only_ledger_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    s1 = _write_file(tmp_path / "in" / "s1.dat", "SPEC")
    db = _write_file(tmp_path / "db" / "ref.fasta", ">p\nM\n")
    out = tmp_path / "out"
    out.mkdir()
    unowned = _write_file(out / "preexisting.txt", "KEEP_ME")
    rparams: dict[str, Any] = {"db_path": str(db)}

    _prepared, staged = _prepare_inputs(spec, (_inp(s1),), out, run_id="r-clean", runtime_params=rparams)
    wrapper_out = _write_file(out / "tool_output.txt", "RESULT")

    _clean_staged(staged)
    assert not (out / "s1.dat").exists()
    assert not (out / "ref.fasta").exists()
    assert unowned.read_text(encoding="utf-8") == "KEEP_ME"
    assert wrapper_out.read_text(encoding="utf-8") == "RESULT"
    assert s1.read_text(encoding="utf-8") == "SPEC" and s1.lstat().st_nlink == 1
    assert db.read_text(encoding="utf-8") == ">p\nM\n" and db.lstat().st_nlink == 1


def test_place_real_wrapper_end_to_end_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    ws = tmp_path / "ws"
    s1 = _write_file(ws / "raw" / "run1.dat", "SPECTRA_1")
    db = _write_file(ws / "db" / "target.fasta", ">sp|P1\nACDE\n")
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"), origin="builtin")
    out = ws / ".msryzen" / "runs" / "node1"
    out.mkdir(parents=True)
    keep_file = _write_file(out / "user_note.txt", "DO_NOT_DELETE")

    res = asyncio.run(
        run_tool_process(
            spec,
            (_inp(s1),),
            out,
            {
                "binary_path": sys.executable,
                "run_id": "me-e2e",
                "_workspace_root": str(ws),
                "db_path": str(db),
            },
            _FAST_CFG,
        ),
    )
    assert res.status == "completed", res.error_message
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert len(report["spectra"]) == 1
    assert report["spectra"][0]["path"] == str(out / "run1.dat")
    assert report["spectra"][0]["is_symlink"] is False
    assert report["spectra"][0]["text"] == "SPECTRA_1"
    assert report["db"]["path"] == str(out / "target.fasta")
    assert report["db"]["is_symlink"] is False
    assert report["db"]["text"] == ">sp|P1\nACDE\n"
    assert report["staged_sources"][str(out / "run1.dat")] == str(s1)

    # Ledger-registered staged files cleaned up; outputs, sidecars, and non-ledger files remain.
    assert not (out / "run1.dat").exists()
    assert not (out / "target.fasta").exists()
    assert (out / "run1.dat.sidecar").read_text(encoding="utf-8") == "side\n"
    assert (out / "target.fasta.idx").read_text(encoding="utf-8") == "idx\n"
    assert keep_file.read_text(encoding="utf-8") == "DO_NOT_DELETE"
    assert not (ws / "raw" / "run1.dat.sidecar").exists()
    assert not (ws / "db" / "target.fasta.idx").exists()
    assert s1.lstat().st_nlink == 1 and db.lstat().st_nlink == 1


def test_place_real_param_slot_list_and_stage_as(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    inputs = [
        {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
        {
            "role": "database", "type": "file", "extensions": [],
            "as": "param:db_path", "place": "real", "stage_as": "db.fa",
        },
        {"role": "aux", "type": "file", "extensions": [], "as": "param:aux_dbs", "multiple": True, "place": "real"},
    ]
    params = [
        {"name": "db_path", "type": "str", "required": False, "core": True, "description": "db"},
        {"name": "aux_dbs", "type": "str_list", "default": [], "core": False, "description": "auxiliary dbs"},
    ]
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs", inputs=inputs, params=params))
    s1 = _write_file(tmp_path / "in" / "s1.dat", "S1")
    db = _write_file(tmp_path / "db" / "orig.fasta", ">d0\nAAA\n")
    e1 = _write_file(tmp_path / "db" / "e1.fasta", ">d1\nBBB\n")
    e2 = _write_file(tmp_path / "db" / "e2.fasta", ">d2\nCCC\n")
    out = tmp_path / "out"
    out.mkdir()
    rparams: dict[str, Any] = {"db_path": str(db), "aux_dbs": [str(e1), str(e2)]}

    _prepared, staged = _prepare_inputs(spec, (_inp(s1),), out, run_id="r-list", runtime_params=rparams)
    assert rparams["db_path"] == str(db)
    assert staged.param_overrides["db_path"] == str(out / "db.fa")
    assert staged.param_overrides["aux_dbs"] == [str(out / "e1.fasta"), str(out / "e2.fasta")]
    assert not (out / "db.fa").is_symlink() and (out / "db.fa").read_text(encoding="utf-8") == ">d0\nAAA\n"
    assert not (out / "e1.fasta").is_symlink() and not (out / "e2.fasta").is_symlink()
    assert set(staged) == {out / "s1.dat", out / "db.fa", out / "e1.fasta", out / "e2.fasta"}
    _clean_staged(staged)
    assert [p for p in out.iterdir() if p.name != ".run"] == []


def test_place_real_param_slot_refuses_preexisting_symlink_and_workspace_escape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    s1 = _write_file(ws / "in" / "s1.dat", "SPEC")
    db = _write_file(ws / "db" / "ref.fasta", ">p\nM\n")
    outside = _write_file(tmp_path / "secret.key", "SECRET_TOKEN")

    # Pre-existing symlink at param target under output_dir is refused fail-closed.
    out = ws / ".msryzen" / "runs" / "r-param-sym"
    out.mkdir(parents=True)
    pre_link = out / "ref.fasta"
    pre_link.symlink_to(outside)
    rparams: dict[str, Any] = {"db_path": str(db)}
    with pytest.raises(staging.RemovalRefused, match="(?i)symlink"):
        _prepare_inputs(spec, (_inp(s1),), out, run_id="r-psym", workspace_root=ws, runtime_params=rparams)
    assert rparams["db_path"] == str(db)
    assert pre_link.is_symlink()
    assert outside.read_text(encoding="utf-8") == "SECRET_TOKEN"
    assert not (out / "s1.dat").exists()

    # Source symlink in param slot escaping workspace is refused without leaking secret target name.
    bad_src = ws / "db" / "escape.fasta"
    bad_src.symlink_to(outside)
    out2 = ws / ".msryzen" / "runs" / "r-param-esc"
    out2.mkdir(parents=True)
    with pytest.raises(staging.RemovalRefused) as exc_info:
        _prepare_inputs(
            spec, (_inp(s1),), out2, run_id="r-pesc", workspace_root=ws, runtime_params={"db_path": str(bad_src)},
        )
    assert "secret.key" not in str(exc_info.value)
    assert [p for p in out2.iterdir() if p.name != ".run"] == []


def test_place_real_refuses_symlink_output_dir_and_escape_target(tmp_path: Path) -> None:
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    link_out = tmp_path / "link_out"
    link_out.symlink_to(real_out)
    src = _write_file(tmp_path / "in" / "s1.dat", "DATA")

    with pytest.raises(staging.RemovalRefused, match="(?i)symlink"):
        stage.stage_real_input(src, link_out)
    assert list(real_out.iterdir()) == []

    with pytest.raises(staging.RemovalRefused, match="(?i)escape"):
        stage.stage_real_input(src, real_out, name="../escaped.dat")
    assert not (tmp_path / "escaped.dat").exists()


def test_place_real_cleanup_refuses_inode_replaced_entry_and_preview_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fs, "clone_fd", lambda _s, _d: False)
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    src = _write_file(tmp_path / "in" / "s1.dat", "ORIG")
    ghost_out = tmp_path / "does_not_exist"
    planned = preview_inputs(spec, (_inp(src),), ghost_out)
    assert planned == (ghost_out / "s1.dat",)
    assert not ghost_out.exists()

    out = tmp_path / "out"
    out.mkdir()
    prepared, staged = _prepare_inputs(spec, (_inp(src),), out, run_id="r-rep")
    target = prepared[0]
    # Replace staged file with a brand-new inode (e.g. rewritten by tool/user): cleanup must refuse to delete it.
    replacement = _write_file(out / ".tmp_rep", "REWRITTEN")
    os.replace(replacement, target)
    errors: list[str] = []
    _clean_staged(staged, errors)
    assert errors and "creation record" in errors[0]
    assert target.read_text(encoding="utf-8") == "REWRITTEN"


def test_place_real_in_place_source_not_ledgered_and_not_deleted(tmp_path: Path) -> None:
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    out = tmp_path / "out"
    out.mkdir()
    src = _write_file(out / "s1.dat", "IN_PLACE")
    db = _write_file(out / "ref.fasta", ">p\nM\n")
    rparams: dict[str, Any] = {"db_path": str(db)}

    prepared, staged = _prepare_inputs(spec, (_inp(src),), out, run_id="r-inplace", runtime_params=rparams)
    assert prepared[0] == src
    assert rparams["db_path"] == str(db)
    assert list(staged) == []
    _clean_staged(staged)
    assert src.read_text(encoding="utf-8") == "IN_PLACE"
    assert db.read_text(encoding="utf-8") == ">p\nM\n"


def test_place_real_preexisting_symlink_through_runner_returns_staging_failed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    s1 = _write_file(ws / "raw" / "run1.dat", "SPECTRA_1")
    victim = _write_file(tmp_path / "outside.txt", "UNTOUCHED")
    spec = _load_spec(_build_synthetic_pack(tmp_path / "packs"))
    out = ws / ".msryzen" / "runs" / "node-bad"
    out.mkdir(parents=True)
    pre_link = out / "run1.dat"
    pre_link.symlink_to(victim)

    res = asyncio.run(
        run_tool_process(
            spec,
            (_inp(s1),),
            out,
            {"binary_path": sys.executable, "run_id": "me-bad", "_workspace_root": str(ws)},
            _FAST_CFG,
        ),
    )
    assert res.status == "failed" and res.error_code == "STAGING_FAILED"
    assert "symlink" in (res.error_message or "").lower()
    assert pre_link.is_symlink()
    assert victim.read_text(encoding="utf-8") == "UNTOUCHED"

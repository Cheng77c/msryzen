"""Tests for MF wrapper sandbox mechanisms: W2 mount_roots, W3 script_io/script_support,
as: param:* mounting in run.validate, and sandbox security boundaries."""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import packs, roots, seccomp, toolsandbox, toolsandbox_mounts
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError, ParamError, ToolServiceConfig
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.runner import run_tool_process

PY = sys.executable


@pytest.fixture
def host_dir() -> Iterator[Path]:
    """Scratch dir outside /tmp because bwrap mounts a fresh tmpfs over /tmp."""
    d = Path(tempfile.mkdtemp(dir="/var/tmp", prefix="td-mf-sec-"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _suite_doc(suite_id: str = "mf-suite", version: str = "1.0.0") -> dict[str, Any]:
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
    tool_id: str = "mf-tool",
    *,
    run_block: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "MF Wrapper",
        "summary": "Synthetic wrapper pack for MF tests",
        "family": ["convert"],
        "binary": {"program": "synth-bin"},
        "supported_input_extensions": [".mzML", ".tsv"],
        "inputs": [
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
            {"role": "annotation", "type": "annotation_tsv", "extensions": [], "as": "param:annotation_file"},
        ],
        "outputs": [{"pattern": "out.json", "type": "json", "required": True}],
        "params": [
            {"name": "annotation_file", "type": "str", "default": "", "core": True, "description": "Annotation file"},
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
    suite_id: str = "mf-suite",
    tool_id: str = "mf-tool",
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


def _mk_mzml(parent: Path, name: str = "sample.mzML") -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    p = parent / name
    p.write_text("<mzML/>", encoding="utf-8")
    return p


def _cfg() -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _require_bwrap() -> None:
    ok, reason = toolsandbox.script_sandbox_status()
    if not ok:
        pytest.skip(f"live tool sandbox unavailable: {reason}")


# ── W2: run.mount_roots schema, availability/mount split, symlink security ───


def test_schema_accepts_wrapper_mount_roots() -> None:
    meta = _meta_doc(
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "mount_roots": [
                {"root": "fragpipe", "path": "fragpipe-24.0/tools/batmass-io-1.36.5.jar"},
                {"root": "fragpipe"},
            ],
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin") == []
    assert pack_schema.meta_problems(meta, origin="user") == []


@pytest.mark.parametrize(
    "bad_run",
    [
        {"form": "command", "argv": ["synth-bin"], "mount_roots": [{"root": "fragpipe"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": []},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": ""}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": ""}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": "/etc/passwd"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": "\\win\\file"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": "C:\\file"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": "../escape"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "path": "a/../b"}]},
        {"form": "wrapper", "script": "scripts/run.py", "mount_roots": [{"root": "fragpipe", "extra": 1}]},
        {
            "form": "wrapper",
            "script": "scripts/run.py",
            "mount_roots": [
                {"root": "fragpipe", "path": "a.jar"},
                {"root": "fragpipe", "path": "a.jar"},
            ],
        },
    ],
)
def test_schema_rejects_invalid_mount_roots(bad_run: dict[str, Any]) -> None:
    problems = pack_schema.meta_problems(_meta_doc(run_block=bad_run), origin="builtin")
    assert problems, f"expected schema error for run={bad_run!r}"


async def test_w2_mount_roots_mounts_readonly_without_affecting_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_bwrap()
    res_dir = tmp_path / "shared_res"
    res_dir.mkdir()
    helper = res_dir / "helper.dat"
    helper.write_text("MOUNTED_DATA", encoding="utf-8")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(res_dir)]))
    monkeypatch.setattr(
        roots, "configured_roots", lambda r=None: dict(r) if r is not None else {"shared_res": str(res_dir)},
    )
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ap.add_argument('--validate', action='store_true')\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "target = pathlib.Path(ctx['roots']['shared_res']) / 'helper.dat'\n"
        "data = target.read_text(encoding='utf-8')\n"
        "write_blocked = False\n"
        "try:\n"
        "    target.write_text('mutated', encoding='utf-8')\n"
        "except OSError:\n"
        "    write_blocked = True\n"
        "report = {'data': data, 'write_blocked': write_blocked, 'roots': ctx['roots']}\n"
        "if ns.validate:\n"
        "    assert data == 'MOUNTED_DATA' and write_blocked\n"
        "elif ns.dry_run:\n"
        "    payload = {'inner_argv': ['synth-bin'], 'files': {'report.json': json.dumps(report)}}\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    (pathlib.Path(ctx['output_dir']) / 'out.json').write_text(json.dumps(report), encoding='utf-8')\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={
            "form": "wrapper", "script": "scripts/run.py", "validate": True,
            "mount_roots": [
                {"root": "shared_res", "path": "helper.dat"},
                {"root": "shared_res", "path": "optional_absent.dat"},
            ],
        },
    )

    # Availability is NOT affected by run.mount_roots even when roots are unconfigured or empty.
    assert roots.check_tool_roots(spec, {}) is None
    empty_dir = tmp_path / "empty_res"
    empty_dir.mkdir()
    assert roots.check_tool_roots(spec, {"shared_res": str(empty_dir)}) is None

    in_file = _mk_mzml(tmp_path / "in")
    wrapper_exec.validate_wrapper_inputs(spec, (in_file,), {})

    dry = wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), tmp_path / "dry_out")
    dry_report = json.loads(dry.files["report.json"])
    assert dry_report["data"] == "MOUNTED_DATA"
    assert dry_report["write_blocked"] is True
    assert dry_report["roots"] == {"shared_res": str(res_dir)}

    run_out = tmp_path / "run_out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra"),),
        run_out,
        {"binary_path": PY, "run_id": "w2-formal"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    formal_report = json.loads((run_out / "out.json").read_text(encoding="utf-8"))
    assert formal_report["data"] == "MOUNTED_DATA"
    assert formal_report["write_blocked"] is True
    assert helper.read_text(encoding="utf-8") == "MOUNTED_DATA"


def test_w2_requires_resources_governs_availability_only_not_wrapper_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    (res_dir / "req.dat").write_text("REQ", encoding="utf-8")
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r) if r is not None else {"shared_res": str(res_dir)},
    )

    _, spec = _write_pack(
        tmp_path / "packs",
        script_body="import sys; sys.exit(0)\n",
        extra_meta={"requires": {"resources": [{"root": "shared_res", "path": "req.dat"}]}},
    )
    assert roots.check_tool_roots(spec, {}) == "root shared_res not configured"
    assert roots.check_tool_roots(spec, {"shared_res": str(res_dir)}) is None
    assert toolsandbox.wrapper_mounted_resources(spec) == ((), {})


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_w2_mount_roots_refuses_symlink_and_junction_attacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("SECRET", encoding="utf-8")

    # 1. Leaf symlink escaping configured root.
    (res_dir / "evil.dat").symlink_to(secret)
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r) if r is not None else {"shared_res": str(res_dir)},
    )
    _, spec_leaf = _write_pack(
        tmp_path / "packs1",
        script_body="import sys; sys.exit(0)\n",
        run_block={
            "form": "wrapper", "script": "scripts/run.py",
            "mount_roots": [{"root": "shared_res", "path": "evil.dat"}],
        },
    )
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.wrapper_mounted_resources(spec_leaf)

    # 2. Intermediate symlink directory inside root.
    (res_dir / "sub_link").symlink_to(outside)
    _, spec_mid = _write_pack(
        tmp_path / "packs2",
        script_body="import sys; sys.exit(0)\n",
        run_block={
            "form": "wrapper",
            "script": "scripts/run.py",
            "mount_roots": [{"root": "shared_res", "path": "sub_link/secret.txt"}],
        },
    )
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.wrapper_mounted_resources(spec_mid)

    # 3. Root itself is a symlink.
    sym_root = tmp_path / "sym_root"
    sym_root.symlink_to(res_dir)
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"shared_res": str(sym_root)}))
    (res_dir / "ok.dat").write_text("OK", encoding="utf-8")
    _, spec_root = _write_pack(
        tmp_path / "packs3",
        script_body="import sys; sys.exit(0)\n",
        run_block={
            "form": "wrapper", "script": "scripts/run.py",
            "mount_roots": [{"root": "shared_res", "path": "ok.dat"}],
        },
    )
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.wrapper_mounted_resources(spec_root)

    # 4. Simulated Windows junction on leaf.
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r) if r is not None else {"shared_res": str(res_dir)},
    )
    monkeypatch.setattr(toolsandbox, "is_link_or_junction", lambda p: str(p).endswith("ok.dat"))
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox.wrapper_mounted_resources(spec_root)


# ── W3: script_io & script_support beneath-root no-follow exclusive helpers ──


def test_w3_script_io_and_script_support_write_and_copy_beneath(tmp_path: Path) -> None:
    from topdown_agent.service.executors import script_io

    src = tmp_path / "src.txt"
    src.write_text("SOURCE_BODY\n", encoding="utf-8")
    for mod in (script_io, script_support):
        root = tmp_path / f"root_{mod.__name__.split('.')[-1]}"
        mod.ensure_dir_beneath(root, "sub/nested")
        assert (root / "sub" / "nested").is_dir()
        written = mod.write_text_beneath(root, "sub/a.txt", "hello\n")
        assert written.read_text(encoding="utf-8") == "hello\n"
        mod.write_bytes_beneath(root, "b.bin", b"\x00\x01\x02")
        assert (root / "b.bin").read_bytes() == b"\x00\x01\x02"
        copied = mod.copy_file_beneath(src, root, "sub/copied.txt", preserve_stat=True)
        assert copied.read_text(encoding="utf-8") == "SOURCE_BODY\n"
        mod.atomic_write_beneath(root, "streamed.txt", lambda fh: fh.write(b"STREAMED"))
        assert (root / "streamed.txt").read_bytes() == b"STREAMED"


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_w3_script_io_and_script_support_refuse_symlink_and_traversal_attacks(tmp_path: Path) -> None:
    from topdown_agent.service.executors import script_io

    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")
    src = tmp_path / "src.txt"
    src.write_text("NEW", encoding="utf-8")
    src_link = tmp_path / "src_link.txt"
    src_link.symlink_to(src)

    for mod in (script_io, script_support):
        root = tmp_path / f"sec_{mod.__name__.split('.')[-1]}"
        root.mkdir()
        (root / "leaf_link.txt").symlink_to(victim)
        (root / "dir_link").symlink_to(outside)
        (root / "existing_dir").mkdir()
        sym_root = tmp_path / f"sym_{mod.__name__.split('.')[-1]}"
        sym_root.symlink_to(root)

        with pytest.raises(OSError, match="symlink"):
            mod.write_text_beneath(root, "leaf_link.txt", "CLOBBER")
        with pytest.raises(OSError, match="symlink"):
            mod.copy_file_beneath(src, root, "leaf_link.txt")
        with pytest.raises(OSError):
            mod.write_text_beneath(root, "dir_link/escape.txt", "CLOBBER")
        with pytest.raises(OSError):
            mod.write_text_beneath(sym_root, "x.txt", "CLOBBER")
        with pytest.raises(OSError):
            mod.write_text_beneath(root, "existing_dir", "CLOBBER")
        for bad_rel in ("../escape.txt", "/abs/path.txt", "C:\\win.txt", "a\x00b", "CON.txt"):
            with pytest.raises(OSError):
                mod.write_text_beneath(root, bad_rel, "CLOBBER")
        with pytest.raises(OSError):
            mod.copy_file_beneath(src_link, root, "nofollow_src.txt", follow_src=False)
        assert victim.read_text(encoding="utf-8") == "KEEP"
        assert not (outside / "escape.txt").exists()

        # replace_symlink=True replaces staged symlink atomically without mutating target.
        mod.write_text_beneath(root, "leaf_link.txt", "LOCALIZED", replace_symlink=True)
        assert not (root / "leaf_link.txt").is_symlink()
        assert (root / "leaf_link.txt").read_text(encoding="utf-8") == "LOCALIZED"
        assert victim.read_text(encoding="utf-8") == "KEEP"


def test_w3_script_io_windows_fallback_refuses_junctions_and_replaces_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.service.executors import script_io

    monkeypatch.setattr(script_io, "_use_dir_fd", lambda: False)
    root = tmp_path / "win_root"
    script_io.ensure_dir_beneath(root, "nested")
    script_io.write_text_beneath(root, "nested/a.txt", "v1")
    assert (root / "nested" / "a.txt").read_text(encoding="utf-8") == "v1"

    # Simulated junction at parent or leaf is refused.
    junction_parent = root / "jdir"
    junction_parent.mkdir()
    monkeypatch.setattr(
        script_io,
        "_is_link_or_reparse",
        lambda p: Path(os.fspath(p)).name == "jdir",
    )
    with pytest.raises(script_io.BeneathIOError, match="symlink|junction"):
        script_io.write_text_beneath(root, "jdir/out.txt", "bad")

    # Simulated Windows PermissionError replacing a single-link read-only regular file.
    monkeypatch.setattr(script_io, "_is_link_or_reparse", lambda _p: False)
    ro_dst = root / "ro.txt"
    ro_dst.write_text("old", encoding="utf-8")
    ro_dst.chmod(stat.S_IRUSR)
    orig_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("read-only destination")
        orig_replace(src_p, dst_p)

    monkeypatch.setattr(script_io, "_is_windows", lambda: True)
    monkeypatch.setattr(script_io, "_OS_REPLACE", flaky_replace)
    script_io.write_text_beneath(root, "ro.txt", "updated")
    assert ro_dst.read_text(encoding="utf-8") == "updated"

    # Extended-length path helper matches _beneath_win rules.
    long_drive = "C:\\" + "a" * 250
    assert script_io._win_io_path(long_drive, windows=True) == "\\\\?\\" + long_drive
    assert script_io._win_io_path("\\\\srv\\share\\" + "b" * 250, windows=True).startswith("\\\\?\\UNC\\")


def test_w3_wrapper_imports_script_io_inside_bwrap_without_exposing_topdown_agent(tmp_path: Path) -> None:
    _require_bwrap()
    body = (
        "import argparse, json, pathlib, script_io\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "out = pathlib.Path(ctx['output_dir'])\n"
        "script_io.write_text_beneath(out, 'written.txt', 'FROM_SCRIPT_IO')\n"
        "script_io.copy_file_beneath(ctx['all_inputs'][0], out, 'copied.mzML')\n"
        "try:\n"
        "    import topdown_agent  # noqa: F401\n"
        "    leaked = True\n"
        "except ModuleNotFoundError:\n"
        "    leaked = False\n"
        "payload = {'inner_argv': ['synth-bin'], 'files': {'leaked.json': json.dumps({'leaked': leaked})}}\n"
        "script_io.write_text_beneath(out, pathlib.Path(ns.dry_run).name, json.dumps(payload))\n"
    )
    _, spec = _write_pack(tmp_path / "packs", script_body=body)
    in_file = _mk_mzml(tmp_path / "in")
    out = tmp_path / "out"
    res = wrapper_exec.dry_run(spec, {"binary_path": PY}, (in_file,), out)
    assert json.loads(res.files["leaked.json"]) == {"leaked": False}
    assert (out / "written.txt").read_text(encoding="utf-8") == "FROM_SCRIPT_IO"
    assert (out / "copied.mzML").read_text(encoding="utf-8") == "<mzML/>"


# ── run.validate (and dry-run / formal) mounting of as: param:* paths ────────


async def test_validate_and_run_mount_param_slot_files_readonly_in_bwrap(tmp_path: Path) -> None:
    _require_bwrap()
    body = (
        "import argparse, json, pathlib, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', default=None)\n"
        "ap.add_argument('--validate', action='store_true')\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "raw = str((ctx.get('params') or {}).get('annotation_file') or '')\n"
        "p = pathlib.Path(raw)\n"
        "if not p.is_absolute() and ctx.get('workspace_root'):\n"
        "    p = pathlib.Path(ctx['workspace_root']) / p\n"
        "if not p.is_file():\n"
        "    err = {'error': {'type': 'ParamError', 'message': f'missing annotation: {raw}'}}\n"
        "    print(json.dumps(err), file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "text = p.read_text(encoding='utf-8').strip()\n"
        "if 'BAD' in text:\n"
        "    err = {'error': {'type': 'ParamError', 'message': 'invalid annotation content'}}\n"
        "    print(json.dumps(err), file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "write_blocked = False\n"
        "try:\n"
        "    p.write_text('hacked', encoding='utf-8')\n"
        "except OSError:\n"
        "    write_blocked = True\n"
        "assert write_blocked, 'param-slot file must be mounted read-only'\n"
        "if ns.validate:\n"
        "    sys.exit(0)\n"
        "if ns.dry_run:\n"
        "    payload = {'inner_argv': ['synth-bin', str(p)], 'files': {'seen.txt': text}}\n"
        "    pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
        "else:\n"
        "    (pathlib.Path(ctx['output_dir']) / 'out.json').write_text(json.dumps({'seen': text}), encoding='utf-8')\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    ann = ws / "ann.tsv"
    ann.write_text("126\tpool\n", encoding="utf-8")
    bad_ann = ws / "bad.tsv"
    bad_ann.write_text("BAD\n", encoding="utf-8")
    mz = _mk_mzml(ws / "in")

    # Absolute path visible read-only in --validate, dry_run, and formal run.
    wrapper_exec.validate_wrapper_inputs(spec, (mz,), {"annotation_file": str(ann), "_workspace_root": str(ws)})
    # Workspace-relative path visible read-only in --validate.
    wrapper_exec.validate_wrapper_inputs(spec, (mz,), {"annotation_file": "ann.tsv", "_workspace_root": str(ws)})
    # Invalid content in param file triggers structured ParamError from --validate.
    with pytest.raises(ParamError, match="invalid annotation content"):
        wrapper_exec.validate_wrapper_inputs(spec, (mz,), {"annotation_file": str(bad_ann), "_workspace_root": str(ws)})
    # Missing file still lets --validate execute and emit structured ParamError.
    with pytest.raises(ParamError, match="missing annotation"):
        wrapper_exec.validate_wrapper_inputs(
            spec, (mz,), {"annotation_file": str(ws / "nope.tsv"), "_workspace_root": str(ws)},
        )

    dry = wrapper_exec.dry_run(
        spec, {"binary_path": PY, "annotation_file": str(ann), "_workspace_root": str(ws)}, (mz,), ws / "dry",
    )
    assert dry.files["seen.txt"] == "126\tpool"

    run_out = ws / "run_out"
    res = await run_tool_process(
        spec,
        (InputSpec(path=str(mz), input_type=InputType.PRIMARY, name="spectra"),),
        run_out,
        {"binary_path": PY, "annotation_file": str(ann), "_workspace_root": str(ws), "run_id": "param-mount-formal"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    assert json.loads((run_out / "out.json").read_text(encoding="utf-8")) == {"seen": "126\tpool"}
    assert ann.read_text(encoding="utf-8") == "126\tpool\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_validate_param_slot_never_mounts_protected_or_symlink_escape(
    tmp_path: Path, host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_bwrap()
    state = host_dir / "state.3"
    (state / "secrets").mkdir(parents=True)
    secret_file = state / "secrets" / "models"
    secret_file.write_text("API_SECRET", encoding="utf-8")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))

    outside = host_dir / "outside"
    outside.mkdir()
    outside_file = outside / "private.tsv"
    outside_file.write_text("OUTSIDE_SECRET", encoding="utf-8")

    ws = host_dir / "ws"
    ws.mkdir()
    (ws / "to_passwd.tsv").symlink_to("/etc/passwd")
    (ws / "to_outside.tsv").symlink_to(outside_file)
    (ws / "to_state.tsv").symlink_to(secret_file)
    mz = _mk_mzml(ws / "in")

    body = (
        "import argparse, json, pathlib, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--validate', action='store_true')\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "raw = str((ctx.get('params') or {}).get('annotation_file') or '')\n"
        "p = pathlib.Path(raw)\n"
        "if not p.is_absolute() and ctx.get('workspace_root'):\n"
        "    p = pathlib.Path(ctx['workspace_root']) / p\n"
        "if p.is_file():\n"
        "    err = {'error': {'type': 'InputError', 'message': 'LEAKED:' + p.read_text(encoding='utf-8')[:20]}}\n"
        "    print(json.dumps(err), file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "print(json.dumps({'error': {'type': 'ParamError', 'message': 'not visible'}}), file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )

    for bad_val in (
        "/etc/passwd",
        str(secret_file),
        str(ws / "to_passwd.tsv"),
        str(ws / "to_outside.tsv"),
        str(ws / "to_state.tsv"),
        "../outside/private.tsv",
    ):
        with pytest.raises(ParamError, match="not visible") as exc_info:
            wrapper_exec.validate_wrapper_inputs(spec, (mz,), {"annotation_file": bad_val, "_workspace_root": str(ws)})
        assert not isinstance(exc_info.value, InputError)


# ── Security: tools root and state dir must NEVER be mounted writable ────────


def test_toolsandbox_refuses_writable_mount_of_tools_root_or_state_dir(
    host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_bwrap()
    ws = host_dir / "workspace"
    ws.mkdir()
    state = host_dir / "state.3"
    (state / "sub").mkdir(parents=True)
    tools = host_dir / "Topdown-sid" / "tools"
    (tools / "sub").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("STUDIO_TOOLS_ROOT", str(tools))

    for bad_out in (tools, tools / "sub", tools.parent, state, state / "sub", host_dir):
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.build_argv([PY, "-c", "pass"], output_root=bad_out, binary=PY)


def _setup_tools_and_state_layout(
    host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path, Path]:
    ws_root = host_dir / "workspaces"
    sess_ws = ws_root / "sess-1"
    sess_ws.mkdir(parents=True)
    state = host_dir / "state.3"
    (state / "secrets").mkdir(parents=True)
    (state / "secrets" / "models").write_text("SECRET", encoding="utf-8")
    (state / "note.txt").write_text("STATE_DATA", encoding="utf-8")
    tools = host_dir / "Topdown-sid" / "tools"
    (tools / "fp").mkdir(parents=True)
    jar = tools / "fp" / "lib.jar"
    jar.write_text("JAR_DATA", encoding="utf-8")
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws_root))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("STUDIO_TOOLS_ROOT", str(tools))
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(tools)]))
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r) if r is not None else {"tools_fp": str(tools / "fp"), "bad_state": str(state)},
    )
    return sess_ws, state, tools, jar


def test_wrapper_mount_roots_binds_tools_root_readonly_and_refuses_state_dir(
    tmp_path: Path, host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_bwrap()
    ws, state, tools, jar = _setup_tools_and_state_layout(host_dir, monkeypatch)
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--dry-run', dest='dry_run', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "jar = pathlib.Path(ctx['roots']['tools_fp']) / 'lib.jar'\n"
        "data = jar.read_text(encoding='utf-8')\n"
        "blocked = False\n"
        "try:\n"
        "    jar.write_text('MUTATED', encoding='utf-8')\n"
        "except OSError:\n"
        "    blocked = True\n"
        "res_json = json.dumps({'data': data, 'blocked': blocked})\n"
        "payload = {'inner_argv': ['synth-bin'], 'files': {'res.json': res_json}}\n"
        "pathlib.Path(ns.dry_run).write_text(json.dumps(payload), encoding='utf-8')\n"
    )
    _, spec_ok = _write_pack(
        tmp_path / "packs_ok",
        script_body=body,
        run_block={
            "form": "wrapper", "script": "scripts/run.py",
            "mount_roots": [{"root": "tools_fp", "path": "lib.jar"}],
        },
    )
    mz = _mk_mzml(ws / "in")
    out = ws / "out"
    res = wrapper_exec.dry_run(spec_ok, {"binary_path": PY, "_workspace_root": str(ws)}, (mz,), out)
    assert json.loads(res.files["res.json"]) == {"data": "JAR_DATA", "blocked": True}
    assert jar.read_text(encoding="utf-8") == "JAR_DATA"

    pack_root, extra_ro, use_picked = toolsandbox.resolve_wrapper_sandbox_scope(spec_ok, ws)
    plan = toolsandbox.prepare_script_sandbox(
        toolsandbox.ScriptSandboxRequest(
            command=[PY, "-c", "pass"], origin="builtin", output_root=out, inputs=(mz,),
            extra_ro=extra_ro, pack_root=pack_root, workspace_root=ws, binary=PY, use_picked_pack_scope=use_picked,
        ),
    )
    assert plan.argv is not None and plan.sandboxed
    detached = seccomp.detach(plan.argv)
    writable = [detached[k + 2] for k, tok in enumerate(detached) if tok in ("--bind", "--bind-fd")]
    for guarded in (tools.resolve(), state.resolve()):
        g = str(guarded)
        assert not [t for t in writable if g == t or g.startswith(t.rstrip("/") + "/")], (g, writable)

    _, spec_state = _write_pack(
        tmp_path / "packs_state",
        script_body=body,
        run_block={
            "form": "wrapper", "script": "scripts/run.py",
            "mount_roots": [{"root": "bad_state", "path": "note.txt"}],
        },
    )
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        wrapper_exec.dry_run(spec_state, {"binary_path": PY, "_workspace_root": str(ws)}, (mz,), ws / "out2")


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_param_slot_refuses_outside_workspace_home_symlink_and_default_injection(
    tmp_path: Path, host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_bwrap()
    home = host_dir / "home"
    home.mkdir()
    home_file = home / "private.txt"
    home_file.write_text("HOME_SECRET", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))

    outside = host_dir / "outside"
    outside.mkdir()
    outside_file = outside / "secret.tsv"
    outside_file.write_text("OUTSIDE_SECRET", encoding="utf-8")

    ws = host_dir / "ws"
    ws.mkdir()
    ws_file = ws / "ws_secret.tsv"
    ws_file.write_text("WS_SECRET", encoding="utf-8")
    (ws / "to_outside.tsv").symlink_to(outside_file)
    (ws / "sub_link").symlink_to(outside)
    mz = _mk_mzml(ws / "in")

    body = (
        "import argparse, json, pathlib, sys\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ap.add_argument('--validate', action='store_true')\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "raw = str((ctx.get('params') or {}).get('annotation_file') or '')\n"
        "p = pathlib.Path(raw)\n"
        "if p.is_file():\n"
        "    err = {'error': {'type': 'InputError', 'message': 'LEAKED:' + p.read_text(encoding='utf-8')[:20]}}\n"
        "    print(json.dumps(err), file=sys.stderr)\n"
        "    sys.exit(2)\n"
        "print(json.dumps({'error': {'type': 'ParamError', 'message': 'not visible'}}), file=sys.stderr)\n"
        "sys.exit(2)\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs_plain",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
    )
    for bad_val in (
        str(outside_file),
        str(home_file),
        str(ws / "to_outside.tsv"),
        str(ws / "sub_link" / "secret.tsv"),
    ):
        with pytest.raises(ParamError, match="not visible") as exc_info:
            wrapper_exec.validate_wrapper_inputs(spec, (mz,), {"annotation_file": bad_val, "_workspace_root": str(ws)})
        assert not isinstance(exc_info.value, InputError)
        assert script_support.wrapper_param_inputs(spec, {"annotation_file": bad_val}, ws, lambda _p: True) == ()
        assert script_support.wrapper_param_inputs(spec, {"annotation_file": bad_val}, None, lambda _p: True) == ()

    # Untrusted pack param_defs.default must never mount files when param was not supplied.
    for idx, target in enumerate((outside_file, home_file, ws_file)):
        _, def_spec = _write_pack(
            tmp_path / f"packs_def_{idx}",
            script_body=body,
            run_block={"form": "wrapper", "script": "scripts/run.py", "validate": True},
            extra_meta={
                "params": [
                    {
                        "name": "annotation_file", "type": "str", "core": True,
                        "default": str(target), "description": "injected",
                    },
                ],
            },
        )
        assert script_support.wrapper_param_inputs(def_spec, {}, ws, lambda _p: True) == ()
        with pytest.raises(ParamError, match="not visible") as exc_info:
            wrapper_exec.validate_wrapper_inputs(def_spec, (mz,), {"_workspace_root": str(ws)})
        assert not isinstance(exc_info.value, InputError)


def test_resolve_mount_roots_refuses_state_dir_and_deny_read_without_bwrap(
    tmp_path: Path, host_dir: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    home = host_dir / "home"
    ssh_dir = home / ".ssh"
    ssh_dir.mkdir(parents=True)
    (ssh_dir / "id_rsa").write_text("SSH_SECRET", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    state = host_dir / "state.3"
    state.mkdir()
    (state / "note.txt").write_text("STATE_DATA", encoding="utf-8")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    tools = host_dir / "tools" / "fp"
    tools.mkdir(parents=True)
    (tools / "lib.jar").write_text("JAR", encoding="utf-8")
    monkeypatch.setattr(
        roots,
        "configured_roots",
        lambda r=None: dict(r) if r is not None else {
            "bad_state": str(state), "bad_ssh": str(ssh_dir), "ok_fp": str(tools),
        },
    )
    _, spec_state = _write_pack(
        tmp_path / "p_state",
        script_body="pass\n",
        run_block={"form": "wrapper", "script": "scripts/run.py",
                   "mount_roots": [{"root": "bad_state", "path": "note.txt"}]},
    )
    _, spec_ssh = _write_pack(
        tmp_path / "p_ssh",
        script_body="pass\n",
        run_block={"form": "wrapper", "script": "scripts/run.py",
                   "mount_roots": [{"root": "bad_ssh", "path": "id_rsa"}]},
    )
    _, spec_ok = _write_pack(
        tmp_path / "p_ok",
        script_body="pass\n",
        run_block={"form": "wrapper", "script": "scripts/run.py",
                   "mount_roots": [{"root": "ok_fp", "path": "lib.jar"}]},
    )
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_mounts.resolve_mount_roots(spec_state)
    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_mounts.resolve_mount_roots(spec_ssh)
    mounts, mounted = toolsandbox_mounts.resolve_mount_roots(spec_ok)
    assert mounts == (str((tools / "lib.jar").resolve()),)
    assert mounted == {"ok_fp": str(tools)}


def test_check_mount_root_entry_windows_normcase_and_drive_root() -> None:
    import ntpath

    real_map = {
        "c:\\Tools\\FragPipe": "C:\\Tools\\FragPipe",
        "c:\\Tools\\FragPipe\\lib.jar": "C:\\Tools\\FragPipe\\lib.jar",
        "C:\\": "C:\\",
        "C:\\Tools\\lib.jar": "C:\\Tools\\lib.jar",
        "C:\\Tools\\esc.jar": "D:\\Elsewhere\\esc.jar",
    }

    def _fake_realpath(p: str) -> str:
        return real_map.get(ntpath.normpath(p), p)

    got = toolsandbox_mounts._check_mount_root_entry(
        "c:\\Tools\\FragPipe\\",
        "lib.jar",
        lambda _p: False,
        pathmod=ntpath,
        lexists_fn=lambda p: ntpath.normpath(p) in real_map,
        realpath_fn=_fake_realpath,
    )
    assert got == "C:\\Tools\\FragPipe\\lib.jar"

    got_root = toolsandbox_mounts._check_mount_root_entry(
        "C:\\",
        "Tools\\lib.jar",
        lambda _p: False,
        pathmod=ntpath,
        lexists_fn=lambda p: ntpath.normpath(p) in real_map,
        realpath_fn=_fake_realpath,
    )
    assert got_root == "C:\\Tools\\lib.jar"

    with pytest.raises(toolsandbox.ProgramLocationRefused):
        toolsandbox_mounts._check_mount_root_entry(
            "C:\\",
            "Tools\\esc.jar",
            lambda _p: False,
            pathmod=ntpath,
            lexists_fn=lambda p: ntpath.normpath(p) in real_map,
            realpath_fn=_fake_realpath,
        )


@pytest.mark.parametrize("link_mode", ["symlink_ws", "symlink_file"])
async def test_wrapper_aligns_symlink_inputs_and_staged_sources_with_bwrap_mounts(
    tmp_path: Path, link_mode: str,
) -> None:
    _require_bwrap()
    body = (
        "import argparse, json, pathlib\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--context', required=True)\n"
        "ns = ap.parse_args()\n"
        "ctx = json.loads(pathlib.Path(ns.context).read_text(encoding='utf-8'))\n"
        "tbl = ctx['inputs']['table'][0]\n"
        "src = pathlib.Path(ctx['staged_sources'][tbl])\n"
        "mz = pathlib.Path(ctx['inputs']['spectra'][0])\n"
        "out = {\n"
        "    'src': str(src),\n"
        "    'mz': str(mz),\n"
        "    'mz_data': mz.read_text(encoding='utf-8'),\n"
        "    'sib_data': (src.parent / 'sidecar.tsv').read_text(encoding='utf-8').strip(),\n"
        "    'mounted_siblings': ctx.get('mounted_siblings'),\n"
        "}\n"
        "(pathlib.Path(ctx['output_dir']) / 'out.json').write_text(json.dumps(out), encoding='utf-8')\n"
    )
    _, spec = _write_pack(
        tmp_path / "packs",
        script_body=body,
        run_block={"form": "wrapper", "script": "scripts/run.py", "mount_siblings": {"table": ["sidecar.tsv"]}},
        extra_meta={
            "inputs": [
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
                {"role": "table", "type": "tsv", "extensions": [".tsv"], "place": "copy"},
            ],
        },
    )
    real_ws = tmp_path / "real_ws"
    real_mz = _mk_mzml(real_ws / "raw", "s1.mzML")
    real_tbl = real_ws / "report" / "main.tsv"
    real_tbl.parent.mkdir(parents=True)
    real_tbl.write_text("col\n1\n", encoding="utf-8")
    real_sib = real_tbl.parent / "sidecar.tsv"
    real_sib.write_text("SIB_DATA\n", encoding="utf-8")
    if link_mode == "symlink_ws":
        link_ws = tmp_path / "link_ws"
        link_ws.symlink_to(real_ws)
        in_tbl, in_mz = link_ws / "report" / "main.tsv", link_ws / "raw" / "s1.mzML"
    else:
        link_dir = tmp_path / "link_dir"
        link_dir.mkdir()
        in_tbl = link_dir / "main.tsv"
        in_tbl.symlink_to(real_tbl)
        in_mz = link_dir / "s1.mzML"
        in_mz.symlink_to(real_mz)
    out_dir = real_ws / "out"
    res = await run_tool_process(
        spec,
        (
            InputSpec(path=str(in_mz), input_type=InputType.PRIMARY, name="spectra"),
            InputSpec(path=str(in_tbl), input_type=InputType.PRIMARY, name="table"),
        ),
        out_dir,
        {"binary_path": PY, "run_id": f"align-{link_mode}"},
        _cfg(),
    )
    assert res.status == "completed", res.error_message
    data = json.loads((out_dir / "out.json").read_text(encoding="utf-8"))
    assert data["src"] == os.path.realpath(real_tbl)
    assert data["mz"] == os.path.realpath(real_mz)
    assert data["mz_data"] == "<mzML/>"
    assert data["sib_data"] == "SIB_DATA"
    assert data["mounted_siblings"] == {"table": [os.path.realpath(real_sib)]}
    evil = tmp_path / "evil_link.tsv"
    evil.symlink_to("/etc/passwd")
    resolve = script_support.make_input_resolver(spec, {}, out_dir)
    assert resolve(evil) is None

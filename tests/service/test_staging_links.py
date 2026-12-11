"""Regression and contract tests for symlink-default staging and copy_reason."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from tests.invariants.conftest import (
    materialise,
    run_stubbed,
    snapshot,
    snapshot_diff,
    stubbed_spec,
)
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import packs, staging
from topdown_agent.service.execution import staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.packs import schema as tool_schema
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from topdown_agent.service.toolpacks import ToolpackError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")

_FAST_CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_inventory(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        rel = str(item.relative_to(root))
        if item.is_symlink():
            out[rel] = "->" + os.readlink(item)
        elif item.is_dir():
            out[rel] = "<dir>"
        else:
            out[rel] = _sha256(item)
    return out


def _inp(path: Path) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name)


def _write_pack(root: Path, name: str, extra: dict) -> Path:
    from tests.helpers.user_pack import write_user_pack

    base: dict = {
        "label": name,
        "summary": "Staging test tool",
        "family": ["utility"],
        "binary": {"program": sys.executable},
        "supported_input_extensions": [".txt", ".tsv", ".mzML"],
        "inputs": [{"role": "primary", "extensions": [".txt"], "type": "file"}],
        "outputs": [{"pattern": "out.txt", "type": "file", "required": True}],
        "params": [{"name": "flag", "type": "bool", "default": False, "core": True, "description": "test"}],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "primary", "extensions": [".txt"], "required": True}],
                "output": {"flag": "-o", "name": "out.txt"},
            },
        },
    }
    extra_copy = dict(extra)
    if "staging" in extra_copy:
        base.setdefault("resources", {})["staging"] = extra_copy.pop("staging")
    base.update(extra_copy)
    return write_user_pack(root, name, "1.0", tools={name: base})


@pytest.mark.parametrize(
    "tool",
    ["topfd", "toppic", "promex", "mspathfindert", "msfragger-closed", "diaumpire", "diatracer"],
)
async def test_p7_real_run_input_dir_unchanged(tmp_path: Path, tool: str) -> None:
    """P7: fixture runs leave customer input entries and per-file SHA-256 unchanged."""
    spec_real = TOOL_SPECS[tool]
    assert spec_real.copy_reason == "writes_beside_inputs"
    inputs, params = materialise(tmp_path, tool)
    in_root = tmp_path / "in"
    before_inv = _dir_inventory(in_root)
    before_snap = snapshot(in_root)

    def sidecar_stub(argv: list[str], _p: dict, prepared: tuple[Path, ...], _out: Path) -> list[str]:
        script = (
            "import pathlib, sys\n"
            "for target in sys.argv[1:]:\n"
            "    p = pathlib.Path(target)\n"
            "    (p.parent / (p.name + '.sidecar')).write_text('side\\n')\n"
            "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
        )
        return [sys.executable, "-c", script, *(str(p) for p in prepared), *(str(a) for a in argv[-1:])]

    spec, probe = stubbed_spec(spec_real, sidecar_stub)
    out = tmp_path / "node"
    await run_stubbed(spec, inputs, params, out)
    assert probe.reached, probe.error
    assert (out / "stub_ran.txt").is_file()
    assert _dir_inventory(in_root) == before_inv
    assert not any(snapshot_diff(before_snap, snapshot(in_root)).values())


async def test_p8_resolves_links_copied(tmp_path: Path) -> None:
    """P8: tools declaring copy_reason=resolves_links receive copies so canonical writes stay in step dir."""
    pack_dir = _write_pack(
        tmp_path / "ws" / ".msryzen" / "toolpacks",
        "link-resolver",
        {"staging": {"copy_reason": "resolves_links"}},
    )
    loaded = packs.load_suite(pack_dir, origin="workspace", strict=True)["link-resolver"]
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    src = src_dir / "sample.txt"
    src.write_text("CUSTOMER\n", encoding="utf-8")
    before = _dir_inventory(src_dir)

    script = (
        "import os, pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "assert not p.is_symlink()\n"
        "real = pathlib.Path(os.path.realpath(p))\n"
        "real.with_suffix('.canon').write_text('side\\n')\n"
        "real.write_text('MUTATED\\n')\n"
        "pathlib.Path('out.txt').write_text('ok\\n')\n"
    )
    spec = dataclasses.replace(
        loaded,
        build_command=lambda _p, ins, _out: [sys.executable, "-c", script, str(ins[0])],
    )
    out = tmp_path / "node"
    res = await run_tool_process(spec, (_inp(src),), out, {"binary_path": sys.executable, "run_id": "p8"}, _FAST_CFG)
    assert res.status == "completed", res.error_message
    assert (out / "sample.canon").read_text(encoding="utf-8") == "side\n"
    assert _dir_inventory(src_dir) == before


@pytest.mark.parametrize("tool", ["ionquant", "ptmshepherd"])
async def test_ionquant_ptmshepherd_copy_reason_protects_psm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Even without builder copies, slot copy_reason=modifies_inputs protects original psm.tsv while symlinking mzML."""
    spec_real = TOOL_SPECS[tool]
    psms_slot = next(s for s in spec_real.inputs if s.role == "psms")
    spec_slot = next(s for s in spec_real.inputs if s.role == "spectra")
    assert psms_slot.place == "copy" and psms_slot.copy_reason == "modifies_inputs"
    assert spec_slot.place == "link" and spec_slot.copy_reason is None

    # Disable shutil.copy2 inside hooks so protection comes purely from framework staging.
    monkeypatch.setattr(shutil, "copy2", lambda *a, **kw: pytest.fail("builder copy should not be needed"))
    monkeypatch.setattr(staging, "copy_path", lambda *a, **kw: pytest.fail("builder copy should not be needed"))

    src_dir = tmp_path / "in"
    src_dir.mkdir()
    orig_psm = src_dir / "psm.tsv"
    orig_psm.write_text("Spectrum\tPeptide\tAssigned Modifications\ns1\tPEPTIDEK\t\n", encoding="utf-8")
    orig_mz = src_dir / "sample.mzML"
    orig_mz.write_text('<?xml version="1.0"?><mzML></mzML>\n', encoding="utf-8")
    before_sha = _sha256(orig_psm)

    seen: list[tuple[bool, bool]] = []
    rewrite = (
        "import pathlib, sys\n"
        "with open(sys.argv[1], 'a') as fh: fh.write('ANNOTATED\\n')\n"
        "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
    )

    def _build(_p: dict, ins: tuple[Path, ...], _out: Path) -> list[str]:
        seen.append((ins[0].is_symlink(), ins[1].is_symlink()))
        return [sys.executable, "-c", rewrite, str(ins[0])]

    spec = dataclasses.replace(
        spec_real,
        build_command=_build,
    )
    out = tmp_path / f"{tool}_node"
    await run_stubbed(spec, (orig_psm, orig_mz), {"binary_path": sys.executable, "run_id": tool}, out)
    assert (out / "stub_ran.txt").is_file()
    assert seen == [(False, True)]
    assert _sha256(orig_psm) == before_sha


def test_writes_beside_inputs_with_place_path_refused(tmp_path: Path) -> None:
    """Schema/loader refuse writes_beside_inputs paired with place: path."""
    bad_tool = _write_pack(
        tmp_path / "packs",
        "bad-tool-conflict",
        {
            "staging": {"copy_reason": "writes_beside_inputs"},
            "inputs": [{"role": "primary", "extensions": [".txt"], "type": "file", "place": "path"}],
        },
    )
    with pytest.raises(ToolpackError, match="writes_beside_inputs"):
        packs.load_suite(bad_tool, origin="workspace", strict=True)

    bad_slot = _write_pack(
        tmp_path / "packs",
        "bad-slot-conflict",
        {
            "inputs": [{
                "role": "primary",
                "extensions": [".txt"],
                "type": "file",
                "place": "path",
                "copy_reason": "writes_beside_inputs",
            }],
        },
    )
    with pytest.raises(ToolpackError, match="writes_beside_inputs"):
        packs.load_suite(bad_slot, origin="workspace", strict=True)

    ok_pack = _write_pack(
        tmp_path / "packs",
        "ok-beside",
        {"staging": {"copy_reason": "writes_beside_inputs"}},
    )
    loaded = packs.load_suite(ok_pack, origin="workspace", strict=True)["ok-beside"]
    assert loaded.copy_reason == "writes_beside_inputs"
    assert loaded.inputs[0].place == "link"
    meta = yaml.safe_load((ok_pack / "tools" / "ok-beside" / "meta.yml").read_text(encoding="utf-8"))
    assert not tool_schema.meta_problems(meta, origin="workspace")


def test_keeps_input_directories_with_writes_beside_inputs_refused(tmp_path: Path) -> None:
    """keeps_input_directories keeps original paths, so writes_beside_inputs is refused at load."""
    tool_level = _write_pack(
        tmp_path / "packs",
        "keep-dirs-tool-conflict",
        {"staging": {"keeps_input_directories": True, "copy_reason": "writes_beside_inputs"}},
    )
    with pytest.raises(ToolpackError, match="keeps_input_directories.*writes_beside_inputs"):
        packs.load_suite(tool_level, origin="workspace", strict=True)

    slot_level = _write_pack(
        tmp_path / "packs",
        "keep-dirs-slot-conflict",
        {
            "staging": {"keeps_input_directories": True},
            "inputs": [{
                "role": "primary",
                "extensions": [".txt"],
                "type": "file",
                "copy_reason": "writes_beside_inputs",
            }],
        },
    )
    with pytest.raises(ToolpackError, match="writes_beside_inputs.*keeps_input_directories"):
        packs.load_suite(slot_level, origin="workspace", strict=True)


def test_maxquant_real_staging_and_easypqp_original_path(tmp_path: Path) -> None:
    """maxquant stages spectra via place=real (database stays path); easypqp keeps place=path."""
    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    raw = src_dir / "s1.raw"
    raw.write_bytes(b"RAW")
    mz = src_dir / "a.mzML"
    mz.write_text("<mzML/>\n", encoding="utf-8")
    pep = src_dir / "interact-a.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
    psm = src_dir / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    (src_dir / "peptide.tsv").write_text("Peptide\nPEP\n", encoding="utf-8")

    mq = TOOL_SPECS["maxquant"]
    mq_by_role = {s.role: s.place for s in mq.inputs}
    assert mq_by_role == {
        "spectra": "real",
        "spectra_bruker_d": "real",
        "spectra_mzml": "path",
        "database": "path",
    }
    mq_out = tmp_path / "mq_out"
    mq_out.mkdir()
    mq_prepared, mq_staged = staging_io._prepare_inputs(mq, (_inp(raw),), mq_out, run_id="mq")
    assert list(mq_prepared) == [mq_out / "s1.raw"]
    assert list(mq_staged) == [mq_out / "s1.raw"]
    assert not mq_prepared[0].is_symlink() and not mq_prepared[0].samefile(raw)
    assert list(staging_io.preview_inputs(mq, (_inp(raw),), mq_out)) == [mq_out / "s1.raw"]

    eq = TOOL_SPECS["easypqp"]
    assert all(s.place == "path" for s in eq.inputs)
    eq_out = tmp_path / "eq_out"
    eq_out.mkdir()
    eq_in = (_inp(pep), _inp(mz), _inp(psm))
    eq_prepared, eq_staged = staging_io._prepare_inputs(eq, eq_in, eq_out, run_id="eq")
    assert list(eq_prepared) == [pep, mz, psm]
    assert eq_staged == []
    assert list(staging_io.preview_inputs(eq, eq_in, eq_out)) == [pep, mz, psm]


def test_default_placement_is_symlink_for_unverified_tool(tmp_path: Path) -> None:
    """An unverified workspace pack defaults to symlink staging in the step dir."""
    pack_dir = _write_pack(tmp_path / "packs", "plain-pack", {})
    spec = packs.load_suite(pack_dir, origin="workspace", strict=True)["plain-pack"]
    src = tmp_path / "src" / "sample.txt"
    src.parent.mkdir()
    src.write_text("HELLO\n", encoding="utf-8")
    out = tmp_path / "node"
    out.mkdir()
    prepared, staged = staging_io._prepare_inputs(spec, (_inp(src),), out, run_id="def1")
    assert prepared[0] == out / "sample.txt"
    assert prepared[0].is_symlink() and prepared[0].samefile(src)
    assert len(staged) == 1


def test_trust_tiers_and_removed_spec_fields_are_gone() -> None:
    from topdown_agent.service import pack_check, staging, tool_status
    for attr in ("resolve_staging", "MANUAL_VERIFIED", "BUNDLED_ORIGINS", "is_verified",
                 "staging_trust", "probe", "mode", "current_mode", "hardlink_or_copy"):
        assert not hasattr(staging, attr), attr
    assert staging.pipeline_mode() == "link"
    for attr in ("_probe_verdict", "staging_fields", "PROBE_CLEAN", "PROBE_BESIDE", "PROBE_MODIFIES"):
        assert not hasattr(pack_check, attr), attr
    for attr in ("DEGRADED_NOTE", "degraded_note"):
        assert not hasattr(tool_status, attr), attr
    spec_fields = {f.name for f in dataclasses.fields(ToolSpec)}
    for removed in ("stage_all_inputs", "copy_staged_inputs", "staging", "inputs_verified"):
        assert removed not in spec_fields, removed


@pytest.mark.parametrize("tool", ["msfragger-closed", "mspathfindert"])
def test_writes_beside_tools_still_refuse_same_named_inputs_without_stage_all_inputs(tmp_path: Path, tool: str) -> None:
    ext = ".mzML" if tool == "msfragger-closed" else ".pbf"
    a = tmp_path / "e1" / f"sample{ext}"
    b = tmp_path / "e2" / f"sample{ext}"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text("A")
    b.write_text("B")
    out = tmp_path / "node"
    out.mkdir()
    with pytest.raises(staging_io.StagedNameClash):
        staging_io._prepare_inputs(TOOL_SPECS[tool], (_inp(a), _inp(b)), out, run_id="clash1")
    assert staging_io.staged_name_clashes(TOOL_SPECS[tool], (_inp(a), _inp(b)), out)


def test_p2_3_staging_cleanup_remnants_removed() -> None:
    """Cleanup contracts: no staging.probe comment, no bool branch in _same_name_subdirs, no degrades in test_11."""
    import ast
    import inspect

    from topdown_agent.service import pack_check

    assert "staging.probe" not in Path(pack_check.__file__).read_text(encoding="utf-8")
    sig = inspect.signature(staging_io._same_name_subdirs)
    src = inspect.getsource(staging_io._same_name_subdirs)
    assert "copy_tier" not in sig.parameters and "is True" not in src and "is False" not in src
    integrity_path = Path(__file__).with_name("test_input_integrity.py")
    fn_names = [
        n.name for n in ast.parse(integrity_path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef)
    ]
    assert not any(name.startswith("test_11_") and "degrades" in name for name in fn_names), fn_names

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
from topdown_agent.service import staging, tooldefs
from topdown_agent.service.execution import staging_io
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec
from topdown_agent.service.tooldefs import schema as tool_schema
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
    pack = root / name
    pack.mkdir(parents=True, exist_ok=True)
    base = {
        "schema_version": 2,
        "name": name,
        "version": "1.0",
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
    base.update(extra)
    (pack / "tool.yaml").write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return pack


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
        tmp_path / "packs",
        "link-resolver",
        {"staging": {"copy_reason": "resolves_links"}},
    )
    loaded = tooldefs.load(pack_dir, origin="workspace", strict=True)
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
        hooks={**loaded.hooks, "validate_inputs": lambda *_: None},
    )
    out = tmp_path / "node"
    res = await run_tool_process(spec, (_inp(src),), out, {"binary_path": sys.executable, "run_id": "p8"}, _FAST_CFG)
    assert res.status == "completed", res.error_message
    assert (out / "sample.canon").read_text(encoding="utf-8") == "side\n"
    assert _dir_inventory(src_dir) == before


async def test_opair_symlink_would_modify_original_so_copied(tmp_path: Path) -> None:
    """opair copies psm.tsv (slot modifies_inputs) while symlinking mzML."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    orig_psm = src_dir / "psm.tsv"
    orig_psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    orig_mz = src_dir / "sample.mzML"
    orig_mz.write_text("<mzML/>\n", encoding="utf-8")
    orig_sha = _sha256(orig_psm)

    # First show directly why symlinking psm.tsv fails: writing through a symlink mutates customer data.
    naive_link = tmp_path / "naive" / "psm.tsv"
    naive_link.parent.mkdir()
    naive_link.symlink_to(orig_psm)
    with naive_link.open("a", encoding="utf-8") as fh:
        fh.write("SYMLINK_LEAK\n")
    assert _sha256(orig_psm) != orig_sha
    orig_psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    orig_sha = _sha256(orig_psm)

    out = tmp_path / "opair_node"
    out.mkdir()
    spec_real = TOOL_SPECS["opair"]
    psms_slot = next(s for s in spec_real.inputs if s.role == "psms")
    assert psms_slot.place == "copy" and psms_slot.copy_reason == "modifies_inputs"

    prepared, staged = staging_io._prepare_inputs(spec_real, (_inp(orig_psm), _inp(orig_mz)), out, run_id="op1")
    staged_psm, staged_mz = prepared
    assert staged_psm.parent == out and not staged_psm.is_symlink()
    assert staged_psm.stat().st_ino != orig_psm.stat().st_ino
    assert staged_mz.parent == out and staged_mz.is_symlink()
    assert staged_mz.samefile(orig_mz)
    staging_io._clean_staged(staged)

    seen_flags: list[tuple[bool, bool]] = []

    def stub(_argv: list[str], _p: dict, ins: tuple[Path, ...], _out: Path) -> list[str]:
        seen_flags.append((ins[0].is_symlink(), ins[1].is_symlink()))
        code = (
            "import pathlib, sys\n"
            "with open(sys.argv[1], 'a') as fh: fh.write('LOCALIZED\\n')\n"
            "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
        )
        return [sys.executable, "-c", code, str(ins[0])]

    spec, _probe = stubbed_spec(spec_real, stub)
    run_out = tmp_path / "opair_run"
    await run_stubbed(spec, (orig_psm, orig_mz), {"binary_path": sys.executable, "run_id": "op2"}, run_out)
    assert (run_out / "stub_ran.txt").is_file()
    assert seen_flags == [(False, True)]
    assert _sha256(orig_psm) == orig_sha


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
        hooks={**spec_real.hooks, "validate_inputs": lambda *_: None},
    )
    out = tmp_path / f"{tool}_node"
    await run_stubbed(spec, (orig_psm, orig_mz), {"binary_path": sys.executable, "run_id": tool}, out)
    assert (out / "stub_ran.txt").is_file()
    assert seen == [(False, True)]
    assert _sha256(orig_psm) == before_sha


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_freequant_labelquant_keep_input_directories(tmp_path: Path, tool: str) -> None:
    """freequant and labelquant declare keeps_input_directories and receive original paths."""
    spec = TOOL_SPECS[tool]
    assert spec.keeps_input_directories is True
    rep = tmp_path / "rep"
    rep.mkdir()
    (rep / ".meta").mkdir()
    psm = rep / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    mz = tmp_path / "spec" / "a.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>\n", encoding="utf-8")

    out = tmp_path / "out"
    out.mkdir()
    inputs = (_inp(psm), _inp(mz))
    prepared, staged = staging_io._prepare_inputs(spec, inputs, out, run_id=tool)
    assert list(prepared) == [psm, mz]
    assert staged == []
    assert list(staging_io.preview_inputs(spec, inputs, out)) == [psm, mz]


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
        tooldefs.load(bad_tool, origin="workspace", strict=True)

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
        tooldefs.load(bad_slot, origin="workspace", strict=True)

    ok_pack = _write_pack(
        tmp_path / "packs",
        "ok-beside",
        {"staging": {"copy_reason": "writes_beside_inputs"}},
    )
    loaded = tooldefs.load(ok_pack, origin="workspace", strict=True)
    assert loaded.copy_reason == "writes_beside_inputs"
    assert loaded.inputs[0].place == "link"
    assert not tool_schema.problems({"schema_version": 2, **yaml.safe_load((ok_pack / "tool.yaml").read_text())})


def test_keeps_input_directories_with_writes_beside_inputs_refused(tmp_path: Path) -> None:
    """keeps_input_directories keeps original paths, so writes_beside_inputs is refused at load."""
    tool_level = _write_pack(
        tmp_path / "packs",
        "keep-dirs-tool-conflict",
        {"staging": {"keeps_input_directories": True, "copy_reason": "writes_beside_inputs"}},
    )
    with pytest.raises(ToolpackError, match="keeps_input_directories.*writes_beside_inputs"):
        tooldefs.load(tool_level, origin="workspace", strict=True)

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
        tooldefs.load(slot_level, origin="workspace", strict=True)


async def test_toppic_database_symlinked_and_idx_in_step_dir(tmp_path: Path) -> None:
    """TopPIC links its database into the step dir and writes <db>_idx beside the symlink."""
    spec_real = TOOL_SPECS["toppic"]
    db_slot = next(s for s in spec_real.inputs if s.role == "database")
    assert db_slot.place == "link"
    assert spec_real.copy_reason == "writes_beside_inputs"

    db_dir = tmp_path / "db_src"
    db_dir.mkdir()
    db = db_dir / "target.fasta"
    db.write_text(">p\nMEYP\n", encoding="utf-8")
    ms_dir = tmp_path / "ms_src"
    ms_dir.mkdir()
    ms = ms_dir / "s_ms2.msalign"
    ms.write_text("BEGIN IONS\nSPECTRUM_ID=1\nEND IONS\n", encoding="utf-8")
    before_db = _dir_inventory(db_dir)

    seen_db: list[tuple[Path, bool]] = []
    idx_script = (
        "import pathlib, sys\n"
        "db = pathlib.Path(sys.argv[1])\n"
        "idx = pathlib.Path(str(db) + '_idx')\n"
        "idx.mkdir()\n"
        "(idx / 'sa.bin').write_text('idx')\n"
        "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
    )

    def stub(argv: list[str], _p: dict, ins: tuple[Path, ...], _out: Path) -> list[str]:
        db_in = next(p for p in ins if p.suffix == ".fasta")
        seen_db.append((db_in, db_in.is_symlink()))
        return [sys.executable, "-c", idx_script, argv[-2]]

    spec, _probe = stubbed_spec(spec_real, stub)
    out = tmp_path / "toppic_node"
    await run_stubbed(
        spec,
        (ms, db),
        {"binary_path": sys.executable, "run_id": "tp1", "no_topfd_feature": True},
        out,
    )
    assert (out / "stub_ran.txt").is_file()
    assert len(seen_db) == 1
    assert seen_db[0][0].parent == out and seen_db[0][1] is True
    assert (out / "target.fasta_idx" / "sa.bin").is_file()
    assert _dir_inventory(db_dir) == before_db


def test_maxquant_easypqp_pass_original_path(tmp_path: Path) -> None:
    """maxquant and easypqp declare place=path so original input paths are passed unchanged."""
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
    assert all(s.place == "path" for s in mq.inputs)
    mq_out = tmp_path / "mq_out"
    mq_out.mkdir()
    mq_prepared, mq_staged = staging_io._prepare_inputs(mq, (_inp(raw),), mq_out, run_id="mq")
    assert list(mq_prepared) == [raw]
    assert mq_staged == []
    assert list(staging_io.preview_inputs(mq, (_inp(raw),), mq_out)) == [raw]

    eq = TOOL_SPECS["easypqp"]
    assert all(s.place == "path" for s in eq.inputs)
    eq_out = tmp_path / "eq_out"
    eq_out.mkdir()
    eq_in = (_inp(pep), _inp(mz), _inp(psm))
    eq_prepared, eq_staged = staging_io._prepare_inputs(eq, eq_in, eq_out, run_id="eq")
    assert list(eq_prepared) == [pep, mz, psm]
    assert eq_staged == []
    assert list(staging_io.preview_inputs(eq, eq_in, eq_out)) == [pep, mz, psm]


def test_msfragger_database_symlinked(tmp_path: Path) -> None:
    """D-340 5: msfragger-closed symlinks param:database_path instead of copying."""
    assert TOOL_SPECS["msfragger-closed"].copy_reason == "writes_beside_inputs"
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    db = db_dir / "target.fasta"
    db.write_text(">sp|P1|A\nMKWVTFIS\n>rev_sp|P1|A\nSIFTVWKM\n", encoding="utf-8")
    mz = tmp_path / "in" / "a.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>\n", encoding="utf-8")
    out = tmp_path / "mf_out"
    out.mkdir()
    TOOL_SPECS["msfragger-closed"].build_command(
        {"database_path": str(db), "binary_path": "x.jar"},
        (mz,),
        out,
    )
    staged_db = out / "target.fasta"
    assert staged_db.is_symlink() and staged_db.samefile(db)


def test_default_placement_is_symlink_for_unverified_tool(tmp_path: Path) -> None:
    """An unverified workspace pack defaults to symlink staging in the step dir."""
    pack_dir = _write_pack(tmp_path / "packs", "plain-pack", {})
    spec = tooldefs.load(pack_dir, origin="workspace", strict=True)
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


@pytest.mark.parametrize(("ext", "fmt"), [(".mzML", "mzML"), (".mzXML", "mzXML")])
def test_msconvert_open_format_inputs_keep_original_path(tmp_path: Path, ext: str, fmt: str) -> None:
    """Open-format inputs keep original paths so --outfile does not collide with a symlink."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    src = src_dir / f"sample{ext}"
    src.write_text('<?xml version="1.0"?><mzML></mzML>\n', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msconvert"]

    assert staging_io.preview_inputs(spec, (_inp(src),), out) == (src,)
    prepared, staged = staging_io._prepare_inputs(spec, (_inp(src),), out, run_id=f"msc_{fmt}")
    assert prepared == (src,)
    assert staged == []
    assert not (out / f"sample{ext}").exists()
    assert not (out / f"sample{ext}").is_symlink()

    argv = spec.build_command({"binary_path": "msconvert", "output_format": fmt}, prepared, out)
    assert str(src) in argv and str(out / f"sample{ext}") not in argv
    assert argv[argv.index("--outfile") + 1] == f"sample{ext}"


@pytest.mark.parametrize(("ext", "fmt"), [(".mzML", "mzML"), (".mzXML", "mzXML")])
async def test_msconvert_open_format_run_writes_output_without_symlink_collision(
    tmp_path: Path, ext: str, fmt: str
) -> None:
    """End-to-end stubbed msconvert run receives original open-format path and claims output."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    src = src_dir / f"sample{ext}"
    tag = "mzML" if fmt == "mzML" else "mzXML"
    src.write_text(f'<?xml version="1.0"?><{tag}></{tag}>\n', encoding="utf-8")
    before_sha = _sha256(src)
    seen_inputs: list[Path] = []

    def stub(argv: list[str], _p: dict, ins: tuple[Path, ...], out_dir: Path) -> list[str]:
        seen_inputs.extend(ins)
        target_name = argv[argv.index("--outfile") + 1]
        script = (
            "import pathlib, sys\n"
            "in_p, out_p, body = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]\n"
            "if in_p == out_p or out_p.exists() or out_p.is_symlink():\n"
            "    sys.stderr.write('Output filepath is the same as input filepath\\n')\n"
            "    sys.exit(1)\n"
            "out_p.write_text(body, encoding='utf-8')\n"
        )
        return [sys.executable, "-c", script, str(ins[0]), str(out_dir / target_name),
                f'<?xml version="1.0"?><{tag}></{tag}>\n']

    spec, probe = stubbed_spec(TOOL_SPECS["msconvert"], stub)
    out = tmp_path / "node"
    res = await run_stubbed(spec, (src,), {"binary_path": sys.executable, "output_format": fmt, "run_id": fmt}, out)
    assert probe.reached, probe.error
    assert res.status == "completed", res.error_message
    assert seen_inputs == [src]
    assert (out / f"sample{ext}").is_file() and not (out / f"sample{ext}").is_symlink()
    assert str(out / f"sample{ext}") in res.output_files
    assert _sha256(src) == before_sha


@pytest.mark.parametrize("open_ext", [".mzML", ".mzXML"])
def test_msconvert_keeps_raw_symlinked_alongside_open_format_path(tmp_path: Path, open_ext: str) -> None:
    """In one mixed step, .raw is still symlinked while .mzML/.mzXML keeps its original path."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    raw = src_dir / "sample.raw"
    raw.write_bytes(b"RAW")
    open_in = src_dir / f"other{open_ext}"
    open_in.write_text('<?xml version="1.0"?><mzML></mzML>\n', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msconvert"]

    assert staging_io.preview_inputs(spec, (_inp(raw), _inp(open_in)), out) == (out / "sample.raw", open_in)
    prepared, staged = staging_io._prepare_inputs(spec, (_inp(raw), _inp(open_in)), out, run_id="msc_mix")
    try:
        assert prepared == (out / "sample.raw", open_in)
        assert staged == [out / "sample.raw"]
        assert (out / "sample.raw").is_symlink() and (out / "sample.raw").samefile(raw)
        assert not (out / f"other{open_ext}").exists()
        assert not (out / f"other{open_ext}").is_symlink()
    finally:
        staging_io._clean_staged(staged)

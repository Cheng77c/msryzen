"""R1 review & gate regression tests for the maxquant wrapper pack."""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from tests._links import symlink_or_skip
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import specs
from topdown_agent.service.execution import staging_io
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError, ParamError

_SPEC = specs.TOOL_SPECS["maxquant"]
_SCRIPTS_DIR = _SPEC.pack.tool_dir / "scripts"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _params(**overrides: object) -> dict:
    params = {name: pd.default for name, pd in _SPEC.param_defs.items() if pd.default is not None}
    params.update(fasta_path="/db/target.fasta", binary_path="/opt/maxquant/MaxQuantCmd.dll")
    params.update(overrides)
    return params


def _mzml(path: Path, levels: list[int], *, compressed: bool = False) -> Path:
    parts: list[str] = []
    for idx, level in enumerate(levels):
        raw = struct.pack("<2d", 100.0 + idx, 200.5)
        data = zlib.compress(raw) if compressed else raw
        comp = (
            '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
            if compressed
            else '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
        )
        enc = base64.b64encode(data).decode()
        arr = (
            f'<binaryDataArray encodedLength="{len(enc)}">'
            f'<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>'
            f'{comp}<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" value=""/>'
            f"<binary>{enc}</binary></binaryDataArray>"
        )
        parts.append(
            f'<spectrum index="{idx}" id="controllerType=0 controllerNumber=1 scan={idx + 10}" defaultArrayLength="2">'
            f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{level}"/>'
            f'<binaryDataArrayList count="1">{arr}</binaryDataArrayList></spectrum>',
        )
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">\n'
        f'<run id="r"><spectrumList count="{len(levels)}">{"".join(parts)}</spectrumList></run>\n</mzML>\n',
        encoding="utf-8",
    )
    return path


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_p0_i01_mzml_inside_output_dir_is_never_overwritten_in_place(tmp_path: Path) -> None:
    """When a compressed/orphan mzML already lives in output_dir, rewriting must preserve the original byte-for-byte."""
    out = tmp_path / "out"
    out.mkdir()
    orig_file = _mzml(out / "sample.mzML", [2, 1, 2], compressed=True)
    orig_bytes = orig_file.read_bytes()
    orig_ino = orig_file.lstat().st_ino

    res = wrapper_exec.dry_run(_SPEC, _params(), (orig_file,), out)
    assert orig_file.read_bytes() == orig_bytes
    assert orig_file.lstat().st_ino == orig_ino

    root = ET.fromstring(res.files["mqpar.xml"])
    file_paths = [e.text for e in root.findall("./filePaths/string")]
    exps = [e.text for e in root.findall("./experiments/string")]
    assert len(file_paths) == 1 and file_paths[0] is not None
    rewritten = Path(file_paths[0])
    assert rewritten != orig_file and rewritten.parent == out and rewritten.is_file()
    assert b"MS:1000574" not in rewritten.read_bytes()
    assert exps == ["sample"]


def test_p1_mzml_staging_and_cleanup_leave_no_ledger_conflict_or_gb_leftover(tmp_path: Path) -> None:
    """Platform cleanup never hits RemovalRefused after mzML rewrite, and real wrapper runs clean their own copy."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = _mzml(src_dir / "run1.mzML", [2, 1, 2], compressed=True)
    orig_bytes = src.read_bytes()
    out = tmp_path / "out"
    out.mkdir()

    inp = InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name)
    prepared, staged = staging_io._prepare_inputs(_SPEC, (inp,), out, run_id="mq-r1-ledger")
    wrapper_exec.dry_run(_SPEC, _params(), prepared, out)
    cleanup_errors: list[str] = []
    staging_io._clean_staged(staged, cleanup_errors)
    assert cleanup_errors == []
    assert src.read_bytes() == orig_bytes

    # Real (non-dry-run) wrapper invocation cleans up the rewritten mzML copy it created while keeping notes + mqpar.
    out_real = tmp_path / "out_real"
    out_real.mkdir()
    stub = tmp_path / "stub_mq.py"
    stub.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    ctx_path = tmp_path / "ctx.json"
    ctx_path.write_text(json.dumps({
        "tool_id": "maxquant",
        "params": _params(),
        "inputs": {"spectra_mzml": [str(src)]},
        "all_inputs": [str(src)],
        "output_dir": str(out_real),
        "binary": str(stub),
        "launcher": sys.executable,
    }), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(_SCRIPTS_DIR / "run.py"), "--context", str(ctx_path)],
        env=script_support.wrapper_script_env(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not (out_real / "run1.mzML").exists()
    assert (out_real / "mqpar.xml").is_file()
    assert json.loads((out_real / "maxquant_staging_notes.json").read_text(encoding="utf-8")) == {"run1.mzML": 1}
    assert src.read_bytes() == orig_bytes


def test_p1_zlib_decompression_bomb_is_refused_fail_closed(tmp_path: Path) -> None:
    """A small compressed array inflating past the per-array cap fails closed with InputError and leaves no partial."""
    bomb_raw = b"\x00" * (130 << 20)
    enc = base64.b64encode(zlib.compress(bomb_raw, level=9)).decode()
    src = tmp_path / "bomb.mzML"
    src.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<mzML xmlns="http://psi.hupo.org/ms/mzml">\n'
        '<run id="r"><spectrumList count="1">'
        '<spectrum index="0" id="scan=1" defaultArrayLength="1">'
        '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
        f'<binaryDataArrayList count="1"><binaryDataArray encodedLength="{len(enc)}">'
        '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
        f"<binary>{enc}</binary></binaryDataArray></binaryDataArrayList>"
        "</spectrum></spectrumList></run></mzML>\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(InputError, match="decompression limit"):
        wrapper_exec.dry_run(_SPEC, _params(), (src,), out)
    assert not (out / "bomb.mzML").exists()


def test_p1_mzml_prep_module_enforces_element_and_total_output_limits(tmp_path: Path) -> None:
    """mzml_prep lives as a sibling module and fails closed on oversized spectrum elements and total output."""
    prep_path = _SCRIPTS_DIR / "mzml_prep.py"
    assert prep_path.is_file()
    assert len((_SCRIPTS_DIR / "run.py").read_text(encoding="utf-8").splitlines()) < 600
    prep = _load_module("mq_mzml_prep_test", prep_path)

    src = _mzml(tmp_path / "s.mzML", [1, 2], compressed=True)
    with pytest.raises(prep.MzmlPrepError, match="element exceeds"):
        list(prep.iter_mzml_elements(src, max_element_bytes=64))

    out_buf = tmp_path / "out.mzML"
    with out_buf.open("wb") as fh, pytest.raises(prep.MzmlPrepError, match="output exceeds"):
        prep.write_indexed_mzml(src, fh, inflate=True, drop_leading=0, max_total_bytes=128)


def test_p2_bruker_d_symlink_cycle_refused_and_stale_children_cleaned(tmp_path: Path) -> None:
    """Symlink cycles inside .d fail closed with InputError; reusing an existing .d output removes stale children."""
    d_cyc = tmp_path / "cyc" / "loop.d"
    d_cyc.mkdir(parents=True)
    (d_cyc / "analysis.tdf").write_bytes(b"SQLite")
    symlink_or_skip(d_cyc / "self_loop", d_cyc)
    out_cyc = tmp_path / "out_cyc"
    out_cyc.mkdir()
    with pytest.raises(InputError, match="cycle"):
        wrapper_exec.dry_run(_SPEC, _params(lcms_run_type="TIMS-DDA"), (d_cyc,), out_cyc)

    d_src = tmp_path / "ds" / "sample.d"
    d_src.mkdir(parents=True)
    (d_src / "analysis.tdf").write_bytes(b"v1")
    (d_src / "stale.bin").write_bytes(b"old")
    out_reuse = tmp_path / "out_reuse"
    out_reuse.mkdir()
    wrapper_exec.dry_run(_SPEC, _params(lcms_run_type="TIMS-DDA"), (d_src,), out_reuse)
    assert (out_reuse / "sample.d" / "stale.bin").is_file()

    (d_src / "stale.bin").unlink()
    (d_src / "fresh.bin").write_bytes(b"new")
    wrapper_exec.dry_run(_SPEC, _params(lcms_run_type="TIMS-DDA"), (d_src,), out_reuse)
    assert (out_reuse / "sample.d" / "fresh.bin").read_bytes() == b"new"
    assert not (out_reuse / "sample.d" / "stale.bin").exists()


def test_p2_invalid_xpath_in_extra_mqpar_surfaces_as_param_error(tmp_path: Path) -> None:
    """Malformed ElementTree XPath syntax in extra_mqpar must surface via C1 as ParamError."""
    raw = tmp_path / "a.raw"
    raw.write_bytes(b"\x00")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ParamError, match="XPath"):
        wrapper_exec.dry_run(_SPEC, _params(extra_mqpar="parameterGroups[ = 1"), (raw,), out)


def test_p2_duplicate_basename_supports_windows_case_insensitive_check(tmp_path: Path) -> None:
    """Duplicate basename detection rejects case-only collisions when case-insensitive matching is active."""
    if str(script_support.script_io_dir()) not in sys.path:
        sys.path.insert(0, str(script_support.script_io_dir()))
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    run_mod = _load_module("mq_run_r1_test", _SCRIPTS_DIR / "run.py")
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    f1, f2 = d1 / "Sample.raw", d2 / "sample.raw"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    with pytest.raises(run_mod.InputRefused, match="share basename"):
        run_mod._collect_spectra([f1, f2], case_insensitive=True)


def test_gate_deploy_linux_allowlist_has_no_mapping_gap() -> None:
    """deploy/linux/public-tree-allowlist.toml must map cleanly in test_selector without a MAPPING_GAP."""
    selector = _load_module("gate_selector_r1_test", _REPO_ROOT / "scripts/gate/test_selector.py")
    res = selector.select_tests(["deploy/linux/public-tree-allowlist.toml"], _REPO_ROOT)
    assert res.gaps == []
    assert "tests/deploy/test_export_public_tree.py" in res.targets

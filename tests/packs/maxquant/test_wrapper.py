"""Wrapper contract, real-file staging, declarative input rules, and L4 advisory fact tests for maxquant."""
from __future__ import annotations

import base64
import copy
import json
import struct
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks, facts, hookkit, specs
from topdown_agent.service.execution import staging_io
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ExecutionError, InputError, ParamError
from topdown_agent.service.result_checks import l4 as l4_runner
from topdown_agent.service.result_checks.models import CheckStatus, L4Input

_SPEC = specs.TOOL_SPECS["maxquant"]


def _params(**overrides: object) -> dict:
    params = {
        name: pd.default
        for name, pd in _SPEC.param_defs.items()
        if pd.default is not None
    }
    params.update(fasta_path="/db/target.fasta", binary_path="/opt/maxquant/MaxQuantCmd.dll")
    params.update(overrides)
    return params


def _inputs(src: Path, names: tuple[str, ...] = ("a.raw", "b.raw")) -> tuple[Path, ...]:
    src.mkdir(parents=True, exist_ok=True)
    for name in names:
        (src / name).write_bytes(b"raw-bytes-" + name.encode())
    return tuple(src / name for name in names)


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


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_pack_uses_wrapper_place_real_and_has_no_hooks() -> None:
    meta = _SPEC.pack.meta
    assert meta["run"] == {"form": "wrapper", "script": "scripts/run.py"}
    assert not meta.get("hooks")
    assert not (_SPEC.pack.tool_dir / "hooks.py").exists()
    by_role = {slot.role: slot for slot in _SPEC.inputs}
    assert by_role["spectra"].place == "real"
    assert by_role["spectra_bruker_d"].place == "real"
    assert by_role["spectra_mzml"].place == "path"
    assert by_role["database"].place == "path"
    assert not meta.get("required_groups")
    assert meta.get("input_rules")
    assert meta.get("checks")


def test_declarative_validate_inputs_refusals_keep_verbatim_bodies(tmp_path: Path) -> None:
    raw = tmp_path / "s1.raw"
    raw.write_bytes(b"RAW\x00thermo")
    bruker = tmp_path / "c.d"
    bruker.mkdir()
    notes = tmp_path / "notes.txt"
    notes.write_text("x", encoding="utf-8")
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">P1\nPEPTIDEK\n", encoding="utf-8")
    ghost = tmp_path / "ghost.fasta"

    cases = [
        ((), {"fasta_path": str(fasta)}, "inputs.groups.spectra",
         "MaxQuant requires at least one .raw/.d/.mzML input"),
        ((notes,), {"fasta_path": str(fasta)}, "inputs.groups.spectra",
         "MaxQuant requires at least one .raw/.d/.mzML input"),
        ((raw,), {"fasta_path": f" {ghost} "}, "path_params.fasta_path",
         f"MaxQuant fasta_path missing or not found: '{ghost}'"),
        ((raw,), {"fasta_path": str(fasta), "ms_instrument": "BrukerTOF"},
         "inputs.spectra.requires_param.ms_instrument",
         "MaxQuant: s1.raw is a .raw file but the run resolves to ms_instrument=BrukerTOF; "
         "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"),
        ((raw,), {"fasta_path": str(fasta), "lcms_run_type": "TIMS-DDA"},
         "inputs.spectra.requires_param.ms_instrument",
         "MaxQuant: s1.raw is a .raw file but the run resolves to ms_instrument=BrukerTIMS; "
         "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"),
        ((bruker,), {"fasta_path": str(fasta)},
         "inputs.spectra_bruker_d.requires_param.ms_instrument",
         "MaxQuant: c.d is a .d file but the run resolves to ms_instrument=ThermoOrbitrap; "
         "set ms_instrument to one of BrukerTIMS, BrukerTOF "
         "(or pick a TIMS run type, which selects BrukerTIMS itself)"),
    ]
    for inputs, params, rule_id, body in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(_SPEC, inputs, params)
        assert type(exc.value) is InputError
        assert str(exc.value) == f"step 'maxquant' [{rule_id}]: {body}"

    # Per-input ordering names the first offending file when both .d and .raw violate ms_instrument.
    with pytest.raises(InputError, match=r"c\.d is a \.d file"):
        checks.validate_inputs(_SPEC, (bruker, raw), {"fasta_path": str(fasta), "ms_instrument": "SciexTOF"})
    with pytest.raises(InputError, match=r"s1\.raw is a \.raw file"):
        checks.validate_inputs(_SPEC, (raw, bruker), {"fasta_path": str(fasta), "ms_instrument": "SciexTOF"})


def test_dry_run_stages_spectra_and_renders_mqpar(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(_SPEC, _params(threads=3), _inputs(tmp_path / "src"), out)
    assert list(res.inner_argv) == ["/opt/maxquant/MaxQuantCmd.dll", str(out / "mqpar.xml")]
    for name in ("a.raw", "b.raw"):
        staged = out / name
        assert staged.is_file() and not staged.is_symlink()
        assert staged.read_bytes() == b"raw-bytes-" + name.encode()
    root = ET.fromstring((out / "mqpar.xml").read_text(encoding="utf-8"))
    assert [e.text for e in root.findall("./filePaths/string")] == [str(out / "a.raw"), str(out / "b.raw")]
    assert [e.text for e in root.findall("./experiments/string")] == ["a", "b"]
    assert root.findtext("./numThreads") == "3"
    assert root.findtext("./fastaFiles/FastaFileInfo/fastaFilePath") == "/db/target.fasta"


def test_dry_run_prepends_launcher_path(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    res = wrapper_exec.dry_run(
        _SPEC, _params(launcher_path="/opt/dotnet/dotnet"), _inputs(tmp_path / "src"), out,
    )
    assert list(res.inner_argv) == ["/opt/dotnet/dotnet", "/opt/maxquant/MaxQuantCmd.dll", str(out / "mqpar.xml")]


def test_dry_run_rewrites_leading_ms2_mzml_and_records_note(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src = _mzml(src_dir / "cut.mzML", [2, 2, 1, 2], compressed=True)
    orig = src.read_bytes()

    wrapper_exec.dry_run(_SPEC, _params(), (src,), out)
    staged = out / "cut.mzML"
    assert staged.is_file() and not staged.is_symlink()
    assert b"MS:1000574" not in staged.read_bytes()
    assert b'<spectrumList count="2"' in staged.read_bytes()
    assert json.loads((out / "maxquant_staging_notes.json").read_text(encoding="utf-8")) == {"cut.mzML": 2}
    assert src.read_bytes() == orig


def test_dry_run_refuses_duplicate_basename_and_blank_fasta_via_c1(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    f1, f2 = d1 / "s.raw", d2 / "s.raw"
    f1.write_bytes(b"\x01")
    f2.write_bytes(b"\x02")
    with pytest.raises(InputError, match=r"MaxQuant: two inputs share basename 's\.raw'"):
        wrapper_exec.dry_run(_SPEC, _params(), (f1, f2), out)
    with pytest.raises(InputError, match="MaxQuant requires fasta_path"):
        wrapper_exec.dry_run(_SPEC, _params(fasta_path=""), (f1,), out)
    with pytest.raises(ParamError, match="matches no element"):
        wrapper_exec.dry_run(_SPEC, _params(extra_mqpar="noSuchElement = 1"), (f1,), out)


def test_dry_run_refuses_planted_symlink_in_output_dir(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("SAFE", encoding="utf-8")
    (out / "mqpar.xml").symlink_to(victim)
    with pytest.raises(ExecutionError, match="refusing to write through symlink"):
        wrapper_exec.dry_run(_SPEC, _params(), _inputs(tmp_path / "src", ("a.raw",)), out)
    assert victim.read_text(encoding="utf-8") == "SAFE"


def test_preview_writes_nothing_and_dry_run_leaves_params_and_inputs_untouched(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    inputs = _inputs(tmp_path / "src")
    params = _params()
    with hookkit.preview():
        argv = _SPEC.build_command(dict(params), inputs, out)
    assert argv
    assert list(out.iterdir()) == []

    before_params = copy.deepcopy(params)
    outside = _tree(tmp_path)
    wrapper_exec.dry_run(_SPEC, params, inputs, out)
    assert params == before_params
    assert {k: v for k, v in _tree(tmp_path).items() if not k.startswith("out/")} == outside


def test_platform_place_real_stages_independent_copy_and_wrapper_reuses_it(tmp_path: Path) -> None:
    src = tmp_path / "src" / "sample.raw"
    src.parent.mkdir()
    src.write_bytes(b"RAW-DATA")
    out = tmp_path / "out"
    out.mkdir()
    inp = InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name)
    prepared, staged = staging_io._prepare_inputs(_SPEC, (inp,), out, run_id="mq-real")
    assert prepared == (out / "sample.raw",)
    assert staged == [out / "sample.raw"]
    assert not prepared[0].is_symlink() and not prepared[0].samefile(src)
    assert prepared[0].read_bytes() == b"RAW-DATA"

    res = wrapper_exec.dry_run(_SPEC, _params(), prepared, out)
    assert list(res.inner_argv) == ["/opt/maxquant/MaxQuantCmd.dll", str(out / "mqpar.xml")]
    assert str(out / "sample.raw") in (out / "mqpar.xml").read_text(encoding="utf-8")


def test_advisory_l4_check_emits_staging_fact_and_stays_advisory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    log = out / "maxquant_stdout.log"
    log.write_text("Finish writing tables\n", encoding="utf-8")
    (out / "maxquant_staging_notes.json").write_text(json.dumps({"a.mzML": 3}), encoding="utf-8")

    l4_res = l4_runner.run_l4_checks(L4Input(spec=_SPEC, output_root=out, log_file=log))
    assert len(l4_res.results) == 1
    assert l4_res.results[0].advisory is True
    assert l4_res.results[0].status is CheckStatus.PASSED

    computed = facts.compute_facts(_SPEC, output_files=(), input_paths=(), params={}, log_file=log)
    assert computed["maxquant_staging"]["dropped_leading_ms2"] == {"a.mzML": 3}
    assert "3 MS2 spectra located before the first MS1 in a.mzML" in computed["maxquant_staging"]["message"]

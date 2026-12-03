"""Streaming mzML audit script bundled with bio-proteomics-data-import."""
from __future__ import annotations

import base64
import csv
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tracemalloc
import zlib
from pathlib import Path

import pytest

from topdown_agent.agent.tools.find_tools import _related_skill_scripts
from topdown_agent.runtime.knowledge_loader import load_card
from topdown_agent.service.sandbox import DEFAULT_DENY_READ, DEPLOYMENT_ROOT, build_bwrap_argv

ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "topdown_agent" / "skills" / "bio-proteomics-data-import"
SKILL_MD = SKILL_DIR / "SKILL.md"
SCRIPT = SKILL_DIR / "scripts" / "mzml_stream_audit.py"

# Whole SKILL.md file: frontmatter (including the required metadata.pack line) and body.
BASELINE_SKILL_BYTES = 24804
BASELINE_SKILL_CHARS = 24710


def _load_audit_module():
    assert SCRIPT.is_file(), f"Missing bundled audit script: {SCRIPT}"
    spec = importlib.util.spec_from_file_location("mzml_stream_audit", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _encode_array(values: list[float], fmt: str = "d", compress: bool = False) -> str:
    raw = struct.pack(f"<{len(values)}{fmt}", *values)
    if compress:
        raw = zlib.compress(raw)
    return base64.b64encode(raw).decode("ascii")


def _write_basic_mzml(path: Path) -> None:
    mz1 = _encode_array([400.0, 500.0, 600.0], "d")
    in1 = _encode_array([1000.0, 2000.0, 1500.0], "f")
    mz2 = _encode_array([200.0, 300.0], "d")
    in2 = _encode_array([50.0, 80.0], "f")
    path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <run id="r1">
    <spectrumList count="2">
      <spectrum index="0" id="scan=1" defaultArrayLength="3">
        <cvParam accession="MS:1000511" value="1"/>
        <scanList count="1"><scan>
          <cvParam accession="MS:1000016" value="30.0" unitAccession="UO:0000010" unitName="second"/>
        </scan></scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000514"/><binary>{mz1}</binary></binaryDataArray>
          <binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000515"/><binary>{in1}</binary></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="1" id="scan=2" defaultArrayLength="2">
        <cvParam accession="MS:1000511" value="2"/>
        <scanList count="1"><scan>
          <cvParam accession="MS:1000016" value="60.0" unitAccession="UO:0000010" unitName="second"/>
        </scan></scanList>
        <precursorList count="1"><precursor>
          <isolationWindow>
            <cvParam accession="MS:1000827" value="500.0"/>
            <cvParam accession="MS:1000828" value="1.0"/>
            <cvParam accession="MS:1000829" value="1.0"/>
          </isolationWindow>
          <selectedIonList count="1"><selectedIon>
            <cvParam accession="MS:1000744" value="500.25"/>
          </selectedIon></selectedIonList>
        </precursor></precursorList>
        <binaryDataArrayList count="2">
          <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000514"/><binary>{mz2}</binary></binaryDataArray>
          <binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000515"/><binary>{in2}</binary></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>""",
        encoding="utf-8",
    )


def _write_compressed_refgroup_numpress_mzml(path: Path) -> None:
    mz3 = _encode_array([100.0, 200.0, 300.0], "d", compress=True)
    in3 = _encode_array([10.0, 20.0, 30.0], "f", compress=True)
    numpress = base64.b64encode(b"numpress-payload").decode("ascii")
    path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <referenceableParamGroupList count="2">
    <referenceableParamGroup id="mzZlib">
      <cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000514"/>
    </referenceableParamGroup>
    <referenceableParamGroup id="intZlib">
      <cvParam accession="MS:1000521"/><cvParam accession="MS:1000574"/><cvParam accession="MS:1000515"/>
    </referenceableParamGroup>
  </referenceableParamGroupList>
  <run id="r1">
    <spectrumList count="2">
      <spectrum index="0" id="scan=1" defaultArrayLength="3">
        <cvParam accession="MS:1000511" value="1"/>
        <scanList count="1"><scan>
          <cvParam accession="MS:1000016" value="1.5" unitAccession="UO:0000031" unitName="minute"/>
        </scan></scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray><referenceableParamGroupRef ref="mzZlib"/><binary>{mz3}</binary></binaryDataArray>
          <binaryDataArray><referenceableParamGroupRef ref="intZlib"/><binary>{in3}</binary></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
      <spectrum index="1" id="scan=2" defaultArrayLength="3">
        <cvParam accession="MS:1000511" value="2"/>
        <scanList count="1"><scan>
          <cvParam accession="MS:1000016" value="2.0" unitAccession="UO:0000031" unitName="minute"/>
        </scan></scanList>
        <binaryDataArrayList count="2">
          <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1002746"/><binary>{numpress}</binary></binaryDataArray>
          <binaryDataArray><referenceableParamGroupRef ref="intZlib"/><binary>{in3}</binary></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>""",
        encoding="utf-8",
    )


def test_audit_handles_normal_and_compressed_synthetic_samples(tmp_path: Path) -> None:
    mod = _load_audit_module()
    normal = tmp_path / "normal.mzML"
    comp = tmp_path / "compressed.mzML"
    _write_basic_mzml(normal)
    _write_compressed_refgroup_numpress_mzml(comp)

    res_norm = mod.audit_mzml_file(normal)
    assert res_norm["stream_status"] == "ok"
    assert res_norm["error"] == ""
    assert res_norm["spectra_total"] == 2
    assert res_norm["ms_level_counts"] == {"1": 1, "2": 1}
    assert res_norm["rt_unit"] == "second"
    assert res_norm["rt_min_minutes"] == pytest.approx(0.5)
    assert res_norm["rt_max_minutes"] == pytest.approx(1.0)
    assert res_norm["binary_decode_errors"] == 0
    assert res_norm["precursor_count"] == 1
    assert res_norm["distinct_precursor_targets"] == 1
    assert res_norm["isolation_window_widths"] == {"2.0": 1}

    res_comp = mod.audit_mzml_file(comp)
    assert res_comp["stream_status"] == "ok"
    assert res_comp["spectra_total"] == 2
    assert res_comp["ms_level_counts"] == {"1": 1, "2": 1}
    assert res_comp["rt_unit"] == "minute"
    assert res_comp["rt_min_minutes"] == pytest.approx(1.5)
    assert res_comp["rt_max_minutes"] == pytest.approx(2.0)
    assert res_comp["binary_decode_errors"] == 0

    out_tsv = tmp_path / "audit.tsv"
    out_json = tmp_path / "audit.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(normal), str(comp), "--out-tsv", str(out_tsv), "--out-json", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    with out_tsv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 2
    assert {r["file"] for r in rows} == {"normal.mzML", "compressed.mzML"}
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed) == 2


def test_audit_reports_explicit_error_on_truncated_and_corrupt_inputs(tmp_path: Path) -> None:
    _load_audit_module()
    valid = tmp_path / "source.mzML"
    _write_basic_mzml(valid)
    raw_text = valid.read_text(encoding="utf-8")

    # Truncate right after the first closing </spectrum>, before closing tags.
    cutoff = raw_text.index("</spectrum>") + len("</spectrum>")
    truncated = tmp_path / "truncated.mzML"
    truncated.write_text(raw_text[:cutoff], encoding="utf-8")

    out_tsv = tmp_path / "err_audit.tsv"
    proc_trunc = subprocess.run(
        [sys.executable, str(SCRIPT), str(truncated), "--out-tsv", str(out_tsv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_trunc.returncode != 0
    assert "incomplete_xml" in proc_trunc.stderr or "XML parse error" in proc_trunc.stderr
    with out_tsv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 1
    assert rows[0]["stream_status"] == "incomplete_xml"
    assert int(rows[0]["spectra_total"]) == 1
    assert rows[0]["error"]

    # Binary decode failures: bad base64, corrupt zlib, length mismatch, empty binary with defaultArrayLength > 0.
    bad_b64 = tmp_path / "bad_b64.mzML"
    bad_b64.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="2">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>!!!not-base64!!!</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )
    bad_zlib = tmp_path / "bad_zlib.mzML"
    bad_zlib.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="2">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>AAAA</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )
    bad_len = tmp_path / "bad_len.mzML"
    bad_len.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="3">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>{_encode_array([100.0], "d")}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )
    non_mzml = tmp_path / "not_mzml.xml"
    non_mzml.write_text("<notMzML><item/></notMzML>", encoding="utf-8")

    for bad_path, expected_status in (
        (bad_b64, "decode_error"),
        (bad_zlib, "decode_error"),
        (bad_len, "decode_error"),
        (non_mzml, "invalid_mzml"),
    ):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), str(bad_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure on {bad_path.name}"
        payload = json.loads(proc.stdout)
        assert payload[0]["stream_status"] == expected_status
        assert payload[0]["error"]
        if expected_status == "decode_error":
            assert payload[0]["binary_decode_errors"] >= 1


def test_audit_distinguishes_explicit_zero_length_from_missing_length(tmp_path: Path) -> None:
    mod = _load_audit_module()
    three_floats = _encode_array([1.0, 2.0, 3.0], "d")
    two_floats = _encode_array([10.0, 20.0], "d")
    empty_zlib = _encode_array([], "d", compress=True)

    # 1. Explicit defaultArrayLength="0" with non-empty peak array must fail as decode_error.
    zero_spec_nonempty = tmp_path / "zero_spec_nonempty.mzML"
    zero_spec_nonempty.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="0">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>{three_floats}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )

    # 2. Explicit arrayLength="0" overriding non-zero defaultArrayLength with non-empty payload must fail.
    zero_arr_nonempty = tmp_path / "zero_arr_nonempty.mzML"
    zero_arr_nonempty.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="2">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray arrayLength="0"><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>{two_floats}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )

    for bad_path, expected_substr in (
        (zero_spec_nonempty, "decoded length 3 != expected 0"),
        (zero_arr_nonempty, "decoded length 2 != expected 0"),
    ):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), str(bad_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure on {bad_path.name}"
        rec = json.loads(proc.stdout)[0]
        assert rec["stream_status"] == "decode_error"
        assert rec["binary_decode_errors"] == 1
        assert expected_substr in rec["error"]

    # 3. Valid explicit zero-length spectra (empty binary / compressed empty bytes) and omitted attributes must pass.
    zero_valid = tmp_path / "zero_valid.mzML"
    zero_valid.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="3">
  <spectrum id="scan=1" index="0" defaultArrayLength="0">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="2">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary/></binaryDataArray>
      <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>{empty_zlib}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
  <spectrum id="scan=2" index="1">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>{two_floats}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
  <spectrum id="scan=3" index="2" defaultArrayLength="0">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray arrayLength="2"><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><binary>{two_floats}</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""",
        encoding="utf-8",
    )
    ok_rec = mod.audit_mzml_file(zero_valid)
    assert ok_rec["stream_status"] == "ok", ok_rec
    assert ok_rec["binary_decode_errors"] == 0


def test_audit_streaming_real_fixtures_and_bounded_memory(tmp_path: Path) -> None:
    mod = _load_audit_module()
    for fixture in (
        ROOT / "tests/analysis/fixtures/orbitrap.mzML",
        ROOT / "tests/analysis/fixtures/unknown_instrument.mzML",
        ROOT / "tests/data/micro/bu-dda/pxd000001.mzML",
        ROOT / "tests/data/micro/td/st_1.mzML",
    ):
        res = mod.audit_mzml_file(fixture)
        assert res["stream_status"] == "ok", f"{fixture}: {res}"
        assert res["binary_decode_errors"] == 0, f"{fixture}: {res}"

    # 1,500 spectra (~1.8 MB XML) should stream with bounded peak allocation.
    big = tmp_path / "many_spectra.mzML"
    mz_b64 = _encode_array([100.0 + i for i in range(64)], "d")
    in_b64 = _encode_array([1000.0] * 64, "f")
    with big.open("w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="utf-8"?>\n<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1500">\n')
        for idx in range(1500):
            fh.write(
                f'<spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="64">'
                f'<cvParam accession="MS:1000511" value="{2 if idx % 3 else 1}"/>'
                f'<scanList count="1"><scan><cvParam accession="MS:1000016" value="{idx * 0.1:.3f}" unitAccession="UO:0000031" unitName="minute"/></scan></scanList>'
                f'<binaryDataArrayList count="2">'
                f'<binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000514"/><binary>{mz_b64}</binary></binaryDataArray>'
                f'<binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000515"/><binary>{in_b64}</binary></binaryDataArray>'
                f'</binaryDataArrayList></spectrum>\n'
            )
        fh.write("</spectrumList></run></mzML>\n")

    tracemalloc.start()
    try:
        res_big = mod.audit_mzml_file(big)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res_big["stream_status"] == "ok"
    assert res_big["spectra_total"] == 1500
    assert res_big["binary_decode_errors"] == 0
    assert peak_bytes < 4 * 1024 * 1024, f"Peak allocation too high for streaming: {peak_bytes} bytes"


def test_skill_discovery_length_budget_and_unified_audit_table_rule() -> None:
    raw = SKILL_MD.read_text(encoding="utf-8")
    assert len(raw) <= BASELINE_SKILL_CHARS, f"chars {len(raw)} > {BASELINE_SKILL_CHARS}"
    assert len(raw.encode("utf-8")) <= BASELINE_SKILL_BYTES, (
        f"utf-8 bytes {len(raw.encode('utf-8'))} > {BASELINE_SKILL_BYTES}"
    )

    body = load_card("bio-proteomics-data-import", base_dir=ROOT / "topdown_agent" / "skills")
    assert body is not None
    assert "mzml_stream_audit.py" in body
    assert "primary" in body.lower() or "主表" in body or "single" in body.lower()
    assert "input" in body.lower() and "audit" in body.lower()

    # Exact find_tools query from g6 trace [072] must surface the bundled script.
    scripts = _related_skill_scripts(
        "DIA-NN report quantify library mzML audit isolation window retention time spectra mzML analysis",
    )
    assert any(
        item.get("name") == "bio-proteomics-data-import"
        and "mzml_stream_audit.py" in item.get("scripts", [])
        for item in scripts
    ), scripts


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bwrap not installed")
def test_bundled_script_is_readable_and_executable_in_bwrap_sandbox(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    sample = ws / "sample.mzML"
    _write_basic_mzml(sample)

    script_in_sandbox = os.path.join(
        DEPLOYMENT_ROOT,
        "topdown_agent",
        "skills",
        "bio-proteomics-data-import",
        "scripts",
        "mzml_stream_audit.py",
    )
    out_tsv = ws / "audit.tsv"
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=(
            f"{sys.executable} {script_in_sandbox} --help && "
            f"{sys.executable} {script_in_sandbox} {sample} --out-tsv {out_tsv}"
        ),
        allow_write=[str(ws)],
        deny_read=list(DEFAULT_DENY_READ),
        deny_write=[],
        cwd=str(ws),
    )
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "usage: mzml_stream_audit.py" in proc.stdout
    assert out_tsv.is_file()

"""Tests for Task (a): multiprocessing, trace/raw export, and truncation handling in targeted_eic.py."""
from __future__ import annotations

import base64
import csv
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from topdown_agent.service.sandbox import DEFAULT_DENY_READ, DEPLOYMENT_ROOT, build_bwrap_argv

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (ROOT / "topdown_agent" / "skills" / "topdown-intact-mass-isoforms"
          / "scripts" / "targeted_eic.py")
SKILL_MD = SCRIPT.parents[1] / "SKILL.md"

BASELINE_SKILL_CHARS = 5902
BASELINE_SKILL_BYTES = 10879

spec = importlib.util.spec_from_file_location("targeted_eic", SCRIPT)
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)
pm = te.pm

_rng = random.Random(7)
SEQ = "M" + "".join(_rng.choice("ADEGKLSTVQRNIFP") for _ in range(179)) + "S"
FASTA = f">sp|P1|A_HUMAN A GN=GENA\n{SEQ}\n"


def _form_mass(seq: str, nph: int, kind: str = "mono") -> float:
    table = pm.MONO if kind == "mono" else pm.AVG
    return (sum(table[c] for c in seq[1:]) + pm.WATER[kind] + pm.ACETYL[kind]
            + nph * pm.PHOSPHO[kind])


def _encode_array(vals: np.ndarray, damaged: bool = False) -> str:
    z = zlib.compress(np.asarray(vals, dtype="<f8").tobytes())
    if damaged:
        z = z[:-4] + b"\x00\x01\x02\x03"
    return base64.b64encode(z).decode("ascii")


def _build_spectrum_xml(
    idx: int,
    rt_min: float,
    mz: np.ndarray,
    it: np.ndarray,
    *,
    ms_level: int = 1,
    centroid: bool = True,
    damaged_mz: bool = False,
) -> str:
    mode_cv = (
        '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>'
        if centroid
        else '<cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum"/>'
    )
    return (
        f'<spectrum index="{idx}" id="scan={idx + 1}" defaultArrayLength="{len(mz)}">'
        f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms_level}"/>'
        f"{mode_cv}"
        '<scanList count="1"><cvParam cvRef="MS" accession="MS:1000795" name="no combination"/>'
        f'<scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" '
        f'value="{rt_min:.6f}" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>'
        '</scan></scanList><binaryDataArrayList count="2">'
        '<binaryDataArray encodedLength="0"><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000514" name="m/z array" unitCvRef="MS" '
        'unitAccession="MS:1000040" unitName="m/z"/>'
        f'<binary>{_encode_array(mz, damaged=damaged_mz)}</binary></binaryDataArray>'
        '<binaryDataArray encodedLength="0"><cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>'
        '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>'
        '<cvParam cvRef="MS" accession="MS:1000515" name="intensity array" unitCvRef="MS" '
        'unitAccession="MS:1000131" unitName="number of detector counts"/>'
        f'<binary>{_encode_array(it)}</binary></binaryDataArray></binaryDataArrayList></spectrum>'
    )


def _write_targeted_mzml(
    path: Path,
    *,
    n_scans: int = 80,
    amp0: float = 1.2e5,
    amp1: float = 4.0e4,
    apex: float = 12.5,
    sig: float = 0.6,
    bad_scans: tuple[int, ...] = (),
    seed: int = 11,
    ms_level: int = 1,
    profile: bool = False,
    indexed_wrapper: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    m0_mono, m0_avg = _form_mass(SEQ, 0, "mono"), _form_mass(SEQ, 0, "average")
    m1_mono, m1_avg = _form_mass(SEQ, 1, "mono"), _form_mass(SEQ, 1, "average")
    forms = [(m0_mono, m0_avg, apex, sig, amp0), (m1_mono, m1_avg, apex + 3.5, sig, amp1)]
    spec_chunks: list[str] = []
    rts = np.linspace(5.0, 25.0, n_scans)
    zs = np.arange(15, 22)
    zc = float(zs.mean())
    for idx, rt in enumerate(rts):
        mzs = list(rng.uniform(700.0, 1400.0, 80))
        its = list(rng.exponential(15.0, 80))
        if ms_level == 1:
            for mono, avg, ap, sig, amp in forms:
                g = float(np.exp(-0.5 * ((rt - ap) / sig) ** 2))
                if g < 1e-3 or amp <= 0:
                    continue
                pat = te.isotope_pattern(avg)
                top_idx = np.argsort(-pat)[:5]
                for z in zs:
                    zw = float(np.exp(-0.5 * ((z - zc) / 2.2) ** 2))
                    for j in top_idx:
                        center = (mono + j * te.ISO + z * te.PROTON) / z
                        pk_it = amp * g * zw * float(pat[j])
                        if profile:
                            for off, wt in ((-0.012, 0.25), (0.0, 1.0), (0.012, 0.25)):
                                mzs.append(center + off)
                                its.append(pk_it * wt)
                        else:
                            mzs.append(center)
                            its.append(pk_it)
        mz_arr = np.asarray(mzs, dtype=float)
        it_arr = np.asarray(its, dtype=float)
        order = np.argsort(mz_arr)
        spec_chunks.append(
            _build_spectrum_xml(
                idx,
                float(rt),
                mz_arr[order],
                it_arr[order],
                ms_level=ms_level,
                centroid=not profile,
                damaged_mz=(idx in bad_scans),
            )
        )
    mzml_body = (
        '<mzML xmlns="http://psi.ms.info/ms/mzML" version="1.1.0">'
        '<cvList count="2"><cv id="MS" fullName="MS" URI="x"/><cv id="UO" fullName="UO" URI="x"/></cvList>'
        '<instrumentConfigurationList count="1"><instrumentConfiguration id="ic"/></instrumentConfigurationList>'
        '<dataProcessingList count="1"><dataProcessing id="dp"/></dataProcessingList>'
        f'<run id="r" defaultInstrumentConfigurationRef="ic"><spectrumList count="{n_scans}" '
        f'defaultDataProcessingRef="dp">{"".join(spec_chunks)}</spectrumList></run></mzML>'
    )
    if indexed_wrapper:
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<indexedmzML xmlns="http://psi.ms.info/ms/mzML">'
            f"{mzml_body}"
            '<indexList count="1"><index name="spectrum"><offset idRef="scan=1">100</offset></index>'
            '</indexList><indexListOffset>999</indexListOffset>'
            '<fileChecksum>0000000000000000000000000000000000000000</fileChecksum></indexedmzML>'
        )
    else:
        xml = '<?xml version="1.0" encoding="utf-8"?>' + mzml_body
    path.write_text(xml, encoding="utf-8")
    return path


def _write_fasta(tmp_path: Path) -> Path:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(FASTA, encoding="utf-8")
    return fasta


def test_multiprocess_jobs_equivalence_and_cap(tmp_path: Path) -> None:
    fasta = _write_fasta(tmp_path)
    r1 = _write_targeted_mzml(tmp_path / "runA.mzML", seed=1, amp0=9e4, amp1=3e4)
    r2 = _write_targeted_mzml(tmp_path / "runB.mzML", seed=2, amp0=7e4, amp1=1e4, bad_scans=(3,))
    r3 = _write_targeted_mzml(tmp_path / "runC.mzML", seed=3, amp0=5e4, amp1=0.0)

    out0, sum0 = tmp_path / "out0.tsv", tmp_path / "sum0.tsv"
    out1, sum1 = tmp_path / "out1.tsv", tmp_path / "sum1.tsv"
    out2, sum2 = tmp_path / "out2.tsv", tmp_path / "sum2.tsv"
    out_cap, sum_cap = tmp_path / "out_cap.tsv", tmp_path / "sum_cap.tsv"

    base_args = [
        sys.executable, str(SCRIPT),
        "--mzml", str(r1), str(r2), str(r3),
        "--fasta", str(fasta), "--genes", "GENA",
        "--nterm", "met-off-acetyl", "--max-phospho", "1", "--max-ox", "0",
    ]
    p0 = subprocess.run([*base_args, "--out", str(out0), "--summary", str(sum0)],
                        capture_output=True, text=True, check=False)
    p1 = subprocess.run([*base_args, "--jobs", "1", "--out", str(out1), "--summary", str(sum1)],
                        capture_output=True, text=True, check=False)
    p2 = subprocess.run([*base_args, "--jobs", "2", "--out", str(out2), "--summary", str(sum2)],
                        capture_output=True, text=True, check=False)
    p_cap = subprocess.run([*base_args, "--jobs", "64", "--out", str(out_cap), "--summary", str(sum_cap)],
                           capture_output=True, text=True, check=False)

    assert p0.returncode == 0, p0.stderr
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    assert p_cap.returncode == 0, p_cap.stderr
    assert te.MAX_JOBS == 8
    assert str(te.MAX_JOBS) in p_cap.stderr

    assert out0.read_bytes() == out1.read_bytes()
    assert sum0.read_bytes() == sum1.read_bytes()
    assert (tmp_path / "out0.tsv.read_report.tsv").read_bytes() == (tmp_path / "out1.tsv.read_report.tsv").read_bytes()
    assert out1.read_bytes() == out2.read_bytes()
    assert sum1.read_bytes() == sum2.read_bytes()
    assert (tmp_path / "out1.tsv.read_report.tsv").read_bytes() == (tmp_path / "out2.tsv.read_report.tsv").read_bytes()
    assert out1.read_bytes() == out_cap.read_bytes()
    assert sum1.read_bytes() == sum_cap.read_bytes()

    p_bad = subprocess.run([*base_args, "--jobs", "0", "--out", str(tmp_path / "bad.tsv"),
                            "--summary", str(tmp_path / "bad_s.tsv")],
                           capture_output=True, text=True, check=False)
    assert p_bad.returncode != 0


@pytest.mark.parametrize("profile", [False, True])
def test_export_traces_writes_pure_data_tables_and_matches_multiprocess(tmp_path: Path, profile: bool) -> None:
    fasta = _write_fasta(tmp_path)
    r1 = _write_targeted_mzml(tmp_path / "s1.mzML", seed=10, profile=profile)
    r2 = _write_targeted_mzml(tmp_path / "s2.mzML", seed=20, amp1=0.0, profile=profile)

    exp1 = tmp_path / "traces_j1"
    exp2 = tmp_path / "traces_j2"
    base_args = [
        sys.executable, str(SCRIPT),
        "--mzml", str(r1), str(r2),
        "--fasta", str(fasta), "--genes", "GENA",
        "--nterm", "met-off-acetyl", "--max-phospho", "1", "--max-ox", "0",
    ]
    p1 = subprocess.run([*base_args, "--jobs", "1", "--export-traces", str(exp1),
                         "--out", str(tmp_path / "o1.tsv"), "--summary", str(tmp_path / "s1.tsv")],
                        capture_output=True, text=True, check=False)
    p2 = subprocess.run([*base_args, "--jobs", "2", "--export-traces", str(exp2),
                         "--out", str(tmp_path / "o2.tsv"), "--summary", str(tmp_path / "s2.tsv")],
                        capture_output=True, text=True, check=False)
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr

    # Pure data tables only (no plots/images/HTML).
    assert sorted(p.name for p in exp1.iterdir()) == ["eic_traces.tsv", "raw_spectra.tsv"]
    assert (exp1 / "eic_traces.tsv").read_bytes() == (exp2 / "eic_traces.tsv").read_bytes()
    assert (exp1 / "raw_spectra.tsv").read_bytes() == (exp2 / "raw_spectra.tsv").read_bytes()

    with open(tmp_path / "o1.tsv", encoding="utf-8", newline="") as fh:
        quant_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert any(r["file"] == "s1.mzML" and r["detected"] == "1" for r in quant_rows)
    assert any(r["file"] == "s2.mzML" and r["form"] == "-Met,N-acetyl,1xPhospho" and r["detected"] == "0"
               for r in quant_rows)

    with open(exp1 / "eic_traces.tsv", encoding="utf-8", newline="") as fh:
        eic_rows = list(csv.DictReader(fh, delimiter="\t"))
    with open(exp1 / "raw_spectra.tsv", encoding="utf-8", newline="") as fh:
        raw_rows = list(csv.DictReader(fh, delimiter="\t"))

    assert eic_rows
    assert raw_rows
    assert {"file", "target_id", "label", "gene", "form", "charge", "rt_min",
            "intensity_gated", "intensity_raw", "in_peak", "is_apex",
            "apex_rt", "rt_start", "rt_end", "detected"}.issubset(eic_rows[0].keys())
    assert {"file", "target_id", "label", "gene", "form", "ms1_scan_index",
            "spectrum_rt_min", "candidate_charge", "mz", "intensity",
            "in_target_ppm"}.issubset(raw_rows[0].keys())

    # Every file x target has EIC traces, and detected targets have sum + individual charges and an apex.
    s1_unmod_sum = [r for r in eic_rows
                    if r["file"] == "s1.mzML" and r["form"] == "-Met,N-acetyl" and r["charge"] == "sum"]
    assert len(s1_unmod_sum) == 80
    assert all(r["detected"] == "1" for r in s1_unmod_sum)
    assert any(r["is_apex"] == "1" for r in s1_unmod_sum)
    assert any(r["in_peak"] == "1" for r in s1_unmod_sum)
    # Representative raw MS1 spectrum at apex must contain both target isotope peaks and adjacent background peaks.
    s1_unmod_raw = [r for r in raw_rows if r["file"] == "s1.mzML" and r["form"] == "-Met,N-acetyl"]
    assert any(r["in_target_ppm"] == "1" for r in s1_unmod_raw)
    assert any(float(r["intensity"]) > 0 for r in s1_unmod_raw)


def test_corrupted_truncated_and_zero_ms1_files_are_reported_never_silent_zero(tmp_path: Path) -> None:
    fasta = _write_fasta(tmp_path)
    valid = _write_targeted_mzml(tmp_path / "valid.mzML", seed=5)
    raw_valid = valid.read_text(encoding="utf-8")

    # Truncated mid-second-spectrum (no </mzML>) and truncated gzipped mzML.gz
    cut_pos = raw_valid.find('index="3"')
    assert cut_pos > 0
    trunc = tmp_path / "truncated.mzML"
    trunc.write_text(raw_valid[:cut_pos], encoding="utf-8")

    import gzip
    gz_raw = gzip.compress(raw_valid.encode("utf-8"))
    trunc_gz = tmp_path / "truncated.mzML.gz"
    trunc_gz.write_bytes(gz_raw[: len(gz_raw) // 2])

    # Corrupt non-XML bytes & empty 0-byte file
    corrupt = tmp_path / "corrupt.mzML"
    corrupt.write_bytes(b"\x00\xffNOT_AN_MZML_STREAM\x89PNG\r\n")
    empty = tmp_path / "empty.mzML"
    empty.write_bytes(b"")

    # Valid closed mzML containing only MS2 scans (0 MS1 scans)
    ms2_only = _write_targeted_mzml(tmp_path / "ms2_only.mzML", n_scans=6, ms_level=2, seed=9)

    # 1) Mixed batch with --jobs 2: valid succeeds, broken files are reported explicitly, never AUC=0 rows.
    out, summ = tmp_path / "mix_o.tsv", tmp_path / "mix_s.tsv"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--mzml", str(trunc), str(trunc_gz), str(corrupt), str(empty), str(ms2_only), str(valid),
         "--fasta", str(fasta), "--genes", "GENA",
         "--nterm", "met-off-acetyl", "--max-phospho", "1", "--max-ox", "0",
         "--jobs", "2", "--out", str(out), "--summary", str(summ)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "truncated.mzML" in proc.stderr and "truncated" in proc.stderr.lower()
    assert "ms2_only.mzML" in proc.stderr and "0 MS1" in proc.stderr
    assert "read summary:" in proc.stderr

    with open(str(out) + ".read_report.tsv", encoding="utf-8", newline="") as fh:
        report = {r["file"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert report["truncated.mzML"]["status"] == "truncated"
    assert report["truncated.mzML.gz"]["status"] == "truncated"
    assert report["truncated.mzML"]["first_error"]
    assert report["corrupt.mzML"]["status"] == "unreadable"
    assert report["empty.mzML"]["status"] == "unreadable"
    assert report["ms2_only.mzML"]["status"] == "unreadable"
    assert "0 MS1" in report["ms2_only.mzML"]["first_error"]
    assert report["valid.mzML"]["status"] == "ok"

    with open(out, encoding="utf-8", newline="") as fh:
        out_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert {r["file"] for r in out_rows} == {"valid.mzML"}

    # 2) Truncated + ms2_only alone -> non-zero exit code, no silent zero rows.
    only_bad_out, only_bad_sum = tmp_path / "bad_only.tsv", tmp_path / "bad_only_s.tsv"
    proc_bad = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--mzml", str(trunc), str(ms2_only),
         "--fasta", str(fasta), "--genes", "GENA",
         "--nterm", "met-off-acetyl", "--max-phospho", "0", "--max-ox", "0",
         "--out", str(only_bad_out), "--summary", str(only_bad_sum)],
        capture_output=True, text=True, check=False,
    )
    assert proc_bad.returncode == 1
    assert json.loads(proc_bad.stdout)["error_code"] == "MZML_INVALID"
    with open(only_bad_out, encoding="utf-8", newline="") as fh:
        assert list(csv.DictReader(fh, delimiter="\t")) == []


def test_skill_doc_budget_and_documented_flags() -> None:
    raw = SKILL_MD.read_text(encoding="utf-8")
    assert len(raw) <= BASELINE_SKILL_CHARS, f"chars {len(raw)} > {BASELINE_SKILL_CHARS}"
    assert len(raw.encode("utf-8")) <= BASELINE_SKILL_BYTES, (
        f"utf-8 bytes {len(raw.encode('utf-8'))} > {BASELINE_SKILL_BYTES}"
    )
    assert "各文件仍独立计 `timeout_s`" not in raw
    for token in ("--jobs", "--export-traces", "eic_traces.tsv", "raw_spectra.tsv",
                  "truncated", ".read_report.tsv", "spectra_skipped", "first_error", "unreadable",
                  "timeout_s"):
        assert token in raw, f"Missing {token!r} in SKILL.md"

    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True, text=True, check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for col in (*te.EIC_COLS, *te.RAW_COLS):
        assert col in help_proc.stdout, f"Missing column {col!r} in --help"
    for token in ("charge", "sum", "all", "ms1_scan_index", "candidate_charge", "in_target_ppm", "timeout_s"):
        assert token in help_proc.stdout, f"Missing {token!r} in --help"


@pytest.mark.skipif(not shutil.which("bwrap"), reason="bwrap not installed")
def test_targeted_eic_multiprocess_and_export_runs_in_bwrap_sandbox(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = _write_fasta(ws)
    r1 = _write_targeted_mzml(ws / "b1.mzML", seed=31)
    r2 = _write_targeted_mzml(ws / "b2.mzML", seed=32)
    out = ws / "forms.tsv"
    summ = ws / "summary.tsv"
    traces_dir = ws / "traces"

    script_in_sandbox = os.path.join(
        DEPLOYMENT_ROOT,
        "topdown_agent",
        "skills",
        "topdown-intact-mass-isoforms",
        "scripts",
        "targeted_eic.py",
    )
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=(
            f"{sys.executable} {script_in_sandbox} "
            f"--mzml {r1} {r2} --fasta {fasta} --genes GENA "
            f"--nterm met-off-acetyl --max-phospho 1 --max-ox 0 "
            f"--jobs 2 --export-traces {traces_dir} --out {out} --summary {summ}"
        ),
        allow_write=[str(ws)],
        deny_read=list(DEFAULT_DENY_READ),
        deny_write=[],
        cwd=str(ws),
    )
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.is_file() and summ.is_file()
    assert (traces_dir / "eic_traces.tsv").is_file()
    assert (traces_dir / "raw_spectra.tsv").is_file()


def test_valid_gzip_wrapping_truncated_xml_and_truncated_indexed_tail(tmp_path: Path) -> None:
    """Reproduce rvM5sci C1-1: valid compressed containers with truncated XML and indexedmzML tails."""
    import gzip

    fasta = _write_fasta(tmp_path)
    valid_plain = _write_targeted_mzml(tmp_path / "complete_idx.mzML", n_scans=20, seed=41, indexed_wrapper=True)
    raw_bytes = valid_plain.read_bytes()

    # 1) Valid .gz wrapping mzML cut cleanly between </spectrum> tags (missing </mzML>)
    cut_between = raw_bytes.index(b"</spectrum>", raw_bytes.index(b"index=\"4\"")) + len(b"</spectrum>")
    gz_between = tmp_path / "gz_cut_between.mzML.gz"
    gz_between.write_bytes(gzip.compress(raw_bytes[:cut_between]))

    # 2) Valid .gz wrapping mzML cut mid-<binary> (missing </mzML>)
    cut_mid = raw_bytes.index(b"<binary>", cut_between) + 20
    gz_mid = tmp_path / "gz_cut_mid.mzML.gz"
    gz_mid.write_bytes(gzip.compress(raw_bytes[:cut_mid]))

    # 3) Multi-member bgzip/pigz: complete member 1 + member 2 truncated mid-gzip stream
    half = len(raw_bytes) // 2
    bgzip_cut_m2 = tmp_path / "bgzip_cut_m2.mzML.gz"
    bgzip_cut_m2.write_bytes(gzip.compress(raw_bytes[:half]) + gzip.compress(raw_bytes[half:])[:-12])

    # 4) Plain & gzipped <indexedmzML> cut inside <indexList> after </mzML> (missing </indexedmzML>)
    cut_idx = raw_bytes.index(b"</mzML>") + len(b"</mzML>") + 25
    plain_idx_cut = tmp_path / "idx_tail_cut.mzML"
    plain_idx_cut.write_bytes(raw_bytes[:cut_idx])
    gz_idx_cut = tmp_path / "idx_tail_cut.mzML.gz"
    gz_idx_cut.write_bytes(gzip.compress(raw_bytes[:cut_idx]))

    # 5) Positive controls: valid multi-member .mzML.gz & complete partial .mzML.gz (1 damaged scan inside)
    valid_multi_gz = tmp_path / "valid_multi.mzML.gz"
    valid_multi_gz.write_bytes(gzip.compress(raw_bytes[:half]) + gzip.compress(raw_bytes[half:]))

    partial_plain = _write_targeted_mzml(tmp_path / "partial_idx.mzML", n_scans=20, bad_scans=(3,), seed=42, indexed_wrapper=True)
    partial_gz = tmp_path / "partial_idx.mzML.gz"
    partial_gz.write_bytes(gzip.compress(partial_plain.read_bytes()))

    # Truncated files alone must fail non-zero and emit 0 quantitative rows.
    for bad in (gz_between, gz_mid, bgzip_cut_m2, plain_idx_cut, gz_idx_cut):
        o = tmp_path / f"{bad.stem}.out.tsv"
        s = tmp_path / f"{bad.stem}.sum.tsv"
        p = subprocess.run(
            [sys.executable, str(SCRIPT), "--mzml", str(bad), "--fasta", str(fasta), "--genes", "GENA",
             "--nterm", "met-off-acetyl", "--max-phospho", "0", "--max-ox", "0", "--out", str(o), "--summary", str(s)],
            capture_output=True, text=True, check=False,
        )
        assert p.returncode == 1, f"{bad.name} expected rc=1, got {p.returncode}\n{p.stderr}"
        assert json.loads(p.stdout)["error_code"] == "MZML_INVALID"
        rep = list(csv.DictReader(open(str(o) + ".read_report.tsv", encoding="utf-8"), delimiter="\t"))
        assert rep[0]["status"] == "truncated", f"{bad.name} report={rep}"
        assert list(csv.DictReader(open(o, encoding="utf-8"), delimiter="\t")) == []

    # Mixed batch: valid_multi_gz + partial_gz succeed byte-identically under --jobs 1 and --jobs 2; truncated ones excluded.
    base_cmd = [
        sys.executable, str(SCRIPT),
        "--mzml", str(gz_between), str(bgzip_cut_m2), str(plain_idx_cut), str(valid_multi_gz), str(partial_gz),
        "--fasta", str(fasta), "--genes", "GENA", "--nterm", "met-off-acetyl", "--max-phospho", "0", "--max-ox", "0",
    ]
    o1, s1 = tmp_path / "mix1.tsv", tmp_path / "mix1_s.tsv"
    o2, s2 = tmp_path / "mix2.tsv", tmp_path / "mix2_s.tsv"
    r1 = subprocess.run([*base_cmd, "--jobs", "1", "--out", str(o1), "--summary", str(s1)], capture_output=True, text=True)
    r2 = subprocess.run([*base_cmd, "--jobs", "2", "--out", str(o2), "--summary", str(s2)], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    assert o1.read_bytes() == o2.read_bytes()
    assert s1.read_bytes() == s2.read_bytes()
    rep_mix = {r["file"]: r for r in csv.DictReader(open(str(o1) + ".read_report.tsv", encoding="utf-8"), delimiter="\t")}
    assert rep_mix["gz_cut_between.mzML.gz"]["status"] == "truncated"
    assert rep_mix["bgzip_cut_m2.mzML.gz"]["status"] == "truncated"
    assert rep_mix["idx_tail_cut.mzML"]["status"] == "truncated"
    assert rep_mix["valid_multi.mzML.gz"]["status"] == "ok"
    assert rep_mix["partial_idx.mzML.gz"]["status"] == "partial"
    assert rep_mix["partial_idx.mzML.gz"]["spectra_skipped"] == "1"


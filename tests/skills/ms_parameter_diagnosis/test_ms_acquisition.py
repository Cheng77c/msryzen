"""Unit & integration tests for offline MS acquisition statistical diagnosis."""
from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "topdown_agent/skills/ms-parameter-diagnosis/scripts/diagnose_ms_acquisition.py"
)
_SPEC = importlib.util.spec_from_file_location("diag_skill_main", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)
MsAcquisitionDiagnosis = _MOD.MsAcquisitionDiagnosis
diagnose_ms_acquisition = _MOD.diagnose_ms_acquisition


def _encode_array(values: list[float], *, float64: bool = True, compress: bool = True) -> tuple[str, str, str]:
    fmt = "d" if float64 else "f"
    raw = struct.pack(f"<{len(values)}{fmt}", *values) if values else b""
    payload = zlib.compress(raw) if compress else raw
    b64 = base64.b64encode(payload).decode("ascii")
    prec_cv = (
        '<cvParam accession="MS:1000523" name="64-bit float"/>'
        if float64
        else '<cvParam accession="MS:1000521" name="32-bit float"/>'
    )
    comp_cv = (
        '<cvParam accession="MS:1000574" name="zlib compression"/>'
        if compress
        else '<cvParam accession="MS:1000576" name="no compression"/>'
    )
    return b64, prec_cv, comp_cv


def _build_mzml_xml(
    spectra: list[dict],
    instrument_acc: str = "MS:1003028",
    instrument_name: str = "Orbitrap Eclipse",
) -> str:
    spec_blocks: list[str] = []
    for idx, sp in enumerate(spectra):
        scan_num = sp["scan"]
        lvl = sp["level"]
        rt_val = sp.get("rt", float(idx + 1) * 0.1)
        rt_unit = sp.get("rt_unit", "minute")
        iit_val = sp.get("iit_ms")
        iit_unit = sp.get("iit_unit", "millisecond")
        res = sp.get("res")
        fstr = sp.get("filter_string", "")
        mzs = sp.get("mzs", [])
        ints = sp.get("ints", [])
        f64 = sp.get("float64", True)
        comp = sp.get("compress", True)
        corrupt_b64 = sp.get("corrupt_binary", False)

        mz_b64, mz_prec, mz_comp = _encode_array(mzs, float64=f64, compress=comp)
        in_b64, in_prec, in_comp = _encode_array(ints, float64=False, compress=comp)
        if corrupt_b64:
            mz_b64 = "NOT_VALID_ZLIB_PAYLOAD===="

        res_cv = f'<cvParam accession="MS:1000800" name="mass resolving power" value="{res}"/>' if res else ""
        iit_cv = (
            f'<cvParam accession="MS:1000927" name="ion injection time" value="{iit_val}" unitName="{iit_unit}"/>'
            if iit_val is not None
            else ""
        )
        flt_cv = f'<cvParam accession="MS:1000512" name="filter string" value="{fstr}"/>' if fstr else ""

        prec_xml = ""
        if lvl == 2:
            parent_scan = sp.get("parent_scan", 1)
            t_mz = sp.get("target_mz", 800.0)
            lo_off = sp.get("lower_offset", 1.0)
            hi_off = sp.get("upper_offset", 1.0)
            sel_mz = sp.get("selected_mz", t_mz)
            charge = sp.get("charge", 10)
            pint = sp.get("precursor_intensity", 1e6)
            act_acc = sp.get("act_acc", "MS:1000422")
            ce = sp.get("ce", 28.0)
            charge_cv = f'<cvParam accession="MS:1000041" name="charge state" value="{charge}"/>' if charge else ""
            prec_xml = f"""
          <precursorList count="1">
            <precursor spectrumRef="scan={parent_scan}">
              <isolationWindow>
                <cvParam accession="MS:1000827" name="isolation window target m/z" value="{t_mz}"/>
                <cvParam accession="MS:1000828" name="isolation window lower offset" value="{lo_off}"/>
                <cvParam accession="MS:1000829" name="isolation window upper offset" value="{hi_off}"/>
              </isolationWindow>
              <selectedIonList count="1">
                <selectedIon>
                  <cvParam accession="MS:1000744" name="selected ion m/z" value="{sel_mz}"/>
                  {charge_cv}
                  <cvParam accession="MS:1000042" name="peak intensity" value="{pint}"/>
                </selectedIon>
              </selectedIonList>
              <activation>
                <cvParam accession="{act_acc}" name="activation"/>
                <cvParam accession="MS:1000045" name="collision energy" value="{ce}"/>
              </activation>
            </precursor>
          </precursorList>"""

        spec_blocks.append(f"""
        <spectrum index="{idx}" id="scan={scan_num}" defaultArrayLength="{len(mzs)}">
          <cvParam accession="MS:1000511" name="ms level" value="{lvl}"/>
          {res_cv}
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="{rt_val}" unitName="{rt_unit}"/>
              {iit_cv}
              {flt_cv}
            </scan>
          </scanList>
          {prec_xml}
          <binaryDataArrayList count="2">
            <binaryDataArray>
              {mz_prec}
              {mz_comp}
              <cvParam accession="MS:1000514" name="m/z array"/>
              <binary>{mz_b64}</binary>
            </binaryDataArray>
            <binaryDataArray>
              {in_prec}
              {in_comp}
              <cvParam accession="MS:1000515" name="intensity array"/>
              <binary>{in_b64}</binary>
            </binaryDataArray>
          </binaryDataArrayList>
        </spectrum>""")

    joined = "\n".join(spec_blocks)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml">
  <instrumentConfigurationList count="1">
    <instrumentConfiguration id="IC1">
      <cvParam accession="{instrument_acc}" name="{instrument_name}"/>
    </instrumentConfiguration>
  </instrumentConfigurationList>
  <run id="test_run">
    <spectrumList count="{len(spectra)}">
      {joined}
    </spectrumList>
  </run>
</mzML>
"""


def _isotopic_comb(base_mz: float, charge: int, n_peaks: int = 5, intensity: float = 10000.0) -> tuple[list[float], list[float]]:
    step = 1.00235 / charge
    mzs = [round(base_mz + k * step, 6) for k in range(n_peaks)]
    ints = [intensity * (1.0 - 0.12 * abs(k - 2)) for k in range(n_peaks)]
    return mzs, ints


def test_ion_starvation_cohort_statistics_and_method_mismatch(tmp_path: Path) -> None:
    """Ion-starved ceiling MS2 scans vs well-filled identified scans + declared Max IT mismatch."""
    ms1_mzs, ms1_ints = _isotopic_comb(850.0, 12, n_peaks=6, intensity=50000.0)
    spectra: list[dict] = [
        {"scan": 1, "level": 1, "rt": 60.0, "rt_unit": "second", "iit_ms": 0.015, "iit_unit": "second", "res": 120000, "mzs": ms1_mzs, "ints": ms1_ints},
    ]
    msalign_blocks: list[str] = []
    prsm_rows: list[str] = []

    # 6 well-filled MS2 scans (IIT 12..22 ms < 50 ms ceiling) -> rich fragments -> identified
    for i in range(6):
        sc = 2 + i
        frag_mzs = [350.0 + 25.0 * k for k in range(18)] + [850.0]
        frag_ints = [4000.0] * 18 + [300.0]
        spectra.append({
            "scan": sc, "level": 2, "parent_scan": 1,
            "rt": 61.0 + i * 0.4, "rt_unit": "second",
            "iit_ms": 14.0 + i * 1.5,
            "filter_string": "FTMS + p NSI d Full ms2 850.00@hcd28.00 @r60000 [150.00-1800.00]",
            "target_mz": 850.2, "lower_offset": 1.0, "upper_offset": 1.0,
            "selected_mz": 850.0, "charge": 12, "precursor_intensity": 2.5e6,
            "mzs": frag_mzs, "ints": frag_ints, "compress": (i % 2 == 0), "float64": (i % 2 == 0),
        })
        peaks_txt = "\n".join(f"{1200.0 + 113.0 * k:.4f}\t5000\t2\t0.95" for k in range(30))
        msalign_blocks.append(
            f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={sc}\nPRECURSOR_MASS=10187.91\nPRECURSOR_CHARGE=12\nPRECURSOR_FEATURE_ID={i}\n{peaks_txt}\nEND IONS"
        )
        prsm_rows.append(
            f"sample_ms2.msalign\t{i}\t{i}\tHCD\t{sc}\t1.0\t30\t12\t10187.9100\t10187.9050\t{i}\t1e6\t{i}\t1e6\t0.99\t1.0\t1\tsp|P00001|PROT1\tdesc\t1\t90\t\tMAAAA\t-\tMAAAA\t-\t10187.9050\tNONE\t\t0\t-\t0\t\t-\t22\t20\t1e-18\t0.001\t0.001"
        )

    # 10 ion-starved MS2 scans hitting 50 ms ceiling (declared method claims 200 ms -> mismatch!)
    for j in range(10):
        sc = 20 + j
        sparse = j >= 5
        n_pk = 2 if sparse else 8
        frag_mzs = [600.0 + 15.0 * k for k in range(n_pk)]
        frag_ints = [250.0] * n_pk
        spectra.append({
            "scan": sc, "level": 2, "parent_scan": 1,
            "rt": 65.0 + j * 0.5, "rt_unit": "second",
            "iit_ms": 50.0,
            "filter_string": "FTMS + p NSI d Full ms2 850.00@hcd28.00 @r60000 [150.00-1800.00]",
            "target_mz": 850.2, "lower_offset": 1.0, "upper_offset": 1.0,
            "selected_mz": 850.0, "charge": 12, "precursor_intensity": 1.2e5,
            "mzs": frag_mzs, "ints": frag_ints,
        })
        spec_id = 6 + j
        peaks_txt = "\n".join(f"{1100.0 + 100.0 * k:.4f}\t300\t1\t0.50" for k in range(0 if sparse else 8))
        body = f"\n{peaks_txt}\n" if peaks_txt else "\n"
        msalign_blocks.append(
            f"BEGIN IONS\nSPECTRUM_ID={spec_id}\nSCANS={sc}\nPRECURSOR_MASS=10187.91\nPRECURSOR_CHARGE=12\nPRECURSOR_FEATURE_ID=99{body}END IONS"
        )

    # 1 spectrum with corrupted binary payload to verify graceful skip
    spectra.append({
        "scan": 99, "level": 1, "rt": 90.0, "rt_unit": "second",
        "iit_ms": 10.0, "res": 120000, "mzs": [500.0], "ints": [100.0], "corrupt_binary": True,
    })

    mzml_file = tmp_path / "sample.mzML"
    mzml_file.write_text(_build_mzml_xml(spectra), encoding="utf-8")
    (tmp_path / "sample_ms2.msalign").write_text("\n\n".join(msalign_blocks) + "\n", encoding="utf-8")

    prsm_header = (
        "********************** Parameters **********************\n"
        "Spectrum-level cutoff type:\tFDR\n"
        "Spectrum-level cutoff value:\t0.01\n"
        "********************** Parameters **********************\n"
        "Data file name\tPrsm ID\tSpectrum ID\tFragmentation\tScan(s)\tRetention time\t# Masses\tCharge\t"
        "Precursor mass\tAdjusted precursor mass\tProteoform ID\tProteoform intensity\tFeature ID\t"
        "Feature intensity\tFeature score\tFeature apex time\t# Protein hits\tProtein accession\t"
        "Protein description\tFirst residue\tLast residue\tSpecial amino acids\tDatabase protein sequence\t"
        "Previous amino acid\tProteoform\tNext amino acid\tProteoform mass\tProtein N-terminal form\t"
        "Fixed PTMs\t# Unexpected modifications\tUnexpected modifications\t# Variable PTMs\tVariable PTMs\t"
        "MIScore\t# Matched masses\t# Matched fragments\tE-value\tSpectrum-level Q-value\tProteoform-level Q-value\n"
    )
    (tmp_path / "sample_ms2_toppic_prsm.tsv").write_text(
        prsm_header + "\n".join(prsm_rows) + "\n", encoding="utf-8",
    )

    diag = diagnose_ms_acquisition(
        mzml_file,
        method_params={"ms2_max_it_ms": 200, "ms2_resolution": 60000, "isolation_width_mz": 2.0, "hcd_nce": 28},
    )
    assert isinstance(diag, MsAcquisitionDiagnosis)
    assert diag.error is None
    assert diag.instrument_profile["damaged_spectra_skipped"] == 1
    assert diag.instrument_profile["ms2_resolution_median"] == 60000.0
    assert diag.instrument_profile["ms1_iit_max_ms"] == pytest.approx(15.0, abs=0.01)

    # Declared 200 ms vs observed 50 ms hard plateau -> flagged mismatch!
    mismatches = diag.method_validation["mismatches"]
    assert any(m["parameter"] == "ms2_max_it_ms" for m in mismatches), mismatches

    # Mutually exclusive 3 cohorts: 6 identified, 5 unidentified_deconv, 5 empty_or_sparse
    assert diag.cohorts["counts"] == {
        "total_ms2": 16,
        "identified": 6,
        "unidentified_deconv": 5,
        "empty_or_sparse": 5,
        "unidentified_total": 10,
    }
    iit_comp = diag.cohorts["metric_comparisons"]["ion_injection_time_ms"]
    assert iit_comp["cliffs_delta"] == -1.0
    assert iit_comp["effect_magnitude"] == "large"
    assert iit_comp["p_value"] < 0.005

    ia = diag.axes["ion_accumulation"]
    assert ia["diagnosis"] == "ion_starvation"
    assert ia["metrics"]["ms2_ceiling_hit_rate"] == pytest.approx(10 / 16, abs=1e-3)
    assert ia["metrics"]["ceiling_id_rate"] == 0.0
    assert ia["metrics"]["non_ceiling_id_rate"] == 1.0
    assert any(r["axis"] == "ion_accumulation" for r in diag.next_injection_plan)
    assert any(r["axis"] == "ion_accumulation" for r in diag.software_remediations)


def test_narrow_isolation_window_envelope_clipping_and_under_fragmentation(tmp_path: Path) -> None:
    """24 kDa z=12 intact protein (~1.33 Th core envelope) isolated at 0.8 m/z + low NCE leaving >65% residual precursor."""
    # 24 kDa @ z=12 -> m/z ~ 2001.0; isotopic step = 0.0835 Th
    ms1_mzs, ms1_ints = _isotopic_comb(1000.0, 24, n_peaks=18, intensity=40000.0)
    spectra: list[dict] = [
        {"scan": 1, "level": 1, "rt": 1.0, "iit_ms": 20.0, "res": 120000, "mzs": ms1_mzs, "ints": ms1_ints},
    ]
    for i in range(6):
        # High unfragmented precursor around 1000.4 Th + charge-reduced ETD species at z=23 (1043.9 Th), almost no fragments
        ms2_mzs = [1000.2, 1000.4, 1043.8, 620.0, 710.0]
        ms2_ints = [45000.0, 35000.0, 20000.0, 2000.0, 1500.0]
        spectra.append({
            "scan": 2 + i, "level": 2, "parent_scan": 1, "rt": 1.05 + i * 0.02,
            "iit_ms": 35.0, "res": 60000,
            "target_mz": 1000.4, "lower_offset": 0.4, "upper_offset": 0.4,  # 0.8 m/z narrow window!
            "selected_mz": 1000.0, "charge": 24, "precursor_intensity": 9e5,
            "act_acc": "MS:1000433", "ce": 15.0,
            "mzs": ms2_mzs, "ints": ms2_ints,
        })

    mzml_file = tmp_path / "clipped_underfrag.mzML"
    mzml_file.write_text(_build_mzml_xml(spectra), encoding="utf-8")

    diag = diagnose_ms_acquisition(mzml_file)
    assert diag.axes["isolation_window"]["diagnosis"] == "envelope_clipping"
    assert diag.axes["isolation_window"]["metrics"]["pif_median"] == pytest.approx(1.0, abs=1e-3)
    assert diag.axes["fragmentation_energy"]["diagnosis"] == "under_fragmentation"
    assert diag.axes["fragmentation_energy"]["metrics"]["residual_precursor_ratio_median"] > 0.80


def test_chimeric_isolation_over_fragmentation_calibration_drift_and_ce_exclusion(tmp_path: Path) -> None:
    """Simultaneously exercises chimeric low-PIF isolation, over-fragmentation, calibration drift + low R, and CE DE mismatch."""
    # Target precursor at 750.0 (z=10 -> step 0.1002), plus strong co-isolated contaminant peaks inside [748.5, 751.5]
    target_mzs, target_ints = _isotopic_comb(750.0, 10, n_peaks=4, intensity=5000.0)
    contam_mzs = [749.15, 749.45, 750.55, 750.85, 751.25]
    contam_ints = [35000.0, 40000.0, 30000.0, 25000.0, 20000.0]
    paired = sorted(zip(target_mzs + contam_mzs, target_ints + contam_ints))
    ms1_mzs = [p[0] for p in paired]
    ms1_ints = [p[1] for p in paired]

    spectra: list[dict] = [
        {"scan": 1, "level": 1, "rt": 5.0, "iit_ms": 10.0, "res": 30000, "mzs": ms1_mzs, "ints": ms1_ints},
    ]
    for i in range(6):
        # Over-fragmented MS2: zero residual precursor around 750, huge <300 m/z internal ions vs tiny >500 m/z
        ms2_mzs = [120.1, 147.1, 175.1, 201.1, 245.2, 560.3, 640.4]
        ms2_ints = [30000.0, 28000.0, 25000.0, 22000.0, 18000.0, 1200.0, 900.0]
        spectra.append({
            "scan": 2 + i, "level": 2, "parent_scan": 1, "rt": 5.02 + i * 0.01,
            "iit_ms": 25.0, "res": 15000,
            "target_mz": 750.0, "lower_offset": 1.5, "upper_offset": 1.5,
            "selected_mz": 750.0, "charge": 10, "precursor_intensity": 5e5,
            "ce": 48.0, "mzs": ms2_mzs, "ints": ms2_ints,
        })
    spectra.append({"scan": 10, "level": 1, "rt": 5.10, "iit_ms": 10.0, "res": 30000, "mzs": ms1_mzs, "ints": ms1_ints})

    mzml_file = tmp_path / "ce_chimeric.mzML"
    mzml_file.write_text(_build_mzml_xml(spectra), encoding="utf-8")

    # Sharp CE peaks (span ~ 8 seconds = 0.133 min) in *_ms1.feature
    ms1_feat_lines = ["Feature_ID\tMass\tIntensity\tMin_time\tMax_time\tApex_time"]
    for fid in range(8):
        ms1_feat_lines.append(f"{fid}\t7490.0\t{1e7 - fid * 5e5}\t5.00\t5.13\t5.05")
    (tmp_path / "ce_chimeric_ms1.feature").write_text("\n".join(ms1_feat_lines) + "\n", encoding="utf-8")

    # Bottom-Up sample-specific PSM table with systematic +11.5 ppm drift
    psm_lines = ["Spectrum\tScan\tProtein\tCalibrated Observed Mass\tMass Error (ppm)\tQ-value"]
    for i in range(4):
        psm_lines.append(f"ce_chimeric.000{2+i}.000{2+i}.10\t{2+i}\tsp|P12345|TEST\t7490.08\t11.5\t0.002")
    (tmp_path / "ce_chimeric_psm.tsv").write_text("\n".join(psm_lines) + "\n", encoding="utf-8")

    diag = diagnose_ms_acquisition(
        mzml_file,
        method_params={"separation_mode": "CE", "dynamic_exclusion_s": 45},
    )
    assert diag.workflow_mode == "bottom_up"
    assert diag.axes["isolation_window"]["diagnosis"] == "co_isolation_chimericity"
    assert diag.axes["isolation_window"]["metrics"]["pif_median"] < 0.25
    assert diag.axes["fragmentation_energy"]["diagnosis"] == "over_fragmentation"
    assert diag.axes["resolution_and_calibration"]["diagnosis"] == "both_resolution_and_calibration"
    assert diag.axes["resolution_and_calibration"]["metrics"]["mass_error_ppm_median"] == pytest.approx(11.5, abs=0.01)
    assert diag.axes["dynamic_exclusion_and_sampling"]["diagnosis"] == "exclusion_longer_than_peak_width"


def _assert_axes_mechanism_and_evidence(axes: dict) -> None:
    assert len(axes) == 5
    for axis in axes.values():
        assert isinstance(axis.get("mechanism"), str) and axis["mechanism"].strip()
        assert "kDa" not in axis["mechanism"]
        evidence = axis.get("evidence")
        assert isinstance(evidence, list) and evidence
        assert all(field in axis["metrics"] for field in evidence)


def test_skill_cli_generates_json_md_html_and_works_in_isolated_sandbox(tmp_path: Path) -> None:
    """Verify isolated CLI emits JSON stdout and generates JSON, MD, and HTML by default."""
    ms1_mzs, ms1_ints = _isotopic_comb(700.0, 10, n_peaks=5, intensity=20000.0)
    spectra = [
        {"scan": 1, "level": 1, "rt": 1.0, "iit_ms": 12.0, "res": 120000, "mzs": ms1_mzs, "ints": ms1_ints},
        {"scan": 2, "level": 2, "parent_scan": 1, "rt": 1.02, "iit_ms": 40.0, "res": 60000, "target_mz": 700.2, "selected_mz": 700.0, "charge": 10, "mzs": [350.0, 520.0, 610.0, 700.0, 820.0], "ints": [2000.0, 3500.0, 4000.0, 500.0, 2500.0]},
        {"scan": 3, "level": 2, "parent_scan": 1, "rt": 1.04, "iit_ms": 42.0, "res": 60000, "target_mz": 700.2, "selected_mz": 700.0, "charge": 10, "mzs": [360.0, 540.0], "ints": [800.0, 900.0]},
    ]
    mzml_file = tmp_path / "mini.mzML"
    mzml_file.write_text(_build_mzml_xml(spectra), encoding="utf-8")

    skills_root = Path(__file__).resolve().parents[3] / "topdown_agent/skills"
    iso_skills = tmp_path / "isolated_skills"
    shutil.copytree(skills_root / "_scriptkit", iso_skills / "_scriptkit")
    shutil.copytree(skills_root / "ms-parameter-diagnosis/scripts", iso_skills / "ms-parameter-diagnosis/scripts")
    isolated_script = iso_skills / "ms-parameter-diagnosis/scripts/diagnose_ms_acquisition.py"
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}

    out_iso = tmp_path / "out_iso"
    res1 = subprocess.run(
        [sys.executable, str(isolated_script), "--mzml", str(mzml_file), "--out-dir", str(out_iso), "--method", '{"ms2_max_it_ms": 50}'],
        env=env, cwd=str(tmp_path), capture_output=True, text=True, check=True,
    )
    envelope = json.loads(res1.stdout)
    assert envelope["ok"] is True
    expected_html = out_iso / "ms_diagnosis_report.html"
    assert envelope["data"]["html_report"] == str(expected_html)
    assert expected_html.is_file()

    diag_json = json.loads((out_iso / "ms_diagnosis.json").read_text(encoding="utf-8"))
    _assert_axes_mechanism_and_evidence(diag_json["axes"])
    md_doc = (out_iso / "ms_diagnosis_report.md").read_text(encoding="utf-8")
    assert "Layer B" in md_doc and "Layer A" in md_doc
    html_doc = expected_html.read_text(encoding="utf-8")
    assert html_doc.count("<svg") == 4
    assert "https://" not in html_doc and "http://" not in html_doc and "window.print" not in html_doc

    out_no_html = tmp_path / "out_no_html"
    res2 = subprocess.run(
        [sys.executable, str(isolated_script), "--mzml", str(mzml_file), "--out-dir", str(out_no_html), "--no-html"],
        env=env, cwd=str(tmp_path), capture_output=True, text=True, check=True,
    )
    env2 = json.loads(res2.stdout)
    assert env2["ok"] is True and env2["data"]["html_report"] is None
    assert not (out_no_html / "ms_diagnosis_report.html").exists()
    assert (out_no_html / "ms_diagnosis.json").is_file() and (out_no_html / "ms_diagnosis_report.md").is_file()


def test_etd_charge_reduced_residual_precursor_and_32bit_raw_arrays(tmp_path: Path) -> None:
    """Verify 32-bit uncompressed arrays + ETD charge-reduced species residual precursor tracking + corrupt graceful fallback."""
    # z=10 precursor at m/z 800.0 -> [M+10H]10+, so charge-reduced [M+10H]9+ is near 800*10/9 = 888.89, [M+10H]8+ near 1000.0
    ms1_mzs, ms1_ints = _isotopic_comb(800.0, 10, n_peaks=5, intensity=15000.0)
    spectra = [
        {"scan": 1, "level": 1, "rt": 60.0, "rt_unit": "second", "iit_ms": 0.02, "iit_unit": "second", "float64": False, "compress": False, "filter_string": "FTMS + p NSI Full ms @r120000 [350.00-2000.00]", "mzs": ms1_mzs, "ints": ms1_ints},
        # Scan 2: ETD with strong charge-reduced [M+10H]9+ (888.89) and [M+10H]8+ (1000.0) -> high residual precursor -> under_fragmentation
        {"scan": 2, "level": 2, "parent_scan": 1, "rt": 61.5, "rt_unit": "second", "iit_ms": 55.0, "float64": False, "compress": False, "act_acc": "MS:1000598", "filter_string": "FTMS + c NSI d Full ms2 800.0000@etd15.00 @r60000 [150.00-2000.00]", "target_mz": 800.2, "selected_mz": 800.0, "charge": 10, "mzs": [410.0, 620.0, 800.1, 888.9, 1000.0], "ints": [1000.0, 1200.0, 25000.0, 35000.0, 20000.0]},
        # Scan 3: corrupt binary payload handled gracefully without crashing
        {"scan": 3, "level": 2, "parent_scan": 1, "rt": 63.0, "rt_unit": "second", "iit_ms": 55.0, "corrupt_binary": True, "act_acc": "MS:1000598", "target_mz": 800.2, "selected_mz": 800.0, "charge": 10, "mzs": [500.0], "ints": [1000.0]},
    ]
    mzml_file = tmp_path / "etd_raw32.mzML"
    mzml_file.write_text(_build_mzml_xml(spectra), encoding="utf-8")

    diag = diagnose_ms_acquisition(mzml_file)
    assert diag.error is None
    assert diag.instrument_profile["activation_methods"] == {"ETD": 2}
    assert diag.instrument_profile["ms1_resolution_median"] == 120000.0
    assert diag.instrument_profile["ms2_resolution_median"] == 60000.0
    assert diag.instrument_profile["damaged_spectra_skipped"] == 1
    # Scan 1 IIT 0.02 second -> normalized to 20.0 ms
    assert diag.axes["ion_accumulation"]["metrics"]["ms1_iit_ms_quantiles"]["median"] == pytest.approx(20.0, abs=0.01)
    # Charge-reduced species at 888.9 and 1000.0 counted toward ETD residual precursor (> 0.90)
    assert diag.axes["fragmentation_energy"]["metrics"]["residual_precursor_ratio_median"] > 0.90
    assert diag.axes["fragmentation_energy"]["diagnosis"] == "under_fragmentation"


def test_skill_card_documents_not_applicable_cases() -> None:
    card = (Path(__file__).resolve().parents[3] / "topdown_agent/skills/ms-parameter-diagnosis/SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "## 何时使用" in card
    assert "不适用" in card.split("## 何时使用", 1)[1].split("## ", 1)[0]
    assert "默认同时生成" in card and "ms_diagnosis_report.html" in card
    assert "--no-html" in card
    assert "create_artifact" in card and "优先" in card


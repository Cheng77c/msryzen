"""Per-suite tests split from tests/service/test_identification_rate.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_identification_rate import _toppic


def test_toppic_default_run_is_an_evalue_cut_and_never_called_fdr(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000)                      # fixture: EVALUE 0.01; 14 / 2000 = 0.7 %
    assert f["identifications"]["scope"] == "evalue_cutoff" and f["identifications"]["evalue"] == 0.01
    r = f["identification_rate"]
    assert (r["identified"], r["searched"], r["evalue"]) == (14, 2000, 0.01)
    assert "fdr" not in r and r["low"] is True
    assert "E 值 ≤ 0.01" in r["note"] and "FDR" not in r["note"] and "FDR" not in r["basis"]
    for words in ("鉴定率异常低", "蛋白库与样品物种不符", "质量误差或酶切设置", "核对蛋白库来源",
                  "富集样品、开放搜索或 labile 修饰搜索"):
        assert words in r["note"]

def test_toppic_fdr_cut_with_decoys_is_an_fdr_rate(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "0.05"))
    assert f["identifications"]["scope"] == "fdr_filtered" and f["identifications"]["fdr"] == 0.05
    r = f["identification_rate"]
    assert r["fdr"] == 0.05 and "5% FDR 下" in r["note"]

def test_toppic_fdr_without_a_decoy_search_is_no_rate(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, cut=("FDR", "0.01"), search="TARGET")
    assert "scope" not in f["identifications"] and "identification_rate" not in f

def test_the_preamble_decides_not_the_params(tmp_path: Path) -> None:
    f = _toppic(tmp_path, spectra=2000, params={"spectrum_cutoff_type": "FDR"})
    assert f["identifications"]["scope"] == "evalue_cutoff"

def test_toppic_ordinary_rate_carries_no_note(tmp_path: Path) -> None:
    r = _toppic(tmp_path, spectra=100)["identification_rate"]  # 14 %
    assert r["low"] is False and "note" not in r

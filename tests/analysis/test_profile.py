from __future__ import annotations

from topdown_agent.analysis._profile import detect_ptm_mode_from_params


def test_no_ptm_when_mod_file_absent() -> None:
    assert detect_ptm_mode_from_params({}) == "no_ptm"
    assert detect_ptm_mode_from_params({"num_shift": 1}) == "no_ptm"
    assert detect_ptm_mode_from_params({"num_shift": 2}) == "no_ptm"   # no mod file wins


def test_no_ptm_when_mod_file_empty_string() -> None:
    assert detect_ptm_mode_from_params({"mod_file_name": ""}) == "no_ptm"
    assert detect_ptm_mode_from_params({"mod_file_name": "   "}) == "no_ptm"


def test_ptm_light_when_mod_file_and_num_shift_le_1() -> None:
    assert detect_ptm_mode_from_params({"mod_file_name": "/x/mods.txt"}) == "ptm_light"
    assert detect_ptm_mode_from_params({"mod_file_name": "mods.txt", "num_shift": 0}) == "ptm_light"
    assert detect_ptm_mode_from_params({"mod_file_name": "mods.txt", "num_shift": 1}) == "ptm_light"


def test_ptm_heavy_when_mod_file_and_num_shift_ge_2() -> None:
    assert detect_ptm_mode_from_params({"mod_file_name": "mods.txt", "num_shift": 2}) == "ptm_heavy"
    assert detect_ptm_mode_from_params({"mod_file_name": "mods.txt", "num_shift": 5}) == "ptm_heavy"


from pathlib import Path
from topdown_agent.analysis._profile import detect_instrument_class_from_mzml

_FIX = Path(__file__).parent / "fixtures"


def test_instrument_class_orbitrap() -> None:
    assert detect_instrument_class_from_mzml(str(_FIX / "orbitrap.mzML")) == "orbitrap"


def test_instrument_class_qtof() -> None:
    assert detect_instrument_class_from_mzml(str(_FIX / "qtof.mzML")) == "qtof"


def test_instrument_class_unknown() -> None:
    assert detect_instrument_class_from_mzml(str(_FIX / "unknown_instrument.mzML")) == "unknown"


def test_instrument_class_nonexistent_path() -> None:
    assert detect_instrument_class_from_mzml("/no/such/path.mzML") == "unknown"


from topdown_agent.analysis._profile import resolve_sibling_mzml_instrument


def test_sibling_mzml_found(tmp_path: Path) -> None:
    # copy the orbitrap fixture next to a fake ms2.feature
    mzml = tmp_path / "run1.mzML"
    mzml.write_bytes((_FIX / "orbitrap.mzML").read_bytes())
    feat = tmp_path / "run1_ms2.feature"
    feat.write_text("Spec_ID\tFraction_feature_score\n1\t0.9\n", encoding="utf-8")
    assert resolve_sibling_mzml_instrument(str(feat)) == "orbitrap"


def test_sibling_mzml_missing(tmp_path: Path) -> None:
    feat = tmp_path / "lonely_ms2.feature"
    feat.write_text("Spec_ID\n1\n", encoding="utf-8")
    assert resolve_sibling_mzml_instrument(str(feat)) == "unknown"


def test_sibling_mzml_from_msalign_suffix(tmp_path: Path) -> None:
    mzml = tmp_path / "run2.mzML"
    mzml.write_bytes((_FIX / "qtof.mzML").read_bytes())
    msa = tmp_path / "run2_ms2.msalign"
    msa.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    assert resolve_sibling_mzml_instrument(str(msa)) == "qtof"

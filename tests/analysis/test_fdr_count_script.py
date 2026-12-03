"""fdr_count.py: deterministic target-decoy FDR filtering and counting (result-analysis skill script).

Hand-built samples; the offline judge script (bu_protein_count.py) is used as a behavioural reference when present.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "topdown_agent" / "skills" / "result-analysis" / "scripts" / "fdr_count.py"
_JUDGE = Path("/share/jubao/c2-logs/exec/demo-mini/tools/bu_protein_count.py")
_REAL_PIN = _ROOT / "tests" / "data" / "micro" / "bu-dda" / "pxd000001.pin"

_spec = importlib.util.spec_from_file_location("fdr_count", _SCRIPT)
fc = importlib.util.module_from_spec(_spec)
sys.modules["fdr_count"] = fc
_spec.loader.exec_module(fc)

# best hit per spectrum, score higher = better: (spectrum, score, is_decoy)
_BEST = [("s1", 10, 0), ("s2", 9, 0), ("s3", 8, 0), ("s4", 7.5, 1), ("s5", 7, 0), ("s6", 6, 0), ("s7", 5, 1), ("s8", 4, 0)]
# hand-computed with +1: FDR = .5? see test_hand_computed_q_values
_Q_PLUS1 = [1 / 3, 1 / 3, 1 / 3, 0.4, 0.4, 0.4, 0.5, 0.5]
_Q_PLAIN = [0, 0, 0, 0.2, 0.2, 0.2, 1 / 3, 1 / 3]


def _rows(five_candidates: bool = True, sign: int = 1, decoy_style: str = "all"):
    """One best row + 4 worse rows per spectrum (5 rows each); worse rows never beat the spectrum's own best."""
    rows = []
    for sid, sc, dec in _BEST:
        n = 5 if five_candidates else 1
        for rank in range(n):
            d = dec if rank == 0 else (rank % 2)  # worse candidates: alternate target/decoy
            score = (sc - 0.1 * rank) * sign
            rows.append({
                "file": "a.mzML", "scan": sid, "rank": rank + 1, "score": score,
                "label": "-1" if d else "1",
                "protein": ("rev_P_" if d else "P_") + sid + (";rev_X" if rank == 3 and not d else ""),
                "peptide": f"PEP{sid}{rank}",
            })
    return rows


def _write(tmp_path, rows, name="in.tsv", sep="\t"):
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, sep=sep, index=False)
    return str(p)


def _count(args: list[str]):
    ns = fc.build_parser().parse_args(["count"] + args)
    return fc.run_count(ns)


_BASE = ["--spectrum-col", "file,scan", "--score-col", "score", "--peptide-col", "peptide", "--protein-col", "protein"]


def test_five_candidates_per_spectrum_are_reduced_to_the_best_one(tmp_path) -> None:
    p = _write(tmp_path, _rows())
    res = _count([p] + _BASE + ["--fdr", "0.4"])
    t = res["totals"]
    assert t["rows_before_dedup"] == 40 and t["spectra_after_dedup"] == 8
    assert (t["targets"], t["decoys"]) == (6, 2)
    assert t["psm_pass"] == 5  # s1 s2 s3 s5 s6; q <= 0.4 boundary inclusive
    assert t["unique_peptides"] == 5 and t["proteins"] == 5
    # the same table without the best-hit step would give a different (wrong) answer
    all_rows = pd.read_csv(p, sep="\t")
    assert len(all_rows) != t["spectra_after_dedup"]


def test_hand_computed_q_values_with_and_without_plus_one() -> None:
    best = pd.DataFrame({"_score": [s for _, s, _ in _BEST], "_decoy": [bool(d) for _, _, d in _BEST]})
    assert np.allclose(fc.add_qvalues(best, True, True)["q_value"], _Q_PLUS1)
    assert np.allclose(fc.add_qvalues(best, True, False)["q_value"], _Q_PLAIN)


def test_q_values_are_monotone_bounded_and_boundary_inclusive() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 200
        df = pd.DataFrame({"_score": rng.normal(size=n), "_decoy": rng.random(n) < 0.5})
        for hb in (True, False):
            q = fc.add_qvalues(df, hb, True)
            assert (np.diff(q["q_value"].to_numpy()) >= -1e-15).all()  # non-decreasing as the score worsens
            assert q["q_value"].between(0, 1).all()
    # q = 1 cap: all decoys -> still <= 1
    q = fc.add_qvalues(pd.DataFrame({"_score": [3, 2, 1], "_decoy": [True, True, True]}), True, True)
    assert (q["q_value"] == 1.0).all()


@pytest.mark.parametrize("fdr,expected", [("0.4", 5), ("0.39", 3), ("0.3333", 0), ("0.34", 3)])
def test_threshold_edges(tmp_path, fdr, expected) -> None:
    res = _count([_write(tmp_path, _rows())] + _BASE + ["--fdr", fdr])
    assert res["totals"]["psm_pass"] == expected


def test_plain_formula_option(tmp_path) -> None:
    res = _count([_write(tmp_path, _rows())] + _BASE + ["--fdr", "0.2", "--no-plus-one"])
    assert res["totals"]["psm_pass"] == 5


@pytest.mark.parametrize("sign,direction", [(1, "higher"), (-1, "lower")])
def test_both_score_directions_agree(tmp_path, sign, direction) -> None:
    res = _count([_write(tmp_path, _rows(sign=sign))] + _BASE + ["--score-direction", direction, "--fdr", "0.4"])
    assert res["totals"]["psm_pass"] == 5 and res["totals"]["spectra_after_dedup"] == 8


def test_wrong_direction_changes_the_answer(tmp_path) -> None:
    try:
        res = _count([_write(tmp_path, _rows())] + _BASE + ["--score-direction", "lower", "--fdr", "0.4"])
    except fc.FdrError:  # the worst candidates are all targets: no decoy survives, also a loud failure
        return
    assert res["totals"]["psm_pass"] != 5


def test_three_decoy_rules_agree(tmp_path) -> None:
    p = _write(tmp_path, _rows())
    by_prefix = _count([p] + _BASE + ["--fdr", "0.4"])
    by_label = _count([p] + _BASE + ["--decoy-col", "label", "--decoy-values", "-1", "--fdr", "0.4"])
    by_regex = _count([p] + _BASE + ["--decoy-regex", r"^rev_", "--fdr", "0.4"])
    for r in (by_label, by_regex):
        assert (r["totals"]["decoys"], r["totals"]["psm_pass"]) == (by_prefix["totals"]["decoys"], 5)
    assert by_prefix["decoy_rule"]["kind"] == "prefix" and "rev_" in by_prefix["decoy_rule"]["prefixes"]
    assert by_label["decoy_rule"]["kind"] == "label" and by_regex["decoy_rule"]["kind"] == "regex"


def test_a_row_is_decoy_only_if_all_its_proteins_are() -> None:
    df = pd.DataFrame({"protein": ["rev_A;rev_B", "rev_A;P1", "P1;P2", ""]})
    m = fc.is_decoy_mask(df, {"kind": "prefix", "column": "protein", "prefixes": ["rev_"]}, ";")
    assert m.tolist() == [True, False, False, False]


def test_no_decoys_is_a_clear_error(tmp_path, capsys) -> None:
    rows = [r for r in _rows() if r["label"] == "1" and not r["protein"].startswith("rev_")]
    rows = [dict(r, protein="P_" + r["scan"]) for r in rows]
    p = _write(tmp_path, rows)
    assert fc.main(["count", p] + _BASE) == 1
    captured = capsys.readouterr()
    assert not captured.err
    error = json.loads(captured.out)
    assert error["ok"] is False and error["error_code"] == "NO_DECOYS"
    assert "no decoy hits" in error["message"] and "impossible" in error["message"]


def test_decoy_outnumbering_targets_warns(tmp_path) -> None:
    rows = [dict(r, label="-1", protein="rev_" + r["scan"]) if i % 5 else r for i, r in enumerate(_rows(False))]
    rows = [dict(r, protein="rev_" + r["scan"]) for r in rows[:6]] + rows[6:]
    res = _count([_write(tmp_path, rows)] + _BASE)
    assert any("outnumber" in w for w in res["warnings"])


def test_missing_column_lists_available_columns(tmp_path, capsys) -> None:
    p = _write(tmp_path, _rows())
    assert fc.main(["count", p, "--spectrum-col", "file,scan_nr", "--score-col", "score", "--protein-col", "protein"]) == 1
    captured = capsys.readouterr()
    assert not captured.err
    error = json.loads(captured.out)
    assert error["ok"] is False and error["error_code"] == "COLUMN_NOT_FOUND"
    assert error["field"] == "scan_nr" and "Available columns" in error["message"] and "peptide" in error["message"]


def test_non_numeric_score_is_rejected(tmp_path, capsys) -> None:
    rows = _rows()
    rows[3]["score"] = "n/a"
    assert fc.main(["count", _write(tmp_path, rows)] + _BASE) == 1
    captured = capsys.readouterr()
    assert not captured.err
    error = json.loads(captured.out)
    assert error["ok"] is False and error["error_code"] == "UNSUPPORTED_FORMAT"
    assert "non-numeric" in error["message"]


def test_files_do_not_collide_on_scan_numbers_and_scope(tmp_path) -> None:
    a = _write(tmp_path, _rows(False), "a.tsv")
    b = _write(tmp_path, _rows(False), "b.tsv")
    per = _count([a, b] + _BASE + ["--fdr", "0.4"])
    assert per["totals"]["spectra_after_dedup"] == 16 and per["totals"]["psm_pass"] == 10
    assert per["totals"]["unique_peptides"] == 5 and per["totals"]["proteins"] == 5  # union over files
    pooled = _count([a, b] + _BASE + ["--fdr", "0.4", "--scope", "pooled"])
    assert pooled["fdr_scope"] == "pooled" and pooled["totals"]["spectra_after_dedup"] == 16


def test_csv_pin_and_inspect_and_outputs(tmp_path, capsys, monkeypatch) -> None:
    csv = _write(tmp_path, _rows(), "x.csv", sep=",")
    assert fc.main(["inspect", csv, "--rows", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and "[3] score" in out["data"]["preview"] and "first 2 rows" in out["data"]["preview"]
    monkeypatch.chdir(tmp_path)
    pj, pp = tmp_path / "r.json", tmp_path / "psm.tsv"
    assert fc.main(["count", csv] + _BASE + ["--fdr", "0.4", "--json", pj.name, "--psm-out", pp.name]) == 0
    printed = json.loads(capsys.readouterr().out)
    js = json.loads(pj.read_text())
    assert printed["ok"] is True and printed["data"] == js
    totals = printed["data"]["totals"]
    assert (totals["rows_before_dedup"], totals["spectra_after_dedup"]) == (40, 8)
    assert "decoy_rule" in printed["data"] and "q_value" in printed["data"]
    assert js["totals"]["psm_pass"] == 5 and js["best_hit_per_spectrum"] is True
    psm = pd.read_csv(pp, sep="\t")
    assert len(psm) == 5 and "q_value" in psm.columns and psm["q_value"].max() <= 0.4 + 1e-12


def test_pin_tail_proteins_and_default_label(tmp_path) -> None:
    pin = tmp_path / "c.pin"
    lines = ["SpecId\tLabel\tScanNr\tlnExpect\tPeptide\tProteins"]
    data = [(1, 10, 0, "A"), (2, 9, 0, "B"), (3, 8, 0, "C"), (4, 7.5, 1, "D"), (5, 7, 0, "E"), (6, 6, 0, "F"), (7, 5, 1, "G"), (8, 4, 0, "H")]
    for scan, sc, dec, nm in data:
        for k in range(5):  # five ranked rows per scan
            d = dec if k == 0 else 0
            prot = "\t".join((["rev_" + nm] if d else ["P_" + nm, "Q_" + nm]))
            lines.append(f"x_{scan}_{k}\t{-1 if d else 1}\t{scan}\t{-(sc - 0.1 * k)}\tK.{nm}{k}.A\t{prot}")
    pin.write_text("\n".join(lines) + "\n")
    res = _count([str(pin), "--spectrum-col", "ScanNr", "--score-col", "lnExpect", "--score-direction", "lower", "--fdr", "0.4"])
    assert res["decoy_rule"]["note"] == "pin default"
    t = res["totals"]
    assert (t["rows_before_dedup"], t["spectra_after_dedup"], t["psm_pass"]) == (40, 8, 5)
    assert t["proteins"] == 10  # two proteins per passing PSM, "all" rule; no inference
    first = _count([str(pin), "--spectrum-col", "ScanNr", "--score-col", "lnExpect", "--score-direction", "lower", "--fdr", "0.4",
                    "--protein-rule", "first"])
    assert first["totals"]["proteins"] == 5


@pytest.mark.skipif(not _JUDGE.is_file(), reason="offline judge script not on this machine")
def test_psm_level_parity_with_the_judge_script(tmp_path) -> None:
    jspec = importlib.util.spec_from_file_location("judge", _JUDGE)
    judge = importlib.util.module_from_spec(jspec)
    jspec.loader.exec_module(judge)
    rng = np.random.default_rng(7)
    lines = ["SpecId\tLabel\tScanNr\tlnExpect\tPeptide\tProteins"]
    for scan in range(1, 301):
        for k in range(5):
            dec = bool(rng.random() < (0.1 if k == 0 else 0.5))
            ln = float(rng.normal((-6 if not dec else -1) if k == 0 else 0, 1.5))
            prot = f"rev_sp|R{scan}{k}|X" if dec else f"sp|T{scan % 120}|X_HUMAN"
            lines.append(f"s_{scan}_{k}\t{-1 if dec else 1}\t{scan}\t{ln}\tK.PEP{scan % 200}{k % 2}.A\t{prot}")
    pin = tmp_path / "j.pin"
    pin.write_text("\n".join(lines) + "\n")
    items = judge.fdr_keep(judge.parse_comet_pin(str(pin)))
    res = _count([str(pin), "--spectrum-col", "ScanNr", "--score-col", "lnExpect", "--score-direction", "lower", "--accession"])
    assert res["totals"]["psm_pass"] == len(items) > 0
    assert res["totals"]["unique_peptides"] == len({x[2] for x in items})
    judge_prots = {judge.acc(p) for x in items for p in x[3] if p and not p.startswith("rev_")}
    assert res["totals"]["proteins"] == len(judge_prots)


@pytest.mark.skipif(not _JUDGE.is_file(), reason="offline judge script not on this machine")
def test_real_pin_sample_matches_the_judge_script(tmp_path) -> None:
    """Real search output (one ranked row per scan): same PSM and peptide counts as the judge script."""
    jspec = importlib.util.spec_from_file_location("judge", _JUDGE)
    judge = importlib.util.module_from_spec(jspec)
    jspec.loader.exec_module(judge)
    pin = tmp_path / "real.pin"
    pin.write_text(_REAL_PIN.read_text().replace("log10_evalue", "lnExpect", 1))
    items = judge.fdr_keep(judge.parse_comet_pin(str(pin)))
    res = _count([str(_REAL_PIN), "--spectrum-col", "ScanNr", "--score-col", "log10_evalue", "--score-direction", "lower"])
    assert res["totals"]["psm_pass"] == len(items) > 0
    assert res["totals"]["unique_peptides"] == len({x[2] for x in items})
    judge_prots = {p.rstrip(";") for x in items for p in x[3] if p and not p.startswith("rev_")}
    assert res["totals"]["proteins"] == len(judge_prots)


def test_help_runs_without_error() -> None:
    for argv in (["--help"], ["count", "--help"], ["inspect", "--help"]):
        r = subprocess.run([sys.executable, str(_SCRIPT)] + argv, capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1"})
        assert r.returncode == 0 and "usage" in r.stdout.lower()

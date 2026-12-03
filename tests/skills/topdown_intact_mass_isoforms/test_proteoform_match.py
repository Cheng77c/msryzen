"""The intact-mass proteoform matcher shipped with the topdown-intact-mass-isoforms skill."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[3] / "topdown_agent" / "skills"
          / "topdown-intact-mass-isoforms" / "scripts" / "proteoform_match.py")
spec = importlib.util.spec_from_file_location("proteoform_match", SCRIPT)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

SEQ_A = "MSDEEVEHVEEEYEEEEKAQREEAAS"   # gene GENA
SEQ_B = "MAPKKAKKRAGGANSNVFSMFEQTQ"    # gene GENB


def _mono(seq: str) -> float:
    return sum(pm.MONO[c] for c in seq) + pm.WATER["mono"]


def _write(tmp: Path, rows: list[tuple[float, float]], name: str, header=("MonoisotopicMass", "SumIntensity")):
    path = tmp / name
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["FeatureIndex", *header])
        for i, (m, v) in enumerate(rows):
            w.writerow([i, m, v])
    return str(path)


def _run(tmp: Path, features: list[str], *extra: str) -> list[dict]:
    fasta = tmp / "db.fasta"
    fasta.write_text(f">sp|P1|A_HUMAN Protein A OS=Homo sapiens GN=GENA\n{SEQ_A}\n"
                     f">sp|P2|B_HUMAN Protein B OS=Homo sapiens GN=GENB\n{SEQ_B}\n"
                     f">rev_sp|P1|A_HUMAN decoy GN=GENA\n{SEQ_A[::-1]}\n")
    out, summary = tmp / "m.tsv", tmp / "s.tsv"
    assert pm.main(["--fasta", str(fasta), "--genes", "gena,GENB", "--features", *features,
                    "--out", str(out), "--summary", str(summary), *extra]) == 0
    return list(csv.DictReader(summary.open(), delimiter="\t"))


def test_met_removal_acetyl_and_phospho_are_assigned(tmp_path):
    processed = _mono(SEQ_A) - pm.MONO["M"] + 42.010565                  # -Met, N-acetyl
    feats = _write(tmp_path, [(processed, 300.0),
                              (processed + 79.966331 + 1.003355, 100.0),  # +1 phospho, off by one peak
                              (_mono(SEQ_B), 50.0),
                              (processed + 500.0, 999.0)], "s1.tsv")
    rows = {(r["gene"], r["form"]): r for r in _run(tmp_path, [feats])}
    assert set(rows) == {("GENA", "-Met,N-acetyl"), ("GENA", "-Met,N-acetyl,1xPhospho"),
                         ("GENB", "unmodified")}
    assert float(rows[("GENA", "-Met,N-acetyl")]["share_of_gene"]) == 0.75
    assert float(rows[("GENA", "-Met,N-acetyl")]["phospho_share_of_entry"]) == 0.25


def test_isotope_errors_zero_rejects_the_off_by_one_peak(tmp_path):
    processed = _mono(SEQ_A) - pm.MONO["M"] + 42.010565
    feats = _write(tmp_path, [(processed + 1.003355, 100.0)], "s1.tsv")
    assert _run(tmp_path, [feats], "--isotope-errors", "0") == []


def test_promex_columns_and_samples_kept_apart(tmp_path):
    a = _write(tmp_path, [(_mono(SEQ_B), 10.0)], "x.ms1ft", header=("MonoMass", "Abundance"))
    b = _write(tmp_path, [(_mono(SEQ_B), 30.0)], "y.ms1ft", header=("MonoMass", "Abundance"))
    rows = _run(tmp_path, [a, b])
    assert [(r["sample"], float(r["intensity"])) for r in rows] == [("x.ms1ft", 10.0), ("y.ms1ft", 30.0)]


def test_proteoform_match_emits_json_envelope_and_failure_codes(tmp_path, capsys):
    fasta = tmp_path / "db.fasta"
    fasta.write_text(f">sp|P1|A_HUMAN Protein A GN=GENA\n{SEQ_A}\n", encoding="utf-8")
    good = _write(tmp_path, [(_mono(SEQ_A), 100.0)], "ok.tsv")
    out, summ = tmp_path / "m.tsv", tmp_path / "s.tsv"

    assert pm.main(["--fasta", str(fasta), "--genes", "GENA", "--features", good,
                    "--out", str(out), "--summary", str(summ)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert pm.main(["--fasta", str(fasta), "--genes", "MISSING", "--features", good,
                    "--out", str(out), "--summary", str(summ)]) == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "NO_TARGETS"

    bad = tmp_path / "bad.tsv"
    bad.write_text("ColA\tColB\n1\t2\n", encoding="utf-8")
    assert pm.main(["--fasta", str(fasta), "--genes", "GENA", "--features", str(bad),
                    "--out", str(out), "--summary", str(summ)]) == 1
    err = json.loads(capsys.readouterr().out)
    assert err["error_code"] == "FEATURES_INVALID" and err["field"] == "features"

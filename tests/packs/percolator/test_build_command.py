"""percolator build_command: declarative steps parity for result-level and conditional flag groups."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS


def _build(params: dict, tmp_path: Path) -> list[str]:
    pin = tmp_path / "up" / "run.pin"
    return TOOL_SPECS["percolator"].build_command({"binary_path": "/t/percolator", **params}, (pin,), tmp_path)


def _after_weights(cmd: list[str]) -> list[str]:
    return cmd[cmd.index("--weights") + 2:]


def test_psm_level_writes_the_two_result_files_with_psm_flags(tmp_path: Path) -> None:
    cmd = _build({"only_psms": True}, tmp_path)
    assert _after_weights(cmd) == ["--only-psms", "--results-psms", str(tmp_path / "target_psms.tsv"),
                                   "--decoy-results-psms", str(tmp_path / "decoy_psms.tsv"),
                                   str(tmp_path / "up" / "run.pin")]


def test_peptide_level_writes_the_same_names_with_peptide_flags_and_psms_elsewhere(tmp_path: Path) -> None:
    cmd = _build({}, tmp_path)
    assert _after_weights(cmd)[:8] == [
        "--results-peptides", str(tmp_path / "target_psms.tsv"),
        "--decoy-results-peptides", str(tmp_path / "decoy_psms.tsv"),
        "--results-psms", str(tmp_path / "psm_level_target.tsv"),
        "--decoy-results-psms", str(tmp_path / "psm_level_decoy.tsv"),
    ]


@pytest.mark.parametrize("fasta", [None, ""])
def test_protein_flags_are_absent_without_picked_protein_fasta(fasta: str | None, tmp_path: Path) -> None:
    cmd = _build({"picked_protein_fasta": fasta, "protein_enzyme": "trypsin", "protein_report_fragments": True},
                 tmp_path)
    assert not [a for a in cmd if a.startswith("--protein") or a == "--picked-protein"]


def test_picked_protein_fasta_brings_the_protein_group(tmp_path: Path) -> None:
    cmd = _build({"only_psms": True, "picked_protein_fasta": "/db.fasta", "decoy_prefix": "DECOY_",
                  "protein_enzyme": "trypsin", "protein_report_duplicates": True}, tmp_path)
    assert _after_weights(cmd)[5:-1] == [
        "--picked-protein", "/db.fasta", "--protein-decoy-pattern", "DECOY_",
        "--results-proteins", str(tmp_path / "target_proteins.tsv"),
        "--decoy-results-proteins", str(tmp_path / "decoy_proteins.tsv"),
        "--protein-enzyme", "trypsin", "--protein-report-duplicates",
    ]


@pytest.mark.parametrize(("weights", "expected"), [("", []), ("/w.tsv", ["--init-weights", "/w.tsv", "--static"])])
def test_static_weights_only_follow_init_weights(weights: str, expected: list[str], tmp_path: Path) -> None:
    cmd = _build({"only_psms": True, "init_weights": weights, "static_weights": True}, tmp_path)
    assert _after_weights(cmd)[5:-1] == expected


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [("default", []), (None, []), ("irls", ["--irls-pep"]), ("pava", ["--pava-pep"]), ("ip", ["--ip-pep"])],
)
def test_pep_algorithm_maps_to_its_own_flag(algorithm: str | None, expected: list[str], tmp_path: Path) -> None:
    cmd = _build({"only_psms": True, "pep_algorithm": algorithm}, tmp_path)
    assert _after_weights(cmd)[5:-1] == expected


def test_extra_cmdline_precedes_the_pin(tmp_path: Path) -> None:
    cmd = _build({"extra_cmdline": "--x 1"}, tmp_path)
    assert cmd[-3:] == ["--x", "1", str(tmp_path / "up" / "run.pin")]
    assert cmd[1:13] == ["--testFDR", "0.01", "--trainFDR", "0.01", "--maxiter", "10", "--num-threads", "8",
                         "--seed", "1", "--subset-max-train", "0"]

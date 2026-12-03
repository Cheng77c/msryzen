"""Fixed 1% target-decoy FDR scorer + policy (FR-1 / FR-2)."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist.fdr import (
    FORCED_TOPPIC_FLAGS, apply_fdr_policy, score_at_fixed_fdr,
)

_COLS = (
    "Data file name\tProtein accession\tProteoform\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_tsv(path: Path, rows: list[tuple[str, float]], header_cutoff: str = "EVALUE",
               header_value: float = 0.5) -> None:
    """rows = [(accession, proteoform_q_value), ...]. Header advertises a LOOSE
    cutoff to prove the scorer ignores it."""
    head = (
        f"# proteoform_cutoff_type\t{header_cutoff}\n"
        f"# proteoform_cutoff_value\t{header_value}\n"
    )
    body = "".join(
        f"d\t{acc}\tPFORM\t0.001\t{q}\t{q}\n" for acc, q in rows
    )
    path.write_text(head + _COLS + body)


class TestScoreAtFixedFdr:
    def test_counts_by_fixed_fdr_ignoring_header_cutoff(self, tmp_path):
        tsv = tmp_path / "x_toppic_proteoform.tsv"
        # Header says EVALUE 0.5 (loose). Scorer must use fixed Q<=0.01 instead.
        _write_tsv(tsv, [
            ("ACC1", 0.005),   # pass
            ("ACC2", 0.05),    # excluded (Q > 0.01)
            ("ACC3", 0.008),   # pass
        ])
        score = score_at_fixed_fdr(tsv)
        assert score.pfm_at_1pct == 2
        assert score.near_zero_id is False

    def test_decoy_hits_drive_effective_fdr(self, tmp_path):
        tsv = tmp_path / "x_toppic_proteoform.tsv"
        _write_tsv(tsv, [
            ("ACC1", 0.005),
            ("ACC2", 0.008),
            ("DECOY_99", 0.009),   # decoy passing threshold
        ])
        score = score_at_fixed_fdr(tsv)
        assert score.pfm_at_1pct == 2
        assert score.decoy_hits == 1
        assert score.effective_fdr == 0.5

    def test_near_zero_id_flagged(self, tmp_path):
        tsv = tmp_path / "x_toppic_proteoform.tsv"
        _write_tsv(tsv, [("ACC1", 0.9), ("ACC2", 0.5)])  # none pass
        score = score_at_fixed_fdr(tsv)
        assert score.pfm_at_1pct == 0
        assert score.near_zero_id is True


class TestApplyFdrPolicy:
    def test_strips_agent_cutoff_and_forces_policy(self):
        # Agent tries to relax the cutoff + disable decoy.
        agent = {
            "num_shift": 2,
            "proteoform_cutoff_value": 0.5,
            "proteoform_cutoff_type": "EVALUE",
            "decoy": False,
        }
        out = apply_fdr_policy(agent)
        assert out["num_shift"] == 2                    # tunable param survives
        assert out["decoy"] is True                     # forced on
        assert out["proteoform_cutoff_type"] == "FDR"   # forced
        assert out["proteoform_cutoff_value"] == 0.01   # forced, agent's 0.5 dropped
        for k, v in FORCED_TOPPIC_FLAGS.items():
            assert out[k] == v

"""Per-suite tests split from tests/service/test_claiming.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_claiming import _report_spec
from topdown_agent.service.claiming import claim_outputs, judge


class TestARequirementSeveralShapesCanMeet:

    def test_philosopher_report_that_wrote_nothing_is_a_failure(self, tmp_path: Path) -> None:
        """Matches the empty philosopher-report claiming baseline."""
        spec = _report_spec()

        verdict = judge(spec, 0, claim_outputs(spec, tmp_path), tmp_path)

        assert (verdict.status, verdict.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")

    def test_philosopher_report_passes_in_both_of_its_run_shapes(self, tmp_path: Path) -> None:
        spec = _report_spec()
        single, per_experiment = tmp_path / "single", tmp_path / "experiments"
        single.mkdir()
        for name in ("psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv"):
            (single / name).write_text("header\n")
        for experiment in ("expA", "expB"):
            (per_experiment / experiment).mkdir(parents=True)
            for name in ("psm.tsv", "peptide.tsv", "protein.tsv", "ion.tsv"):
                (per_experiment / experiment / name).write_text("header\n")

        for root in (single, per_experiment):
            assert judge(spec, 0, claim_outputs(spec, root), root).status == "completed", root

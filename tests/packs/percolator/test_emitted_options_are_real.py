"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _out,
    _seed,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_percolator_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pin", "db.fasta")
        params = _defaults("percolator", {
            "picked_protein_fasta": str(f["db.fasta"]), "only_psms": False,
            "post_processing_tdc": True, "quick_validation": True,
            "nested_xval_bins": 5, "train_fdr_initial": 0.02,
            "train_best_positive": True, "default_direction": "hyperscore",
            "init_weights": str(tmp_path / "w.tsv"), "static_weights": True,
            "unit_norm": True, "test_each_iteration": True, "pep_algorithm": "pava",
            "output_retention_time": True, "pepxml_output": str(tmp_path / "o.pep.xml"),
            "protein_enzyme": "trypsin", "protein_report_fragments": True,
            "protein_report_duplicates": True, "spectral_counting_fdr": 0.05,
            "no_terminate": True, "verbose": 2,
        })
        argv = TOOL_SPECS["percolator"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["run.pin"],), _out(tmp_path))
        self._assert("percolator", argv, "percolator.flags")

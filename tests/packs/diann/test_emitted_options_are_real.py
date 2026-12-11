"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _out,
    _seed,
    _surface,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_diann_every_flag_is_real(self, tmp_path: Path) -> None:
        """Turn every DIA-NN switch on at once so the whole emitted surface is
        covered in one build."""
        f = _seed(tmp_path, "run.mzML", "lib.tsv", "db.fasta")
        params = _defaults("diann", {
            "library_path": str(f["lib.tsv"]), "fasta_path": str(f["db.fasta"]),
            "mbr": True, "matrices": True, "relaxed_protein_inference": True,
            "no_protein_inference": True, "no_quant_files": True, "quant_only": True,
            "fasta_search": True, "gen_spec_lib": True, "predictor": True,
            "cut": "K*,R*", "missed_cleavages": 2, "min_pep_len": 7, "max_pep_len": 30,
            "min_pr_mz": 300.0, "max_pr_mz": 1800.0, "min_pr_charge": 1,
            "max_pr_charge": 4, "min_fr_mz": 200.0, "max_fr_mz": 1800.0,
            "met_excision": True, "unimod4": True, "unimod35": True, "max_var_mods": 2,
            "var_mods": "UniMod:21,79.966331,STY", "mass_acc": 15.0,
            "mass_acc_ms1": 12.0, "scan_window": 8, "smart_profiling": True,
            "peak_center": True, "no_ifs_removal": True, "no_maxlfq": True,
            "no_normalization": True, "pg_level": 2, "il_eq": True, "reannotate": True,
            "temp_dir": "diann_tmp", "out_lib": str(tmp_path / "lib.out.tsv"),
        })
        argv = TOOL_SPECS["diann"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["run.mzML"],), _out(tmp_path))
        self._assert("diann", argv, "diann.flags")

    def test_diann_rejects_the_removed_no_quant(self, tmp_path: Path) -> None:
        """Belt and braces: the option that started this guard stays gone."""
        assert "--no-quant" not in _surface("diann.flags")

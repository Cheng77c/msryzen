"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

import yaml

from tests.service.test_param_coverage_fixes import _defaults, _out
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _tmt_config(tmp_path: Path, overrides: dict | None = None) -> dict:
    src = tmp_path / "in"; src.mkdir(exist_ok=True)
    psm = src / "psm.tsv"; psm.write_text("Probability\n1\n")
    annot = src / "annot.txt"; annot.write_text("126 pool\n")
    out = _out(tmp_path)
    params = _defaults("tmtintegrator", {"annotation_file": str(annot)})
    if overrides:
        params.update(overrides)
    wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], params, (psm,), out)  # type: ignore[index]  reason: dynamic spec lookup
    return yaml.safe_load((out / "tmt-i_config.yml").read_text())["tmtintegrator"]

class TestTmtIntegratorCoverage:
    def test_ghost_params_are_honored(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"label_masses": 304.20715, "min_ntt": 2,
                                      "max_pep_prob_thres": 0.99, "glyco_qval": 0.01})
        assert conf["label_masses"] == 304.20715
        assert conf["min_ntt"] == 2
        assert conf["max_pep_prob_thres"] == 0.99
        assert conf["glyco_qval"] == 0.01

    def test_print_ref_int_and_glycan_composition_not_hardcoded(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"print_RefInt": True, "use_glycan_composition": True})
        assert conf["print_RefInt"] is True
        assert conf["use_glycan_composition"] is True

    def test_hyperplex_and_report_shape(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {
            "medium_subplex": "18:pool", "heavy_subplex": "18:pool",
            "abn_type": 1, "min_resolution": 30000.0,
        })
        assert conf["medium_subplex"] == "18:pool"
        assert conf["heavy_subplex"] == "18:pool"
        assert conf["abn_type"] == 1
        assert conf["min_resolution"] == 30000.0

    def test_optional_keys_absent_by_default(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path)
        for key in ("medium_subplex", "heavy_subplex", "abn_type", "min_resolution",
                    "combined_protein"):
            assert key not in conf

    def test_extra_params_typed_via_yaml(self, tmp_path: Path) -> None:
        conf = _tmt_config(tmp_path, {"extra_params": "some_flag = true; some_int = 3"})
        assert conf["some_flag"] is True
        assert conf["some_int"] == 3

    def test_itraq4_label_mass_matches_fragpipe(self, tmp_path: Path) -> None:
        assert _tmt_config(tmp_path, {"channel_num": 4})["label_masses"] == 144.10207

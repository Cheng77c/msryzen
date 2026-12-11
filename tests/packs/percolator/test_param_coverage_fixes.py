"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service.specs import TOOL_SPECS


class TestPercolatorCoverage:
    def _cmd(self, tmp_path: Path, overrides: dict) -> list[str]:
        f = _seed(tmp_path, "run.pin")
        return TOOL_SPECS["percolator"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("percolator", overrides), (f["run.pin"],), _out(tmp_path),
        )

    def test_pep_algorithm(self, tmp_path: Path) -> None:
        assert "--pava-pep" in self._cmd(tmp_path, {"pep_algorithm": "pava"})
        assert "--irls-pep" in self._cmd(tmp_path, {"pep_algorithm": "irls"})
        assert not any(f.endswith("-pep") for f in self._cmd(tmp_path, {}))

    def test_training_controls(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"quick_validation": True, "nested_xval_bins": 5,
                                   "train_fdr_initial": 0.02, "default_direction": "hyperscore"})
        pairs = list(zip(cmd, cmd[1:], strict=False))
        assert "--quick-validation" in cmd
        assert ("--nested-xval-bins", "5") in pairs
        assert ("--train-fdr-initial", "0.02") in pairs
        assert ("--default-direction", "hyperscore") in pairs

    def test_pin_stays_last_positional(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"extra_cmdline": "--no-analytics"})
        assert cmd[-1].endswith("run.pin")
        assert "--no-analytics" in cmd

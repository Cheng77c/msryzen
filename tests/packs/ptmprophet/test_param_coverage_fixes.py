"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service.executors.script import dry_run
from topdown_agent.service.specs import TOOL_SPECS


class TestPtmProphetCoverage:
    def _cmd(self, tmp_path: Path, overrides: dict | None = None) -> list[str]:
        f = _seed(tmp_path, "interact.pep.xml", "run.mzML")
        return list(dry_run(
            TOOL_SPECS["ptmprophet"],  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("ptmprophet", overrides),
            (f["interact.pep.xml"], f["run.mzML"]),
            _out(tmp_path),
        ).inner_argv)

    def test_threads_is_tunable(self, tmp_path: Path) -> None:
        """`threads` replaces legacy `maxthreads`."""
        assert "threads" in TOOL_SPECS["ptmprophet"].param_defs
        assert "MAXTHREADS=8" in self._cmd(tmp_path, {"threads": 8})

    def test_order_sensitive_flags_precede_mods(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"nostack": True, "lability": True,
                                   "massdiffmode": True, "denoise": True})
        mods_idx = next(i for i, a in enumerate(cmd) if a.startswith("STY:"))
        for flag in ("NOSTACK", "LABILITY", "MASSDIFFMODE", "DENOISE"):
            assert cmd.index(flag) < mods_idx, flag
        # MINPROB must follow the mods string (PTMProphet is order-sensitive).
        assert next(i for i, a in enumerate(cmd) if a.startswith("MINPROB=")) > mods_idx

    def test_tolerance_variants(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, {"daltontol": 0.05, "ppmtol": 5.0, "maxfragz": -1,
                                   "cions": "y,z"})
        assert "DALTONTOL=0.05" in cmd
        assert "PPMTOL=5.0" in cmd
        assert "MAXFRAGZ=-1" in cmd
        assert "CIONS=y,z" in cmd

"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


class TestOpairCoverage:
    def test_verbosity_and_extra(self, tmp_path: Path) -> None:
        src = tmp_path / "in"
        src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"
        psm.write_text("x", encoding="utf-8")
        mz = src / "run.mzML"
        mz.write_text("x", encoding="utf-8")
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["opair"],
            _defaults("opair", {"verbosity": "minimal", "extra_cmdline": "-q 1"}),
            (psm, mz),
            _out(tmp_path),
        )
        chain = " ".join(dry.steps[-1]["run"])
        assert "-v minimal" in chain
        assert "-q 1" in chain

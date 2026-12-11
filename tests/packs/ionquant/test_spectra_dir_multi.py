"""Per-suite tests split from tests/service/test_spectra_dir_multi.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_spectra_dir_multi import NAMES, _defaults, _mzmls
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


class TestIonquantUnaffected:
    def test_one_specdir_per_distinct_directory(self, tmp_path: Path) -> None:
        mzs = _mzmls(tmp_path, NAMES)
        psm = tmp_path / "report"; psm.mkdir()
        (psm / "psm.tsv").write_text("h\n")
        out = tmp_path / "out"; out.mkdir()
        cmd = list(wrapper_exec.dry_run(
            TOOL_SPECS["ionquant"], _defaults(TOOL_SPECS["ionquant"]), (psm / "psm.tsv", *mzs), out,
        ).inner_argv)
        dirs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--specdir"]
        assert dirs == [str(m.parent) for m in mzs]

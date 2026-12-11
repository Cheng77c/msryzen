"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import _assert_config_keys, _defaults, _out, _seed
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestConfigKeysExist:
    def _assert_keys(self, tool: str, text: str, surface_file: str) -> None:
        _assert_config_keys(tool, text, surface_file)

    def test_crystalc_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta", "run.mzML")
        out = _out(tmp_path)
        res = wrapper_exec.dry_run(
            TOOL_SPECS["crystalc"],
            _defaults("crystalc"),
            (f["run.pepXML"], f["db.fasta"], f["run.mzML"]),
            out,
        )
        self._assert_keys("crystalc", res.files["crystalc.params"], "crystalc.keys")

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

    def test_msfragger_keys_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        out = _out(tmp_path)
        params = _defaults("msfragger-closed", {
            "database_path": str(f["db.fasta"]), "binary_path": "/opt/msfragger.jar",
            "tmt_label_mass": 229.16293, "variable_mods": "79.966331 STY 3",
            "enzyme_name_2": "lysc", "fixed_mods": "add_S_serine = 79.96633",
            "labile_search_mode": "nglycan", "Y_type_masses": "0/203.07937",
            "diagnostic_fragments": "204.086646", "remainder_fragment_masses": "203.07937",
        })
        res = wrapper_exec.dry_run(
            TOOL_SPECS["msfragger-closed"],  # type: ignore[index]  reason: dynamic spec lookup
            {"_workspace_root": str(tmp_path), **params},
            (f["run.mzML"],),
            out,
        )
        self._assert_keys("msfragger-closed", res.files["fragger.params"],
                          "msfragger-closed.keys")

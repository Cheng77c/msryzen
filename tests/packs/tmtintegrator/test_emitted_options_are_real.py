"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.service.test_emitted_options_are_real import _assert_config_keys, _defaults, _out, _surface
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestConfigKeysExist:
    def _assert_keys(self, tool: str, text: str, surface_file: str) -> None:
        _assert_config_keys(tool, text, surface_file)

    def test_tmtintegrator_keys_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("Probability\n1\n")
        annot = src / "annot.txt"; annot.write_text("126 pool\n")
        out = _out(tmp_path)
        params = _defaults("tmtintegrator", {
            "annotation_file": str(annot), "medium_subplex": "18:pool",
            "heavy_subplex": "18:pool", "abn_type": 1, "min_resolution": 30000.0,
            "combined_protein": str(src / "combined_protein.tsv"),
        })
        wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], params, (psm,), out)  # type: ignore[index]  reason: dynamic spec lookup
        conf = yaml.safe_load((out / "tmt-i_config.yml").read_text())["tmtintegrator"]
        unknown = sorted(set(conf) - _surface("tmtintegrator.keys"))
        assert not unknown, f"tmtintegrator writes unknown YAML keys: {unknown}"

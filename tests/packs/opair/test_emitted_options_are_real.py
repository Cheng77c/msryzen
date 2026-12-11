"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _emitted_flags,
    _out,
    _surface,
)
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_opair_flags_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("opair", {"filter_oxonium": True,
                                     "oxonium_filter_file": str(src / "oxo.tsv")})
        dry = wrapper_exec.dry_run(TOOL_SPECS["opair"], params, (psm, mz), _out(tmp_path))
        # last stage is the dotnet CMD.dll call; earlier ones are link / java PairScans
        stage = list(dry.steps[-1]["run"])
        unknown = sorted(_emitted_flags(stage) - _surface("opair.flags"))
        assert not unknown, f"opair emits unknown flags: {unknown}"

"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _out,
    _seed,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_diatracer_every_flag_is_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "sample.d")
        argv = TOOL_SPECS["diatracer"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("diatracer", {"writeInter": True}), (f["sample.d"],), _out(tmp_path))
        self._assert("diatracer", argv, "diatracer.flags")

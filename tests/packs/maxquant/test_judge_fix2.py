"""Per-suite tests split from tests/service/test_judge_fix2.py."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.service.test_judge_fix2 import CFG
from topdown_agent.service import specs as S
from topdown_agent.service.runner import run_tool_process


@pytest.mark.asyncio
async def test_a_builder_that_raises_does_not_quote_an_old_error_file(tmp_path: Path) -> None:
    out = tmp_path / "mq"
    err = out / "combined" / "proc"
    err.mkdir(parents=True)
    (err / "x.error.txt").write_text("id\t0\nerror\tOLD run: disk full\n")

    def build(p, i, o):
        raise RuntimeError("cannot build the command")

    spec = dataclasses.replace(S.TOOL_SPECS["maxquant"], build_command=build)
    r = await run_tool_process(spec, (), out, {"binary_path": "x", "run_id": "e"}, CFG)
    assert r.status == "failed" and "cannot build the command" in r.error_message
    assert "OLD run" not in r.error_message, r.error_message

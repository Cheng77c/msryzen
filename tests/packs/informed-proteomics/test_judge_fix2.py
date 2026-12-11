"""Per-suite tests split from tests/service/test_judge_fix2.py."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.service.test_judge_fix2 import CFG, _stub
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import specs as S
from topdown_agent.service.runner import run_tool_process


@pytest.mark.asyncio
async def test_a_reused_pbf_of_another_input_is_not_this_runs_product(tmp_path: Path) -> None:
    out = tmp_path / "pbf_out"
    out.mkdir()
    (out / "A.pbf").write_bytes(b"pbf of A")                       # left by a run on input A
    spec = dataclasses.replace(S.TOOL_SPECS["pbfgen"], build_command=lambda p, i, o: _stub("print('nothing written')"))
    b = tmp_path / "B.raw"
    b.write_bytes(b"raw")
    ins = (InputSpec(path=str(b), input_type=InputType.PRIMARY, name="B"),)
    r = await run_tool_process(spec, ins, out, {"binary_path": "x", "run_id": "b1"}, CFG)
    assert r.status == "failed" and r.output_files == (), (r.status, r.output_files)
    # ... while the cache of THIS input still stands.
    (out / "B.pbf").write_bytes(b"pbf of B")
    r = await run_tool_process(spec, ins, out, {"binary_path": "x", "run_id": "b2"}, CFG)
    assert r.status == "completed" and r.output_files == (str(out / "B.pbf"),)

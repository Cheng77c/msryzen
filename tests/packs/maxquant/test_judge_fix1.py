"""Per-suite tests split from tests/service/test_judge_fix1.py."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.service.test_judge_fix1 import CFG, _stub
from topdown_agent.service import specs as S
from topdown_agent.service.runner import run_tool_process


@pytest.mark.asyncio
async def test_an_old_error_file_in_a_reused_directory_is_not_quoted(tmp_path: Path) -> None:
    from topdown_agent.service import failure_words
    out = tmp_path / "mq"
    writes = (
        f"import pathlib; d = pathlib.Path(r'{out}') / 'combined' / 'proc'; d.mkdir(parents=True, exist_ok=True);"
        "(d / 'x.error.txt').write_text('id\\t0\\nerror\\tOLD run: disk full\\n'); raise SystemExit(3)"
    )
    quiet = "raise SystemExit(3)"
    mode = {"code": writes}
    base = dataclasses.replace(S.TOOL_SPECS["maxquant"], build_command=lambda p, i, o: _stub(mode["code"]),
                               outputs=(S.OutputDecl("never", required=False),), required_any=())
    first = await run_tool_process(base, (), out, {"binary_path": "x", "run_id": "a"}, CFG)
    assert "OLD run: disk full" in first.error_message and failure_words.MARKER in first.error_message
    mode["code"] = quiet
    second = await run_tool_process(base, (), out, {"binary_path": "x", "run_id": "b"}, CFG)
    assert second.status == "failed"
    assert "OLD run" not in second.error_message, second.error_message

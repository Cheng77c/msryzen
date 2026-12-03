"""判定守门基线（轨道 B1c Task 1）：删回调前后，认领与判定必须逐项一致。

对每个 in-tree 工具，用 test_claim_parity 的 CASES 构造健康输出目录与空输出目录，
记录 `(claim_outputs 认领到的相对路径, judge.status, judge.error_code)`，与检入的
``fixtures/judgement-baseline.json`` 逐项比对。

基线里没有回调的份额：记下来的就是框架自己按 ``outputs:`` 声明认领、按"退出码 +
required 输出是否生成"判定的结果（design §10.2, C11）。B1c 把 ``validate_output``
整条回调链删掉，这份基线必须一动不动——它一旦变红，说明删多了或删错了，而不是
"基线该更新了"。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service.claiming import claim_outputs, judge
from topdown_agent.service.specs import TOOL_SPECS

from .test_claim_parity import CASES

BASELINE = Path(__file__).parent / "fixtures" / "judgement-baseline.json"


def _judged(spec: Any, root: Path) -> dict[str, Any]:
    """一个输出目录的认领结果与判定，路径取相对值以便跨机器比对。"""
    claimed = claim_outputs(spec, root)
    verdict = judge(spec, 0, claimed, root)
    return {
        "claimed": sorted(Path(os.path.relpath(c, root)).as_posix() for c in claimed),
        "status": verdict.status,
        "error_code": verdict.error_code,
    }


def record(tool: str, tmp: Path) -> dict[str, Any]:
    """健康目录与空目录各判一次。基线 JSON 也由这个函数生成。"""
    spec = TOOL_SPECS[tool]
    healthy = tmp / "healthy"
    healthy.mkdir(parents=True)
    CASES[tool](healthy, tmp)
    empty = tmp / "empty"
    empty.mkdir()
    return {"healthy": _judged(spec, healthy), "empty": _judged(spec, empty)}


def _baseline() -> dict[str, Any]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("tool", sorted(CASES))
def test_judgement_matches_the_checked_in_baseline(tool: str, tmp_path: Path) -> None:
    assert record(tool, tmp_path) == _baseline()[tool], (
        f"{tool} 的认领/判定与基线不符：B1c 只许删回调，判定语义不得改变"
    )


def test_the_baseline_covers_every_in_tree_tool() -> None:
    assert set(_baseline()) == {n for n, s in TOOL_SPECS.items() if s.origin == "builtin" and not s.invocation}

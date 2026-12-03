"""R1-AGENT3 fix1：bind_input 写了不存在的槽名时，给出最接近的合法槽名。

R1 开发运行 tpl-td #1：模型写了 role=fasta，报错已列出合法槽名，它仍读成「数据库槽不能绑 FASTA」
并停下。报错里直接问「是否指 database」。
"""
from __future__ import annotations

import pytest

from .test_edit_workflow import _edit, adapter  # noqa: F401  (fixture)


async def _toppic_tab(adapter) -> str:  # type: ignore[no-untyped-def]
    env = await _edit(adapter, [{"op": "add_step", "step_id": "search", "tool": "toppic"}])
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong,right", [("fasta", "database"), ("db", "database"),
                                         ("database_file", "database"), ("spectrum", "spectra"),
                                         ("features", "feature")])
async def test_an_unknown_slot_name_points_at_the_closest_declared_one(adapter, wrong, right) -> None:  # type: ignore[no-untyped-def]
    tab_id = await _toppic_tab(adapter)
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "search", "role": wrong,
                                 "source": "workflow.fasta"}], tab_id)
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert f"Did you mean {right!r}?" in env["message"], env["message"]
    assert "declares: " in env["message"]                     # the full list stays


@pytest.mark.asyncio
async def test_a_name_close_to_nothing_gets_no_guess(adapter) -> None:  # type: ignore[no-untyped-def]
    tab_id = await _toppic_tab(adapter)
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "search", "role": "zzqx",
                                 "source": "workflow.fasta"}], tab_id)
    assert env["ok"] is False and "Did you mean" not in env["message"], env["message"]
    assert "declares: " in env["message"]


@pytest.mark.asyncio
async def test_the_hint_does_not_name_a_function(adapter) -> None:  # type: ignore[no-untyped-def]
    tab_id = await _toppic_tab(adapter)
    env = await _edit(adapter, [{"op": "bind_input", "step_id": "search", "role": "fasta",
                                 "source": "workflow.fasta"}], tab_id)
    hint = env["message"].split("Did you mean", 1)[1]
    for name in ("edit_workflow", "bind_input", "run_workflow"):
        assert name not in hint

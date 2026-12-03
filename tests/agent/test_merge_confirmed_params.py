"""Unit tests for _merge_confirmed_params — deterministic confirmed_params
merge that yields COMPLETE tool args (non-param keys preserved).

M2 §6：`submit_pipeline` / `submit_ic_pipeline` 的逐步深合并分支连同它们的
用例一起删了 —— 两个键自工具层 v3 起就不是工具，分支永远命不中。"""
from __future__ import annotations

from topdown_agent.agent.graph import _merge_confirmed_params


def test_flat_overrides_params_keeps_non_param_keys():
    original = {
        "input_path": "/ws/a.mzML",
        "submission_idempotency_key": "k1",
        "ms2_sn": 3.0,
        "max_charge": 30,
    }
    confirmed = {"ms2_sn": 5.0}  # patch: only the modified key
    merged = _merge_confirmed_params(confirmed, original)
    assert merged["ms2_sn"] == 5.0
    assert merged["max_charge"] == 30
    assert merged["input_path"] == "/ws/a.mzML"
    assert merged["submission_idempotency_key"] == "k1"


def test_empty_confirmed_returns_original_equivalent():
    original = {"input_path": "/ws/a.mzML", "ms2_sn": 3.0}
    merged = _merge_confirmed_params({}, original)
    assert merged == original

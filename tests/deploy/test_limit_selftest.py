from __future__ import annotations

import pytest

from topdown_agent.limit_selftest import run_selftest


@pytest.mark.asyncio
async def test_limit_selftest_classifies_failure_and_recovers(tmp_path) -> None:
    report = await run_selftest(tmp_path)

    assert report["ok"] is True
    assert report["forced_failure"] == {
        "status": "failed",
        "error_code": "RESOURCE_LIMIT_EXCEEDED",
        "limit_dimension": "FSIZE",
    }
    assert report["follow_up"] == {"status": "completed", "error_code": None}

"""Tests for topdown_agent.common.timeutil."""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone

import pytest

from topdown_agent.common.timeutil import isoformat_z, utcnow

_Z_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")


def test_isoformat_z_fixed_width_and_timezone_conversion() -> None:
    zero_us = datetime(2026, 11, 18, 8, 0, 0, 0, tzinfo=UTC)
    s_zero = isoformat_z(zero_us)
    assert s_zero == "2026-11-18T08:00:00.000000Z"
    assert _Z_RE.match(s_zero)

    tz_plus_8 = timezone(timedelta(hours=8))
    local_dt = datetime(2026, 11, 18, 16, 0, 0, 42, tzinfo=tz_plus_8)
    s_local = isoformat_z(local_dt)
    assert s_local == "2026-11-18T08:00:00.000042Z"
    assert s_zero < s_local


def test_isoformat_z_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="aware"):
        isoformat_z(datetime(2026, 11, 18, 8, 0, 0))


def test_utcnow_returns_canonical_z_timestamp() -> None:
    now_str = utcnow()
    assert _Z_RE.match(now_str)
    parsed = datetime.fromisoformat(now_str.replace("Z", "+00:00"))
    assert parsed.tzinfo == UTC

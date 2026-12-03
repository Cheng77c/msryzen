"""Anomaly threshold settings, standalone reader, and startup preflight echo (PY-4, U-047)."""
from __future__ import annotations

import importlib
import io
import json
import logging

import pytest
from pydantic import ValidationError

from topdown_agent.config import preflight as pf
from topdown_agent.config import settings

U047_DEFAULTS = {
    "repeated_call": 4,
    "ping_pong": 6,
    "no_progress_minutes": 30.0,
    "long_segment_minutes": 120.0,
    "wake_idle": 3,
    "token_heavy": 35_000_000,
    "context_pressure": 2,
    "model_unavailable": 3,
}

ENV_CASES = [
    ("repeated_call", "STUDIO_ANOMALY_REPEATED_CALL", "7", 7),
    ("ping_pong", "STUDIO_ANOMALY_PING_PONG", "4", 4),
    ("no_progress_minutes", "STUDIO_ANOMALY_NO_PROGRESS_MINUTES", "45.5", 45.5),
    ("long_segment_minutes", "STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "180", 180.0),
    ("wake_idle", "STUDIO_ANOMALY_WAKE_IDLE", "5", 5),
    ("token_heavy", "STUDIO_ANOMALY_TOKEN_HEAVY", "50000000", 50_000_000),
    ("context_pressure", "STUDIO_ANOMALY_CONTEXT_PRESSURE", "4", 4),
    ("model_unavailable", "STUDIO_ANOMALY_MODEL_UNAVAILABLE", "6", 6),
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    settings.get_settings.cache_clear()
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    for _, env_name, _, _ in ENV_CASES:
        monkeypatch.delenv(env_name, raising=False)
    yield
    settings.get_settings.cache_clear()


def test_anomaly_settings_defaults_match_u047_without_llm_key(monkeypatch: pytest.MonkeyPatch) -> None:
    standalone = settings.studio_anomaly_thresholds()
    assert {name: getattr(standalone, name) for name in U047_DEFAULTS} == U047_DEFAULTS

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert settings.get_settings().anomaly == standalone


@pytest.mark.parametrize(("field_name", "env_name", "raw", "expected"), ENV_CASES)
def test_anomaly_threshold_env_overrides_work_without_llm_key(
    monkeypatch: pytest.MonkeyPatch, field_name: str, env_name: str, raw: str, expected: int | float
) -> None:
    monkeypatch.setenv(env_name, raw)
    standalone = settings.studio_anomaly_thresholds()
    assert getattr(standalone, field_name) == expected

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    assert getattr(settings.get_settings().anomaly, field_name) == expected


@pytest.mark.parametrize(
    ("env_name", "raw"),
    [
        ("STUDIO_ANOMALY_REPEATED_CALL", "0"),
        ("STUDIO_ANOMALY_REPEATED_CALL", "-1"),
        ("STUDIO_ANOMALY_REPEATED_CALL", "4.5"),
        ("STUDIO_ANOMALY_REPEATED_CALL", ""),
        ("STUDIO_ANOMALY_REPEATED_CALL", "true"),
        ("STUDIO_ANOMALY_PING_PONG", "0"),
        ("STUDIO_ANOMALY_PING_PONG", "7"),
        ("STUDIO_ANOMALY_PING_PONG", "9"),
        ("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "0"),
        ("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "-5"),
        ("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "nan"),
        ("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "inf"),
        ("STUDIO_ANOMALY_NO_PROGRESS_MINUTES", "abc"),
    ],
)
def test_invalid_anomaly_threshold_env_is_rejected(monkeypatch: pytest.MonkeyPatch, env_name: str, raw: str) -> None:
    monkeypatch.setenv(env_name, raw)
    with pytest.raises(ValidationError):
        settings.studio_anomaly_thresholds()


def test_preflight_echoes_anomaly_thresholds_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-main-0000")
    monkeypatch.setenv("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "150")
    monkeypatch.setenv("STUDIO_ANOMALY_REPEATED_CALL", "5")
    items = {item.domain: item for item in pf.build_report(probe=False).items}

    assert items["STUDIO_ANOMALY_LONG_SEGMENT_MINUTES"].level is pf.Level.INFO
    assert items["STUDIO_ANOMALY_LONG_SEGMENT_MINUTES"].fields == {"value": 150.0, "source": "env"}
    assert items["STUDIO_ANOMALY_REPEATED_CALL"].fields == {"value": 5, "source": "env"}
    assert items["STUDIO_ANOMALY_TOKEN_HEAVY"].level is pf.Level.INFO
    assert items["STUDIO_ANOMALY_TOKEN_HEAVY"].fields == {"value": 35_000_000, "source": "default"}

    lg = importlib.import_module("langgraph_api.logging")
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(lg.OTLPFormatter(None, None, "%"))
    pf.logger.addHandler(handler)
    prev_level = pf.logger.level
    pf.logger.setLevel(logging.INFO)
    try:
        pf.run_preflight(probe=False)
    finally:
        pf.logger.removeHandler(handler)
        pf.logger.setLevel(prev_level)
    records = [json.loads(line) for line in buf.getvalue().splitlines()]
    by_key = {row["preflight_key"]: row for row in records[1:]}
    assert by_key["STUDIO_ANOMALY_LONG_SEGMENT_MINUTES"]["value"] == 150.0
    assert by_key["STUDIO_ANOMALY_LONG_SEGMENT_MINUTES"]["source"] == "env"
    assert by_key["STUDIO_ANOMALY_WAKE_IDLE"] == {
        **by_key["STUDIO_ANOMALY_WAKE_IDLE"],
        "value": 3,
        "source": "default",
    }


@pytest.mark.parametrize(
    ("env_name", "field_name", "raw"),
    [
        ("STUDIO_ANOMALY_REPEATED_CALL", "repeated_call", "0"),
        ("STUDIO_ANOMALY_PING_PONG", "ping_pong", "7"),
        ("STUDIO_ANOMALY_LONG_SEGMENT_MINUTES", "long_segment_minutes", "nan"),
    ],
)
def test_invalid_anomaly_threshold_fails_preflight_at_startup(
    monkeypatch: pytest.MonkeyPatch, env_name: str, field_name: str, raw: str
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-main-0000")
    monkeypatch.setenv(env_name, raw)
    report = pf.build_report(probe=False)
    assert report.has_fatal()
    domain = f"settings.anomaly.{field_name}"
    assert any(item.level is pf.Level.FATAL and item.domain == domain for item in report.items)
    with pytest.raises(SystemExit):
        pf.run_preflight(probe=False)

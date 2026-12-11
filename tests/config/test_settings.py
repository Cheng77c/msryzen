from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from topdown_agent.config import settings
from topdown_agent.config.settings import get_settings


@pytest.fixture(autouse=True)
def _clear_cache(monkeypatch: pytest.MonkeyPatch):
    get_settings.cache_clear()
    for _, env_name in settings.COMPACTION_ENV:
        monkeypatch.delenv(env_name, raising=False)
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("raw, expected", [(None, 2000), ("35", 35)])
def test_recursion_limit_is_available_without_model_settings(monkeypatch, raw, expected):
    monkeypatch.delenv("STUDIO_RECURSION_LIMIT", raising=False)
    if raw is not None:
        monkeypatch.setenv("STUDIO_RECURSION_LIMIT", raw)
    assert settings.studio_recursion_limit() == expected
    assert get_settings().recursion_limit == expected


@pytest.mark.parametrize("raw", ["zero", "0", "-1"])
def test_invalid_recursion_limit_is_rejected(monkeypatch, raw):
    monkeypatch.setenv("STUDIO_RECURSION_LIMIT", raw)
    with pytest.raises(ValidationError):
        settings.studio_recursion_limit()


@pytest.mark.parametrize("var, fn_name, field_name", [
    ("STUDIO_SANDBOX_DENY_READ_EXTRA", "studio_sandbox_deny_read_extra", "sandbox_deny_read_extra"),
    ("STUDIO_SANDBOX_READONLY_EXTRA", "studio_sandbox_readonly_extra", "sandbox_readonly_extra"),
    ("STUDIO_SANDBOX_EXEC_PREFIXES", "studio_sandbox_exec_prefixes", "sandbox_exec_prefixes"),
])
@pytest.mark.parametrize("raw, expected", [
    (None, []),
    ("", []),
    ("   ", []),
    ("[]", []),
    ('["/data/a", "/data/b"]', ["/data/a", "/data/b"]),
])
def test_sandbox_path_list_env_parses_json_arrays(monkeypatch, var, fn_name, field_name, raw, expected):
    monkeypatch.delenv(var, raising=False)
    if raw is not None:
        monkeypatch.setenv(var, raw)
    assert getattr(settings, fn_name)() == expected
    assert getattr(get_settings(), field_name) == expected


@pytest.mark.parametrize("var, fn_name", [
    ("STUDIO_SANDBOX_DENY_READ_EXTRA", "studio_sandbox_deny_read_extra"),
    ("STUDIO_SANDBOX_READONLY_EXTRA", "studio_sandbox_readonly_extra"),
    ("STUDIO_SANDBOX_EXEC_PREFIXES", "studio_sandbox_exec_prefixes"),
])
@pytest.mark.parametrize("raw", ["/a,/b", '"/a"', "[123]", "{}", "null"])
def test_sandbox_path_list_env_rejects_non_string_json_lists(monkeypatch, var, fn_name, raw):
    monkeypatch.setenv(var, raw)
    with pytest.raises(ValidationError):
        getattr(settings, fn_name)()
    with pytest.raises(ValidationError):
        get_settings()


def test_workspace_default(monkeypatch):
    monkeypatch.delenv("STUDIO_WORKSPACE", raising=False)
    s = get_settings()
    assert str(s.workspace.root) == "/tmp/topdown_workspace"


def test_studio_presets_dir_uses_env_override_or_state_dir(monkeypatch, tmp_path):
    state = tmp_path / "state"
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.delenv("STUDIO_PRESETS_DIR", raising=False)
    assert settings.studio_presets_dir() == state / "presets"

    override = tmp_path / "custom-presets"
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(override))
    assert settings.studio_presets_dir() == override


_COMPACTION_DEFAULTS = {
    "default_window_tokens": 1_000_000,
    "clear_trigger_tokens": None,
    "clear_at_least_tokens": 0,
    "tail_tokens": 10_000,
    "tail_min_messages": 8,
    "trigger_ratio": 0.8,
    "trigger_cap_tokens": 200_000,
    "target_ratio": 0.20875,
    "user_verbatim_tokens": 20_000,
    "max_summary_tokens": 8_000,
    "bypass_ratio": 1.5,
}

_COMPACTION_ENV_CASES = [
    ("default_window_tokens", "STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "500000", 500_000),
    ("clear_trigger_tokens", "STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS", "150000", 150_000),
    ("clear_trigger_tokens", "STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS", "", None),
    ("clear_at_least_tokens", "STUDIO_COMPACTION_CLEAR_AT_LEAST_TOKENS", "25000", 25_000),
    ("tail_tokens", "STUDIO_COMPACTION_TAIL_TOKENS", "12000", 12_000),
    ("tail_min_messages", "STUDIO_COMPACTION_TAIL_MIN_MESSAGES", "6", 6),
    ("trigger_ratio", "STUDIO_COMPACTION_TRIGGER_RATIO", "0.75", 0.75),
    ("trigger_cap_tokens", "STUDIO_COMPACTION_TRIGGER_CAP_TOKENS", "150000", 150_000),
    ("trigger_cap_tokens", "STUDIO_COMPACTION_TRIGGER_CAP_TOKENS", "   ", None),
    ("target_ratio", "STUDIO_COMPACTION_TARGET_RATIO", "0.4", 0.4),
    ("user_verbatim_tokens", "STUDIO_COMPACTION_USER_VERBATIM_TOKENS", "15000", 15_000),
    ("max_summary_tokens", "STUDIO_COMPACTION_MAX_SUMMARY_TOKENS", "6000", 6_000),
    ("bypass_ratio", "STUDIO_COMPACTION_BYPASS_RATIO", "1.8", 1.8),
]


def test_compaction_settings_defaults_match_specification() -> None:
    standalone = settings.studio_compaction_settings()
    actual = {
        "default_window_tokens": standalone.default_window_tokens,
        "clear_trigger_tokens": standalone.clear_trigger_tokens,
        "clear_at_least_tokens": standalone.clear_at_least_tokens,
        "tail_tokens": standalone.tail_tokens,
        "tail_min_messages": standalone.tail_min_messages,
        "trigger_ratio": standalone.trigger_ratio,
        "trigger_cap_tokens": standalone.trigger_cap_tokens,
        "target_ratio": standalone.target_ratio,
        "user_verbatim_tokens": standalone.user_verbatim_tokens,
        "max_summary_tokens": standalone.max_summary_tokens,
        "bypass_ratio": standalone.bypass_ratio,
    }
    assert actual == _COMPACTION_DEFAULTS
    assert get_settings().compaction == standalone


@pytest.mark.parametrize(("field_name", "env_name", "raw", "expected"), _COMPACTION_ENV_CASES)
def test_compaction_settings_env_overrides(
    monkeypatch: pytest.MonkeyPatch, field_name: str, env_name: str, raw: str, expected: int | float | None,
) -> None:
    monkeypatch.setenv(env_name, raw)
    standalone = settings.studio_compaction_settings()
    assert getattr(standalone, field_name) == expected
    assert getattr(get_settings().compaction, field_name) == expected


@pytest.mark.parametrize(
    ("env_name", "raw"),
    [
        ("STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "0"),
        ("STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS", "0"),
        ("STUDIO_COMPACTION_CLEAR_AT_LEAST_TOKENS", "-1"),
        ("STUDIO_COMPACTION_TAIL_TOKENS", "0"),
        ("STUDIO_COMPACTION_TAIL_MIN_MESSAGES", "0"),
        ("STUDIO_COMPACTION_TRIGGER_RATIO", "0"),
        ("STUDIO_COMPACTION_TRIGGER_RATIO", "1.1"),
        ("STUDIO_COMPACTION_TRIGGER_RATIO", "nan"),
        ("STUDIO_COMPACTION_TRIGGER_CAP_TOKENS", "-5"),
        ("STUDIO_COMPACTION_TARGET_RATIO", "0"),
        ("STUDIO_COMPACTION_TARGET_RATIO", "1.0"),
        ("STUDIO_COMPACTION_TARGET_RATIO", "inf"),
        ("STUDIO_COMPACTION_USER_VERBATIM_TOKENS", "0"),
        ("STUDIO_COMPACTION_MAX_SUMMARY_TOKENS", "-1"),
        ("STUDIO_COMPACTION_BYPASS_RATIO", "1.0"),
        ("STUDIO_COMPACTION_BYPASS_RATIO", "abc"),
    ],
)
def test_invalid_compaction_env_is_rejected(monkeypatch: pytest.MonkeyPatch, env_name: str, raw: str) -> None:
    monkeypatch.setenv(env_name, raw)
    with pytest.raises(ValidationError):
        settings.studio_compaction_settings()
    with pytest.raises(ValidationError):
        get_settings()



_WIN_TOOLS = "C:\\ProgramData\\Topdown-ab\\tools"


@pytest.mark.parametrize("raw,expected", [(None, None), ("", None), ("  ", None),
                                          (f" {_WIN_TOOLS} ", _WIN_TOOLS), ("rel/tools", "rel/tools")])
def test_studio_tools_root_env_is_read_stripped_and_left_for_the_consumer_to_validate(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)
    else:
        monkeypatch.setenv("STUDIO_TOOLS_ROOT", raw)
    got = settings.studio_tools_root_env()
    assert got == (None if expected is None else Path(expected))

"""models.yaml schema and the eight load-time rules (L10 §3.2, §3.3): one counter-example per rule at least."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.models.conftest import (
    ANTHROPIC_RECORD,
    DEEPSEEK_RECORD,
    GEMINI_RECORD,
    OPENAI_RECORD,
    env_getter,
    record_dict,
)
from topdown_agent.models.config import (
    ModelConfigError,
    ModelRecord,
    ModelsConfig,
    check_config,
    config_path,
    load_models_config,
    parse_models_config,
    save_models_config,
)

Doc = dict[str, Any]


def valid_doc() -> Doc:
    aux = record_dict(ANTHROPIC_RECORD, reasoning={"effort": "low", "display": "omitted"})
    aux["capabilities"]["max_output_tokens"] = 8192
    return {"version": 1, "models": {"main": record_dict(ANTHROPIC_RECORD), "aux": aux}}


def parse(doc: Doc, state_dir: Path) -> ModelsConfig:
    return parse_models_config(yaml.safe_dump(doc), state_dir=state_dir, env_getter=env_getter)


def set_path(doc: Doc, dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = doc
    for key in parents:
        node = node[key]
    node[leaf] = value


def del_path(doc: Doc, dotted: str) -> None:
    *parents, leaf = dotted.split(".")
    node = doc
    for key in parents:
        node = node[key]
    del node[leaf]


def setting(**values: Any) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        for dotted, value in values.items():
            set_path(doc, dotted.replace("__", "."), value)

    return mutate


def test_valid_document_loads_with_reasoning_field(state_dir: Path) -> None:
    doc = valid_doc()
    doc["models"]["vision"] = record_dict(ANTHROPIC_RECORD)
    config = parse(doc, state_dir)
    assert set(config.models) == {"main", "aux", "vision"}
    assert config.models["main"].capabilities.reasoning_field is None


@pytest.mark.parametrize("record", [OPENAI_RECORD, DEEPSEEK_RECORD], ids=["openai", "deepseek"])
def test_valid_openai_compat_records_load(state_dir: Path, record: Doc) -> None:
    doc = valid_doc()
    doc["models"]["aux"] = record_dict(record)
    assert parse(doc, state_dir).models["aux"].protocol == "openai_compat"


def test_gemini_record_passes_validation(state_dir: Path) -> None:
    doc = valid_doc()
    no_effort = {"effort": None, "display": None}
    gemini = record_dict(OPENAI_RECORD, protocol="gemini", provider="google", reasoning=no_effort)
    gemini["capabilities"]["reasoning"] = "none"
    doc["models"]["aux"] = gemini
    assert parse(doc, state_dir).models["aux"].protocol == "gemini"


def test_unparseable_yaml_is_rejected(state_dir: Path) -> None:
    with pytest.raises(ModelConfigError) as info:
        parse_models_config("version: [1\n", state_dir=state_dir, env_getter=env_getter)
    assert info.value.code == "MODEL_CONFIG_INVALID"


# (rule, mutation, error path prefix expected in the error list)
REJECTIONS: list[tuple[str, Callable[[Doc], None], str]] = [
    ("1-extra-top-key", setting(defaults={}), "defaults"),
    ("1-version-2", setting(version=2), "version"),
    ("2-missing-aux", lambda d: del_path(d, "models.aux"), "models"),
    ("2-unknown-role", setting(models__draft=record_dict(ANTHROPIC_RECORD)), "models.draft"),
    ("3-missing-field", lambda d: del_path(d, "models.main.capabilities.reasoning_field"),
     "models.main.capabilities.reasoning_field"),
    ("3-extra-field", setting(models__main__timeout__first_byte=30), "models.main.timeout.first_byte"),
    ("3-bool-as-string", setting(models__main__capabilities__vision="yes"), "models.main.capabilities.vision"),
    ("3-int-as-string", setting(models__main__capabilities__context_window="1000"),
     "models.main.capabilities.context_window"),
    ("3-reasoning-field-type", setting(models__main__capabilities__reasoning_field=1),
     "models.main.capabilities.reasoning_field"),
    ("4-not-http", setting(models__main__base_url="ftp://api.anthropic.com"), "models.main"),
    ("4-plain-http-remote", setting(models__main__base_url="http://api.anthropic.com"), "models.main"),
    ("5-connect-low", setting(models__main__timeout__connect=0.5), "models.main"),
    ("5-idle-high", setting(models__main__timeout__idle=601), "models.main"),
    ("5-total-low", setting(models__main__timeout__total=30), "models.main"),
    ("5-idle-not-below-total", setting(models__main__timeout__idle=600, models__main__timeout__total=600),
     "models.main"),
    ("6-main-without-tools", setting(models__main__capabilities__tool_calling=False,
                                     models__main__capabilities__parallel_tool_calls=False), "models"),
    ("6-parallel-without-tools", setting(models__aux__capabilities__tool_calling=False), "models.aux"),
    ("6-vision-role-without-vision", setting(models__vision=record_dict(
        ANTHROPIC_RECORD, capabilities={**ANTHROPIC_RECORD["capabilities"], "vision": False})), "models"),
    ("6-anthropic-reasoning-effort", setting(models__main__capabilities__reasoning="effort"), "models.main"),
    ("6-openai-strict", setting(models__aux=record_dict(
        OPENAI_RECORD, capabilities={**OPENAI_RECORD["capabilities"], "strict_tools": True})), "models.aux"),
    ("6-openai-explicit-cache", setting(models__aux=record_dict(
        OPENAI_RECORD, capabilities={**OPENAI_RECORD["capabilities"], "prompt_cache": "explicit"})), "models.aux"),
    ("6-openai-adaptive", setting(models__aux=record_dict(
        OPENAI_RECORD, reasoning={"effort": None, "display": None},
        capabilities={**OPENAI_RECORD["capabilities"], "reasoning": "adaptive"})), "models.aux"),
    ("6-field-without-official-package", setting(models__aux=record_dict(DEEPSEEK_RECORD, provider="moonshot")),
     "models.aux"),
    ("7-anthropic-effort-null", setting(models__main__reasoning__effort=None), "models.main"),
    ("7-anthropic-effort-unknown", setting(models__main__reasoning__effort="minimal"), "models.main.reasoning.effort"),
    ("7-openai-effort-unknown", setting(models__aux=record_dict(OPENAI_RECORD, reasoning={"effort": "minimal",
                                                                                          "display": None})),
     "models.aux.reasoning.effort"),
    ("7-effort-without-effort-capability", setting(models__aux=record_dict(DEEPSEEK_RECORD, reasoning={
        "effort": "low", "display": None})), "models.aux"),
    ("7-display-on-openai", setting(models__aux=record_dict(OPENAI_RECORD, reasoning={"effort": "high",
                                                                                      "display": "omitted"})),
     "models.aux"),
    ("8-secret-missing", setting(models__main__api_key="secret:not-there"), "models.main.api_key"),
    ("8-env-unset", setting(models__aux__api_key="env:UNSET_TEST_VAR"), "models.aux.api_key"),
    ("8-none-on-public-host", setting(models__main__api_key="none"), "models.main"),
    ("8-bad-reference", setting(models__main__api_key="secret:../escape"), "models.main"),
]


@pytest.mark.parametrize(("mutate", "path"), [r[1:] for r in REJECTIONS], ids=[r[0] for r in REJECTIONS])
def test_rule_violation_is_rejected_with_field_path(state_dir: Path, mutate: Callable[[Doc], None], path: str) -> None:
    doc = valid_doc()
    mutate(doc)
    with pytest.raises(ModelConfigError) as info:
        parse(doc, state_dir)
    paths = [p for p, _ in info.value.errors]
    assert any(p.startswith(path) for p in paths), info.value.errors


def test_every_rule_has_a_counter_example() -> None:
    assert {r[0].split("-")[0] for r in REJECTIONS} == {str(n) for n in range(1, 9)}


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_openai_compat_accepts_xhigh_and_max_efforts(state_dir: Path, effort: str) -> None:
    doc = valid_doc()
    doc["models"]["aux"] = record_dict(OPENAI_RECORD, reasoning={"effort": effort, "display": None})
    parsed = parse(doc, state_dir)
    assert parsed.models["aux"].reasoning.effort == effort


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_gemini_accepts_supported_reasoning_efforts(state_dir: Path, effort: str) -> None:
    doc = valid_doc()
    gemini = record_dict(GEMINI_RECORD, reasoning={"effort": effort, "display": None})
    gemini["capabilities"]["reasoning"] = "effort"
    doc["models"]["aux"] = gemini
    assert parse(doc, state_dir).models["aux"].reasoning.effort == effort


@pytest.mark.parametrize(
    ("cap_reasoning", "effort"),
    [("adaptive", None), ("field", None), ("effort", "xhigh"), ("effort", "max"), ("effort", None), ("none", "low")],
)
def test_gemini_rejects_unsupported_reasoning_combinations(
    state_dir: Path, cap_reasoning: str, effort: str | None,
) -> None:
    doc = valid_doc()
    gemini = record_dict(GEMINI_RECORD, reasoning={"effort": effort, "display": None})
    gemini["capabilities"]["reasoning"] = cap_reasoning
    doc["models"]["aux"] = gemini
    with pytest.raises(ModelConfigError) as info:
        parse(doc, state_dir)
    assert any(p.startswith("models.aux") for p, _ in info.value.errors), info.value.errors


def test_secret_with_loose_mode_is_rejected_at_load(state_dir: Path) -> None:
    secret = state_dir / "secrets" / "models" / "anthropic-main"
    os.chmod(secret, 0o644)
    with pytest.raises(ModelConfigError) as info:
        parse(valid_doc(), state_dir)
    assert sorted(p for p, _ in info.value.errors) == ["models.aux.api_key", "models.main.api_key"]


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:18400", "http://localhost:11434/v1", "https://10.1.2.3/v1"])
def test_none_key_is_allowed_on_local_or_private_hosts(state_dir: Path, base_url: str) -> None:
    doc = valid_doc()
    set_path(doc, "models.main.api_key", "none")
    set_path(doc, "models.main.base_url", base_url)
    assert parse(doc, state_dir).models["main"].api_key == "none"


def test_error_messages_never_contain_key_material(state_dir: Path) -> None:
    doc = valid_doc()
    set_path(doc, "models.main.timeout.idle", 5)
    with pytest.raises(ModelConfigError) as info:
        parse(doc, state_dir)
    assert "sk-test" not in str(info.value)


def test_missing_file_loads_as_not_configured(state_dir: Path) -> None:
    assert load_models_config(state_dir, env_getter=env_getter) is None


def test_save_then_load_round_trips_with_mode_0600(state_dir: Path) -> None:
    config = parse(valid_doc(), state_dir)
    save_models_config(config, state_dir=state_dir, env_getter=env_getter)
    path = config_path(state_dir)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_models_config(state_dir, env_getter=env_getter) == config


def test_save_with_unset_env_key_writes_config_and_returns_warning(state_dir: Path) -> None:
    doc = valid_doc()
    set_path(doc, "models.aux.api_key", "env:TEST_MODEL_KEY")
    config = parse(doc, state_dir)
    warnings = save_models_config(config, state_dir=state_dir, env_getter=lambda _name: None)
    path = config_path(state_dir)
    assert path.exists() and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(warnings) == 1
    assert warnings[0].path == "models.aux.api_key"
    assert warnings[0].code == "MODEL_ENV_VAR_UNSET"
    assert warnings[0].env_var == "TEST_MODEL_KEY"


def test_save_with_missing_secret_file_writes_nothing(state_dir: Path) -> None:
    doc = valid_doc()
    config = parse(doc, state_dir)
    (state_dir / "secrets" / "models" / "anthropic-main").unlink()
    with pytest.raises(ModelConfigError):
        save_models_config(config, state_dir=state_dir, env_getter=env_getter)
    assert not config_path(state_dir).exists()


def test_invalid_file_on_disk_fails_load(state_dir: Path) -> None:
    path = config_path(state_dir)
    path.parent.mkdir(parents=True)
    doc = valid_doc()
    del doc["models"]["aux"]
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ModelConfigError):
        load_models_config(state_dir, env_getter=env_getter)


# Single-record rules 4-8 must hold on every public entry point, not only on whole-file parsing.
BAD_RECORDS = {
    "plain-http-remote": {"base_url": "http://evil.example"},
    "none-key-public-host": {"api_key": "none"},
    "negative-connect": {"timeout": {"connect": -1, "idle": 240, "total": 900}},
    "openai-only-effort": {"reasoning": {"effort": None, "display": "omitted"}},
}


@pytest.mark.parametrize("overrides", BAD_RECORDS.values(), ids=BAD_RECORDS.keys())
def test_model_record_model_validate_applies_record_rules(overrides: Doc) -> None:
    with pytest.raises(ValueError):
        ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD, **overrides))


@pytest.mark.parametrize("overrides", BAD_RECORDS.values(), ids=BAD_RECORDS.keys())
def test_model_record_constructor_applies_record_rules(overrides: Doc) -> None:
    with pytest.raises(ValueError):
        ModelRecord(**record_dict(ANTHROPIC_RECORD, **overrides))


@pytest.mark.parametrize("overrides", BAD_RECORDS.values(), ids=BAD_RECORDS.keys())
def test_check_config_applies_record_rules_to_prebuilt_config(state_dir: Path, overrides: Doc) -> None:
    good = ModelRecord.model_validate(record_dict(ANTHROPIC_RECORD))
    raw = record_dict(ANTHROPIC_RECORD, **overrides)
    bad = ModelRecord.model_construct(**{**raw, "timeout": good.timeout.model_construct(**raw["timeout"]),
                                         "reasoning": good.reasoning.model_construct(**raw["reasoning"]),
                                         "capabilities": good.capabilities})
    config = ModelsConfig.model_construct(version=1, models={"main": bad, "aux": good})
    with pytest.raises(ModelConfigError) as info:
        check_config(config, state_dir=state_dir, env_getter=env_getter)
    assert [p for p, _ in info.value.errors] == ["models.main"]

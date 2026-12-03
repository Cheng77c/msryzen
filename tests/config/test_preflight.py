from __future__ import annotations

from pathlib import Path

import anthropic
import httpx
import openai
import pytest

from topdown_agent.config import preflight as pf
from topdown_agent.models.errors import ModelCallError
from topdown_agent.models.secrets import SecretError, write_secret


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    monkeypatch.delenv("TEST_PREFLIGHT_KEY", raising=False)


def _write_models_yaml(state_dir: Path, *, secret_env_var: str | None = "TEST_PREFLIGHT_KEY") -> None:
    import yaml

    from tests.models.conftest import ANTHROPIC_RECORD, record_dict

    cfg_dir = state_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    write_secret(state_dir, "anthropic-main", "sk-test-main")
    rec = record_dict(ANTHROPIC_RECORD, model="claude-haiku-4-5", base_url="https://relay.example")
    if secret_env_var:
        rec["api_key"] = f"env:{secret_env_var}"
    doc = {"version": 1, "models": {"main": rec, "aux": rec}}
    (cfg_dir / "models.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def test_classify_auth_error_is_fatal():
    assert pf._classify(ModelCallError("authentication", status_code=401)) == pf.Level.FATAL
    assert pf._classify(ModelCallError("permission", status_code=403)) == pf.Level.FATAL
    assert pf._classify(SecretError("missing key")) == pf.Level.FATAL


@pytest.mark.parametrize("exc_factory", [
    lambda: anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")),
    lambda: openai.RateLimitError(
        "429", response=httpx.Response(429, request=httpx.Request("POST", "https://example.invalid")), body=None,
    ),
    lambda: ModelCallError("upstream", status_code=503),
])
def test_classify_transient_is_warn(exc_factory):
    assert pf._classify(exc_factory()) == pf.Level.WARN


def test_unconfigured_models_yaml_is_not_fatal(monkeypatch):
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "1")
    called = []
    monkeypatch.setattr(pf, "_probe_profile", lambda name: called.append(name))
    report = pf.build_report(probe=True)
    assert called == []
    assert not report.has_fatal()
    by_domain = {item.domain: item for item in report.items}
    assert by_domain["models.config"].level is pf.Level.INFO
    assert by_domain["models.config"].fields["configured"] is False


def test_build_report_unset_env_key_warns_without_fatal_when_probe_disabled(tmp_path: Path) -> None:
    _write_models_yaml(tmp_path / "state")
    report = pf.build_report(probe=False)
    assert not report.has_fatal()
    assert any(item.level is pf.Level.WARN and item.domain == "models.main.api_key" for item in report.items)


def test_probe_disabled_skips_network(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TEST_PREFLIGHT_KEY", "sk-test")
    _write_models_yaml(tmp_path / "state")
    called = []
    monkeypatch.setattr(pf, "_probe_profile", lambda name: called.append(name))
    report = pf.build_report(probe=False)
    assert called == []
    assert not report.has_fatal()


def test_auth_error_makes_report_fatal(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TEST_PREFLIGHT_KEY", "sk-test")
    _write_models_yaml(tmp_path / "state")
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "1")

    def _boom(_name):
        raise ModelCallError("authentication", status_code=401)

    monkeypatch.setattr(pf, "_probe_profile", _boom)
    report = pf.build_report(probe=True)
    assert report.has_fatal()


def test_network_error_is_not_fatal(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TEST_PREFLIGHT_KEY", "sk-test")
    _write_models_yaml(tmp_path / "state")
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "1")

    def _net(_name):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(pf, "_probe_profile", _net)
    report = pf.build_report(probe=True)
    assert not report.has_fatal()
    assert any(i.level is pf.Level.WARN for i in report.items)


def test_run_preflight_raises_systemexit_on_fatal(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("TEST_PREFLIGHT_KEY", "sk-test")
    _write_models_yaml(tmp_path / "state")
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "1")
    monkeypatch.setattr(
        pf, "_probe_profile",
        lambda _name: (_ for _ in ()).throw(ModelCallError("authentication", status_code=401)),
    )
    with pytest.raises(SystemExit):
        pf.run_preflight(probe=True)


def test_invalid_models_yaml_is_fatal_with_clean_domain(tmp_path: Path):
    cfg_dir = tmp_path / "state" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "models.yaml").write_text("version: 99\nmodels: {}\n", encoding="utf-8")
    report = pf.build_report(probe=False)
    assert report.has_fatal()
    fatal = [i for i in report.items if i.level is pf.Level.FATAL]
    assert fatal
    assert all(not i.domain.endswith(".") for i in fatal), [i.domain for i in fatal]


def test_version_readers_tolerate_undecodable_files(tmp_path: Path):
    from scripts.ops import backup_state

    bad = tmp_path / "VERSION"
    bad.write_bytes(b"\xff\xfe\x00bad")
    assert pf._read_version_marker(bad) is None
    assert pf._read_text_stripped(bad) is None
    assert backup_state._read_text_stripped(bad) is None


def test_check_models_doctor_unconfigured_returns_warn_line(tmp_path: Path) -> None:
    state_dir = tmp_path / "empty-state"
    report = pf.check_models_doctor(state_dir, env_getter=lambda _name: None)
    assert not report.has_fatal()
    assert pf.format_models_doctor(report) == [
        '[WARN] 模型：未配置，请在“设置 → 模型”中完成配置',
    ]


def test_check_models_doctor_probe_ok_via_fake_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    from tests.agent.fake_upstream import FakeUpstream, chat_reply
    from tests.models.conftest import OPENAI_RECORD, record_dict

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    upstream = FakeUpstream()
    try:
        upstream.routes["/v1/chat/completions"] = lambda _req: (
            200,
            {"content-type": "text/event-stream"},
            chat_reply("pong"),
        )
        state_dir = tmp_path / "doctor-ok"
        cfg_dir = state_dir / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        rec = record_dict(
            OPENAI_RECORD,
            model="fake-doctor-model",
            base_url=f"{upstream.url}/v1",
            api_key="none",
        )
        doc = {"version": 1, "models": {"main": rec, "aux": rec}}
        (cfg_dir / "models.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        report = pf.check_models_doctor(state_dir, env_getter=lambda _name: None)
        assert not report.has_fatal()
        assert pf.format_models_doctor(report) == [
            "[OK] 模型 main：连通（fake-doctor-model）",
        ]
    finally:
        upstream.close()


def test_check_models_doctor_probe_failure_redacts_key_and_t5_goes_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "doctor-fail"
    fake_key = "sk-test-XXXXsecret9876543210"
    _write_models_yaml(state_dir)

    def _boom(_name: str) -> None:
        raise RuntimeError(f"upstream failed with Authorization: Bearer {fake_key}")

    monkeypatch.setattr(pf, "_probe_profile", _boom)

    def _env_getter(name: str) -> str | None:
        return fake_key if name == "TEST_PREFLIGHT_KEY" else None

    report = pf.check_models_doctor(state_dir, env_getter=_env_getter)
    lines = pf.format_models_doctor(report)
    assert len(lines) == 1
    assert lines[0].startswith("[FAIL] 模型 main：连通失败（")
    assert lines[0].endswith("），请检查接口地址与密钥")
    assert fake_key not in lines[0]
    assert "Bearer" not in lines[0]

    # T-5 red check: disabling redaction causes the fake key to leak into doctor output.
    monkeypatch.setattr(pf, "_redact_text", lambda text: text)
    unredacted_report = pf.check_models_doctor(
        state_dir, env_getter=lambda name: fake_key if name == "TEST_PREFLIGHT_KEY" else None
    )
    unredacted_lines = pf.format_models_doctor(unredacted_report)
    assert fake_key in unredacted_lines[0]


@pytest.mark.parametrize(
    ("protocol", "base_record", "expected_cap_key", "forbidden_cap_key"),
    [
        ("gemini", "GEMINI_RECORD", "max_output_tokens", "max_tokens"),
        ("openai_compat", "OPENAI_RECORD", "max_tokens", "max_output_tokens"),
        ("anthropic", "ANTHROPIC_RECORD", "max_tokens", "max_output_tokens"),
    ],
)
def test_probe_profile_uses_protocol_correct_output_token_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    base_record: str,
    expected_cap_key: str,
    forbidden_cap_key: str,
) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    from tests.models import conftest as models_conftest
    from topdown_agent.models import factory as model_factory
    from topdown_agent.models.config import ModelRecord, ModelsConfig

    seen_bound: list[dict] = []

    class StrictProbeModel(GenericFakeChatModel):
        def bind(self, **kwargs):
            if forbidden_cap_key in kwargs:
                raise TypeError(f"extra_forbidden: {forbidden_cap_key}")
            seen_bound.append(dict(kwargs))
            return super().bind(**kwargs)

        async def ainvoke(self, input, config=None, **kwargs):
            if forbidden_cap_key in kwargs:
                raise TypeError(f"extra_forbidden: {forbidden_cap_key}")
            assert kwargs.get(expected_cap_key) == 16
            return AIMessage(content="pong")

    raw = getattr(models_conftest, base_record)
    rec = ModelRecord.model_validate(models_conftest.record_dict(raw, api_key="none", base_url="http://127.0.0.1:9/v1"))
    cfg = ModelsConfig(version=1, models={"main": rec, "aux": rec})
    model_factory.activate(cfg, state_dir=tmp_path, env_getter=lambda _name: None)
    monkeypatch.setattr(
        pf,
        "get_model",
        lambda _role, thinking_off=True: StrictProbeModel(messages=iter([AIMessage(content="pong")])),
    )

    pf._probe_profile("main")
    assert seen_bound == [{expected_cap_key: 16}]


"""Startup echo of the deployment settings (L6 §7.1), one log record per line, readable by field."""
from __future__ import annotations

import importlib
import io
import json
import logging
import subprocess
from pathlib import Path

import pytest

from topdown_agent.config import preflight as pf
from topdown_agent.config.settings import COMPACTION_ENV
from topdown_agent.models.secrets import write_secret

_ECHOED = (
    "VIEWER_TD_URL", "VIEWER_TD_PUBLIC_BASE_URL", "JOB_MONITOR_ENABLED", "LANGSMITH_TRACING", "LOG_JSON",
    "STUDIO_AUTOSEARCH_RPC_RETRY_S", "STUDIO_SANDBOX_DENY_READ_EXTRA", "STUDIO_SANDBOX_READONLY_EXTRA",
    "STUDIO_SANDBOX_EXEC_PREFIXES",
)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("LLM_PREFLIGHT_PROBE", "0")
    for name in (*_ECHOED, "STUDIO_RECURSION_LIMIT", *(env_name for _, env_name in COMPACTION_ENV)):
        monkeypatch.delenv(name, raising=False)


def _items(report: pf.PreflightReport) -> dict[str, pf.Item]:
    return {i.domain: i for i in report.items}


def test_each_deployment_variable_is_echoed_with_its_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOB_MONITOR_ENABLED", "1")
    monkeypatch.setenv("LOG_JSON", "true")
    items = _items(pf.build_report(probe=False))
    assert items["JOB_MONITOR_ENABLED"].message == "1 (source=env)"
    assert items["LOG_JSON"].message == "true (source=env)"
    assert items["LANGSMITH_TRACING"].message == "<unset> (source=default)"
    assert items["LOG_JSON"].fields == {"value": "true", "source": "env"}
    assert items["LANGSMITH_TRACING"].fields == {"value": None, "source": "default"}
    assert all(name in items for name in _ECHOED)


def test_a_viewer_api_without_a_public_address_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer:8765")
    item = _items(pf.build_report(probe=False))["VIEWER_TD_PUBLIC_BASE_URL"]
    assert item.level is pf.Level.WARN and "VIEWER_TD_URL" in item.message
    assert not pf.build_report(probe=False).has_fatal()


@pytest.mark.parametrize("env", [
    {},                                                                        # neither: local defaults
    {"VIEWER_TD_URL": "http://viewer:8765", "VIEWER_TD_PUBLIC_BASE_URL": "http://host:50005"},
    {"VIEWER_TD_PUBLIC_BASE_URL": "http://host:50005"},
])
def test_no_viewer_warning_unless_only_the_api_address_is_set(monkeypatch: pytest.MonkeyPatch, env: dict) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    report = pf.build_report(probe=False)
    assert all(i.level is pf.Level.INFO for i in report.items), report.render()


def test_the_app_version_is_the_checkouts_commit() -> None:
    repo = Path(pf.__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    item = _items(pf.build_report(probe=False))["app.version"]
    assert item.message == f"{head} (source=git)" and item.fields == {"value": head}


def _without_git(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    def _no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(pf, "_REPO", repo)
    monkeypatch.setattr(pf.subprocess, "run", _no_git)


def test_without_git_the_app_version_is_unknown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "app"
    repo.mkdir()
    _without_git(monkeypatch, repo)
    item = _items(pf.build_report(probe=False))["app.version"]
    assert item.message == "unknown (source=default)" and item.fields == {"value": "unknown"}


def test_without_git_the_app_version_reads_git_head(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "app"
    head = "a" * 40
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "main").write_text(f"{head}\n", encoding="utf-8")
    _without_git(monkeypatch, repo)
    item = _items(pf.build_report(probe=False))["app.version"]
    assert item.message == f"{head} (source=git)" and item.fields == {"value": head}


# ── the log records run_preflight writes ────────────────────────────────────


def _json_log(run) -> list[dict]:
    """Records ``run()`` logs, rendered by langgraph_api's LOG_JSON formatter."""
    root_level = logging.getLogger().level
    lg = importlib.import_module("langgraph_api.logging")
    logging.getLogger().setLevel(root_level)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(lg.OTLPFormatter(None, None, "%"))
    pf.logger.addHandler(handler)
    previous = pf.logger.level
    pf.logger.setLevel(logging.INFO)
    try:
        run()
    finally:
        pf.logger.removeHandler(handler)
        pf.logger.setLevel(previous)
    return [json.loads(line) for line in buf.getvalue().splitlines()]


def _write_models_yaml(state_dir: Path) -> None:
    import yaml

    from tests.models.conftest import ANTHROPIC_RECORD, record_dict

    cfg_dir = state_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    write_secret(state_dir, "anthropic-main", "sk-main-0000")
    rec = record_dict(ANTHROPIC_RECORD, model="claude-haiku-4-5", base_url="http://127.0.0.1:18321")
    doc = {"version": 1, "models": {"main": rec, "aux": rec}}
    (cfg_dir / "models.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def test_every_line_is_its_own_record_with_its_key_as_a_field(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write_models_yaml(tmp_path / "state")
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer:8765")
    records = _json_log(lambda: pf.run_preflight(probe=False))
    assert records[0]["event"] == "Config preflight OK"
    by_key = {r["preflight_key"]: r for r in records[1:]}
    main = by_key["llm.main"]
    assert (main["model"], main["base_url"], main["protocol"]) == (
        "claude-haiku-4-5", "http://127.0.0.1:18321", "anthropic",
    )
    assert main["event"].startswith("llm.main: model=claude-haiku-4-5 ")
    public = by_key["VIEWER_TD_PUBLIC_BASE_URL"]
    assert (public["level"], public["preflight_level"], public["source"]) == ("warning", "WARN", "default")
    assert by_key["VIEWER_TD_URL"]["value"] == "http://viewer:8765"
    assert "sk-main-0000" not in json.dumps(records)


def test_a_failed_preflight_logs_its_header_and_items_before_exiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_RECURSION_LIMIT", "0")

    def _run() -> None:
        with pytest.raises(SystemExit):
            pf.run_preflight(probe=False)

    records = _json_log(_run)
    assert (records[0]["event"], records[0]["level"]) == ("Config preflight FAILED", "error")
    assert any(r.get("preflight_level") == "FATAL" for r in records[1:])


@pytest.mark.parametrize("explicit", [True, False])
def test_the_state_directory_is_echoed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit: bool) -> None:
    """PY-4: the state directory (Settings.state_dir) is in the startup report, as set or as
    defaulted to the deployment workspace."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    if explicit:
        monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    else:
        monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    want = tmp_path / ("state" if explicit else "ws")
    item = _items(pf.build_report(probe=False))["state"]
    assert item.level is pf.Level.INFO
    assert item.message == f"dir={want}" and item.fields == {"value": str(want)}


@pytest.mark.parametrize("raw, value, source", [(None, 2000, "default"), ("35", 35, "env")])
def test_recursion_limit_is_echoed(monkeypatch: pytest.MonkeyPatch, raw, value, source) -> None:
    monkeypatch.delenv("STUDIO_RECURSION_LIMIT", raising=False)
    if raw is not None:
        monkeypatch.setenv("STUDIO_RECURSION_LIMIT", raw)
    item = _items(pf.build_report(probe=False))["STUDIO_RECURSION_LIMIT"]
    assert item.level is pf.Level.INFO
    assert item.fields == {"value": value, "source": source}


@pytest.mark.parametrize("var", [
    "STUDIO_SANDBOX_DENY_READ_EXTRA", "STUDIO_SANDBOX_READONLY_EXTRA", "STUDIO_SANDBOX_EXEC_PREFIXES",
])
@pytest.mark.parametrize("raw, value, source", [
    (None, [], "default"),
    ("", [], "env"),
    ('["/data/a"]', ["/data/a"], "env"),
])
def test_sandbox_path_lists_are_echoed(monkeypatch: pytest.MonkeyPatch, var, raw, value, source) -> None:
    if raw is not None:
        monkeypatch.setenv(var, raw)
    item = _items(pf.build_report(probe=False))[var]
    assert item.level is pf.Level.INFO
    assert item.fields == {"value": value, "source": source}


@pytest.mark.parametrize("var", [
    "STUDIO_SANDBOX_DENY_READ_EXTRA", "STUDIO_SANDBOX_READONLY_EXTRA", "STUDIO_SANDBOX_EXEC_PREFIXES",
])
def test_invalid_sandbox_path_list_fails_preflight_at_startup(monkeypatch: pytest.MonkeyPatch, var) -> None:
    monkeypatch.setenv(var, "/a,/b")
    report = pf.build_report(probe=False)
    assert report.has_fatal()
    with pytest.raises(SystemExit):
        pf.run_preflight(probe=False)


def test_compaction_settings_are_echoed_with_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_COMPACTION_TRIGGER_CAP_TOKENS", "200000")
    monkeypatch.setenv("STUDIO_COMPACTION_TAIL_TOKENS", "12000")
    items = _items(pf.build_report(probe=False))
    for _, env_name in COMPACTION_ENV:
        assert env_name in items
        assert items[env_name].level is pf.Level.INFO
    assert items["STUDIO_COMPACTION_TRIGGER_CAP_TOKENS"].fields == {"value": 200_000, "source": "env"}
    assert items["STUDIO_COMPACTION_TAIL_TOKENS"].fields == {"value": 12_000, "source": "env"}
    assert items["STUDIO_COMPACTION_TRIGGER_RATIO"].fields == {"value": 0.8, "source": "default"}
    assert items["STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS"].fields == {"value": None, "source": "default"}

    records = _json_log(lambda: pf.run_preflight(probe=False))
    by_key = {row["preflight_key"]: row for row in records[1:]}
    assert by_key["STUDIO_COMPACTION_TRIGGER_CAP_TOKENS"]["value"] == 200_000
    assert by_key["STUDIO_COMPACTION_TRIGGER_CAP_TOKENS"]["source"] == "env"
    assert by_key["STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS"]["value"] == 1_000_000
    assert by_key["STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS"]["source"] == "default"


@pytest.mark.parametrize(
    ("env_name", "field_name", "raw"),
    [
        ("STUDIO_COMPACTION_TRIGGER_RATIO", "trigger_ratio", "1.5"),
        ("STUDIO_COMPACTION_TARGET_RATIO", "target_ratio", "0"),
        ("STUDIO_COMPACTION_BYPASS_RATIO", "bypass_ratio", "1.0"),
        ("STUDIO_COMPACTION_TAIL_TOKENS", "tail_tokens", "0"),
    ],
)
def test_invalid_compaction_env_fails_preflight_at_startup(
    monkeypatch: pytest.MonkeyPatch, env_name: str, field_name: str, raw: str,
) -> None:
    monkeypatch.setenv(env_name, raw)
    report = pf.build_report(probe=False)
    assert report.has_fatal()
    domain = f"settings.compaction.{field_name}"
    assert any(item.level is pf.Level.FATAL and item.domain == domain for item in report.items)
    with pytest.raises(SystemExit):
        pf.run_preflight(probe=False)

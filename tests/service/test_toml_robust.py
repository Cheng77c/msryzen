"""A broken tool_service.toml must not stop the backend: it is ignored and reported."""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import HumanMessage

from topdown_agent.agent.prompts import build_prompt_messages
from topdown_agent.service import limits
from topdown_agent.service.service import ToolService, config_warnings

GOOD = '[process]\nheartbeat_interval = 7.0\n'
BAD = {
    "duplicate-table": (b'[tools.sage]\nbinary = "a"\n[tools.sage]\nbinary = "b"\n', 3),
    "syntax": (b'[process]\nheartbeat_interval = = 5\n', 2),
    "encoding": (b'[process]\n# \xff\xfe bad bytes\n', 2),
}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    limits.reset_resolution()
    yield
    limits.reset_resolution()


@pytest.mark.parametrize("kind", BAD)
def test_bad_file_is_ignored_and_reported(kind, monkeypatch, tmp_path):
    body, line = BAD[kind]
    cfg = tmp_path / "bad.toml"
    cfg.write_bytes(body)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    svc = ToolService.auto()                       # must not raise
    assert "toppic" in svc.list_tools()
    (w,) = config_warnings()
    assert w["file"] == str(cfg) and w["line"] == line
    assert str(cfg) in w["message"] and f"第 {line} 行" in w["message"]
    assert w["fallback"] == "已改用内置默认配置"


def test_falls_back_to_next_file_in_search_order(monkeypatch, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_bytes(BAD["syntax"][0])
    (tmp_path / "tool_service.toml").write_text(GOOD)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad))
    svc = ToolService.auto()
    assert svc.config.heartbeat_interval == 7.0    # the cwd file was used
    (w,) = config_warnings()
    assert w["file"] == str(bad) and w["fallback"] == f"已改用 {tmp_path / 'tool_service.toml'}"


def test_good_config_has_no_warning_and_clears_old_ones(monkeypatch, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_bytes(BAD["syntax"][0])
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    assert config_warnings()
    cfg.write_text(GOOD)
    assert config_warnings()                 # fixed for the process: needs a restart
    assert "需重启" in config_warnings()[0]["text"]
    limits.reset_resolution()                # = restart
    ToolService.auto()
    assert config_warnings() == []


def test_warning_reaches_the_agent_prompt_every_turn(monkeypatch, tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_bytes(BAD["duplicate-table"][0])
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    msgs = [HumanMessage(content="hi")]
    out = build_prompt_messages({}, msgs)
    assert any("工具配置告警" in str(m.content) and str(cfg) in str(m.content) for m in out)
    cfg.write_text(GOOD)
    limits.reset_resolution()
    ToolService.auto()
    out = build_prompt_messages({}, msgs)
    assert not any("工具配置告警" in str(m.content) for m in out)


def test_from_config_file_still_raises_valueerror(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_bytes(BAD["syntax"][0])
    with pytest.raises(ValueError, match="invalid TOML"):
        ToolService.from_config_file(cfg)


@pytest.mark.asyncio
async def test_startup_warnings_endpoint(monkeypatch, tmp_path):
    from topdown_agent.api.system import get_startup_warnings
    cfg = tmp_path / "bad.toml"
    cfg.write_bytes(BAD["syntax"][0])
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    body = await get_startup_warnings()
    assert len(body["warnings"]) == 1 and "第 2 行" in body["warnings"][0]


SECRET = "SECRET_TOKEN_EXAMPLE"
LEAKY = {
    "dup-table-name": f'[tools.{SECRET}]\nx = 1\n[tools.{SECRET}]\ny = 2\n'.encode(),
    "bad-value": f'[process]\nheartbeat_interval = "{SECRET}"\n'.encode(),
    "syntax": f'[process]\nproxy = http://user:{SECRET}@h\n'.encode(),
    "unregistered-tool": f'[tools.{SECRET}]\nbinary = "x"\n'.encode(),
}


def _everything_shown(caplog, prompt_msgs) -> str:
    import json
    from topdown_agent.api.system import get_startup_warnings
    import asyncio
    shown = json.dumps(config_warnings(), ensure_ascii=False)
    shown += json.dumps(asyncio.run(get_startup_warnings()), ensure_ascii=False)
    shown += "".join(str(m.content) for m in prompt_msgs)
    shown += caplog.text
    return shown


@pytest.mark.parametrize("kind", LEAKY)
def test_warning_never_carries_file_content(kind, monkeypatch, tmp_path, caplog):
    cfg = tmp_path / "leaky.toml"
    cfg.write_bytes(LEAKY[kind])
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    assert config_warnings(), "the file must have been rejected"
    shown = _everything_shown(caplog, build_prompt_messages({}, [HumanMessage(content="hi")]))
    assert SECRET not in shown
    assert str(cfg) in shown


def test_affected_tools_are_marked_in_tool_list_and_prompt(monkeypatch, tmp_path):
    import asyncio
    from topdown_agent.api import tools_meta
    cfg = tmp_path / "bad.toml"
    cfg.write_bytes(b'[tools.sage]\nbinary = "a"\n[tools.sage]\nbinary = "b"\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    svc = ToolService.auto()
    monkeypatch.setattr(tools_meta, "_service", lambda: svc)
    out = asyncio.run(tools_meta.list_tools())
    rows = {t["name"]: t for t in out["tools"]}
    assert "第 3 行" in rows["sage"]["config_note"] and "已改用内置默认配置" in rows["sage"]["config_note"]
    assert "config_note" not in rows["toppic"]
    msgs = build_prompt_messages({}, [HumanMessage(content="hi")])
    assert any("受影响的工具：sage" in str(m.content) for m in msgs)


def test_startup_endpoint_names_the_replacement(monkeypatch, tmp_path):
    import asyncio
    from topdown_agent.api.system import get_startup_warnings
    bad = tmp_path / "bad.toml"
    bad.write_bytes(BAD["syntax"][0])
    good = tmp_path / "tool_service.toml"
    good.write_text(GOOD)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad))
    ToolService.auto()
    (text,) = asyncio.run(get_startup_warnings())["warnings"]
    assert f"已改用 {good}" in text


def test_every_reader_uses_the_same_effective_file(monkeypatch, tmp_path):
    from topdown_agent.service import web_fetch
    bad = tmp_path / "bad.toml"
    bad.write_bytes(BAD["encoding"][0])
    good = tmp_path / "tool_service.toml"
    good.write_text('[network]\nenabled = true\nallow = ["example.org"]\n[jvm]\nmax_concurrency = 3\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad))
    limits._jvm_sections.cache_clear()
    assert limits.discover_config_path() == good
    assert limits._jvm_sections()[0].get("max_concurrency") == 3
    assert "example.org" in web_fetch.load_policy().allow
    assert ToolService.auto().config.log_encoding == "utf-8"
    limits._jvm_sections.cache_clear()


def test_netproxy_survives_non_utf8_policy_file(tmp_path):
    from topdown_agent.service import netproxy
    cfg = tmp_path / "p.toml"
    cfg.write_bytes(BAD["encoding"][0])
    pol = netproxy.PolicyFile(cfg).current()        # must not raise
    assert pol.enabled is False or pol is not None


def test_line_comes_from_message_tail_and_eof_has_none(tmp_path, monkeypatch):
    dup = tmp_path / "a.toml"
    dup.write_bytes(b'[tools."line 999"]\nx=1\n[tools."line 999"]\n')
    eof = tmp_path / "b.toml"
    eof.write_bytes(b'[process]\nx = [1, 2\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(dup))
    assert config_warnings()[0]["line"] == 3
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(eof))
    limits.reset_resolution()
    (w,) = config_warnings()
    assert w["line"] is None and "文件末尾" in w["message"]


def test_prompt_block_is_capped(monkeypatch, tmp_path):
    from topdown_agent.agent.prompt_budget import CONFIG_WARNING_CHAR_BUDGET
    from topdown_agent.agent.turn_block import platform_context_text
    deep = tmp_path / ("d" * 200) / ("e" * 200)
    deep.mkdir(parents=True)
    cfg = deep / "c.toml"
    cfg.write_bytes(BAD["syntax"][0])
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    msgs = build_prompt_messages({}, [HumanMessage(content="hi")])
    tail = next(platform_context_text(m) for m in msgs if "工具配置告警" in platform_context_text(m))
    block = next(b for b in tail.split("\n\n---\n\n") if "工具配置告警" in b)
    assert "已忽略该文件" in block              # the cut still keeps the start
    assert len(block) <= CONFIG_WARNING_CHAR_BUDGET


# ── fix round 2 ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_disk_access_on_the_event_loop(monkeypatch, tmp_path):
    """langgraph dev installs blockbuster: os.getcwd / stat / read on the loop abort the request."""
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    from topdown_agent.api import tools_meta
    from topdown_agent.api.system import get_startup_warnings
    (tmp_path / "tool_service.toml").write_text(GOOD)
    svc = ToolService.auto()
    monkeypatch.setattr(tools_meta, "_service", lambda: svc)
    for bad in (False, True):
        if bad:
            cfg = tmp_path / "bad.toml"
            cfg.write_bytes(BAD["syntax"][0])
            monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
        limits.reset_resolution()                  # the first call must resolve lazily
        bb = queue._enable_blockbuster()
        try:
            await get_startup_warnings()
            limits.reset_resolution()
            await tools_meta.list_tools()
            await asyncio.to_thread(ToolService.auto)   # startup work, off the loop
            build_prompt_messages({}, [HumanMessage(content="hi")])   # runs in async `reason`
        finally:
            bb.deactivate()


def test_prompt_block_does_not_resolve_config_itself(monkeypatch, tmp_path):
    (tmp_path / "tool_service.toml").write_bytes(BAD["syntax"][0])
    limits.reset_resolution()
    build_prompt_messages({}, [HumanMessage(content="hi")])
    assert limits._RESOLVED is None        # no disk read from the per-turn path


def test_config_is_decided_once_per_process(monkeypatch, tmp_path):
    from topdown_agent.service import web_fetch
    bad = tmp_path / "bad.toml"
    bad.write_bytes(BAD["syntax"][0])
    good = tmp_path / "tool_service.toml"
    good.write_text(GOOD)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad))
    svc = ToolService.auto()
    bad.write_text(GOOD + '[network]\nenabled = true\nallow = ["late.example"]\n')   # repaired later
    assert limits.discover_config_path() == good
    assert "late.example" not in web_fetch.load_policy().allow
    assert config_warnings() and svc.config.heartbeat_interval == 7.0


def test_resource_monitor_loader_uses_effective_file_and_logs_no_content(monkeypatch, tmp_path, caplog):
    from topdown_agent.api.app import _load_resource_monitor_config
    bad = tmp_path / "bad.toml"
    bad.write_bytes(LEAKY["dup-table-name"])
    (tmp_path / "tool_service.toml").write_text("[resource_monitor]\nsample = 3\n")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad))
    ToolService.auto()
    assert _load_resource_monitor_config() == {"sample": 3}
    assert SECRET not in caplog.text
    bad_only = tmp_path / "only.toml"
    bad_only.write_bytes(LEAKY["dup-table-name"])
    (tmp_path / "tool_service.toml").unlink()
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(bad_only))
    ToolService.auto()
    assert _load_resource_monitor_config() == {}
    assert SECRET not in caplog.text


@pytest.mark.parametrize("enc", ["quoted", "utf16-bom", "utf16-le-nobom"])
def test_tool_name_found_in_quoted_and_utf16_files(enc, monkeypatch, tmp_path):
    body = '[tools."sage"]\nbinary = "a"\n[tools."sage"]\n' if enc == "quoted" else \
        '[tools.sage]\nbinary = "a"\n[tools.sage]\n'
    raw = {"quoted": body.encode(),
           "utf16-bom": body.encode("utf-16"),
           "utf16-le-nobom": body.encode("utf-16-le")}[enc]
    cfg = tmp_path / "t.toml"
    cfg.write_bytes(raw)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    (w,) = config_warnings()
    assert w["tools"] == ["sage"]


def test_only_config_rejected_for_content_still_warns_in_prompt(monkeypatch, tmp_path):
    cfg = tmp_path / "unregistered.toml"
    cfg.write_bytes(LEAKY["unregistered-tool"])      # valid TOML, tool not registered
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    ToolService.auto()
    assert limits._RESOLVED is not None              # settled before auto() returned
    msgs = build_prompt_messages({}, [HumanMessage(content="hi")])
    assert any("工具配置告警" in str(m.content) and str(cfg) in str(m.content) for m in msgs)

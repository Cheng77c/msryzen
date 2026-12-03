"""`/api/extensions/hooks` —— 设置页看到的用户 hooks（设计稿 §6.5）。

这里要守住的一条是：**「关着」有两种，它们不能长成一个样**。
`unapproved` 是没人开过，`stale` 是开过之后东西变了——把后者显示成前者，
等于把「有人动过它」这件事藏起来，而那正是摘要机制唯一想抓的事。
"""
from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.agent.hooks import user_hooks as uh
from topdown_agent.api.extensions import router


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    (tmp_path / ".msryzen/state/registry").mkdir(parents=True)
    uh.reset_cache()
    uh.reset_last_runs_for_tests()
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app)
    uh.reset_cache()
    uh.reset_last_runs_for_tests()


def write(tmp_path, hooks_doc, **top) -> None:
    (tmp_path / ".msryzen/state/registry" / uh.HOOKS_FILE).write_text(
        json.dumps({"schema_version": 1, "hooks": hooks_doc, **top}), encoding="utf-8")
    uh.reset_cache()


def one(command: str, event: str = "PreToolUse", **kw) -> dict:
    return {event: [{"matcher": "bash", "hooks": [
        {"type": "command", "command": command, **kw}]}]}


def test_nothing_configured_is_an_empty_list_not_an_error(client):
    assert client.get("/api/extensions/hooks").json() == {
        "hooks": [], "disableAllHooks": False, "invalid": []}


def test_a_hook_is_shown_in_full_and_switched_off(client, tmp_path):
    write(tmp_path, one("/bin/sh -c 'exit 0'"))
    hook, = client.get("/api/extensions/hooks").json()["hooks"]
    assert hook["event"] == "PreToolUse"
    assert hook["matcher"] == "bash"
    # 全文，不是摘要：看不到内容的开关不是一个能做的决定。
    assert hook["command"] == "/bin/sh -c 'exit 0'"
    assert hook["timeout_s"] == uh.DEFAULT_TIMEOUT_S
    assert hook["enabled"] is False
    assert hook["trust_state"] == "unapproved"
    assert hook["last_run"] is None


def test_enabling_a_hook_records_the_content_that_was_approved(client, tmp_path):
    write(tmp_path, one("/bin/sh -c 'exit 0'"))
    hook_id = client.get("/api/extensions/hooks").json()["hooks"][0]["id"]
    body = client.put(f"/api/extensions/hooks/{hook_id}/enabled",
                      json={"enabled": True}).json()
    assert body["enabled"] is True and body["digest"].startswith("sha256:")
    hook, = client.get("/api/extensions/hooks").json()["hooks"]
    assert hook["enabled"] is True and hook["trust_state"] == "trusted"


def test_disabling_puts_it_back(client, tmp_path):
    write(tmp_path, one("/bin/sh -c 'exit 0'"))
    hook_id = client.get("/api/extensions/hooks").json()["hooks"][0]["id"]
    client.put(f"/api/extensions/hooks/{hook_id}/enabled", json={"enabled": True})
    client.put(f"/api/extensions/hooks/{hook_id}/enabled", json={"enabled": False})
    hook, = client.get("/api/extensions/hooks").json()["hooks"]
    assert hook["enabled"] is False and hook["trust_state"] == "unapproved"


def test_a_changed_script_reads_as_stale_not_as_never_approved(client, tmp_path):
    script = tmp_path / "gate.sh"
    script.write_text("exit 0\n", encoding="utf-8")
    write(tmp_path, one(f"/bin/sh {script}"))
    hook_id = client.get("/api/extensions/hooks").json()["hooks"][0]["id"]
    client.put(f"/api/extensions/hooks/{hook_id}/enabled", json={"enabled": True})
    assert client.get("/api/extensions/hooks").json()["hooks"][0]["trust_state"] == "trusted"

    script.write_text("exit 2\n", encoding="utf-8")
    uh.reset_cache()
    hook, = client.get("/api/extensions/hooks").json()["hooks"]
    assert hook["id"] == hook_id, "命令没变，id 不该变"
    assert hook["enabled"] is False
    assert hook["trust_state"] == "stale"
    assert str(script) in hook["scripts"]


def test_a_malformed_entry_is_listed_with_its_reason(client, tmp_path):
    write(tmp_path, {"PreToolUse": [{"hooks": [
        {"type": "command", "command": "x", "netwrok": True}]}]})
    body = client.get("/api/extensions/hooks").json()
    assert body["hooks"] == []
    assert body["invalid"][0]["label"] == "PreToolUse[0].hooks[0]"
    assert "netwrok" in body["invalid"][0]["reason"]


def test_disable_all_is_reported(client, tmp_path):
    write(tmp_path, one("/bin/sh -c 'exit 0'"), disableAllHooks=True)
    assert client.get("/api/extensions/hooks").json()["disableAllHooks"] is True


def test_a_hook_that_pins_nothing_says_so(client, tmp_path):
    write(tmp_path, one("echo hi"))
    hook, = client.get("/api/extensions/hooks").json()["hooks"]
    assert hook["scripts"] == []
    assert "只锁定命令文本" in hook["note"]


def test_enabling_an_unknown_hook_is_a_404(client, tmp_path):
    write(tmp_path, one("/bin/sh -c 'exit 0'"))
    r = client.put("/api/extensions/hooks/PreToolUse:deadbeefcafe/enabled",
                   json={"enabled": True})
    assert r.status_code == 404


def test_the_api_never_edits_the_command(client, tmp_path):
    """只写一个批准记录；命令本身由人在文件里改。"""
    write(tmp_path, one("/bin/sh -c 'exit 0'"))
    path = tmp_path / ".msryzen/state/registry" / uh.HOOKS_FILE
    before = path.read_bytes()
    hook_id = client.get("/api/extensions/hooks").json()["hooks"][0]["id"]
    client.put(f"/api/extensions/hooks/{hook_id}/enabled", json={"enabled": True})
    assert path.read_bytes() == before

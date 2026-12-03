"""「项目外读取」设置的 API（service/permission_settings.py）：默认直接放行，
PUT 只收两个取值，写下后 gate 下一次调用就按新值判。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from topdown_agent.service import permission_settings


@pytest.fixture(autouse=True)
def _registry(tmp_path, monkeypatch):
    monkeypatch.setattr(permission_settings, "registry_root", lambda: tmp_path / "reg")


def test_default_is_allow(api_client: TestClient) -> None:
    r = api_client.get("/permissions-settings")
    assert r.status_code == 200
    assert r.json() == {"outside_read": "allow", "choices": ["allow", "ask_per_dir"]}


def test_put_round_trips_and_reaches_the_gate(api_client: TestClient, tmp_path,
                                              monkeypatch) -> None:
    # 项目放在线程根下，参考数据在根外：沙箱档的隔离规则不介入
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", str(tmp_path / "threads"))
    r = api_client.put("/permissions-settings", json={"outside_read": "ask_per_dir"})
    assert r.status_code == 200 and r.json()["outside_read"] == "ask_per_dir"
    assert api_client.get("/permissions-settings").json()["outside_read"] == "ask_per_dir"
    assert permission_settings.outside_read() == "ask_per_dir"

    from topdown_agent.agent.permissions import decide
    ref = tmp_path / "ref"
    ref.mkdir()
    d = decide("read_file", {"file_path": str(ref / "a.tsv")}, {"approval_mode": "auto"},
               workspace_root=str(tmp_path / "threads" / "ws"))
    assert d.behavior == "ask" and d.category == f"read:{ref}"


@pytest.mark.parametrize("body", [
    {"outside_read": "everything"}, {"outside_read": None}, {}, [],
    {"outside_read": "allow", "extra": 1}, "allow",
])
def test_put_rejects_anything_else(api_client: TestClient, body) -> None:
    r = api_client.put("/permissions-settings", json=body)
    assert r.status_code == 400
    assert permission_settings.outside_read() == "allow"

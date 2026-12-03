import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import api_client  # noqa: F401
from topdown_agent.api import demo_presets as demo_api
from topdown_agent.api import uploads
from topdown_agent.api.deps import get_thread_store


def _configure_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides):
    root = tmp_path / "demo-root"
    root.mkdir(parents=True, exist_ok=True)
    shared = tmp_path.parent / f"{tmp_path.name}-shared"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "sample.txt").write_text("ok", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "demo-presets.json"
    payload = {
        "workspace_root": str(root),
        "presets": [
            {
                "id": "p1",
                "title": {"zh": "示例", "en": "Preset 1"},
                "description": {"zh": "摘要", "en": "Summary"},
                "duration_minutes": 1,
                "workspace": str(shared),
                "prompt_file": str(prompt),
            }
        ],
        **overrides,
    }
    cfg_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_path))
    return root, cfg_path


def _set_disk_free(monkeypatch: pytest.MonkeyPatch, free_bytes: int) -> None:
    monkeypatch.setattr(
        uploads.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=free_bytes, total=100 * 1024**3, used=100 * 1024**3 - free_bytes),
    )


def test_demo_workspace_requires_disk_reserve(api_client, tmp_path, monkeypatch):
    root, _ = _configure_demo(tmp_path, monkeypatch)
    _set_disk_free(monkeypatch, uploads.DEMO_DISK_RESERVE - 1)
    tid = str(uuid4())

    low = api_client.post(f"/threads/{tid}/workspace")
    assert low.status_code == 507, low.text
    body = low.json()
    assert body.get("code") == "DEMO_DISK_FULL"
    assert isinstance(body.get("error"), str) and body["error"]

    dest = root / ".studio-demo-workspaces" / tid
    assert not dest.exists()
    assert api_client.get(f"/threads/{tid}").json()["workspace"] is None

    _set_disk_free(monkeypatch, uploads.DEMO_DISK_RESERVE)
    ok = api_client.post(f"/threads/{tid}/workspace")
    assert ok.status_code == 200, ok.text
    assert Path(ok.json()["workspace"]).is_dir()


def test_demo_workspace_per_address_rate_limit_and_xff_spoof(api_client, tmp_path, monkeypatch):
    root, _ = _configure_demo(
        tmp_path,
        monkeypatch,
        max_workspaces_per_address=2,
        max_workspaces=20,
        request_ttl_seconds=3600,
    )
    _set_disk_free(monkeypatch, 20 * 1024**3)
    now = 1000.0
    monkeypatch.setattr(api_client.app.state.demo_scheduler, "_clock", lambda: now)
    t1, t2, t3 = str(uuid4()), str(uuid4()), str(uuid4())

    assert api_client.post(f"/threads/{t1}/workspace").status_code == 200
    assert api_client.post(f"/threads/{t2}/workspace").status_code == 200

    # Idempotent repeat call for already-created workspace still succeeds without extra quota.
    again = api_client.post(f"/threads/{t1}/workspace")
    assert again.status_code == 200, again.text

    # Spoofed X-Forwarded-For must NOT bypass per-address rate limiting.
    blocked = api_client.post(
        f"/threads/{t3}/workspace",
        headers={"X-Forwarded-For": "198.51.100.77"},
    )
    assert blocked.status_code == 429, blocked.text
    body = blocked.json()
    assert body.get("code") == "DEMO_WORKSPACE_RATE_LIMIT"
    assert isinstance(body.get("error"), str) and body["error"]
    assert not (root / ".studio-demo-workspaces" / t3).exists()
    assert api_client.get(f"/threads/{t3}").json()["workspace"] is None

    # Advancing the scheduler's injected clock past request_ttl_seconds expires per-address creations.
    now += 3601.0
    assert api_client.post(f"/threads/{t3}/workspace").status_code == 200


def _wait_deleted(client: TestClient, thread_id: str) -> None:
    """Wait for a backgrounded 202 deletion task on the portal loop without sleeping."""
    from topdown_agent.runtime import session_delete as sdel

    async def _join():
        task = sdel._bg.get(thread_id)
        if task is not None:
            await task

    assert client.portal is not None
    client.portal.call(_join)
    status = client.get(f"/threads/{thread_id}/deletion-status")
    assert status.status_code == 200 and status.json().get("state") == "deleted", status.text


def _post_from(api_client: TestClient, client_addr: tuple[str, int], path: str, **kwargs):
    """Issue a POST against ``api_client.app`` on its portal loop with a spoofed peer address."""
    import httpx

    async def _send():
        transport = httpx.ASGITransport(app=api_client.app, client=client_addr)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, **kwargs)

    assert api_client.portal is not None
    return api_client.portal.call(_send)


def test_demo_workspace_global_limit_and_delete_frees_capacity(api_client, tmp_path, monkeypatch):
    root, _ = _configure_demo(
        tmp_path,
        monkeypatch,
        max_workspaces=2,
        max_workspaces_per_address=10,
    )
    _set_disk_free(monkeypatch, 20 * 1024**3)

    a1, a2, a3 = ("10.0.0.1", 50001), ("10.0.0.2", 50002), ("10.0.0.3", 50003)

    t1, t2, t3 = str(uuid4()), str(uuid4()), str(uuid4())
    assert _post_from(api_client, a1, f"/threads/{t1}/workspace").status_code == 200
    assert _post_from(api_client, a2, f"/threads/{t2}/workspace").status_code == 200

    # Idempotent repeat still succeeds even at global cap.
    assert _post_from(api_client, a1, f"/threads/{t1}/workspace").status_code == 200

    over = _post_from(api_client, a3, f"/threads/{t3}/workspace")
    assert over.status_code == 429, over.text
    body = over.json()
    assert body.get("code") == "DEMO_WORKSPACE_LIMIT"
    assert isinstance(body.get("error"), str) and body["error"]
    assert not (root / ".studio-demo-workspaces" / t3).exists()
    assert api_client.get(f"/threads/{t3}").json()["workspace"] is None

    # Deleting an active demo thread frees a slot and lets c3 succeed (proving the failed attempt didn't leak quota).
    deleted = _post_from(api_client, a1, f"/threads/{t1}/delete", json={"confirmed": True})
    assert deleted.status_code in (200, 202), deleted.text
    if deleted.status_code == 202:
        _wait_deleted(api_client, t1)
    retry = _post_from(api_client, a3, f"/threads/{t3}/workspace")
    assert retry.status_code == 200, retry.text


def test_demo_workspace_respects_scheduler_queue_pressure(api_client, tmp_path, monkeypatch):
    from topdown_agent.runtime.demo_presets import load_config

    root, _ = _configure_demo(
        tmp_path,
        monkeypatch,
        max_concurrent=1,
        max_queue=5,
        max_queue_per_address=1,
        max_workspaces=50,
        max_workspaces_per_address=10,
    )
    _set_disk_free(monkeypatch, 20 * 1024**3)
    cfg = load_config()
    assert cfg is not None

    scheduler = api_client.app.state.demo_scheduler
    scheduler.requests["q1"] = demo_api.DemoRequest(
        ticket_id="q1",
        config=cfg,
        preset=cfg.presets[0],
        language="zh",
        source_address="10.0.0.9",
    )
    scheduler.queue.append("q1")

    tid = str(uuid4())
    resp = _post_from(api_client, ("10.0.0.9", 50009), f"/threads/{tid}/workspace")
    assert resp.status_code == 429, resp.text
    assert resp.json().get("code") == "DEMO_QUEUE_FULL"
    assert not (root / ".studio-demo-workspaces" / tid).exists()


def test_demo_workspace_ignores_queue_pressure_when_sessions_unlimited(api_client, tmp_path, monkeypatch):
    from topdown_agent.runtime.demo_presets import load_config

    _configure_demo(
        tmp_path,
        monkeypatch,
        max_queue=5,
        max_queue_per_address=1,
        max_workspaces=50,
        max_workspaces_per_address=10,
    )
    _set_disk_free(monkeypatch, 20 * 1024**3)
    cfg = load_config()
    assert cfg is not None and cfg.max_concurrent is None

    scheduler = api_client.app.state.demo_scheduler
    scheduler.requests["q1"] = demo_api.DemoRequest(
        ticket_id="q1",
        config=cfg,
        preset=cfg.presets[0],
        language="zh",
        source_address="10.0.0.9",
    )
    scheduler.queue.append("q1")

    tid = str(uuid4())
    resp = _post_from(api_client, ("10.0.0.9", 50009), f"/threads/{tid}/workspace")
    assert resp.status_code != 429, resp.text
    assert resp.json().get("code") != "DEMO_QUEUE_FULL"


def test_demo_workspace_failed_attempts_do_not_consume_quota(api_client, tmp_path, monkeypatch):
    root, _ = _configure_demo(
        tmp_path,
        monkeypatch,
        max_workspaces_per_address=1,
        max_workspaces=10,
    )
    # 1. Fail via low disk first
    _set_disk_free(monkeypatch, uploads.DEMO_DISK_RESERVE - 1)
    t_fail_disk = str(uuid4())
    assert api_client.post(f"/threads/{t_fail_disk}/workspace").status_code == 507

    # 2. Fail via conflict (non-demo thread already has workspace outside demo root)
    _set_disk_free(monkeypatch, 20 * 1024**3)
    existing_ws = tmp_path / "external-ws"
    existing_ws.mkdir()
    t_conflict = str(uuid4())
    store = get_thread_store()
    assert api_client.portal is not None
    api_client.portal.call(store.set_workspace, t_conflict, str(existing_ws))
    conflict = api_client.post(f"/threads/{t_conflict}/workspace")
    assert conflict.status_code == 409, conflict.text
    assert not (root / ".studio-demo-workspaces" / t_conflict).exists()

    # 3. Genuine fresh request must STILL have its 1-workspace allowance intact!
    t_ok = str(uuid4())
    ok = api_client.post(f"/threads/{t_ok}/workspace")
    assert ok.status_code == 200, ok.text


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_workspaces", 0),
        ("max_workspaces", -1),
        ("max_workspaces", True),
        ("max_workspaces_per_address", 0),
        ("max_workspaces_per_address", True),
    ],
)
def test_demo_workspace_invalid_config_limits_fail_closed(api_client, tmp_path, monkeypatch, field, value):
    root, _ = _configure_demo(tmp_path, monkeypatch, **{field: value})
    _set_disk_free(monkeypatch, 20 * 1024**3)
    tid = str(uuid4())

    resp = api_client.post(f"/threads/{tid}/workspace")
    assert resp.status_code == 503, resp.text
    assert not (root / ".studio-demo-workspaces" / tid).exists()


def test_list_dir_503_distinguishes_missing_session_and_broken_config(api_client, tmp_path, monkeypatch):
    _, cfg_path = _configure_demo(tmp_path, monkeypatch)
    _set_disk_free(monkeypatch, 20 * 1024**3)

    missing = api_client.post("/list-dir", json={"path": str(tmp_path), "thread_id": str(uuid4())})
    assert missing.status_code == 503
    assert missing.json().get("code") == "DEMO_SESSION_UNAVAILABLE"
    assert missing.json().get("error") == "session is unavailable"

    tid = str(uuid4())
    assert api_client.post(f"/threads/{tid}/workspace").status_code == 200

    cfg_path.write_text("{not-json", encoding="utf-8")
    broken = api_client.post("/list-dir", json={"path": str(tmp_path), "thread_id": tid})
    assert broken.status_code == 503, broken.text
    assert broken.json().get("code") == "DEMO_CONFIG_UNAVAILABLE"
    assert broken.json().get("error") != "session is unavailable"


def test_demo_workspace_cleanup_inside_store_lock_avoids_retry_race(api_client, tmp_path, monkeypatch):
    root, _ = _configure_demo(tmp_path, monkeypatch, max_workspaces_per_address=10)
    _set_disk_free(monkeypatch, 20 * 1024**3)
    # Initialize lifespan/store once.
    assert api_client.get("/demo-presets").status_code == 200
    store = get_thread_store()

    tid = str(uuid4())
    dest = root / ".studio-demo-workspaces" / tid
    orig_claim = store.claim_demo_workspace
    calls = 0
    observed_exists_after_claim: bool | None = None

    async def patched_claim(thread_id, workspace_root, validate, **kwargs):
        nonlocal calls, observed_exists_after_claim
        calls += 1
        if calls == 1:
            async def failing_validate(existing, workspaces, projects):
                ok = await validate(existing, workspaces, projects)
                assert ok is True
                assert dest.exists()
                return False  # Simulate validation refusal AFTER prepare() created the dir.

            result = await orig_claim(thread_id, workspace_root, failing_validate, **kwargs)
            # Cleanup MUST already have removed dest before claim_demo_workspace released store._lock!
            observed_exists_after_claim = dest.exists()
            return result
        return await orig_claim(thread_id, workspace_root, validate, **kwargs)

    monkeypatch.setattr(store, "claim_demo_workspace", patched_claim)

    first = api_client.post(f"/threads/{tid}/workspace")
    assert first.status_code == 409
    assert observed_exists_after_claim is False, "empty dir still existed when claim_demo_workspace released store._lock"

    second = api_client.post(f"/threads/{tid}/workspace")
    assert second.status_code == 200, second.text

"""P0-6a T9 / PF-25: one idempotency key, one run — over HTTP.

Every request builds its own ``AgentAdapter`` (api/dag.py ``_get_adapter``), and
the cache used to be an attribute of the adapter: two requests carrying the same
key each started a run. Two threads post at once so the second request finds the
first still preparing (the case a check-then-set cache cannot cover).
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient


def _workspace(api_client: TestClient, thread: str) -> Path:
    ws = Path(os.environ["STUDIO_WORKSPACE"]) / thread
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "x.raw").write_bytes(b"raw")
    r = api_client.put(f"/threads/{thread}/workspace", json={"path": str(ws)})
    assert r.status_code == 200, r.text
    return ws


def _body(thread: str, ws: Path, key: str | None, tab: str = "tab-1") -> dict:
    return {
        "thread_id": thread, "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(ws / "x.raw")], "tab_id": tab, "idempotency_key": key,
    }


def _runs(api_client: TestClient, thread: str, tab: str = "tab-1") -> list[dict]:
    return api_client.get(
        f"/dag-tab-runs?thread_id={thread}&tab_id={tab}&panel=bottom-up").json()["runs"]


def test_t9_two_concurrent_posts_with_one_key_start_one_run(api_client: TestClient) -> None:
    ws = _workspace(api_client, "t-idem")
    barrier = threading.Barrier(2)

    def post() -> dict:
        barrier.wait()
        r = api_client.post("/dag/submit", json=_body("t-idem", ws, "key-1"))
        assert r.status_code == 200, r.text
        return r.json()["pre_ref"]

    with ThreadPoolExecutor(2) as pool:
        a, b = [f.result() for f in [pool.submit(post), pool.submit(post)]]

    assert a["job_group_id"] == b["job_group_id"]
    assert len(_runs(api_client, "t-idem")) == 1


def test_a_retry_after_the_first_response_returns_the_same_run(api_client: TestClient) -> None:
    """PF-25: the first request failed on the client's side although the graph had
    started; the retry with the same key must not start another."""
    ws = _workspace(api_client, "t-retry")
    first = api_client.post("/dag/submit", json=_body("t-retry", ws, "key-r")).json()["pre_ref"]
    again = api_client.post("/dag/submit", json=_body("t-retry", ws, "key-r")).json()["pre_ref"]
    assert again["job_group_id"] == first["job_group_id"]
    assert len(_runs(api_client, "t-retry")) == 1


def test_the_key_is_scoped_to_its_thread(api_client: TestClient) -> None:
    ws1, ws2 = _workspace(api_client, "t-one"), _workspace(api_client, "t-two")
    a = api_client.post("/dag/submit", json=_body("t-one", ws1, "shared")).json()["pre_ref"]
    b = api_client.post("/dag/submit", json=_body("t-two", ws2, "shared")).json()["pre_ref"]
    assert a["job_group_id"] != b["job_group_id"]


def test_without_a_key_every_post_is_its_own_run(api_client: TestClient) -> None:
    """Two tabs: a second post on a tab with a run going is refused (RUN_ACTIVE, D17)."""
    ws = _workspace(api_client, "t-nokey")
    a = api_client.post("/dag/submit", json=_body("t-nokey", ws, None, tab="tab-1"))
    b = api_client.post("/dag/submit", json=_body("t-nokey", ws, None, tab="tab-2"))
    assert a.status_code == b.status_code == 200
    assert a.json()["pre_ref"]["job_group_id"] != b.json()["pre_ref"]["job_group_id"]
    assert len(_runs(api_client, "t-nokey", "tab-1")) == len(_runs(api_client, "t-nokey", "tab-2")) == 1


def test_a_failing_user_ops_log_does_not_turn_a_started_run_into_a_500(
    api_client: TestClient, monkeypatch,
) -> None:
    """PF-25: `database is locked` in the bookkeeping after the graph started."""
    from topdown_agent.api import dag as dag_api

    class _Broken:
        async def record(self, *a, **k):
            raise RuntimeError("database is locked")

    monkeypatch.setattr(dag_api, "get_user_ops_log", lambda: _Broken())
    ws = _workspace(api_client, "t-locked")
    r = api_client.post("/dag/submit", json=_body("t-locked", ws, "key-l"))
    assert r.status_code == 200, r.text
    assert len(_runs(api_client, "t-locked")) == 1

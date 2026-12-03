"""P4-B1: GET /dag-compare."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.runtime._p4b1_world import THREAD, make_world
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime import deletion_gate


@pytest.fixture(autouse=True)
def _gate():
    deletion_gate.clear()
    yield
    deletion_gate.clear()


def _world(api_client: TestClient, tmp_path: Path):
    return api_client.portal.call(lambda: make_world(get_job_store(), tmp_path))


def test_compare_answers_and_keeps_its_files(api_client: TestClient, tmp_path: Path) -> None:
    w = _world(api_client, tmp_path)
    r = api_client.get("/dag-compare", params={"thread_id": THREAD, "tab_ids": "tab_a,tab_b"})
    assert r.status_code == 200
    doc = r.json()
    m = next(x for x in doc["metrics"] if x["metric"] == "psm@fdr")
    assert m["comparable"] and m["delta_vs_baseline"] == {"tab_b": m["per_member"]["tab_b"]["value"]
                                                            - m["per_member"]["tab_a"]["value"]}
    kept = Path(doc["files"]["json"])
    assert kept.parent.parent.parent.parent == w.group_dirs["gA"]            # <group>/.run/compare/<id>/
    assert kept.parent.parent.parent.name == ".run" and kept.parent.parent.name == "compare"
    assert json.loads(kept.read_text(encoding="utf-8")) == {k: v for k, v in doc.items() if k != "files"}


def test_write_false_only_answers(api_client: TestClient, tmp_path: Path) -> None:
    w = _world(api_client, tmp_path)
    r = api_client.get("/dag-compare", params={"thread_id": THREAD, "tab_ids": "tab_a,tab_b", "write": "false"})
    assert r.status_code == 200 and r.json()["files"] is None
    assert not (w.group_dirs["gA"] / ".run").exists()


@pytest.mark.parametrize("params,status,code", [
    ({"tab_ids": "tab_a"}, 400, "BAD_MEMBERS"),
    ({"tab_ids": "tab_a,nope"}, 404, "TAB_NOT_FOUND"),
    ({"tab_ids": "tab_a,tab_b", "node_ids": "a-report,b-report"}, 400, "BAD_MEMBERS"),
    ({}, 400, "BAD_MEMBERS"),
])
def test_requests_that_cannot_be_answered(api_client: TestClient, tmp_path: Path, params, status, code) -> None:
    _world(api_client, tmp_path)
    r = api_client.get("/dag-compare", params={"thread_id": THREAD, **params})
    assert r.status_code == status and r.json()["error_code"] == code


def test_a_conversation_being_deleted_gets_no_files(api_client: TestClient, tmp_path: Path) -> None:
    w = _world(api_client, tmp_path)
    deletion_gate.mark(THREAD)
    r = api_client.get("/dag-compare", params={"thread_id": THREAD, "tab_ids": "tab_a,tab_b"})
    assert r.status_code == 409
    assert r.json() == {"code": "THREAD_DELETING", "message": r.json()["message"], "details": []}
    assert not (w.group_dirs["gA"] / ".run").exists()
    # reading without writing is not a write
    r = api_client.get("/dag-compare", params={"thread_id": THREAD, "tab_ids": "tab_a,tab_b", "write": "false"})
    assert r.status_code == 200


def test_the_route_is_classified_for_the_write_gate() -> None:
    from topdown_agent.api import thread_gate
    from topdown_agent.api.app import app
    assert "GET /dag-compare" in thread_gate.ROUTES
    assert thread_gate.stale_classifications(app) == []

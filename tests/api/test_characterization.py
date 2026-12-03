"""Black-box characterization of the HTTP API surface.

Every endpoint is exercised against its empty-state behavior. Where the
endpoint has meaningful happy-path side effects (e.g. /datasets/ensure
creates a node), we also exercise the follow-up read.

This test pins the public HTTP contract of topdown_agent/api/ and must stay
green across every refactor touching the routers.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store


def test_log_content_missing_dir(api_client: TestClient, tmp_path) -> None:
    r = api_client.get("/log-content", params={"output_dir": str(tmp_path / "nope")})
    assert r.status_code == 200
    body = r.json()
    assert body["lines"] == []
    assert body["offset"] == 0
    # No node owns this directory, so nothing will ever write it: done, or the
    # browser polls it forever (cai2019 BU: 28 runs of other threads).
    assert body["done"] is True
    assert body["status"] is None


def test_job_group_empty(api_client: TestClient) -> None:
    r = api_client.get("/job-group", params={"job_group_id": "does-not-exist"})
    assert r.status_code == 200
    # P0-4 PF-3 (intended, additive): `steps_without_node` is always present so the
    # shape does not depend on the data; the frontend reads only `nodes`.
    assert r.json() == {"nodes": [], "steps_without_node": []}


def test_nodes_empty(api_client: TestClient) -> None:
    r = api_client.get("/nodes", params={"node_ids": "aaa,bbb"})
    assert r.status_code == 200
    assert r.json() == {"nodes": []}


def test_nodes_blank_returns_empty(api_client: TestClient) -> None:
    r = api_client.get("/nodes", params={"node_ids": ""})
    assert r.status_code == 200
    assert r.json() == {"nodes": []}


def test_trees_empty(api_client: TestClient) -> None:
    r = api_client.get("/trees", params={"thread_id": "nope"})
    assert r.status_code == 200
    assert r.json() == {"trees": []}


def test_datasets_ensure_then_nodes_roundtrip(
    api_client: TestClient, tmp_path
) -> None:
    api_client.portal.call(seed_thread, get_job_store(), "thread-1")
    fake_file = tmp_path / "sample.mzML"
    fake_file.write_text("")
    r = api_client.post(
        "/datasets/ensure",
        json={"path": str(fake_file), "thread_id": "thread-1"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == str(fake_file)
    assert body["thread_id"] == "thread-1"
    node_id = body["node_id"]
    assert isinstance(node_id, str) and len(node_id) > 0

    # Idempotency: second call returns same node_id.
    r2 = api_client.post(
        "/datasets/ensure",
        json={"path": str(fake_file), "thread_id": "thread-1"},
    )
    assert r2.status_code == 200
    assert r2.json()["node_id"] == node_id

    # /nodes read-back.
    r3 = api_client.get("/nodes", params={"node_ids": node_id})
    assert r3.status_code == 200
    nodes = r3.json()["nodes"]
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == node_id


def test_datasets_ensure_rejects_missing_path(api_client: TestClient) -> None:
    r = api_client.post("/datasets/ensure", json={})
    assert r.status_code == 400
    assert "path" in r.json()["error"]


def test_node_tags_404_on_unknown_node(api_client: TestClient) -> None:
    r = api_client.patch(
        "/nodes/does-not-exist/tags",
        json={"tags": ["x"]},
    )
    assert r.status_code == 404


def test_node_tags_rejects_non_list(api_client: TestClient) -> None:
    r = api_client.patch(
        "/nodes/whatever/tags",
        json={"tags": "not-a-list"},
    )
    assert r.status_code == 400


def test_datasets_ensure_without_a_thread_is_refused_with_workspace_not_selected(
    api_client: TestClient, tmp_path
) -> None:
    """A dataset is lineage of a conversation's workspace (L8-S2a X12): without a thread there is
    none, and the refusal is the one /dag/submit gives (400 WORKSPACE_NOT_SELECTED, L9 §2)."""
    fake_file = tmp_path / "no-thread.mzML"
    fake_file.write_text("")
    r = api_client.post("/datasets/ensure", json={"path": str(fake_file)})
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["ok"] is False and body["error_code"] == "WORKSPACE_NOT_SELECTED"
    assert body["codes"] == ["WORKSPACE_NOT_SELECTED"]


def test_datasets_ensure_rejects_non_string_thread_id(
    api_client: TestClient, tmp_path
) -> None:
    fake_file = tmp_path / "bad-thread.mzML"
    fake_file.write_text("")
    r = api_client.post(
        "/datasets/ensure",
        json={"path": str(fake_file), "thread_id": 123},
    )
    assert r.status_code == 400
    assert "thread_id" in r.json()["error"]


def test_node_tags_200_happy_path_updates_and_returns_tags(
    api_client: TestClient, tmp_path
) -> None:
    api_client.portal.call(seed_thread, get_job_store(), "t-1")
    fake_file = tmp_path / "tagged.mzML"
    fake_file.write_text("")
    ensure = api_client.post(
        "/datasets/ensure",
        json={"path": str(fake_file), "thread_id": "t-1"},
    )
    node_id = ensure.json()["node_id"]

    r = api_client.patch(f"/nodes/{node_id}/tags", json={"tags": ["a", "b"]})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "node_id": node_id, "tags": ["a", "b"]}


def test_log_content_reads_actual_file(api_client: TestClient, tmp_path) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    log = output_dir / "msconvert_stdout.log"
    log.write_text("line one\nline two\n")

    r = api_client.get("/log-content", params={"output_dir": str(output_dir)})
    assert r.status_code == 200
    body = r.json()
    assert body["lines"] == ["line one", "line two"]
    assert body["offset"] == len(log.read_bytes())
    assert body["tool"] == "msconvert"
    assert body["done"] is True          # no node owns the directory
    assert body["status"] is None

    # Subsequent poll at the new offset returns no new lines but preserves offset.
    r2 = api_client.get(
        "/log-content",
        params={"output_dir": str(output_dir), "offset": body["offset"]},
    )
    body2 = r2.json()
    assert body2["lines"] == []
    assert body2["offset"] == body["offset"]


def test_log_content_sends_only_the_tail_of_a_large_log(api_client: TestClient, tmp_path) -> None:
    # A finished TopPIC step's 20–40 MB log, read from offset 0, came back whole
    # and the browser tab died rendering it.
    from topdown_agent.api.logs import LOG_TAIL_BYTES

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    log = output_dir / "toppic_stdout.log"
    log.write_text("".join(f"line {i:07d}\n" for i in range(200_000)))   # ~2.6 MB
    size = len(log.read_bytes())

    body = api_client.get("/log-content", params={"output_dir": str(output_dir)}).json()
    assert body["offset"] == size
    assert body["lines"][0].startswith("… ") and "earlier output not shown" in body["lines"][0]
    assert body["lines"][-1] == "line 0199999"
    assert all(len(x) == 12 for x in body["lines"][1:])             # no half-cut line
    assert sum(len(x) + 1 for x in body["lines"][1:]) <= LOG_TAIL_BYTES

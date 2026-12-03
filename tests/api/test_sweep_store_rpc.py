"""POST /internal/autosearch-store — the detached sweep runner's only way into jobs.db."""
from __future__ import annotations

from topdown_agent.runtime.experimentalist.remote_store import RPC_PATH

#: The conversation the runs belong to: every AutoSearch run needs one with a workspace.
TH = "t-rpc"


def _with_thread(client, tmp_path) -> None:
    ws = tmp_path / "ws-rpc"
    ws.mkdir()
    assert client.put(f"/threads/{TH}/workspace", json={"path": str(ws)}).status_code == 200


def _call(client, op: str, *args, **kwargs):
    return client.post(RPC_PATH, json={"op": op, "args": list(args), "kwargs": kwargs})


def test_runner_ops_round_trip_through_the_backend_store(api_client, tmp_path) -> None:
    _with_thread(api_client, tmp_path)
    assert _call(api_client, "insert_run", "r1", "{}", state="CREATED",
                 outputs_dir="/o", thread_id=TH).status_code == 200
    assert _call(api_client, "mark_started", "r1").status_code == 200
    assert _call(api_client, "insert_cycle", "r1", 1).status_code == 200
    assert _call(api_client, "finish_cycle", "r1", 1, status="ok",
                 best_metric_value=3.0).status_code == 200
    assert _call(api_client, "touch_heartbeat", "r1").status_code == 200

    row = _call(api_client, "get_run", "r1").json()["result"]
    assert row["state"] == "RUNNING"
    assert row["outputs_dir"] == "/o"
    assert row["heartbeat_at"]
    cycles = _call(api_client, "get_cycles", "r1").json()["result"]
    assert [(c["cycle_id"], c["best_metric_value"]) for c in cycles] == [(1, 3.0)]
    # the same row the rest of the product reads
    assert api_client.get("/autosearch/r1").json()["state"] == "RUNNING"


def test_only_runner_ops_are_callable(api_client) -> None:
    for op in ("mark_deleted", "delete_cycle", "_db", "__init__"):
        r = _call(api_client, op, "r1")
        assert r.status_code == 404, (op, r.text)


def test_bad_arguments_and_conflicts_are_client_errors(api_client, tmp_path) -> None:
    _with_thread(api_client, tmp_path)
    assert _call(api_client, "get_run").status_code == 400
    assert _call(api_client, "insert_run", "dup", "{}", thread_id=TH).status_code == 200
    assert _call(api_client, "insert_run", "dup", "{}", thread_id=TH).status_code == 200
    assert _call(api_client, "insert_run", "dup", '{"k": 1}', thread_id=TH).status_code == 409

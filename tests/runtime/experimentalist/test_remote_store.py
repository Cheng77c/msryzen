"""RemoteExperimentalistStore (runner side of /internal/autosearch-store) and who uses it."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tests.helpers.state import state_db_file
from topdown_agent.runtime.backend_lock import hold_data_dir
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.remote_store import (
    RPC_PATH, RUNNER_OPS, BackendUnavailable, RemoteExperimentalistStore, RemoteStoreError,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

PKG = Path(__file__).resolve().parents[3] / "topdown_agent"


class _Fake:
    """Answers the first `fail` requests with `fail_status`, then echoes."""

    def __init__(self, fail: int = 0, fail_status: int = 503) -> None:
        self.fail, self.fail_status, self.seen = fail, fail_status, []
        fake = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.seen.append((self.path, dict(self.headers), body))
                if fake.fail:
                    fake.fail -= 1
                    self.send_response(fake.fail_status)
                    self.end_headers()
                    self.wfile.write(b'{"detail": "nope"}')
                    return
                out = json.dumps({"result": {"echo": body}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


async def test_calls_post_op_args_kwargs_with_the_desktop_token(monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "tok")
    fake = _Fake()
    try:
        res = await RemoteExperimentalistStore(fake.url).update_run_state(
            "r1", "COMPLETED", finished_at=True, expected_state="RUNNING")
    finally:
        fake.close()
    path, headers, body = fake.seen[0]
    assert path == RPC_PATH
    assert headers["X-Topdown-Token"] == "tok"
    assert body == {"op": "update_run_state", "args": ["r1", "COMPLETED"],
                    "kwargs": {"finished_at": True, "expected_state": "RUNNING"}}
    assert res == {"echo": body}


async def test_a_restarting_backend_is_waited_for() -> None:
    fake = _Fake(fail=2, fail_status=503)
    try:
        await RemoteExperimentalistStore(fake.url, retry_s=30).get_run("r1")
    finally:
        fake.close()
    assert len(fake.seen) == 3


async def test_a_store_error_is_not_retried() -> None:
    fake = _Fake(fail=1, fail_status=409)
    try:
        with pytest.raises(RemoteStoreError, match="409"):
            await RemoteExperimentalistStore(fake.url).insert_run("r1", "{}")
    finally:
        fake.close()
    assert len(fake.seen) == 1


async def test_no_backend_gives_up_after_the_retry_window() -> None:
    fake = _Fake()
    url = fake.url
    fake.close()  # nothing listens any more
    with pytest.raises(BackendUnavailable):
        await RemoteExperimentalistStore(url, retry_s=1).get_run("r1")


def test_runner_ops_cover_every_store_call_the_runner_makes() -> None:
    assert all(callable(getattr(ExperimentalistStore, op, None)) for op in RUNNER_OPS)
    used = set()
    for f in ("runtime/experimentalist/controller.py", "cli/run.py"):
        used |= set(re.findall(r"\bstore\.(\w+)\(", (PKG / f).read_text()))
    assert used - {"call_sync"} <= RUNNER_OPS, used - RUNNER_OPS


def test_inside_the_backend_the_runner_is_told_to_call_back(tmp_path, monkeypatch) -> None:
    db = state_db_file(tmp_path)
    sm = SweepManager(store=None, db_path=db, outputs_root=tmp_path / "out")  # type: ignore[arg-type]: no store is needed for this path
    assert sm._store_args() == ["--db", str(db)]
    hold_data_dir(tmp_path / "state")  # this process is now the backend
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:2024")
    assert sm._store_args() == ["--backend", "http://127.0.0.1:2024"]
    monkeypatch.delenv("LANGGRAPH_API_URL")
    with pytest.raises(RuntimeError, match="LANGGRAPH_API_URL"):
        sm._store_args()


def test_cli_refuses_to_open_a_database_a_backend_holds(tmp_path) -> None:
    hold_data_dir(tmp_path / "state")  # the "backend"
    db = state_db_file(tmp_path)
    r = subprocess.run(
        [sys.executable, "-m", "topdown_agent.cli.run", "--db", str(db), "status", "r1"],
        cwd=PKG.parent, capture_output=True, text=True, timeout=120,
    )
    assert r.returncode != 0
    assert "DataDirBusy" in r.stderr and "已被另一个进程占用" in r.stderr
    assert not db.exists()

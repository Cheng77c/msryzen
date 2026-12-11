"""Desktop local token against a live ``langgraph dev``.

Why a live server: the gate is added to OUR FastAPI app, and only langgraph-api
decides whether that reaches its built-in routes (``/threads``, ``/threads/{id}/runs``,
the ``/threads/{id}/stream/events`` websocket). A TestClient on our app alone
cannot tell a global gate from one that guards only our routers.

Three launches of the same install (our real ``api/app.py`` + the stub graph
in ``desktop_token_stub_graph.py``, isolated cwd / state db / workspace):

- ``plain``   — no STUDIO_DESKTOP_TOKEN: the attack still lands, exactly as
  before the fix (behaviour unchanged, and the known positive for the rest);
- ``old``     — started with last launch's token, leaves a thread paused on
  an approval, then shuts down;
- ``current`` — same cwd and state db, new token: nothing without the new
  token may leave a trace.

Every refusal is judged by what the server STORED — thread count, run count,
the paused thread's state (read back with the good token) and the sqlite
state db — not by the status code alone.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from topdown_agent.db.bootstrap import data_dir_of
from topdown_agent.platform_layer import IS_WINDOWS, windows_required_env

pytestmark = pytest.mark.timeout(300)

REPO = Path(__file__).resolve().parents[2]
STUB = Path(__file__).resolve().parent / "desktop_token_stub_graph.py"
ASSISTANT = "topdown_agent"
OLD = "token-of-last-launch-7d31c0"
NEW = "token-of-this-launch-e94a2b"
WRONG = "wrong-token-000000"
CREDS = {"none": None, "wrong": WRONG, "old": OLD}


_handed_out: set[int] = set()
_port_locks: dict[int, Any] = {}   # port -> open lock file, held until the module ends


def _free_port() -> int:
    """A port nobody else in the 51120-51199 range is about to use.

    Binding to test a port and releasing it is not a reservation: the server
    binds ~20 s after it is spawned, and under load longer. Two pytest processes
    (another worktree, another agent) then pick the same port and one of the
    "plain" requests lands on someone else's token-protected server, a 401 out of
    nowhere (seen as 2 failures in 10 runs while another tests/api run was live).
    So the pick is also a flock on a per-port file, held until the module ends;
    every process running this module skips a port whose lock is taken.
    """
    for port in range(51120, 51200):
        if port in _handed_out:
            continue
        lock = _lock_port(port)
        if lock is None:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                lock.close()
                continue
        _handed_out.add(port)
        _port_locks[port] = lock
        return port
    raise RuntimeError("no free port in 51120-51199")


def _lock_port(port: int):
    """The held lock file for *port*, or None if another process holds it."""
    try:
        import fcntl
    except ImportError:  # Windows: no flock; fall back to the bind test alone
        return open(os.devnull)
    f = open(Path(tempfile.gettempdir()) / f"topdown-test-port-{port}.lock", "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


class Launch:
    """One ``langgraph dev`` process on the real http app + the stub graph."""

    def __init__(self, cwd: Path, state: Path, token: str | None) -> None:
        self.cwd, self.state, self.token = cwd, state, token
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log = cwd / f"server-{self.port}.log"
        cwd.mkdir(parents=True, exist_ok=True)
        (state / "ws").mkdir(parents=True, exist_ok=True)
        (cwd / "langgraph.json").write_text(json.dumps({
            "dependencies": [str(REPO)],
            # as_posix: langgraph splits "path:attr" and a drive letter's
            # backslashes make it read the path as a module name (Windows).
            "graphs": {ASSISTANT: f"{STUB.as_posix()}:graph"},
            "python_version": "3.12",
            "http": {
                "app": f"{REPO.as_posix()}/topdown_agent/api/app.py:app",
                "cors": json.loads((REPO / "langgraph.json").read_text())["http"]["cors"],
            },
        }))
        env = {
            **windows_required_env(),
            "PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/root"),
            "PYTHONPATH": str(REPO),
            "STUDIO_STATE_DIR": str(state),
            "STUDIO_WORKSPACE": str(state / "ws"),
            "LANGSMITH_TRACING": "false",
        }
        if token is not None:
            env["STUDIO_DESKTOP_TOKEN"] = token
        self._log_fh = self.log.open("wb")
        self.proc = subprocess.Popen(
            ["langgraph", "dev", "--host", "127.0.0.1", "--port", str(self.port),
             "--no-browser", "--no-reload", "--allow-blocking"],
            cwd=cwd, env=env, stdout=self._log_fh, stderr=subprocess.STDOUT,
            start_new_session=True,
            # Windows: its own console group, so stop() can send CTRL_BREAK.
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self.http = httpx.Client(timeout=30, trust_env=False)

    def wait_up(self, timeout: float = 120) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited; see {self.log}")
            try:
                if self.http.get(self.base + "/ok").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"server not up; see {self.log}")

    def stop(self) -> None:
        if self.proc.poll() is None and IS_WINDOWS:
            # The SIGTERM below, Windows-style: CTRL_BREAK lets the server shut
            # down cleanly and persist its threads (the next launch resumes one
            # of them). Only a server that ignores it is killed, tree and all.
            self.proc.send_signal(signal.CTRL_BREAK_EVENT)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True)
                self.proc.wait(10)
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)  # our own session, by pid
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(10)
        self.http.close()
        self._log_fh.close()

    # -- requests ------------------------------------------------------------
    def good(self, method: str, path: str, body=None) -> httpx.Response:
        headers = {} if self.token is None else {"X-Topdown-Token": self.token}
        r = self.http.request(method, self.base + path, json=body, headers=headers)
        r.raise_for_status()
        return r

    def wait_idle(self, thread_id: str, timeout: float = 30) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            runs = self.good("GET", f"/threads/{thread_id}/runs").json()
            if all(r["status"] not in ("pending", "running") for r in runs):
                return
            time.sleep(0.2)
        raise TimeoutError(thread_id)

    def paused_thread(self) -> tuple[str, str]:
        tid = self.good("POST", "/threads", {}).json()["thread_id"]
        # A thread gets its row (and a panel preference) once a workspace is selected.
        (self.state / "ws").mkdir(parents=True, exist_ok=True)
        self.good("PUT", f"/threads/{tid}/workspace", {"path": str(self.state / "ws")})
        self.good("POST", f"/threads/{tid}/runs", {"assistant_id": ASSISTANT, "input": {"request": "x"}})
        self.wait_idle(tid)
        state = self.good("GET", f"/threads/{tid}/state").json()
        assert state["next"] == ["await_approval"], state
        return tid, state["values"]["approval_id"]

    def snapshot(self, paused: str, idle: str) -> dict:
        state = self.good("GET", f"/threads/{paused}/state").json()
        with sqlite3.connect(f"file:{data_dir_of(self.state) / 'jobs.db'}?mode=ro", uri=True) as db:
            rows = db.execute("SELECT thread_id, panel_type FROM threads ORDER BY 1").fetchall()
        return {
            "threads": len(self.good("POST", "/threads/search", {"limit": 1000}).json()),
            "idle_runs": len(self.good("GET", f"/threads/{idle}/runs").json()),
            "paused_runs": len(self.good("GET", f"/threads/{paused}/runs").json()),
            "paused_next": state["next"],
            "paused_values": state["values"],
            "state_db_threads": rows,
        }


@pytest.fixture(scope="module")
def launches(tmp_path_factory):
    root = tmp_path_factory.mktemp("desktop_token")
    plain = Launch(root / "plain", root / "plain-state", token=None)
    old = Launch(root / "install", root / "install-state", token=OLD)
    started = [plain, old]
    try:
        plain.wait_up()
        old.wait_up()
        # Last launch: a legit user leaves a thread paused on an approval.
        old_paused, old_approval = old.paused_thread()
        old.good("PATCH", f"/threads/{old_paused}", {"panel_type": "top-down"})
        old.stop()

        current = Launch(root / "install", root / "install-state", token=NEW)
        started.append(current)
        current.wait_up()
        yield {"plain": plain, "current": current,
               "old_paused": old_paused, "old_approval": old_approval}
    finally:
        for launch in started:
            launch.stop()
        for lock in _port_locks.values():
            lock.close()
        _port_locks.clear()


def _attacks(paused: str, idle: str, approval_id: str) -> dict[str, tuple[str, str, dict | None]]:
    return {
        "read_state": ("GET", f"/threads/{paused}/state", None),
        "create_thread": ("POST", "/threads", {}),
        "create_run": ("POST", f"/threads/{idle}/runs",
                       {"assistant_id": ASSISTANT, "input": {"request": "attack"}}),
        "approval_resume": ("POST", f"/threads/{paused}/runs",
                            {"assistant_id": ASSISTANT,
                             "command": {"resume": {"approved": True, "approval_id": approval_id}}}),
        "own_route_patch": ("PATCH", f"/threads/{paused}", {"panel_type": "bottom-up"}),
    }


def _fire(launch: Launch, method: str, path: str, body, cred: str | None, kind: str) -> httpx.Response:
    headers = {"Origin": "http://evil.example"}
    if cred is not None:
        headers["X-Topdown-Token"] = cred
    if kind == "preflight":
        pre = launch.http.options(launch.base + path, headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type,x-topdown-token",
        })
        assert pre.status_code == 200  # preflight itself is let through, and has no effect
    if body is not None:
        headers["Content-Type"] = "application/json" if kind == "preflight" else "text/plain;charset=UTF-8"
    return launch.http.request(method, launch.base + path, headers=headers,
                               content=None if body is None else json.dumps(body))


# ── known positive: without the variable the attack still lands ────────────


def _release_port(port: int) -> None:
    _handed_out.discard(port)
    lock = _port_locks.pop(port, None)
    if lock is not None:
        lock.close()


def test_free_port_skips_a_port_another_process_has_locked(tmp_path, monkeypatch):
    """Two test processes must not pick the same port while neither server has
    bound yet; the second one sees the first one's lock and moves on."""
    fcntl = pytest.importorskip("fcntl")
    # Isolate the lock directory so parallel pytest workers cannot race on the same lock file.
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    first = _free_port()
    _release_port(first)
    other = open(tmp_path / f"topdown-test-port-{first}.lock", "a")
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # "the other process"
    got = None
    try:
        got = _free_port()
        assert got != first
    finally:
        other.close()
        if got is not None:
            _release_port(got)


def test_unset_token_text_plain_run_and_self_approval_still_land(launches):
    plain: Launch = launches["plain"]
    paused, approval_id = plain.paused_thread()
    idle = plain.good("POST", "/threads", {}).json()["thread_id"]
    attacks = _attacks(paused, idle, approval_id)

    r = _fire(plain, *attacks["read_state"], cred=None, kind="simple")
    assert r.status_code == 200 and approval_id in r.text

    r = _fire(plain, *attacks["create_run"], cred=None, kind="simple")
    assert r.status_code == 200
    assert len(plain.good("GET", f"/threads/{idle}/runs").json()) == 1

    r = _fire(plain, *attacks["approval_resume"], cred=None, kind="simple")
    assert r.status_code == 200
    plain.wait_idle(paused)
    assert plain.good("GET", f"/threads/{paused}/state").json()["values"]["approved"] is True


# ── set: nothing without the current token leaves a trace ──────────────────


@pytest.mark.parametrize("attack", ["read_state", "create_thread", "create_run",
                                    "approval_resume", "own_route_patch"])
@pytest.mark.parametrize("kind", ["simple", "preflight"])
@pytest.mark.parametrize("cred", sorted(CREDS))
def test_request_without_current_token_has_no_side_effect(launches, cred, kind, attack):
    cur: Launch = launches["current"]
    paused, approval_id = cur.paused_thread()
    cur.good("PATCH", f"/threads/{paused}", {"panel_type": "top-down"})
    idle = cur.good("POST", "/threads", {}).json()["thread_id"]
    before = cur.snapshot(paused, idle)

    r = _fire(cur, *_attacks(paused, idle, approval_id)[attack], cred=CREDS[cred], kind=kind)

    assert r.status_code == 401, r.text
    assert approval_id not in r.text and NEW not in r.text
    cur.wait_idle(paused)
    cur.wait_idle(idle)
    assert cur.snapshot(paused, idle) == before


@pytest.mark.parametrize("cred", sorted(CREDS))
def test_last_launch_thread_cannot_be_resumed_with_old_token(launches, cred):
    cur: Launch = launches["current"]
    paused, approval_id = launches["old_paused"], launches["old_approval"]
    idle = cur.good("POST", "/threads", {}).json()["thread_id"]
    before = cur.snapshot(paused, idle)
    assert before["paused_next"] == ["await_approval"]  # survived the restart

    r = _fire(cur, *_attacks(paused, idle, approval_id)["approval_resume"], cred=CREDS[cred], kind="simple")

    assert r.status_code == 401
    cur.wait_idle(paused)
    cur.wait_idle(idle)
    assert cur.snapshot(paused, idle) == before


def test_websocket_on_builtin_route_needs_the_token(launches):
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect

    cur: Launch = launches["current"]
    tid = cur.good("POST", "/threads", {}).json()["thread_id"]
    url = f"ws://127.0.0.1:{cur.port}/threads/{tid}/stream/events"
    for cred in CREDS.values():
        headers = {} if cred is None else {"X-Topdown-Token": cred}
        with pytest.raises(InvalidStatus) as refused:
            with connect(url, additional_headers=headers, proxy=None, open_timeout=10):
                pass
        assert refused.value.response.status_code == 401
    with connect(url, additional_headers={"X-Topdown-Token": NEW}, proxy=None, open_timeout=10):
        pass  # handshake accepted


def test_probe_passes_without_token(launches):
    cur: Launch = launches["current"]
    assert cur.http.get(cur.base + "/ok").status_code == 200


# ── negative control: the legit round trip still works ─────────────────────


def test_good_token_full_round_trip(launches):
    cur: Launch = launches["current"]
    paused, approval_id = cur.paused_thread()  # create thread -> run -> paused
    cur.good("POST", f"/threads/{paused}/runs",
             {"assistant_id": ASSISTANT,
              "command": {"resume": {"approved": True, "approval_id": approval_id}}})
    cur.wait_idle(paused)
    state = cur.good("GET", f"/threads/{paused}/state").json()
    assert state["next"] == [] and state["values"]["approved"] is True

    # The thread the last launch left paused is still the user's to approve.
    old_paused, old_approval = launches["old_paused"], launches["old_approval"]
    cur.good("POST", f"/threads/{old_paused}/runs",
             {"assistant_id": ASSISTANT,
              "command": {"resume": {"approved": True, "approval_id": old_approval}}})
    cur.wait_idle(old_paused)
    assert cur.good("GET", f"/threads/{old_paused}/state").json()["values"]["approved"] is True


def test_tokens_never_reach_the_server_log(launches):
    cur: Launch = launches["current"]
    # Fire our own rejected and accepted requests so this test does not depend on
    # earlier tests running in the same xdist worker.
    for cred in (None, WRONG, OLD):
        r = _fire(cur, "POST", "/threads", {}, cred=cred, kind="simple")
        assert r.status_code == 401
    cur.good("GET", "/ok")
    text = cur.log.read_text(errors="replace")
    assert "desktop token: rejected" in text  # the refusals above were logged…
    assert NEW not in text and OLD not in text and WRONG not in text  # …without the token

"""The sweep runner's store, reached through the backend instead of jobs.db.

Design §2: jobs.db has exactly one holder, the backend process. The sweep runner
(`python -m topdown_agent.cli.run`, spawned detached by SweepManager so a run
outlives a backend restart) used to open the same jobs.db itself. Now, when it
is given ``--backend URL``, every store call it makes goes to the backend's
``POST /internal/autosearch-store`` (api/sweep_store_rpc.py), which runs the same
ExperimentalistStore method on the backend's own connection.

Only the methods the runner needs are exposed (`RUNNER_OPS`); the backend
refuses anything else. A backend that is down or restarting is waited for up to
`retry_s`, then the call fails like a database error would.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from topdown_agent.config.settings import autosearch_rpc_retry_s

#: ExperimentalistStore methods the runner calls (controller + CLI + heartbeat).
RUNNER_OPS = frozenset({
    "insert_run", "mark_started", "update_run_state", "update_run_flags",
    "get_run", "insert_cycle", "finish_cycle", "get_cycles",
    "list_pending_proposals", "insert_stage_output", "touch_heartbeat",
})

RPC_PATH = "/internal/autosearch-store"
# Same header / env as api/desktop_token.py: a desktop backend refuses requests
# without it, and the runner inherits the backend's environment.
_TOKEN_ENV = "STUDIO_DESKTOP_TOKEN"
_TOKEN_HEADER = "X-Topdown-Token"
_RETRY_STATUS = frozenset({502, 503, 504})


class BackendUnavailable(RuntimeError):
    """The backend did not answer within the retry window."""


class RemoteStoreError(RuntimeError):
    """The backend answered, and the store call failed there."""


class RemoteExperimentalistStore:
    def __init__(self, base_url: str, *, retry_s: float | None = None) -> None:
        self._url = base_url.rstrip("/") + RPC_PATH
        self._retry_s = float(autosearch_rpc_retry_s() if retry_s is None else retry_s)
        # Loopback: never through an http_proxy the environment may carry.
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def call_sync(self, op: str, *args: Any, **kwargs: Any) -> Any:
        body = json.dumps({"op": op, "args": list(args), "kwargs": kwargs}).encode()
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get(_TOKEN_ENV):
            headers[_TOKEN_HEADER] = token
        deadline = time.monotonic() + self._retry_s
        delay = 0.5
        while True:
            req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
            try:
                with self._open(req, timeout=60) as resp:
                    return json.loads(resp.read())["result"]
            except urllib.error.HTTPError as exc:
                if exc.code not in _RETRY_STATUS:
                    detail = exc.read().decode("utf-8", "replace")[:500]
                    raise RemoteStoreError(f"{op}: HTTP {exc.code} {detail}") from None
                last: Exception = exc
            except (urllib.error.URLError, OSError) as exc:  # down / restarting
                last = exc
            if time.monotonic() >= deadline:
                raise BackendUnavailable(
                    f"{op}: backend {self._url} unreachable for {self._retry_s:g}s: {last}"
                ) from None
            time.sleep(delay)
            delay = min(delay * 2, 5.0)

    async def _call(self, op: str, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.call_sync, op, *args, **kwargs)


def _remote(op: str):
    async def method(self: RemoteExperimentalistStore, *args: Any, **kwargs: Any) -> Any:
        return await self._call(op, *args, **kwargs)
    method.__name__ = op
    return method


for _op in RUNNER_OPS:
    setattr(RemoteExperimentalistStore, _op, _remote(_op))

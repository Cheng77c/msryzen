"""Acceptance tests for L3-S7a: autosearch store RPC idempotency, CAS, and retry window."""
from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.api.sweep_store_rpc import router as rpc_router
from topdown_agent.config import settings
from topdown_agent.runtime import state_db
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    RunController,
    StageOutput,
    StubStage,
)
from topdown_agent.runtime.experimentalist.remote_store import (
    RPC_PATH,
    RemoteExperimentalistStore,
    RemoteStoreError,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

THREAD = "t-idem"
THREAD_OTHER = "t-idem-other"


@pytest.fixture
def rpc_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """FastAPI TestClient with only the autosearch store RPC router mounted."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    for getter in (
        state_db.get_artifact_store,
        state_db.get_job_store,
        state_db.get_thread_store,
    ):
        getter.cache_clear()
    app = FastAPI()
    app.include_router(rpc_router)
    with TestClient(app) as client:
        assert client.portal is not None
        js = state_db.get_job_store()
        client.portal.call(js.initialize)
        client.portal.call(seed_thread, js, THREAD, tmp_path / "ws1")
        client.portal.call(seed_thread, js, THREAD_OTHER, tmp_path / "ws2")
        yield client
    asyncio.run(state_db.aclose_stores())


def _bind_remote(
    client: TestClient,
    *,
    drop_after_commit: list[int] | None = None,
    retry_s: float = 10.0,
) -> tuple[RemoteExperimentalistStore, list[dict[str, Any]]]:
    """Attach a RemoteExperimentalistStore opener backed by TestClient."""
    calls: list[dict[str, Any]] = []
    remaining = list(drop_after_commit or ())
    remote = RemoteExperimentalistStore("http://rpc.local", retry_s=retry_s)

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()

    def _open(req, timeout=60):
        payload = json.loads(req.data.decode())
        calls.append(payload)
        resp = client.post(RPC_PATH, json=payload)
        if remaining:
            code = remaining.pop(0)
            raise urllib.error.HTTPError(req.full_url, code, "transient", {}, None)
        if resp.status_code >= 400:
            raise urllib.error.HTTPError(
                req.full_url,
                resp.status_code,
                resp.text,
                {},
                io.BytesIO(resp.content),
            )
        return _Resp(resp.content)

    remote._open = _open  # type: ignore[method-assign] -- swap urllib opener for TestClient stub
    return remote, calls


def test_insert_run_rpc_503_replay_and_mismatch_409(
    rpc_client: TestClient, tmp_path: Path,
) -> None:
    remote, calls = _bind_remote(rpc_client, drop_after_commit=[503])
    out = str(tmp_path / "ws1" / "runs" / "r1")
    row = remote.call_sync(
        "insert_run", "r1", '{"k": 1}', state="CREATED", thread_id=THREAD, outputs_dir=out,
    )
    assert len(calls) == 2
    assert isinstance(row, dict) and row["run_id"] == "r1"
    assert row["config_json"] == '{"k": 1}'

    # Exact replay continues to succeed cleanly without duplicating the row.
    again = remote.call_sync(
        "insert_run", "r1", '{"k": 1}', state="CREATED", thread_id=THREAD, outputs_dir=out,
    )
    assert again["run_id"] == "r1"

    # Mismatched config_json, thread_id, or outputs_dir must return 409 without retry.
    for kwargs in (
        {"config_json": '{"k": 2}', "thread_id": THREAD, "outputs_dir": out},
        {"config_json": '{"k": 1}', "thread_id": THREAD_OTHER, "outputs_dir": out},
        {"config_json": '{"k": 1}', "thread_id": THREAD, "outputs_dir": str(tmp_path / "ws1" / "other")},
    ):
        before = len(calls)
        with pytest.raises(RemoteStoreError, match="409"):
            remote.call_sync("insert_run", "r1", state="CREATED", **kwargs)
        assert len(calls) == before + 1


async def test_insert_cycle_idempotent_keeps_finished_and_checks_fk(
    tmp_path: Path,
) -> None:
    js = await make_job_store(tmp_path)
    await seed_thread(js, THREAD, tmp_path / "ws")
    store = ExperimentalistStore(js)
    try:
        await store.insert_run("rc", "{}", thread_id=THREAD)
        await store.insert_cycle("rc", 1)
        await store.finish_cycle("rc", 1, status="ok", best_metric_value=9.5)
        await store.insert_cycle("rc", 1)
        cycles = await store.get_cycles("rc")
        assert len(cycles) == 1
        assert cycles[0]["best_metric_value"] == 9.5

        with pytest.raises(sqlite3.IntegrityError):
            await store.insert_cycle("missing-run", 1)
    finally:
        await js.close()


def test_finish_cycle_and_stage_output_replay_mismatch_and_replace(
    rpc_client: TestClient, tmp_path: Path,
) -> None:
    remote, calls = _bind_remote(rpc_client)
    remote.call_sync("insert_run", "r2", "{}", thread_id=THREAD)
    remote.call_sync("insert_cycle", "r2", 1)

    remote.call_sync(
        "finish_cycle", "r2", 1,
        status="ok", stage_outputs={"last_summary": "s1"}, best_metric_value=1.5, notes="n1",
    )
    # Identical retry (replace=False default) replays cleanly.
    remote.call_sync(
        "finish_cycle", "r2", 1,
        status="ok", stage_outputs={"last_summary": "s1"}, best_metric_value=1.5, notes="n1",
    )
    before = len(calls)
    with pytest.raises(RemoteStoreError, match="409"):
        remote.call_sync(
            "finish_cycle", "r2", 1,
            status="ok", stage_outputs={"last_summary": "s1"}, best_metric_value=2.0, notes="n1",
        )
    assert len(calls) == before + 1

    remote.call_sync(
        "finish_cycle", "r2", 1,
        status="ok", stage_outputs={"last_summary": "s1"}, best_metric_value=2.0, notes="n2",
        replace=True,
    )
    assert remote.call_sync("get_cycles", "r2")[0]["best_metric_value"] == 2.0

    stage_kw = {
        "run_id": "r2", "cycle_id": 1, "stage_order": 0, "stage_name": "gap",
        "summary": "g1", "metadata": {"a": 1},
    }
    remote.call_sync("insert_stage_output", **stage_kw)
    remote.call_sync("insert_stage_output", **stage_kw)
    with pytest.raises(RemoteStoreError, match="409"):
        remote.call_sync("insert_stage_output", **{**stage_kw, "summary": "g2"})
    remote.call_sync("insert_stage_output", **{**stage_kw, "summary": "g2", "replace": True})


class _SpyStore(ExperimentalistStore):
    def __init__(self, js) -> None:
        super().__init__(js)
        self.finish_replaces: list[tuple[int, bool]] = []
        self.stage_replaces: list[tuple[int, str, bool]] = []

    async def finish_cycle(self, run_id: str, cycle_id: int, **kwargs: Any) -> None:
        self.finish_replaces.append((cycle_id, bool(kwargs.get("replace", False))))
        await super().finish_cycle(run_id, cycle_id, **kwargs)

    async def insert_stage_output(self, **kwargs: Any) -> None:
        self.stage_replaces.append(
            (kwargs["cycle_id"], kwargs["stage_name"], bool(kwargs.get("replace", False))),
        )
        await super().insert_stage_output(**kwargs)


class _PauseAfterCycleStage:
    name = "reflect"

    def __init__(self, ctl: RunController, stop_at: int) -> None:
        self._ctl = ctl
        self._stop_at = stop_at

    async def run(self, state: Any, prior_output: Any) -> StageOutput:
        if state.cycle_id == self._stop_at:
            await self._ctl.request_pause()
        return StageOutput(summary="reflect-fresh", metadata={"ok": 1})


async def test_controller_resume_sets_replace_only_on_resumed_cycle(
    tmp_path: Path,
) -> None:
    js = await make_job_store(tmp_path)
    await seed_thread(js, THREAD, tmp_path / "ws")
    store = _SpyStore(js)
    try:
        cfg = RunConfig.from_dict({
            "thread_id": THREAD,
            "run_id": "r-res",
            "dataset_path": str(tmp_path / "ws" / "fake.msalign"),
            "fasta_path": str(tmp_path / "ws" / "fake.fasta"),
            "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 1e9}},
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 1.0},
        })
        out = tmp_path / "ws" / "runs" / "r-res"
        base_stages = [
            StubStage(name=n, return_value=StageOutput(summary=f"{n}-fresh", metadata={"ok": 1}))
            for n in ("gap", "hypothesize", "design", "acquire", "execute")
        ]
        ctl1 = RunController(
            cfg, store, CheckpointManager(out),
            [*base_stages, StubStage(name="reflect")], output_dir=out,
        )
        ctl1.stages[-1] = _PauseAfterCycleStage(ctl1, stop_at=1)
        await ctl1.create()
        await ctl1.start(max_cycles=5)

        # Simulate crash in uncheckpointed cycle 2 after writing stale DB outputs.
        await store.insert_cycle("r-res", 2)
        await store.insert_stage_output(
            run_id="r-res", cycle_id=2, stage_order=0, stage_name="gap",
            summary="gap-stale", metadata={"ok": 0},
        )
        await store.finish_cycle("r-res", 2, status="degraded", best_metric_value=0.0)
        await store.update_run_state(
            "r-res", "CREATED", clear_finished_at=True, expected_state="PAUSED",
        )

        store.finish_replaces.clear()
        store.stage_replaces.clear()
        full_stages = [
            *base_stages,
            StubStage(name="reflect", return_value=StageOutput(summary="reflect-fresh", metadata={"ok": 1})),
        ]
        ctl2 = RunController(cfg, store, CheckpointManager(out), full_stages, output_dir=out)
        await ctl2.resume_from_checkpoint()
        await ctl2.start(max_cycles=3)

        assert (2, True) in store.finish_replaces
        assert (3, False) in store.finish_replaces
        assert all(rep is True for cyc, _, rep in store.stage_replaces if cyc == 2)
        assert all(rep is False for cyc, _, rep in store.stage_replaces if cyc == 3)
        gap2 = [r for r in await store.get_stage_outputs_for_cycle("r-res", 2) if r["stage_name"] == "gap"][0]
        assert gap2["summary"] == "gap-fresh"
    finally:
        await js.close()


def test_update_run_state_requires_expected_state_and_detects_cas_conflict(
    rpc_client: TestClient,
) -> None:
    remote, calls = _bind_remote(rpc_client)
    remote.call_sync("insert_run", "r-cas", "{}", state="CREATED", thread_id=THREAD)
    remote.call_sync("mark_started", "r-cas")

    # Missing expected_state raises TypeError on local/direct store call.
    with pytest.raises(RemoteStoreError, match="400"):
        remote.call_sync("update_run_state", "r-cas", "PAUSED")

    # Tuple expected_state matches RUNNING -> PAUSED.
    remote.call_sync(
        "update_run_state", "r-cas", "PAUSED", expected_state=("CREATED", "RUNNING"),
    )

    # Concurrent runner completion expecting RUNNING hits 409 without retrying or overwriting.
    before = len(calls)
    with pytest.raises(RemoteStoreError, match="409"):
        remote.call_sync(
            "update_run_state", "r-cas", "COMPLETED", finished_at=True, expected_state="RUNNING",
        )
    assert len(calls) == before + 1
    assert remote.call_sync("get_run", "r-cas")["state"] == "PAUSED"


def test_rpc_retry_window_setting_default_override_and_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUDIO_AUTOSEARCH_RPC_RETRY_S", raising=False)
    assert settings.autosearch_rpc_retry_s() == 1800.0
    assert RemoteExperimentalistStore("http://127.0.0.1:2024")._retry_s == 1800.0
    assert RemoteExperimentalistStore("http://127.0.0.1:2024", retry_s=0)._retry_s == 0.0
    assert "STUDIO_AUTOSEARCH_RPC_RETRY_S" in settings.echoed_env()

    monkeypatch.setenv("STUDIO_AUTOSEARCH_RPC_RETRY_S", "42")
    assert settings.autosearch_rpc_retry_s() == 42.0
    assert RemoteExperimentalistStore("http://127.0.0.1:2024")._retry_s == 42.0
    assert settings.echoed_env()["STUDIO_AUTOSEARCH_RPC_RETRY_S"] == "42"

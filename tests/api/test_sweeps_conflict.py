"""Tests for HTTP 409 conflict mapping on REST /autosearch pause and abort."""
from __future__ import annotations

import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from topdown_agent.api import deps as _deps
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.state_db import studio_db_path
from topdown_agent.workspace import layout


@pytest.fixture(autouse=True)
def _reset_sweep_manager():
    _deps.clear_sweep_manager()
    yield
    _deps.clear_sweep_manager()


def _seed_run(client, run_id: str, state: str = "RUNNING") -> None:
    client.get("/autosearch")
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    with sqlite3.connect(Path(studio_db_path())) as cx:
        cx.execute(
            "INSERT INTO sweep_runs (run_id, config_json, state, created_at, thread_id) "
            "VALUES (?, '{}', ?, ?, 't-conflict')",
            (run_id, state, now),
        )
        cx.commit()


def _seed_run_config(run_id: str) -> None:
    run_dir = layout.run_dir(os.environ["STUDIO_WORKSPACE"], run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(f"run_id: {run_id}\n", encoding="utf-8")


def _seed_degraded_run(client, run_id: str) -> None:
    _seed_run(client, run_id, state="ABORTED")
    _seed_run_config(run_id)
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    with sqlite3.connect(Path(studio_db_path())) as cx:
        cx.execute(
            "INSERT INTO sweep_cycles (run_id, cycle_id, started_at, finished_at, status, "
            "stage_outputs_json) VALUES (?, 2, ?, ?, 'degraded', '{}')",
            (run_id, now, now),
        )
        cx.commit()


@pytest.mark.parametrize(
    ("action", "loser_state", "winner_state", "winner_finished"),
    [
        ("pause", "PAUSED", "ABORTED", True),
        ("abort", "ABORTED", "PAUSED", False),
    ],
)
def test_concurrent_pause_and_abort_returns_409(
    api_client,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    loser_state: str,
    winner_state: str,
    winner_finished: bool,
) -> None:
    run_id = f"r-race-{action}"
    _seed_run(api_client, run_id)
    orig_update = ExperimentalistStore.update_run_state
    raced = {"done": False}

    async def racing_update(self, target_run_id, state, **kwargs):
        if state == loser_state and not raced["done"]:
            raced["done"] = True
            await orig_update(
                self, target_run_id, winner_state,
                expected_state="RUNNING", finished_at=winner_finished,
            )
        return await orig_update(self, target_run_id, state, **kwargs)

    monkeypatch.setattr(ExperimentalistStore, "update_run_state", racing_update)
    res = api_client.post(f"/autosearch/{run_id}/{action}")
    assert res.status_code == 409
    assert api_client.get(f"/autosearch/{run_id}").json()["state"] == winner_state


def test_concurrent_resume_returns_409(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    run_id = "r-race-resume"
    _seed_run(api_client, run_id, state="PAUSED")
    _seed_run_config(run_id)
    orig_update = ExperimentalistStore.update_run_state
    raced = {"done": False}

    async def racing_update(self, target_run_id, state, **kwargs):
        if state == "CREATED" and not raced["done"]:
            raced["done"] = True
            await orig_update(
                self, target_run_id, "ABORTED", expected_state="PAUSED", finished_at=True,
            )
        return await orig_update(self, target_run_id, state, **kwargs)

    monkeypatch.setattr(ExperimentalistStore, "update_run_state", racing_update)
    res = api_client.post(f"/autosearch/{run_id}/resume")
    assert res.status_code == 409
    assert api_client.get(f"/autosearch/{run_id}").json()["state"] == "ABORTED"


def test_concurrent_retry_latest_degraded_returns_409_and_keeps_cycle(
    api_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "r-race-retry"
    _seed_degraded_run(api_client, run_id)
    orig_update = ExperimentalistStore.update_run_state
    raced = {"done": False}

    async def racing_update(self, target_run_id, state, **kwargs):
        if state == "PAUSED" and not raced["done"]:
            raced["done"] = True
            await orig_update(self, target_run_id, "PAUSED", expected_state="ABORTED")
        return await orig_update(self, target_run_id, state, **kwargs)

    monkeypatch.setattr(ExperimentalistStore, "update_run_state", racing_update)
    res = api_client.post(f"/autosearch/{run_id}/retry-latest-degraded")
    assert res.status_code == 409
    assert api_client.get(f"/autosearch/{run_id}").json()["state"] == "PAUSED"
    cycles = api_client.get(f"/autosearch/{run_id}/cycles").json()["cycles"]
    assert [c["cycle_id"] for c in cycles] == [2]

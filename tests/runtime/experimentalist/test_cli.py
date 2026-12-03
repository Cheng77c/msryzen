"""Smoke tests for the CLI in topdown_agent.cli.run.

These run the CLI synchronously via main(argv=...) and inspect SQLite + outputs.
"""
from __future__ import annotations

import asyncio
import json
import sys
from io import StringIO
from pathlib import Path

import pytest

from topdown_agent.cli.run import main
from tests.helpers.state import make_job_store, state_db_file, seed_thread

SWEEP_THREAD = "t-sweep"


MINIMAL_YAML = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  threshold: { metric: pfm, op: ">=", value: 99999 }
budget:
  max_cpu_hours: 100
  max_wall_clock_hours: 100
  max_disk_gb: 100
run_id: cli-test-run
"""


def _write_yaml(tmp_path: Path) -> Path:
    """The run config, and the conversation it is started for (registered with a workspace)."""
    p = tmp_path / "run.yaml"
    p.write_text(MINIMAL_YAML)

    async def _seed() -> None:
        js = await make_job_store(tmp_path)
        try:
            await seed_thread(js, SWEEP_THREAD)
        finally:
            await js.close()

    asyncio.run(_seed())
    return p


def _run(monkeypatch, *argv: str) -> tuple[int, str, str]:
    # These tests exercise the CLI's lifecycle, not a sweep: the stub stages keep
    # the loop from searching the nonexistent dataset above.
    monkeypatch.setenv("STAGES_STUB", "1")
    out, err = StringIO(), StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def test_start_creates_run_and_completes(tmp_path: Path, monkeypatch):
    cfg = _write_yaml(tmp_path)
    db = state_db_file(tmp_path)
    outputs = tmp_path / "out"

    rc, out, err = _run(
        monkeypatch,
        "--db", str(db),
        "start", "--config", str(cfg), "--thread", SWEEP_THREAD,
        "--outputs", str(outputs),
        "--max-cycles", "2",
    )
    assert rc == 0
    assert "run_id=cli-test-run" in out
    assert "cycles=2" in out
    # config.yaml should have been copied to outputs/<run-id>/
    assert (outputs / "cli-test-run" / "config.yaml").exists()
    # Checkpoints written
    assert (outputs / "cli-test-run" / "checkpoints" / "cycle_00002.json").exists()


def test_status_unknown_run(tmp_path: Path, monkeypatch):
    db = state_db_file(tmp_path)
    rc, out, err = _run(
        monkeypatch,
        "--db", str(db),
        "status", "nope",
    )
    assert rc == 1
    assert "not found" in err


def test_status_after_start(tmp_path: Path, monkeypatch):
    cfg = _write_yaml(tmp_path)
    db = state_db_file(tmp_path)
    outputs = tmp_path / "out"

    _run(monkeypatch,
         "--db", str(db),
         "start", "--config", str(cfg), "--thread", SWEEP_THREAD,
         "--outputs", str(outputs),
         "--max-cycles", "1")

    rc, out, err = _run(monkeypatch,
                        "--db", str(db),
                        "status", "cli-test-run")
    assert rc == 0
    data = json.loads(out)
    assert data["run_id"] == "cli-test-run"
    assert data["state"] == "COMPLETED"
    assert data["cycles_completed"] == 1


def test_abort_on_terminal_run_errors(tmp_path: Path, monkeypatch):
    cfg = _write_yaml(tmp_path)
    db = state_db_file(tmp_path)
    outputs = tmp_path / "out"

    _run(monkeypatch,
         "--db", str(db),
         "start", "--config", str(cfg), "--thread", SWEEP_THREAD,
         "--outputs", str(outputs),
         "--max-cycles", "1")

    rc, out, err = _run(monkeypatch,
                        "--db", str(db),
                        "abort", "cli-test-run")
    assert rc == 1
    assert "already terminal" in err


def test_pause_then_resume(tmp_path: Path, monkeypatch):
    """Pause via DB signal, then resume continues from checkpoint."""
    cfg = _write_yaml(tmp_path)
    db = state_db_file(tmp_path)
    outputs = tmp_path / "out"

    # Initial start that completes 2 cycles
    _run(monkeypatch,
         "--db", str(db),
         "start", "--config", str(cfg), "--thread", SWEEP_THREAD,
         "--outputs", str(outputs),
         "--max-cycles", "2")

    # State should be COMPLETED after max_cycles
    # Force it back to PAUSED for the resume scenario
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    async def force_paused():
        js = await make_job_store(tmp_path)
        s = ExperimentalistStore(js)
        await s.update_run_state("cli-test-run", "PAUSED", expected_state="COMPLETED")
        await js.close()
    asyncio.run(force_paused())

    rc, out, err = _run(
        monkeypatch,
        "--db", str(db),
        "resume", "cli-test-run",
        "--config", str(cfg),
        "--outputs", str(outputs),
        "--max-cycles", "4",
    )
    assert rc == 0, err
    assert "resumed from cycle 2" in out
    assert "cycles=4" in out

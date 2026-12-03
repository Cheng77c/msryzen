"""``cli/run.py start`` runs only for a conversation that has a workspace (U-019 Q-6)."""
from __future__ import annotations

import asyncio
import sys
from io import StringIO
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.cli.run import main
from topdown_agent.runtime.thread_store import ThreadStore

CONFIG = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  threshold: { metric: pfm, op: ">=", value: 99999 }
budget:
  max_cpu_hours: 1
  max_wall_clock_hours: 1
  max_disk_gb: 1
run_id: cli-thread-run
"""


def _sweep_rows(tmp_path: Path) -> int:
    async def count() -> int:
        js = await make_job_store(tmp_path)
        try:
            async with js.read() as db, db.execute("SELECT COUNT(*) FROM sweep_runs") as cur:
                return (await cur.fetchone())[0]
        finally:
            await js.close()
    return asyncio.run(count())


def _start(monkeypatch, tmp_path: Path, config: str, *extra: str) -> tuple[int, str]:
    monkeypatch.setenv("STAGES_STUB", "1")
    cfg = tmp_path / "run.yaml"
    cfg.write_text(config)
    err = StringIO()
    monkeypatch.setattr(sys, "stdout", StringIO())
    monkeypatch.setattr(sys, "stderr", err)
    rc = main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg),
               "--outputs", str(tmp_path / "out"), "--max-cycles", "1", *extra])
    return rc, err.getvalue()


@pytest.mark.parametrize("case", ["no_thread", "thread_without_workspace"])
def test_start_without_a_bound_workspace_is_refused(tmp_path: Path, monkeypatch, case: str) -> None:
    extra = ("--thread", "t-none") if case == "thread_without_workspace" else ()
    rc, err = _start(monkeypatch, tmp_path, CONFIG, *extra)
    assert rc != 0
    assert ("--thread" in err) if case == "no_thread" else ("has no workspace" in err)
    assert _sweep_rows(tmp_path) == 0


def test_start_takes_the_thread_from_the_config_and_writes_under_its_workspace(
        tmp_path: Path, monkeypatch) -> None:
    async def seed() -> Path:
        js = await make_job_store(tmp_path)
        try:
            return await seed_thread(js, "t-cfg")
        finally:
            await js.close()
    workspace = asyncio.run(seed())
    monkeypatch.setenv("STAGES_STUB", "1")
    cfg = tmp_path / "run.yaml"
    cfg.write_text(CONFIG + "thread_id: t-cfg\n")
    monkeypatch.setattr(sys, "stdout", StringIO())
    rc = main(["--db", str(state_db_file(tmp_path)), "start", "--config", str(cfg), "--max-cycles", "1"])
    assert rc == 0

    async def row() -> tuple[str, str | None]:
        js = await make_job_store(tmp_path)
        try:
            sql = "SELECT thread_id, outputs_root_id FROM sweep_runs"
            async with js.read() as db, db.execute(sql) as cur:
                r = await cur.fetchone()
            record = await ThreadStore(js.database).get_thread("t-cfg")
            return r[0], record.workspace_root if record and r[1] else None
        finally:
            await js.close()
    thread_id, ws = asyncio.run(row())
    assert thread_id == "t-cfg" and ws == str(workspace.resolve())
    assert (workspace / ".msryzen" / "runs" / "cli-thread-run" / "config.yaml").exists()


def test_db_must_name_the_state_database(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", err := StringIO())
    rc = main(["--db", str(tmp_path / "jobs.db"), "status", "r1"])
    assert rc != 0 and "state database" in err.getvalue()

"""Read segment statistics from the actual state database."""

import json
import sqlite3

import pytest

from topdown_agent.db.bootstrap import open_state
from topdown_agent.repos import agent_requests, agent_segments


@pytest.fixture
async def segment_db(tmp_path):
    async with await open_state(tmp_path) as db, db.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req", "thread_id": "thread", "opened_by": "user", "state": "working",
            "user_message_id": "message",
        })
        for i, duration in enumerate((100, 200, 300, 400)):
            await agent_segments.insert(tx, {
                "run_id": f"run-{i}", "request_id": "req", "thread_id": "thread",
                "segment_kind": "wake" if i == 3 else "user", "exit": "reply_done",
                "started_at": "2026-01-01T00:00:00.000000Z",
                "ended_at": f"2026-01-01T00:00:0{i}.000000Z", "app_version": "unknown",
                "duration_ms": duration,
            })
    (path,) = tmp_path.glob("db-v*/jobs.db")
    return path


def test_segment_stats_uses_read_only_rows_and_checks_missing(segment_db, tmp_path, monkeypatch, capsys):
    from scripts.ops import segment_stats

    rows = segment_stats.read_segments(segment_db, thread_id="thread", since="2026-01-01T00:00:01Z")
    assert [row["run_id"] for row in rows] == ["run-1", "run-2", "run-3"]
    stats = segment_stats.segment_statistics(rows)
    assert stats["user"]["duration_ms"] == {"p50": 250.0, "p95": 295.0, "max": 300}
    assert stats["wake"]["duration_ms"] == {"p50": 400.0, "p95": 400.0, "max": 400}
    assert segment_stats.read_segments(segment_db, thread_id="other") == []
    with pytest.raises(sqlite3.OperationalError):
        segment_stats.read_segments(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()

    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([{"run_id": "run-0"}, {"run_id": "missing"}]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["segment_stats", "--db", str(segment_db), "--missing", str(runs)])
    segment_stats.main()
    assert json.loads(capsys.readouterr().out) == ["missing"]


def test_segment_stats_missing_respects_since(segment_db, tmp_path, monkeypatch, capsys):
    from scripts.ops import segment_stats

    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([
        {"run_id": "run-0", "status": "success", "updated_at": "2026-01-01T00:00:00Z"},
        {"run_id": "run-1", "status": "success", "updated_at": "2026-01-01T00:00:01Z"},
        {"run_id": "before", "status": "error", "updated_at": "2026-01-01T00:00:00.999999Z"},
        {"run_id": "at", "status": "success", "updated_at": "2026-01-01T01:00:01+01:00"},
        {"run_id": "after", "status": "interrupted", "updated_at": "2026-01-01T00:00:02Z"},
        {"run_id": "running", "status": "running"},
    ]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "segment_stats", "--db", str(segment_db), "--missing", str(runs), "--since", "2026-01-01T00:00:01Z",
    ])
    segment_stats.main()
    assert json.loads(capsys.readouterr().out) == ["after", "at"]

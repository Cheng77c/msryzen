import asyncio
import importlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from topdown_agent.db.bootstrap import open_state
from topdown_agent.obs import segment_row
from topdown_agent.obs.usage import Usage


def test_call_fingerprint_and_counter_anomaly_fields():
    from topdown_agent.obs import segment_row

    t0 = datetime(2026, 1, 2, tzinfo=UTC)
    counters = segment_row.SegmentCounters(last_progress_at=t0, stage3_compactions=2)
    fp_a = segment_row.call_fingerprint("lookup", {"q": "a", "k": 1}, ok=True, error_code=None)
    fp_b = segment_row.call_fingerprint("lookup", {"k": 1, "q": "a"}, ok=True, error_code=None)
    assert fp_a == fp_b

    for idx in range(14):
        counters.add_tool_receipt(
            "lookup", {"i": idx % 2}, ok=True, error_code=None, failed=False,
        )
    assert len(counters.recent_fingerprints) == 12
    assert counters.last_progress_at == t0
    assert counters.stage3_compactions == 2
    assert counters.repeat_counts()[counters.repeat_fingerprint] == 7


async def test_completed_segment_round_trips_through_the_repository(tmp_path, monkeypatch):
    from scripts.e2e.agent_driver import invariants
    importlib.import_module("topdown_agent.agent")
    from topdown_agent.repos import agent_requests, agent_segments

    start = datetime(2026, 1, 2, tzinfo=UTC)
    seg = SimpleNamespace(
        run_id="run-a", request_id="req-a", thread_id="thread-a",
        kind="wake", mode="report", started_at=start,
        counters=segment_row.SegmentCounters(
            request_model="requested", response_models=["first", "second", "first"], provider="provider-a",
            llm_calls=3, tool_calls=2, tool_errors=1, tool_calls_by_name={"lookup": 2},
            error_kinds={"NOT_FOUND": 1}, max_repeat_call=2, repeat_fingerprint="a" * 64,
            input_tokens=1000, output_tokens=10, cache_read_tokens=700, approvals_requested=1,
            anomaly_flags=["shadow:repeated_call"],
        ),
    )
    outcome = segment_row.SegmentOutcome(
        exit="waiting_background", checks_fired=("unkept_promise",),
        waiting_run_ids=("job-a",), submitted_run_ids=("job-a", "job-b"), subagent_task_ids=("job-b",),
        memory_ops=({"op": "create", "scope": "user", "name": "preference"},),
    )
    monkeypatch.setattr(segment_row, "app_version", lambda: None)

    row = await asyncio.to_thread(segment_row.build_row, seg, outcome, ended_at=start + timedelta(milliseconds=1250))

    assert isinstance(row, Mapping)
    assert "seq" not in row
    expected_json = {
        "checks_fired_json": ["unkept_promise"],
        "memory_ops_json": [{"op": "create", "scope": "user", "name": "preference"}],
        "waiting_run_ids_json": ["job-a"],
        "submitted_run_ids_json": ["job-a", "job-b"],
        "subagent_task_ids_json": ["job-b"],
        "response_models_json": ["first", "second"],
        "tool_calls_by_name_json": {"lookup": 2},
        "error_kinds_json": {"NOT_FOUND": 1},
        "anomaly_flags_json": ["shadow:repeated_call"],
    }
    assert {key: json.loads(row[key]) for key in expected_json} == expected_json
    assert {key: value for key, value in row.items() if key not in expected_json} == {
        "run_id": "run-a", "request_id": "req-a", "thread_id": "thread-a",
        "segment_kind": "wake", "segment_mode": "report", "exit": "waiting_background", "exit_code": None,
        "started_at": "2026-01-02T00:00:00.000000Z", "ended_at": "2026-01-02T00:00:01.250000Z",
        "duration_ms": 1250, "request_model": "requested", "provider": "provider-a",
        "llm_calls": 3, "tool_calls": 2, "tool_errors": 1, "max_repeat_call": 2, "repeat_fingerprint": "a" * 64,
        "input_tokens": 1000, "output_tokens": 10, "cache_read_tokens": 700, "cache_write_tokens": 0,
        "cache_supported": None, "approvals_requested": 1, "app_version": "unknown",
    }

    async with await open_state(tmp_path) as db:
        async with db.write() as tx:
            assert await agent_requests.insert(tx, {
                "request_id": "req-a", "thread_id": "thread-a", "opened_by": "user", "state": "working",
                "user_message_id": "message-a",
            })
            assert await agent_segments.insert(tx, row)
        async with db.read() as conn:
            (stored,) = await agent_segments.for_request(conn, "req-a")
    stored_dict = dict(stored)
    assert stored_dict == {**row, "seq": 1}
    assert invariants.segment_rows_complete([stored_dict]) is True


@pytest.mark.parametrize("commit", ["a" * 40, None], ids=["git-available", "git-missing"])
def test_default_app_version_reads_git_once(tmp_path, monkeypatch, commit):
    from topdown_agent.obs import segment_row

    calls = []

    def git(args, **kwargs):
        calls.append(args)
        if commit is None:
            raise FileNotFoundError("git")
        return SimpleNamespace(stdout=f"{commit}\n")

    monkeypatch.setattr(segment_row, "_REPO", tmp_path)
    monkeypatch.setattr(segment_row.subprocess, "run", git)
    assert segment_row.app_version() == segment_row.app_version() == commit
    assert calls == [["git", "-C", str(tmp_path), "rev-parse", "HEAD"]]


@pytest.mark.parametrize(
    ("usages", "expected_write", "expected_supported"),
    [
        ([], 0, None),
        ([Usage(input_tokens=10, cache_read_tokens=4, cache_write_tokens=6, cache_supported=True)], 6, 1),
        (
            [
                Usage(input_tokens=10, cache_write_tokens=3, cache_supported=True),
                Usage(input_tokens=12, cache_write_tokens=5, cache_supported=True),
            ],
            8, 1,
        ),
        (
            [
                Usage(input_tokens=10, cache_write_tokens=3, cache_supported=True),
                Usage(input_tokens=12, cache_write_tokens=0, cache_supported=False),
            ],
            3, 1,
        ),
        (
            [
                Usage(input_tokens=12, cache_write_tokens=0, cache_supported=False),
                Usage(input_tokens=10, cache_write_tokens=4, cache_supported=True),
            ],
            4, 1,
        ),
        (
            [
                Usage(input_tokens=12, cache_write_tokens=0, cache_supported=False),
                Usage(input_tokens=10, cache_write_tokens=0, cache_supported=False),
            ],
            0, 0,
        ),
        ([Usage(input_tokens=10, output_tokens=2, cache_supported=None)], 0, 0),
    ],
    ids=[
        "no-calls",
        "single-supported",
        "all-supported",
        "supported-then-not",
        "not-then-supported",
        "all-unsupported",
        "missing-usage",
    ],
)
def test_segment_counters_accumulate_cache_write_and_support(
    monkeypatch, usages: list[Usage], expected_write: int, expected_supported: int | None,
) -> None:
    counters = segment_row.SegmentCounters()
    for usage in usages:
        counters.add_model_response("m", "m", "p", usage)
    start = datetime(2026, 1, 2, tzinfo=UTC)
    seg = SimpleNamespace(
        run_id="r", request_id="req", thread_id="t", kind="user", mode="continue", started_at=start, counters=counters,
    )
    monkeypatch.setattr(segment_row, "app_version", lambda: None)
    row = segment_row.build_row(seg, segment_row.SegmentOutcome("reply_done"), ended_at=start)
    assert row["cache_write_tokens"] == expected_write
    assert row["cache_supported"] == expected_supported
    if expected_supported is not None:
        assert type(row["cache_supported"]) is int


def test_segment_counters_normalize_external_cache_input_tokens() -> None:
    from topdown_agent.obs.usage import read_usage

    counters = segment_row.SegmentCounters()
    counters.add_model_response(
        "m",
        "m",
        "p",
        Usage(
            input_tokens=500,
            output_tokens=20,
            cache_read_tokens=4000,
            cache_write_tokens=1000,
            cache_supported=True,
        ),
    )
    assert counters.input_tokens == 5500
    assert counters.cache_read_tokens == 4000
    assert counters.cache_write_tokens == 1000

    raw_counters = segment_row.SegmentCounters()
    raw_usage = read_usage({
        "type": "ai",
        "response_metadata": {
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 25,
                "cache_read_input_tokens": 3000,
                "cache_creation_input_tokens": 1000,
            }
        },
    })
    raw_counters.add_model_response("m", "m", "p", raw_usage)
    assert raw_counters.input_tokens == 9000
    assert raw_counters.cache_read_tokens == 3000
    assert raw_counters.cache_write_tokens == 1000

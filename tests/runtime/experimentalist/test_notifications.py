"""Tests for runtime.experimentalist.notifications."""
from __future__ import annotations

import json
from pathlib import Path

from topdown_agent.runtime.experimentalist.notifications import (
    NotificationDispatcher,
    make_notification,
)


def test_dispatch_appends(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    n = make_notification("run-1", "info", "hello")
    p = d.dispatch(n)
    assert p == tmp_path / "notifications.jsonl"
    assert p.exists()
    line = json.loads(p.read_text().splitlines()[0])
    assert line["run_id"] == "run-1"
    assert line["level"] == "info"
    assert line["message"] == "hello"


def test_multiple_appends(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    d.dispatch(make_notification("r", "info", "a"))
    d.dispatch(make_notification("r", "approval_required", "b", awaiting_user=True))
    d.dispatch(make_notification("r", "run_completed", "c"))
    lines = (tmp_path / "notifications.jsonl").read_text().strip().split("\n")
    assert len(lines) == 3
    parsed = [json.loads(l) for l in lines]
    assert [p["message"] for p in parsed] == ["a", "b", "c"]


def test_read_since(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    n1 = make_notification("r", "info", "first")
    d.dispatch(n1)
    # Sleep marker — second notification has later ts
    import time
    time.sleep(0.01)
    n2 = make_notification("r", "info", "second")
    d.dispatch(n2)
    # Read all
    assert len(d.read_since()) == 2
    # Read since n2's timestamp - only second
    only_recent = d.read_since(n2.timestamp)
    assert len(only_recent) == 1
    assert only_recent[0].message == "second"


def test_read_no_file(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    assert d.read_since() == []


def test_notification_ids_unique(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    ids = set()
    for _ in range(20):
        n = make_notification("r", "info", "x")
        d.dispatch(n)
        ids.add(n.notification_id)
    assert len(ids) == 20


def test_awaiting_user_field(tmp_path: Path):
    d = NotificationDispatcher(tmp_path)
    n = make_notification(
        "r", "approval_required", "approve me?",
        proposal_id="p-7", awaiting_user=True, timeout_at="2026-05-17T12:00:00Z",
    )
    d.dispatch(n)
    loaded = d.read_since()[0]
    assert loaded.awaiting_user is True
    assert loaded.proposal_id == "p-7"
    assert loaded.timeout_at == "2026-05-17T12:00:00Z"

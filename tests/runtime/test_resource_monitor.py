"""Unit tests for the resource monitor sampler."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from topdown_agent.runtime import resource_monitor as rm


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Each test gets a clean module-level singleton."""
    yield
    asyncio.get_event_loop_policy()
    # ensure any started monitor is shut down
    if rm.get_monitor() is not None:
        try:
            asyncio.run(rm.shutdown())
        except RuntimeError:
            pass


def test_levels():
    assert rm.cpu_level(50.0) == "green"
    assert rm.cpu_level(75.0) == "yellow"
    assert rm.cpu_level(95.0) == "red"
    assert rm.mem_level(89.9) == "yellow"
    assert rm.mem_level(90.0) == "red"
    assert rm.disk_level(50.0) == "green"
    assert rm.disk_level(80.0) == "yellow"
    assert rm.disk_level(95.0) == "red"


@pytest.mark.asyncio
async def test_sampler_appends_to_ring_buffer(tmp_path: Path):
    monitor = rm.ResourceMonitor(
        output_dir=tmp_path,
        sample_interval_seconds=0.05,
        history_length=5,
    )
    await monitor.start()
    try:
        # Wait for a few ticks. Polled rather than a fixed 0.3 s: on Windows
        # the first psutil sample alone can take longer than that.
        for _ in range(200):
            if len(monitor.history()) >= 2:
                break
            await asyncio.sleep(0.05)
        history = monitor.history()
        assert len(history) >= 2
        assert len(history) <= 5
        latest = monitor.latest()
        assert latest is not None
        # Disk fields populated for an existing tmp dir.
        assert latest.disk_total_gb is not None
        assert latest.disk_used_percent is not None
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_ring_buffer_respects_maxlen(tmp_path: Path):
    monitor = rm.ResourceMonitor(
        output_dir=tmp_path,
        sample_interval_seconds=0.02,
        history_length=3,
    )
    await monitor.start()
    try:
        await asyncio.sleep(0.3)
        assert len(monitor.history()) <= 3
    finally:
        await monitor.stop()


@pytest.mark.asyncio
async def test_missing_disk_path_returns_none(tmp_path: Path):
    monitor = rm.ResourceMonitor(
        output_dir=tmp_path / "does-not-exist",
        sample_interval_seconds=0.05,
        history_length=5,
    )
    await monitor.start()
    try:
        await asyncio.sleep(0.2)
        latest = monitor.latest()
        assert latest is not None
        assert latest.disk_used_percent is None
        assert latest.disk_free_gb is None
        assert latest.disk_total_gb is None
    finally:
        await monitor.stop()


def test_list_top_processes_returns_dicts():
    rows = rm.list_top_processes(limit=3)
    assert isinstance(rows, list)
    assert len(rows) <= 3
    for row in rows:
        assert {"pid", "name", "cpu_percent", "mem_mb"} <= set(row.keys())


def test_list_agent_processes_runs_without_error():
    # Tools may not be running during tests; just confirm the call works.
    rows = rm.list_agent_processes()
    assert isinstance(rows, list)


def test_list_agent_processes_reads_from_registry_specs(monkeypatch):
    """Registered executable stems match case-insensitively; generic launchers and jars are ignored."""
    from types import SimpleNamespace

    fake_specs = {
        "custom-conv": SimpleNamespace(
            name="custom-conv",
            binary_program=None,
            binary_under=("suite", "CustomConv.exe"),
            default_binary="/opt/suite/CustomConv.exe",
        ),
        "native-search": SimpleNamespace(
            name="native-search",
            binary_program="NativeSearch",
            binary_under=None,
            default_binary="NativeSearch",
        ),
        "jar-tool": SimpleNamespace(
            name="jar-tool",
            binary_program=None,
            binary_under=("suite", "Tool-1.0.jar"),
            default_binary="/opt/suite/Tool-1.0.jar",
        ),
        "java-wrapper": SimpleNamespace(
            name="java-wrapper",
            binary_program="java",
            binary_under=None,
            default_binary="java",
        ),
    }

    def _fake_proc(pid: int, name: str):
        info = {
            "pid": pid,
            "name": name,
            "cpu_percent": 12.5,
            "memory_info": SimpleNamespace(rss=10 * 1024**2),
        }
        return SimpleNamespace(info=info)

    monkeypatch.setattr(
        rm.psutil,
        "process_iter",
        lambda attrs=None: [
            _fake_proc(101, "CustomConv.exe"),
            _fake_proc(102, "nativesearch"),
            _fake_proc(103, "java"),
            _fake_proc(104, "Tool-1.0.jar"),
            _fake_proc(105, "unrelated-daemon"),
        ],
    )
    rows = rm.list_agent_processes(specs=fake_specs)
    assert [(r["pid"], r["tool"]) for r in rows] == [(101, "customconv"), (102, "nativesearch")]


def test_configure_is_idempotent(tmp_path: Path):
    a = rm.configure(output_dir=tmp_path)
    b = rm.configure(output_dir=tmp_path / "other")
    assert a is b  # singleton — second configure returns existing instance

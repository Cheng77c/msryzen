"""Unit tests for async tool installation/acquisition task manager and config hot reload."""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.launcher.paths import InstallLockError, LauncherError
from topdown_agent.launcher.restricted_acquire import AcquireError
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime import task_lifecycle
from topdown_agent.runtime.tool_tasks import (
    TaskCancelledError,
    ToolTaskContext,
    ToolTaskManager,
)
from topdown_agent.service import tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


async def _wait_terminal(mgr: ToolTaskManager, task_id: str, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = mgr.get(task_id)
        if snap is not None and snap.status in ("completed", "failed", "cancelled"):
            return snap
        await asyncio.sleep(0.01)
    raise AssertionError(f"task {task_id} did not finish within {timeout}s")


@pytest.mark.asyncio
async def test_task_lifecycle_tracks_running_task_and_records_completion() -> None:
    mgr = ToolTaskManager()
    gate = threading.Event()
    started = threading.Event()

    def worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("downloading", "Downloading archive", downloaded_bytes=0, total_bytes=100)
        started.set()
        assert gate.wait(timeout=3.0)
        ctx.report_progress(50, 100)
        ctx.set_stage("extracting", "Extracting archive")
        ctx.report_progress(100, 100)
        return {"installed_modules": ["java21"]}

    initial = mgr.submit("module_install", ("java21",), worker, message="Queued module install")
    assert initial.status == "queued"
    assert initial.stage == "queued"
    assert initial.targets == ("java21",)
    assert initial.created_at.endswith("Z")

    assert await asyncio.to_thread(started.wait, 3.0)
    assert any(not t.done() for t in task_lifecycle._tasks)
    running = mgr.get(initial.task_id)
    assert running is not None
    assert running.status == "running"
    assert running.stage == "downloading"
    assert running.total_bytes == 100

    gate.set()
    done = await _wait_terminal(mgr, initial.task_id)
    assert done.status == "completed"
    assert done.stage == "done"
    assert done.downloaded_bytes == 100
    assert done.total_bytes == 100
    assert done.result == {"installed_modules": ["java21"]}
    assert done.finished_at is not None and done.finished_at.endswith("Z")
    assert done.error_code is None


@pytest.mark.asyncio
async def test_running_task_cancels_cooperatively_on_progress_callback() -> None:
    mgr = ToolTaskManager()
    started = threading.Event()

    def worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("downloading", "Streaming chunks", downloaded_bytes=0, total_bytes=1000)
        started.set()
        for step in range(1, 200):
            ctx.report_progress(step * 5, 1000)
            ctx.cancel_event.wait(0.02)
            ctx.check_cancelled()
        return {"ok": True}

    initial = mgr.submit("restricted_acquire", ("msfragger",), worker)
    assert await asyncio.to_thread(started.wait, 3.0)

    cancelled_req = mgr.cancel(initial.task_id)
    assert cancelled_req is not None

    done = await _wait_terminal(mgr, initial.task_id)
    assert done.status == "cancelled"
    assert done.stage == "cancelled"
    assert done.finished_at is not None


@pytest.mark.asyncio
async def test_worker_explicit_task_cancelled_error_marks_cancelled() -> None:
    mgr = ToolTaskManager()

    def worker(_ctx: ToolTaskContext) -> dict[str, Any]:
        raise TaskCancelledError("aborted by user")

    snap = mgr.submit("module_install", ("topdown",), worker)
    done = await _wait_terminal(mgr, snap.task_id)
    assert done.status == "cancelled"
    assert done.stage == "cancelled"


@pytest.mark.asyncio
async def test_acquire_error_populates_structured_failure_fields() -> None:
    mgr = ToolTaskManager()

    def worker(_ctx: ToolTaskContext) -> dict[str, Any]:
        raise AcquireError(
            "SSRF_HOST_NOT_ALLOWED",
            "Host is not allowlisted.",
            next_step="Download manually from official site.",
            official_url="https://example.org/official",
            license_url="https://example.org/license",
        )

    snap = mgr.submit("restricted_acquire", ("maxquant",), worker)
    done = await _wait_terminal(mgr, snap.task_id)
    assert done.status == "failed"
    assert done.stage == "error"
    assert done.error_code == "SSRF_HOST_NOT_ALLOWED"
    assert "allowlisted" in done.message
    assert done.next_step == "Download manually from official site."
    assert done.official_url == "https://example.org/official"
    assert done.license_url == "https://example.org/license"
    assert done.finished_at is not None


@pytest.mark.asyncio
async def test_install_lock_error_and_lock_timeout_map_to_install_lock_busy() -> None:
    mgr = ToolTaskManager()

    def lock_err_worker(_ctx: ToolTaskContext) -> dict[str, Any]:
        raise InstallLockError("another install is in progress")

    def wrapped_timeout_worker(_ctx: ToolTaskContext) -> dict[str, Any]:
        try:
            raise file_lock.LockTimeout("busy")
        except file_lock.LockTimeout as exc:
            raise LauncherError("install lock busy") from exc

    s1 = mgr.submit("module_install", ("java21",), lock_err_worker)
    s2 = mgr.submit("module_install", ("dotnet8",), wrapped_timeout_worker)
    d1 = await _wait_terminal(mgr, s1.task_id)
    d2 = await _wait_terminal(mgr, s2.task_id)
    assert d1.status == "failed" and d1.error_code == "INSTALL_LOCK_BUSY"
    assert d2.status == "failed" and d2.error_code == "INSTALL_LOCK_BUSY"


@pytest.mark.asyncio
async def test_task_history_retention_evicts_oldest_finished_only() -> None:
    mgr = ToolTaskManager(max_history=3)
    ids: list[str] = []
    for idx in range(5):
        snap = mgr.submit("module_install", (f"mod-{idx}",), lambda _ctx, i=idx: {"idx": i})
        ids.append(snap.task_id)
        await _wait_terminal(mgr, snap.task_id)

    listed = mgr.list_tasks()
    assert len(listed) == 3
    assert [t.task_id for t in listed] == [ids[4], ids[3], ids[2]]
    assert mgr.get(ids[0]) is None
    assert mgr.get(ids[1]) is None


@pytest.mark.asyncio
async def test_task_execution_runs_blocking_io_off_event_loop_under_blockbuster(tmp_path: Path) -> None:
    from blockbuster import blockbuster_ctx

    mgr = ToolTaskManager()
    target = tmp_path / "payload.bin"

    def io_worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("extracting", "Writing file in worker thread")
        target.write_bytes(b"hello-world")
        return {"size": len(target.read_bytes())}

    with blockbuster_ctx():
        snap = mgr.submit("module_install", ("java21",), io_worker)
        done = await _wait_terminal(mgr, snap.task_id)

    assert done.status == "completed"
    assert done.result == {"size": 11}


def test_tool_service_reload_config_reloads_env_toml_and_leaves_in_memory_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    in_mem = ToolService(
        ToolServiceConfig(
            binaries={"topfd": ToolBinaryConfig(binary="/bin/true", launcher="")},
            bundled_tools=frozenset({"topfd"}),
        )
    )
    assert in_mem.reload_config() is False
    assert in_mem.config.bundled_tools == frozenset({"topfd"})

    bin_a = tmp_path / "topfd-bin"
    bin_a.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_a.chmod(0o755)
    bin_b = tmp_path / "sage-bin"
    bin_b.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_b.chmod(0o755)

    cfg_path = tmp_path / "tool_service.toml"
    cfg_path.write_text(
        f'[supply]\nbundled = ["topfd"]\n\n[tools.topfd]\nbinary = "{bin_a}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_path))
    tool_supply._reset_for_tests()
    svc = ToolService.from_config_file(cfg_path)
    assert svc.config.bundled_tools == frozenset({"topfd"})
    assert "sage" not in svc.config.binaries

    cfg_path.write_text(
        f'[supply]\nbundled = ["topfd", "sage"]\n\n'
        f'[tools.topfd]\nbinary = "{bin_a}"\n\n'
        f'[tools.sage]\nbinary = "{bin_b}"\n',
        encoding="utf-8",
    )
    assert svc.reload_config() is True
    assert svc.config.bundled_tools == frozenset({"topfd", "sage"})
    assert svc.config.binaries["sage"].binary == str(bin_b)
    assert svc.locate(TOOL_SPECS["sage"])[0] == str(bin_b)

    # Corrupt TOML fails safely without destroying the active config or limits resolution.
    from topdown_agent.service import limits as limits_mod

    resolved_before = limits_mod._RESOLVED
    assert resolved_before is not None and resolved_before[0] == cfg_path
    cfg_path.write_text("[tools.sage\nbroken = ", encoding="utf-8")
    assert svc.reload_config() is False
    assert svc.config.binaries["sage"].binary == str(bin_b)
    assert resolved_before == limits_mod._RESOLVED


def test_concurrent_reload_config_is_serialized_and_readers_never_tear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_a = tmp_path / "topfd-bin"
    bin_a.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_a.chmod(0o755)
    bin_b = tmp_path / "sage-bin"
    bin_b.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_b.chmod(0o755)
    cfg_a = tmp_path / "a.toml"
    cfg_a.write_text(f'[supply]\nbundled = ["topfd"]\n\n[tools.topfd]\nbinary = "{bin_a}"\n', encoding="utf-8")
    cfg_b = tmp_path / "b.toml"
    cfg_b.write_text(f'[supply]\nbundled = ["sage"]\n\n[tools.sage]\nbinary = "{bin_b}"\n', encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_a))
    svc = ToolService.from_config_file(cfg_a)

    in_flight = 0
    max_in_flight = 0
    overlap_lock = threading.Lock()
    orig_from_file = ToolService.from_config_file

    def _tracked_from_file(cls: Any, path: str | Path, *, verify_binaries: bool = False) -> ToolService:
        nonlocal in_flight, max_in_flight
        with overlap_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        time.sleep(0.03)
        try:
            return orig_from_file(path, verify_binaries=verify_binaries)
        finally:
            with overlap_lock:
                in_flight -= 1

    monkeypatch.setattr(ToolService, "from_config_file", classmethod(_tracked_from_file))
    errors: list[BaseException] = []

    def _reloader(target: Path) -> None:
        try:
            for _ in range(3):
                assert svc.reload_config(target) is True
        except BaseException as exc:  # noqa: BLE001 — collect thread failure
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(30):
                svc.supply(TOOL_SPECS["topfd"])
                svc.supply(TOOL_SPECS["sage"])
        except BaseException as exc:  # noqa: BLE001 — collect thread failure
            errors.append(exc)

    threads = [
        threading.Thread(target=_reloader, args=(cfg_a,)),
        threading.Thread(target=_reloader, args=(cfg_b,)),
        threading.Thread(target=_reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []
    assert max_in_flight == 1

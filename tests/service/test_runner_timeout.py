"""Tools that do not end.

cpu_seconds, the RSS watchdog and fsize between them cover "burns CPU", "eats
memory" and "writes a huge file". None of them covers the failure that actually
happened: a tool blocked on IO, or spinning in a wait, allocating nothing and
writing nothing. It runs until someone notices.

Two dimensions, because one is not enough. The wall clock is the hard ceiling,
but at eight hours it is a backstop, not a detector. The no-progress timer is
the detector — and it has to look at the output directory as well as stdout,
because a real search can go an hour without printing a line while writing
files the whole time. Getting that half wrong would kill working runs, which is
worse than the hang.
"""
from __future__ import annotations

import time

import pytest

from topdown_agent.service.execution.monitor import _newest_output_mtime
from topdown_agent.service.limits import resolve_limits
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec


def _spec(name: str, script: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: ["python3", "-u", "-c", script],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


_SILENT = "import time\ntime.sleep(600)\n"


class TestConfig:
    def test_the_keys_are_read_from_the_limits_table(self):
        limits = resolve_limits("x", {"wall_seconds": 60, "stall_seconds": 30}, None)
        assert limits.wall_seconds == 60 and limits.stall_seconds == 30

    def test_zero_means_unlimited_like_fsize_gb(self):
        limits = resolve_limits("x", {"wall_seconds": 0, "stall_seconds": 0}, None)
        assert limits.wall_seconds is None and limits.stall_seconds is None

    def test_absent_keys_leave_both_off(self):
        limits = resolve_limits("x", {}, None)
        assert limits.wall_seconds is None and limits.stall_seconds is None

    def test_a_tool_can_override_the_default(self):
        limits = resolve_limits("slowtool", {"wall_seconds": 60},
                                {"slowtool": {"wall_seconds": 7200}})
        assert limits.wall_seconds == 7200

    def test_the_shipped_defaults_are_eight_hours_and_thirty_minutes(self):
        """The numbers an operator inherits without touching anything."""
        import tomllib
        from pathlib import Path

        from topdown_agent.service.sandbox import DEPLOYMENT_ROOT

        data = tomllib.loads(
            (Path(DEPLOYMENT_ROOT) / "tool_service.toml").read_text(encoding="utf-8"))
        limits = data["process"]["limits"]
        assert limits["wall_seconds"] == 28800
        assert limits["stall_seconds"] == 1800


class TestNewestOutputMtime:
    def test_it_ignores_the_run_records_directory(self, tmp_path):
        """The heartbeat rewrites .run/status.json every few seconds. Counting
        it would make every stalled tool look busy — the watchdog would never
        fire, and would read as working."""
        (tmp_path / ".run").mkdir()
        (tmp_path / ".run" / "status.json").write_text("{}")
        assert _newest_output_mtime(tmp_path) == 0.0

        product = tmp_path / "result.tsv"
        product.write_text("x")
        assert _newest_output_mtime(tmp_path) == product.stat().st_mtime

    def test_it_reaches_into_subdirectories(self, tmp_path):
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)
        (nested / "deep.txt").write_text("x")
        assert _newest_output_mtime(tmp_path) > 0.0


@pytest.mark.asyncio
class TestEnforcement:
    async def test_the_wall_clock_ends_a_tool_that_will_not(self, tmp_path):
        config = ToolServiceConfig(heartbeat_interval=0.2,
                                   limits_default={"wall_seconds": 2})
        started = time.monotonic()
        result = await run_tool_process(
            _spec("sleeper", _SILENT), (), tmp_path,
            {"binary_path": "/usr/bin/python3"}, config)
        assert result.status == "failed"
        assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
        assert result.metadata["limit_dimension"] == "WALL"
        assert result.metadata["wall_limit_seconds"] == 2
        assert "wall-clock" in result.error_message
        assert time.monotonic() - started < 60, "it waited far longer than the limit"

    async def test_no_progress_is_caught_long_before_the_wall_clock(self, tmp_path):
        config = ToolServiceConfig(
            heartbeat_interval=0.2,
            limits_default={"wall_seconds": 600, "stall_seconds": 2})
        result = await run_tool_process(
            _spec("staller", _SILENT), (), tmp_path,
            {"binary_path": "/usr/bin/python3"}, config)
        assert result.status == "failed"
        assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
        assert result.metadata["limit_dimension"] == "STALL"
        assert result.metadata["idle_seconds"] >= 2
        assert "no progress" in result.error_message

    async def test_a_tool_that_only_writes_files_is_not_stalled(self, tmp_path):
        """The case that makes the naive version wrong: a search can run for an
        hour without printing a line."""
        script = (
            "import time\n"
            "for i in range(12):\n"
            "    open('product.%d.tmp' % i, 'w').write('x')\n"
            "    time.sleep(0.5)\n"
        )
        config = ToolServiceConfig(
            heartbeat_interval=0.2,
            limits_default={"wall_seconds": 600, "stall_seconds": 1})
        result = await run_tool_process(
            _spec("quietwriter", script), (), tmp_path,
            {"binary_path": "/usr/bin/python3"}, config)
        assert result.status == "completed", result.error_message

    async def test_a_tool_that_only_computes_is_not_stalled(self, tmp_path, monkeypatch):
        """A silent process spending CPU across multiple stall windows is not stalled."""
        from types import SimpleNamespace

        from topdown_agent.service.execution import monitor

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        done_flag = tmp_path / "done.flag"
        script = (
            "import os, time\n"
            f"flag = {str(done_flag)!r}\n"
            "while not os.path.exists(flag):\n"
            "    time.sleep(0.02)\n"
        )
        base_mono = time.monotonic()
        fake_now = base_mono
        stall_checks = 0
        cpu_calls = 0

        def fake_monotonic() -> float:
            nonlocal fake_now
            if stall_checks < 3:
                fake_now += 0.5
            return fake_now

        def fake_cpu(_pid: int) -> float:
            nonlocal cpu_calls, stall_checks
            cpu_calls += 1
            if cpu_calls == 1:
                return 0.0
            stall_checks += 1
            if stall_checks >= 3:
                done_flag.write_text("done", encoding="utf-8")
            return 0.8 * (fake_now - base_mono)

        # Keep wall clock ahead of pre-existing log mtime so only the CPU branch can clear the stall check.
        monkeypatch.setattr(monitor, "time", SimpleNamespace(monotonic=fake_monotonic, time=lambda: time.time() + 60.0))
        monkeypatch.setattr(monitor, "tree_cpu_seconds", fake_cpu)
        config = ToolServiceConfig(
            heartbeat_interval=0.2,
            limits_default={"wall_seconds": 600, "stall_seconds": 1.5})
        result = await run_tool_process(
            _spec("cruncher", script), (), out_dir,
            {"binary_path": "/usr/bin/python3"}, config)
        assert stall_checks >= 3
        assert result.status == "completed", result.error_message

    async def test_a_tool_that_only_logs_is_not_stalled(self, tmp_path):
        script = (
            "import time\n"
            "for i in range(12):\n"
            "    print('step', i, flush=True)\n"
            "    time.sleep(0.5)\n"
        )
        config = ToolServiceConfig(
            heartbeat_interval=0.2,
            limits_default={"wall_seconds": 600, "stall_seconds": 1})
        result = await run_tool_process(
            _spec("chatterbox", script), (), tmp_path,
            {"binary_path": "/usr/bin/python3"}, config)
        assert result.status == "completed", result.error_message

    async def test_neither_limit_fires_when_both_are_off(self, tmp_path):
        """A deployment with no tool_service.toml keeps exactly its old
        behaviour — the keys default to absent, not to a number."""
        script = "import time\ntime.sleep(1.5)\nprint('done')\n"
        result = await run_tool_process(
            _spec("plain", script), (), tmp_path,
            {"binary_path": "/usr/bin/python3"},
            ToolServiceConfig(heartbeat_interval=0.2))
        assert result.status == "completed", result.error_message

    async def test_the_reason_reaches_the_run_record(self, tmp_path):
        """`.run/status.json` is written from the result by the job manager, so
        what matters here is that the result carries a readable reason."""
        config = ToolServiceConfig(heartbeat_interval=0.2,
                                   limits_default={"wall_seconds": 2})
        result = await run_tool_process(
            _spec("sleeper", _SILENT), (), tmp_path,
            {"binary_path": "/usr/bin/python3"}, config)
        assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
        assert result.metadata["elapsed_seconds"] >= 2
        assert result.status == "failed" and result.exit_code is None


def test_a_trickle_of_cpu_is_not_computing():
    """A hung JVM still spends a little CPU on its GC and compiler threads; over
    a 30-minute window that is well over a tenth of a second, so "any CPU at
    all" would never call it stalled. A step that is computing keeps a core
    busy for most of the window."""
    from topdown_agent.service.execution.monitor import _computing

    window = 1800.0
    assert not _computing(1.0, window)            # a hung JVM's background threads
    assert not _computing(0.0, window)
    assert _computing(window * 0.9, window)       # one core, mostly busy
    assert not _computing(5.0, 0.0)

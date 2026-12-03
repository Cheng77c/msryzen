from __future__ import annotations

import os
from contextlib import suppress

from topdown_agent.service.limits import ResourceLimits, resolve_limits
from topdown_agent.service.service import ToolService

_TOTAL = 100 * 1024**3  # 100 GiB host for deterministic percent math


def test_resolve_uses_global_defaults() -> None:
    limits = resolve_limits(
        "topfd",
        limits_default={"rss_percent": 80, "cpu_seconds": 28800, "fsize_gb": 200},
        tool_limits={},
        total_mem_bytes=_TOTAL,
    )
    assert limits.rss_bytes == int(_TOTAL * 0.80)
    assert limits.cpu_seconds == 28800
    assert limits.fsize_bytes == 200 * 1024**3
    assert limits.core == 0


def test_per_tool_override_wins() -> None:
    limits = resolve_limits(
        "mspathfindert",
        limits_default={"rss_percent": 80, "cpu_seconds": 28800},
        tool_limits={"mspathfindert": {"rss_percent": 90}},
        total_mem_bytes=_TOTAL,
    )
    assert limits.rss_bytes == int(_TOTAL * 0.90)   # overridden
    assert limits.cpu_seconds == 28800              # inherited


def test_missing_dims_are_none() -> None:
    limits = resolve_limits("topfd", limits_default={}, tool_limits={}, total_mem_bytes=_TOTAL)
    assert limits.rss_bytes is None
    assert limits.cpu_seconds is None
    assert limits.fsize_bytes is None
    assert limits.nproc is None


def test_zero_values_are_honored_not_treated_as_unset() -> None:
    limits = resolve_limits(
        "topfd",
        limits_default={"cpu_seconds": 0, "rss_percent": 0},
        tool_limits={},
        total_mem_bytes=_TOTAL,
    )
    assert limits.cpu_seconds == 0
    assert limits.rss_bytes == 0


def test_cpu_seconds_scale_with_cores() -> None:
    # RLIMIT_CPU sums every thread: 28800 s unscaled killed a 32-thread TopPIC
    # after 15 min of wall time.
    limits = resolve_limits(
        "toppic",
        limits_default={"cpu_seconds": 28800},
        tool_limits={},
        total_mem_bytes=_TOTAL,
        cores=32,
    )
    assert limits.cpu_seconds == 28800 * 32


def test_runner_passes_host_cores_to_tool_limits() -> None:
    import inspect

    from topdown_agent.service.execution import launch
    src = inspect.getsource(launch)
    assert "cores=(len(os.sched_getaffinity(0))" in src and "os.cpu_count()" in src


def test_zero_fsize_disables_the_cap_rather_than_setting_it_to_zero() -> None:
    # fsize is the one dimension where 0 means "no RLIMIT_FSIZE" instead of a
    # literal zero-byte cap — a real 0 would forbid the process from writing
    # anything at all, which is never a useful configuration. The exemption
    # exists for .NET tools (MaxQuant): CoreCLR ftruncates large memory-mapped
    # files, RLIMIT_FSIZE counts those by target size and kills with SIGXFSZ
    # before any real output lands. See limits.py and tool_service.toml
    # [tools.maxquant.limits].
    limits = resolve_limits(
        "topfd",
        limits_default={"fsize_gb": 0},
        tool_limits={},
        total_mem_bytes=_TOTAL,
    )
    assert limits.fsize_bytes is None


# ---------------------------------------------------------------------------
# Task 2: prlimit prefix + setrlimit preexec fallback
# ---------------------------------------------------------------------------
import asyncio
import shutil

import pytest

from topdown_agent.service.limits import (
    build_prlimit_prefix,
    build_setrlimit_preexec,
    prlimit_available,
    tree_rss_bytes,
)


def test_prlimit_prefix_excludes_memory() -> None:
    prefix = build_prlimit_prefix(
        ResourceLimits(cpu_seconds=10, rss_bytes=999, fsize_bytes=1024, nproc=None)
    )
    assert prefix[0] == "prlimit"
    assert prefix[-1] == "--"
    joined = " ".join(prefix)
    assert "--cpu=10:70" in joined
    assert "--fsize=1024" in joined
    assert "--core=0" in joined
    assert "rss" not in joined and "999" not in joined   # memory never via rlimit


@pytest.mark.skipif(not shutil.which("prlimit"), reason="prlimit not installed")
@pytest.mark.asyncio
async def test_prlimit_kills_on_fsize(tmp_path) -> None:
    """A child that writes past --fsize is killed by SIGXFSZ (returncode -25).

    Uses `dd` (a C program), not python: Python's I/O layer catches SIGXFSZ and
    converts it to an OSError (exit 1), so the signal never reaches process death.
    """
    import signal
    outfile = tmp_path / "big"
    prefix = build_prlimit_prefix(ResourceLimits(fsize_bytes=1024))
    cmd = [*prefix, "dd", "if=/dev/zero", "bs=1M", "count=10", f"of={outfile}"]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    rc = await proc.wait()
    assert rc == -signal.SIGXFSZ


def test_setrlimit_preexec_is_callable() -> None:
    fn = build_setrlimit_preexec(ResourceLimits(cpu_seconds=10, fsize_bytes=1024))
    assert callable(fn)


def test_prlimit_available_returns_bool() -> None:
    result = prlimit_available()
    assert isinstance(result, bool)
    assert result == (shutil.which("prlimit") is not None)


# ---------------------------------------------------------------------------
# Task 3: tree_rss_bytes — process-group RSS aggregation
# ---------------------------------------------------------------------------


def test_tree_rss_counts_self() -> None:
    rss = tree_rss_bytes(os.getpid())
    assert rss > 0   # this very process has resident memory


def test_tree_rss_dead_pid_is_zero() -> None:
    # PID 2**31-1 is effectively never live.
    assert tree_rss_bytes(2**31 - 1) == 0


@pytest.mark.asyncio
async def test_tree_rss_includes_child() -> None:
    """RSS must aggregate the whole tree (wine/mono fork children).

    Spawns parent → grandchild (so recursion is exercised). Parent and
    grandchild share a process group (start_new_session) so the finally block
    can kill the whole tree even if an assertion fails — no orphaned grandchild.
    """
    import signal

    parent = await asyncio.create_subprocess_exec(
        "python3", "-c",
        "import subprocess,time;"
        "subprocess.Popen(['python3','-c','x=bytearray(60*1024*1024);import time;time.sleep(30)']);"
        "time.sleep(30)",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # Poll until the grandchild has forked, exec'd, and faulted in its
        # ~60 MiB — avoids racing fork+exec latency on a loaded host.
        total = 0
        for _ in range(50):  # up to ~10s
            total = await asyncio.to_thread(tree_rss_bytes, parent.pid)
            if total > 50 * 1024 * 1024:
                break
            await asyncio.sleep(0.2)
        assert total > 50 * 1024 * 1024, f"tree RSS only {total} bytes — grandchild not counted"
    finally:
        with suppress(ProcessLookupError):
            os.killpg(os.getpgid(parent.pid), signal.SIGKILL)
        await parent.wait()


# ---------------------------------------------------------------------------
# Task 4: ToolServiceConfig carries raw limits; from_config_file parses them
# ---------------------------------------------------------------------------


def test_config_file_parses_limits(tmp_path) -> None:
    toml = tmp_path / "tool_service.toml"
    toml.write_text(
        '[tools.topfd]\nbinary = "/usr/bin/topfd"\nversion = "1.8.1"\n'
        "[process.limits]\nrss_percent = 80\ncpu_seconds = 28800\nfsize_gb = 200\n"
        "[tools.mspathfindert.limits]\nrss_percent = 90\n",
        encoding="utf-8",
    )
    svc = ToolService.from_config_file(toml, verify_binaries=False)
    cfg = svc._config  # ToolServiceConfig
    assert cfg.limits_default == {"rss_percent": 80, "cpu_seconds": 28800, "fsize_gb": 200}
    assert cfg.tool_limits == {"mspathfindert": {"rss_percent": 90}}


@pytest.mark.asyncio
async def test_setrlimit_preexec_enforces_fsize(tmp_path) -> None:
    """The preexec closure must actually cap fsize in the forked child.

    Spawns dd (a C program — Python suppresses SIGXFSZ) with the setrlimit
    preexec applied directly, and asserts the child dies from SIGXFSZ.
    """
    import signal
    outfile = tmp_path / "big"
    preexec = build_setrlimit_preexec(ResourceLimits(fsize_bytes=1024))
    proc = await asyncio.create_subprocess_exec(
        "dd", "if=/dev/zero", "bs=1M", "count=10", f"of={outfile}",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        preexec_fn=preexec,
    )
    rc = await proc.wait()
    assert rc == -signal.SIGXFSZ


def test_files_cut_at_size_limit_finds_only_new_files_of_exactly_the_limit(tmp_path):
    import os
    import time

    from topdown_agent.service.limits import files_cut_at_size_limit

    old = tmp_path / "old.bin"
    old.write_bytes(b"x" * 100)
    os.utime(old, (time.time() - 3600,) * 2)
    since = time.time() - 1
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "cut.bin").write_bytes(b"x" * 100)
    (tmp_path / "short.bin").write_bytes(b"x" * 99)
    (tmp_path / "link.bin").symlink_to(tmp_path / "sub" / "cut.bin")
    assert files_cut_at_size_limit(tmp_path, 100, since) == [str(tmp_path / "sub" / "cut.bin")]


def test_files_written_since_leaves_out_what_the_product_writes_meanwhile(tmp_path):
    """A timed-out command was said to have been writing the agent's memory notes
    and a background workflow's outputs (cai2019 goal run)."""
    import time

    from topdown_agent.service import limits
    from topdown_agent.service.limits import files_written_since
    from topdown_agent.workspace import layout

    assert "jobs" not in limits._NOT_THE_COMMANDS
    assert layout.PRODUCT_RUNS_DIR in limits._NOT_THE_COMMANDS
    since = time.time() - 1
    for rel in ("analysis/half.mzML", ".td_memory/notes.md", f"{layout.PRODUCT_RUNS_DIR}/wf/step/out.tsv",
                "sub/runs/kept.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    assert files_written_since(tmp_path, since) == [
        str(tmp_path / "analysis/half.mzML"), str(tmp_path / "sub/runs/kept.txt")]

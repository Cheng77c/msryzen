from __future__ import annotations


import shutil
import signal

import pytest

from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec


def _fsize_bomb_spec() -> ToolSpec:
    """A tool that tries to write ~10 MiB via `dd` (trips a tiny --fsize cap).

    Uses dd (a C program), NOT python: Python's I/O layer catches SIGXFSZ and
    converts it to an OSError (exit 1), so the raw signal never reaches process
    death. dd dies from the signal, which is what the runner must classify.
    """
    return ToolSpec(
        name="fsizebomb",
        default_binary="/usr/bin/dd",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            "dd", "if=/dev/zero", "bs=1M", "count=10", f"of={out / 'big.bin'}",
        ],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


@pytest.mark.skipif(not shutil.which("prlimit"), reason="prlimit not installed")
@pytest.mark.asyncio
async def test_fsize_limit_classified_as_resource_limit(tmp_path) -> None:
    spec = _fsize_bomb_spec()
    config = ToolServiceConfig(limits_default={"fsize_gb": 0.001})  # ~1 MiB cap
    result = await run_tool_process(
        spec, (), tmp_path, {"binary_path": "/usr/bin/dd"}, config
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.exit_code == -signal.SIGXFSZ


def _mem_hog_spec() -> ToolSpec:
    """Allocates ~400 MiB in 50 MiB steps over ~5s, touching pages so RSS is real."""
    return ToolSpec(
        name="memhog",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            "python3", "-u", "-c",
            "import time\n"
            "blocks = []\n"
            "for _ in range(8):\n"
            "    blocks.append(bytearray(50 * 1024 * 1024))\n"
            "    print('alloc', flush=True)\n"
            "    time.sleep(0.6)\n",
        ],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


@pytest.mark.asyncio
async def test_rss_watchdog_kills_over_budget(tmp_path) -> None:
    spec = _mem_hog_spec()
    # Host-independent budget via the absolute escape hatch (see Step 3a):
    # percent-of-host would vary per machine. heartbeat_interval=0.5 makes the
    # watchdog check RSS twice a second so the over-budget tool is killed promptly.
    rss_cap = 150 * 1024 * 1024  # 150 MiB; the hog climbs to ~400 MiB
    config = ToolServiceConfig(
        heartbeat_interval=0.5,
        limits_default={"rss_bytes_abs": rss_cap},
    )
    result = await run_tool_process(
        spec, (), tmp_path, {"binary_path": "/usr/bin/python3"}, config
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.metadata.get("limit_dimension") == "MEM"


def _cpu_hog_spec() -> ToolSpec:
    """A tool that burns CPU in a tight loop (trips a 1s cpu-time cap)."""
    return ToolSpec(
        name="cpuhog",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda params, inputs, out: [
            "python3", "-c", "\nwhile True:\n    pass\n",
        ],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
    )


@pytest.mark.skipif(not shutil.which("prlimit"), reason="prlimit not installed")
@pytest.mark.asyncio
async def test_cpu_limit_classified_as_resource_limit(tmp_path) -> None:
    spec = _cpu_hog_spec()
    config = ToolServiceConfig(limits_default={"cpu_seconds": 1})
    result = await run_tool_process(
        spec, (), tmp_path, {"binary_path": "/usr/bin/python3"}, config
    )
    assert result.status == "failed"
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.exit_code == -signal.SIGXCPU
    assert result.metadata.get("limit_dimension") == "CPU"

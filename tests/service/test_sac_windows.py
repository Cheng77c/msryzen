"""Smart App Control on a real Windows machine: a blocked DLL is reported as such, and
nothing else is (service/sac.py, through the runner and the launcher).

Positive samples: TD_SAC_SAMPLE names files or directories of images SAC has refused on
this machine. SAC's verdict for one hash comes and goes (desk-S4C; winpc 09-25: numba's
mviewbuf.pyd refused 3 of 3 loads at 23:20, allowed at 00:44, while ProteoWizard's
msdir.exe, QTFLProtoCS.dll ... were refused), so the test probes the pool on fresh copies,
runs the tool on one refused right now, and skips (saying so) when none is.
Without SAC (the second Windows machine), the same run must not be called a block.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from topdown_agent.platform_layer import IS_WINDOWS
from topdown_agent.service import sac
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

pytestmark = pytest.mark.skipif(not IS_WINDOWS, reason="Windows Smart App Control")
SAMPLE = os.environ.get("TD_SAC_SAMPLE", "")


def _loader(dll: str) -> ToolSpec:
    """A tool that loads `dll` and fails either way (exit 3 when it loaded)."""
    script = f"import ctypes; ctypes.WinDLL({dll!r}); raise SystemExit(3)"
    return ToolSpec(
        name="sacload", default_binary=sys.executable, version="0",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=("out.txt",),
        build_command=lambda params, inputs, out: [sys.executable, "-c", script],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None})


async def _run(dll: str, out: Path):
    return await run_tool_process(_loader(dll), (), out, {"binary_path": sys.executable},
                                  ToolServiceConfig())


_PROBE = r"""
import ctypes, os, shutil, sys
here, pool = sys.argv[1], sys.argv[2:]
for i, f in enumerate(pool):
    dst = os.path.join(here, f"{i}-" + os.path.basename(f))
    shutil.copyfile(f, dst)
    try:
        ctypes.WinDLL(dst)
    except OSError as exc:
        if exc.winerror == 4551:
            print(dst)
            break
"""


def _pool() -> list[str]:
    """TD_SAC_SAMPLE: files or directories (os.pathsep-separated) of images SAC has refused
    here. Its verdict for one hash comes and goes, so a pool, probed each time."""
    found: list[str] = []
    for part in filter(None, SAMPLE.split(os.pathsep)):
        p = Path(part)
        if p.is_dir():
            found += sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in (".dll", ".pyd", ".exe"))
        elif p.is_file():
            found.append(str(p))
    return found


@pytest.mark.asyncio
async def test_a_dll_smart_app_control_refuses_is_reported_as_such(tmp_path: Path) -> None:
    pool = _pool()
    if not pool:
        pytest.skip("TD_SAC_SAMPLE names no DLL")
    # Not under tmp_path: pytest makes it 0o700, which Python turns into an ACL for the
    # creating user alone, and an elevated caller's launcher runs the tool under a
    # restricted token that then cannot read it (WinError 5, as desk-S2B2 found for the
    # frozen plan's stage). A plain directory inherits its parent's ACL.
    here = Path(os.environ.get("TEMP") or tmp_path) / f"sac-sample-{uuid.uuid4().hex}"
    os.mkdir(here)
    try:
        if not sac.enforced():
            # No SAC here: whatever happens to the pool's first file, it is not a block.
            dll = here / os.path.basename(pool[0])
            shutil.copyfile(pool[0], dll)
            res = await _run(str(dll), tmp_path / "out")
            assert res.error_code != sac.ERROR_CODE, res.error_message
            return
        # Prove the refusal first, on a fresh copy, in a separate process (loading a pool
        # of third-party DLLs into the test process is not the point).
        probe = subprocess.run([sys.executable, "-c", _PROBE, str(here), *pool],
                               capture_output=True, text=True, timeout=600)
        refused = probe.stdout.strip()
        if not refused:
            pytest.skip(f"SAC refuses none of the {len(pool)} pool files right now")
        res = await _run(refused, tmp_path / "out")
        if res.error_code != sac.ERROR_CODE and "4551" not in (res.log_tail or ""):
            pytest.skip(f"SAC let {os.path.basename(refused)} through between the probe and the run")
        assert res.status == "failed" and res.error_code == sac.ERROR_CODE, (res.error_message, res.log_tail)
        assert "智能应用控制" in res.error_message
        assert res.metadata["smart_app_control"]["program"] == sys.executable
    finally:
        shutil.rmtree(here, ignore_errors=True)


@pytest.mark.asyncio
async def test_an_ordinary_load_failure_is_not_a_block(tmp_path: Path) -> None:
    """Whatever the SAC state: a DLL that is not there (WinError 126) is an ordinary failure."""
    res = await _run(str(tmp_path / "missing.dll"), tmp_path / "out")
    assert (res.status, res.error_code) == ("failed", "NON_ZERO_EXIT")

"""The runner executes a step plan (desk-S2B1): each program through
`platform_layer.proc`, in order, stopping at the first that fails; a cancel
reaches whichever step is running — preparation included — and ends its whole
tree; one wall clock for the whole plan.

Real processes (python -c). Every cancel test first proves its precondition:
the grandchild exists and its heartbeat file is growing.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from topdown_agent.service import stepplan
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec

pytestmark = pytest.mark.integration

PY = sys.executable


@pytest.fixture
def tmp_path(tmp_path: Path):
    """On Windows, a directory the launched steps can write to.

    pytest makes its temporary tree with mode 0o700, which CPython (3.12.4+)
    turns into an ACL for the directory's owner. Under an elevated caller (ssh
    on winpc) that owner is the Administrators group, and the launcher starts
    every step with a restricted token in which Administrators is deny-only
    (design §3), so a step could not write its own files there — measured:
    PermissionError, exit code 1. A desktop user's token owns what it makes, and
    the product makes its run directories without a mode. So the steps here get
    a directory made the product's way, as tests/runtime/test_platform_s2b2_windows.py does.
    """
    if sys.platform != "win32":
        yield tmp_path
        return
    d = Path(tempfile.gettempdir()) / "td-step-plan" / f"{tmp_path.name}-{uuid.uuid4().hex[:6]}"
    os.makedirs(d)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _spec(plan_for) -> ToolSpec:
    return ToolSpec(
        name="msconvert",  # a real ToolName literal; irrelevant to the runner
        default_binary=PY, version="0", supported_input_extensions=(), param_defs={},
        expected_output_patterns=(), build_command=lambda p, i, out: plan_for(out),
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
    )


def _cfg(**limits) -> ToolServiceConfig:
    return ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05,
                             kill_grace_seconds=1.0,
                             tool_limits={"msconvert": limits} if limits else {})


def _touch(path: Path, code: int = 0, text: str = "") -> list[str]:
    return [PY, "-c", f"import sys; open({str(path)!r}, 'w').write('x'); "
                      f"print({text!r}); sys.exit({code})"]


def _tree(pidfile: Path, beat: Path) -> list[str]:
    """A step whose grandchild writes its pid, then beats into `beat` forever."""
    grandchild = (f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
                  f"while True:\n    open({str(beat)!r}, 'a').write('.')\n    time.sleep(0.05)\n")
    return [PY, "-c", f"import subprocess, sys, time; "
                      f"subprocess.Popen([sys.executable, '-c', {grandchild!r}]); time.sleep(600)"]


async def _run(plan_for, tmp_path, cfg=None, cancel=None):
    return await run_tool_process(_spec(plan_for), (), tmp_path / "out",
                                  {"binary_path": PY, "run_id": "t"}, cfg or _cfg(),
                                  cancel_requested=cancel)


async def test_steps_run_in_order_each_on_its_own(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    result = await _run(lambda out: stepplan.StepPlan((
        stepplan.run(_touch(a, text="first")), stepplan.run(_touch(b, text="second")))), tmp_path)
    assert result.status == "completed", result.error_message
    assert a.exists() and b.exists() and a.stat().st_mtime_ns <= b.stat().st_mtime_ns
    assert Path(result.log_file).read_text().splitlines() == ["first", "second"]
    record = result.metadata["execution"]
    assert [s["run"][0] for s in record["plan"]] == [PY, PY]


async def test_a_failing_step_ends_the_plan(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    result = await _run(lambda out: stepplan.StepPlan((
        stepplan.run(_touch(a, code=3)), stepplan.run(_touch(b)))), tmp_path)
    assert a.exists(), "precondition: the first step ran"
    assert not b.exists(), "the step after a failure ran"
    assert result.status == "failed" and result.exit_code == 3


async def test_a_failing_preparation_is_an_execution_error_and_the_run_never_starts(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    result = await _run(lambda out: stepplan.StepPlan((
        stepplan.run(_touch(a, code=1, text="prep says"), prepare=True),
        stepplan.run(_touch(b)))), tmp_path)
    assert a.exists() and not b.exists()
    assert result.error_code == "EXECUTION_ERROR" and "exit status 1" in result.error_message
    assert "prep says" in Path(result.log_file).read_text()  # FIX-U5: a preparation's notes are read from the log


async def test_local_steps_happen_before_the_programs_that_need_them(tmp_path):
    src = tmp_path / "src.txt"
    src.write_text("data")

    def plan(out):
        return stepplan.StepPlan((
            stepplan.MakeDir(str(out / "d")),
            stepplan.Link(str(src), str(out / "d" / "src.txt")),
            stepplan.run([PY, "-c", "print(open('d/src.txt').read())"]),
        ))
    result = await _run(plan, tmp_path)
    assert result.status == "completed", result.error_message
    assert Path(result.log_file).read_text().strip() == "data"


async def test_one_wall_clock_for_the_whole_plan(tmp_path):
    """2 s + 2 s against 3 s: each step alone fits, the plan does not."""
    sleep = [PY, "-c", "import time; time.sleep(2)"]
    t0 = time.monotonic()
    result = await _run(lambda out: stepplan.StepPlan((stepplan.run(sleep), stepplan.run(sleep))),
                        tmp_path, _cfg(wall_seconds=3))
    assert result.error_code == "RESOURCE_LIMIT_EXCEEDED"
    assert result.metadata["limit_dimension"] == "WALL"
    assert time.monotonic() - t0 < 3.9


async def _cancel_when_up(pidfile: Path, beat: Path, cancel: asyncio.Event) -> int:
    for _ in range(400):
        if pidfile.exists() and pidfile.read_text() and beat.exists():
            size = beat.stat().st_size
            await asyncio.sleep(0.3)
            if beat.stat().st_size > size:
                cancel.set()
                return int(pidfile.read_text())
        await asyncio.sleep(0.05)
    raise AssertionError("precondition failed: the grandchild never came up / grew")


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        # os.kill(pid, 0) is TerminateProcess(pid, 0) there: it would end the
        # very process whose survival is being checked (and raises WinError 87
        # once it is gone). Asked the way test_platform_proc_windows.py asks.
        import psutil
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone_within(pid: int, seconds: float) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if not _alive(pid):
            return time.monotonic() - t0
        time.sleep(0.05)
    raise AssertionError(f"grandchild {pid} still alive after {seconds}s")


@pytest.mark.parametrize("prepare", [True, False], ids=["during-preparation", "during-a-step"])
async def test_a_cancel_ends_the_running_steps_whole_tree(tmp_path, prepare):
    pidfile, beat, after = tmp_path / "gc.pid", tmp_path / "beat", tmp_path / "after"
    cancel = asyncio.Event()
    run = asyncio.ensure_future(_run(lambda out: stepplan.StepPlan((
        stepplan.run(_tree(pidfile, beat), prepare=prepare),
        stepplan.run(_touch(after)))), tmp_path, cancel=cancel))
    pid = await _cancel_when_up(pidfile, beat, cancel)
    t0 = time.monotonic()
    result = await asyncio.wait_for(run, timeout=15)
    assert result.status == "cancelled" and result.error_code == "CANCELLED"
    _gone_within(pid, 15 - (time.monotonic() - t0))
    size = beat.stat().st_size
    await asyncio.sleep(0.5)
    assert beat.stat().st_size == size, "output still growing after the cancel"
    assert not after.exists(), "a step after the cancelled one ran"


def test_p2_linux_argv_golden_unchanged(tmp_path: Path, monkeypatch) -> None:
    """L2b P2: deleting host Windows branches leaves Linux argv/StepPlan generation intact."""
    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service.execution.staging_io import preview_inputs
    from topdown_agent.service.specs import TOOL_SPECS

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    out = tmp_path / "node"
    out.mkdir()

    raw = tmp_path / "sample.raw"
    raw.write_bytes(b"raw")
    msconv = TOOL_SPECS["msconvert"].build_command(
        {"binary_path": "/opt/ProteoWizard_Win/msconvert.exe", "launcher_path": "/usr/bin/wine"},
        (raw,), out,
    )
    assert msconv[:7] == [
        "/usr/bin/wine", "/opt/ProteoWizard_Win/msconvert.exe", str(raw), "--mzML", "-o", str(out), "-v",
    ]

    pbf_cmd = TOOL_SPECS["pbfgen"].build_command(
        {"binary_path": "/opt/InformedProteomics/PbfGen.exe", "launcher_path": "/usr/bin/wine"},
        (raw,), out,
    )
    assert pbf_cmd == ["/usr/bin/wine", "/opt/InformedProteomics/PbfGen.exe", f"-i={raw}", f"-o={out}"]

    staged_pbf = out / "sample.pbf"
    staged_pbf.write_bytes(b"pbf")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|X\nPEPTIDE\n", encoding="utf-8")
    mpf_plan = stepplan.as_plan(TOOL_SPECS["mspathfindert"].build_command(
        {"binary_path": "/opt/InformedProteomics/MSPathFinderT.exe", "launcher_path": "/usr/bin/wine"},
        (staged_pbf, fasta), out,
    ))
    assert len(mpf_plan.steps) == 2
    assert any("ProMex.exe" in s for s in mpf_plan.steps[0].argv)
    assert "-i=sample.pbf" in mpf_plan.steps[0].argv and "-o=." in mpf_plan.steps[0].argv
    assert any("MSPathFinderT.exe" in s for s in mpf_plan.steps[1].argv)
    assert "-i=sample.pbf" in mpf_plan.steps[1].argv and f"-d={fasta}" in mpf_plan.steps[1].argv

    mzml = tmp_path / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    topfd_inputs = preview_inputs(
        TOOL_SPECS["topfd"],
        (InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name=mzml.name),),
        out,
    )
    topfd_plan = stepplan.as_plan(TOOL_SPECS["topfd"].build_command(
        {"binary_path": "/usr/bin/topfd"}, topfd_inputs, out,
    ))
    assert len(topfd_plan.steps) == 1
    assert topfd_plan.steps[0].argv == ("/usr/bin/topfd", "sample.mzML")
    assert (topfd_plan.steps[0].cwd or str(out)) == str(out)

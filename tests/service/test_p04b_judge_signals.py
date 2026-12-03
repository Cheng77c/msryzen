"""P0-4b (DEC-055): what the judge accepts as a non-zero exit, and the pipe drain.

`accept_nonzero_exit_if_output_valid` takes only an ordinary known non-zero exit code; a signal
death, an unknown exit status and the shell's "never ran" codes are never completed. A failure
message carries the exit code or signal whether or not products exist. The runner reads a
finished program's pipe to EOF, with a time limit when a child keeps the pipe open.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.invariants import _support_i347 as S
from topdown_agent.service import claiming
from topdown_agent.service.specs import TOOL_SPECS

SPEC = SimpleNamespace(name="t", accept_nonzero_exit_if_output_valid=True, outputs=(),
                       expected_output_patterns=(), required_any=())


def _judge(code, spec=SPEC, claimed=()):
    return claiming.judge(spec, code, claimed, "/out")


@pytest.mark.parametrize("code", [1, 2, 3, 125, 137, 193, 255, 2203263403])
def test_an_ordinary_nonzero_exit_is_accepted_when_nothing_is_required(code) -> None:
    assert _judge(code).status == "completed"


# 137 is acceptable for a plain tool (its own code); see the java / sandbox cases below.
@pytest.mark.parametrize("code", [-9, -15, -6, -11, 126, 127, 3221225477, 0xC00000FD, 0xFFFFFFFF])
def test_signals_and_unusual_codes_are_never_completed(code) -> None:
    v = _judge(code)
    assert v.status == "failed" and v.error_code == "NON_ZERO_EXIT" and str(code) in v.message


def test_windows_crash_codes_are_named_in_hex() -> None:
    assert "0xC0000005 访问冲突" in _judge(0xC0000005).message
    assert "0xC00000FD 栈溢出" in _judge(0xC00000FD).message


@pytest.mark.parametrize("code", [193, 2203263403])
def test_mspathfindert_real_baseline_exits_stay_completed(code, tmp_path: Path) -> None:
    """Real records: Wine exit 193 (phase1/p0-4/a100/nm/results.json), Windows exit 2203263403
    (phase0/z5-winbaseline/tool-matrix/results.json): the FDR step failed, the target table was written."""
    spec = TOOL_SPECS["mspathfindert"]
    files = []
    for rel in S.required_files(spec):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("content")
        files.append(str(f))
    v = claiming.judge(spec, code, tuple(files), tmp_path)
    assert v.status == "completed", v


def test_an_unknown_exit_status_is_never_completed() -> None:
    v = _judge(None)
    assert v.status == "failed" and v.error_code == "LOST", v


def test_the_message_names_the_exit_when_the_product_is_missing(code=3, word="exited with code 3") -> None:
    spec = SimpleNamespace(name="t", accept_nonzero_exit_if_output_valid=True, outputs=(),
                           expected_output_patterns=(), required_any=(("a.tsv",),))
    v = _judge(code, spec)
    assert v.status == "failed" and word in v.message and "a.tsv" in v.message, v


def test_abacus_declares_its_required_product() -> None:
    spec = TOOL_SPECS["abacus"]
    assert S.has_required(spec)
    assert claiming.missing_required(spec, (), "/out") != []


def test_a_child_holding_the_pipe_does_not_hold_the_run(tmp_path: Path) -> None:
    """The program says its last words and exits; a background child (own session, so the launcher does not reap it) keeps stdout open for 8 s.
    The run ends within the drain limit, and the words are in the message."""
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    code = ("import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'], start_new_session=True)\n"
            "sys.stderr.write('Error: last words zq9\\n'); sys.stderr.flush()\n"
            "sys.exit(3)\n")
    try:
        t = time.monotonic()
        res = asyncio.run(S.run(TOOL_SPECS["diann"], tmp_path / "o", code))
        took = time.monotonic() - t
    finally:
        mp.undo()
    assert res.status == "failed" and "last words zq9" in (res.error_message or ""), res.error_message
    assert took < 6.0, took


def _run_stub(code: str, tmp_path: Path):
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    try:
        t = time.monotonic()
        res = asyncio.run(S.run(TOOL_SPECS["diann"], tmp_path / "o", code))
        return res, time.monotonic() - t
    finally:
        mp.undo()


def _log_text(tmp_path: Path) -> str:
    return "\n".join(p.read_text(errors="replace") for p in (tmp_path / "o").rglob("*.log"))


def test_a_tail_written_after_the_program_exit_and_a_read_timeout_is_not_lost(tmp_path: Path) -> None:
    """The program exits at once; a grandchild (own session, inherited pipe) writes the last
    error line 0.6 s later: after the exit and after the first 0.1 s read timeout."""
    grand = ("import sys, time\ntime.sleep(0.6)\n"
             "sys.stdout.write('Error: grandchild tail zq9\\n'); sys.stdout.flush()\n")
    code = ("import subprocess, sys\n"
            f"subprocess.Popen([sys.executable, '-c', {grand!r}], start_new_session=True)\n"
            "sys.exit(3)\n")
    res, took = _run_stub(code, tmp_path)
    assert "grandchild tail zq9" in (res.error_message or ""), res.error_message
    assert took < 5.0, took


def test_a_child_writing_every_50ms_does_not_hold_the_run(tmp_path: Path) -> None:
    """The limit runs from the program's exit, not from a read timeout, which a steady writer never causes."""
    child = ("import sys, time\nfor _ in range(200):\n sys.stdout.write('tick\\n'); sys.stdout.flush(); time.sleep(0.05)\n")
    code = ("import subprocess, sys\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True)\n"
            "import time; time.sleep(0.5)\n"      # the child's ticks are flowing before the program exits
            "sys.stderr.write('Error: last words zq9\\n'); sys.stderr.flush()\nsys.exit(3)\n")
    res, took = _run_stub(code, tmp_path)
    assert "last words zq9" in (res.error_message or ""), res.error_message
    assert took < 6.0, took
    assert "output truncated" in _log_text(tmp_path), _log_text(tmp_path)[-300:]


# Real file names whose MSPathFinderT exit code (the hash of its error message, opus exp4,
# review/opus-exp/exp4.out) lies in the Windows crash range. The FDR step failed after the
# target table was written: completed, as in the baseline.
HASH_EXITS = {"st_1.mzML": 3342185290, "st_3.mzML": 3685202956,
              "Mit_Old1_T1.mzML": 3807790244, "sample.mzML": 3467328467}


@pytest.mark.parametrize("name", sorted(HASH_EXITS))
def test_mspathfindert_hash_exit_codes_in_the_crash_range_stay_completed(name, tmp_path: Path) -> None:
    spec = TOOL_SPECS["mspathfindert"]
    f = tmp_path / f"{name.rsplit('.', 1)[0]}_IcTarget.tsv"
    f.write_text("Scan\tSequence\n")
    v = claiming.judge(spec, HASH_EXITS[name], (str(f),), tmp_path)
    assert v.status == "completed", v


def test_a_hash_exit_is_never_worded_as_a_crash(tmp_path: Path) -> None:
    for tool in ("mspathfindert", "promex", "pbfgen"):
        assert TOOL_SPECS[tool].exit_code_is_hash
    v = claiming.judge(TOOL_SPECS["promex"], 3342185290, (), tmp_path)
    assert v.status == "failed" and "崩溃" not in v.message and "0xC7" not in v.message, v


def test_128_plus_signal_is_a_signal_where_the_jvm_or_bwrap_reports_it() -> None:
    assert _judge(143).status == "completed"                     # a plain tool: its own code
    v = claiming.judge(SPEC, 143, (), "/out", signal_as_exit_code=True)
    assert v.status == "failed" and "信号 15" in v.message, v
    assert claiming.judge(SPEC, 193, (), "/out", signal_as_exit_code=True).status == "completed"


def test_the_runner_judges_a_jvm_that_exits_143_after_writing_its_product_as_failed(tmp_path: Path) -> None:
    """A JVM answers SIGTERM by exiting 143 itself. Real runner, real crystalc spec, stub program."""
    spec = TOOL_SPECS["crystalc"]
    assert spec.java_launched
    files = S.required_files(spec)
    code = S.writes_code(tmp_path / "o", files) + "import sys\nsys.exit(143)\n"
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    try:
        res = asyncio.run(S.run(spec, tmp_path / "o", code))
    finally:
        mp.undo()
    assert res.status == "failed" and res.exit_code == 143 and "信号 15" in (res.error_message or ""), res


def test_the_message_points_to_the_log_when_output_was_cut(tmp_path: Path) -> None:
    child = ("import sys, time\nfor _ in range(200):\n sys.stdout.write('tick\\n'); sys.stdout.flush(); time.sleep(0.05)\n")
    code = ("import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True)\n"
            "time.sleep(0.5)\nsys.stderr.write('Error: boom\\n'); sys.stderr.flush()\nsys.exit(3)\n")
    res, _ = _run_stub(code, tmp_path)
    assert "full log:" in (res.error_message or "") and ".log" in res.error_message, res.error_message

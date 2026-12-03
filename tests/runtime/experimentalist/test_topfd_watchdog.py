"""TopFD in the sweep: limits by progress, threads by physical cores, products kept.

A 5760-MS1-scan input needed at least 2400 s of TopFD on this host (measured in
isolation, two threads), while the sweep killed it at the 1800 s it inherited
from the TopPIC search limit; the thread count came from a quarter share of the
logical CPUs although the baseline stage runs one process; and the timeout
removed the half-written msalign along with any trace of how far it got.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage, SubprocessToppicRunner, ToppicRunResult,
)

_TSV_HEAD = (
    "# proteoform_cutoff_type\tFDR\n# proteoform_cutoff_value\t0.01\n"
    "Data file name\tProtein accession\tProteoform\tE-value\t"
    "Spectrum-level Q-value\tProteoform-level Q-value\n"
)


def _msalign(n: int) -> str:
    head = "#TopFD 1.8.1\n#Number of MS/MS scans:\t%d\n\n" % n
    return head + "".join(
        f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={i + 10}\nPRECURSOR_MASS=1000\n"
        f"100.{i} 5 1 0.9\nEND IONS\n\n" for i in range(n))


def _feature(n: int) -> str:
    head = "File_name\tFraction_ID\tSpectrum_ID\tScans\tFraction_feature_score\n"
    return head + "".join(f"x.mzML\t0\t{i}\t{i + 10}\t0.9\n" for i in range(n))


# A stand-in TopFD: argv = [stem, mode]. "progress" redraws a percentage with
# "\r" for about three seconds (no newline in between, as TopFD does) and then
# writes its outputs; "silent" writes a partial MS1 file and then does nothing;
# "endless" keeps reporting progress until killed.
_FAKE_TOPFD = r"""
import sys, time
stem, mode = sys.argv[1], sys.argv[2]
print("MS1 deconvolution started", flush=True)
if mode == "silent":
    open(stem + "_ms1.msalign", "w").write("BEGIN IONS\nSPECTRUM_ID=0\n")
    time.sleep(60)
steps = 12 if mode == "progress" else 600
for i in range(1, steps + 1):
    time.sleep(0.25 if mode == "progress" else 0.1)
    sys.stdout.write("\rProcessing spectrum %d ... %d%% finished" % (i, i * 100 // steps))
    sys.stdout.flush()
print("\nMS1 deconvolution finished", flush=True)
open(stem + "_ms2.msalign", "w").write(MSALIGN)
open(stem + "_ms2.feature", "w").write(FEATURE)
""".replace("MSALIGN", repr(_msalign(3))).replace("FEATURE", repr(_feature(3)))


class FakeTopfdProcess:
    """Runs the stand-in as a real subprocess under the sweep's runner."""

    def __init__(self, mode: str, stall_seconds: int | None = None):
        self.mode = mode
        self.inner = SubprocessToppicRunner(sys.executable, stall_seconds=stall_seconds)

    def run(self, cmd, cwd, timeout):
        return self.inner.run(["engine", "-c", _FAKE_TOPFD, Path(cmd[-1]).stem, self.mode],
                              cwd, timeout)


class RecordingTopfd:
    def __init__(self):
        self.calls: list[list[str]] = []

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        (Path(cwd) / f"{stem}_ms2.msalign").write_text(_msalign(3))
        (Path(cwd) / f"{stem}_ms2.feature").write_text(_feature(3))
        return ToppicRunResult(returncode=0)


class RecordingToppic:
    def __init__(self):
        self.calls: list[list[str]] = []

    def run(self, cmd, cwd, timeout):
        self.calls.append(list(cmd))
        stem = Path(cmd[-1]).stem
        (Path(cwd) / f"{stem}_toppic_proteoform.tsv").write_text(
            _TSV_HEAD + "d\tACC1\tPF\t0.001\t0.005\t0.005\n")
        return ToppicRunResult(returncode=0)


def _mzml(tmp_path: Path, ms1: int = 3, ms2: int = 2) -> Path:
    scans = "".join(
        f'<spectrum index="{i}"><cvParam cvRef="MS" accession="MS:1000511" name="ms level" '
        f'value="{1 if i < ms1 else 2}"/></spectrum>\n' for i in range(ms1 + ms2))
    path = tmp_path / "sample.mzML"
    path.write_text(f'<mzML><spectrumList count="{ms1 + ms2}">\n{scans}</spectrumList></mzML>\n')
    return path


def _joint_stage(tmp_path: Path, topfd, toppic=None, **kw) -> ExecuteStage:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nMEYP\n")
    return ExecuteStage(fasta_path=fasta, msalign_path=None, work_root=tmp_path / "run",
                        mzml_path=_mzml(tmp_path), mode="joint",
                        runner=toppic or RecordingToppic(), topfd_runner=topfd, **kw)


# ── limits by progress ──────────────────────────────────────────────────────

def test_slow_deconvolution_with_progress_outlives_the_search_limit(tmp_path):
    """The TopPIC search limit (here 1 s) no longer applies to TopFD, and a
    percentage redrawn with "\\r" counts as progress for the stall window."""
    stage = _joint_stage(tmp_path, FakeTopfdProcess("progress", stall_seconds=2),
                         timeout_seconds=1, physical_cores=2)
    t0 = time.monotonic()
    result = stage._topfd_artifact({})
    assert result.msalign is not None and result.msalign.exists(), result.error
    assert time.monotonic() - t0 >= 2.5


def test_silent_deconvolution_is_ended_by_the_stall_window_not_the_cap(tmp_path):
    stage = _joint_stage(tmp_path, FakeTopfdProcess("silent", stall_seconds=1),
                         timeout_seconds=1, topfd_timeout_seconds=60, physical_cores=2)
    t0 = time.monotonic()
    result = stage._topfd_artifact({})
    assert time.monotonic() - t0 < 20
    assert result.msalign is None
    assert "no progress for" in result.error and "MS1 deconvolution started" in result.error
    record = json.loads((stage.work_root / "stage-diagnostics.jsonl").read_text().splitlines()[-1])
    assert record["stage"] == "topfd" and record["status"] == "stalled"


def test_total_cap_ends_a_deconvolution_that_keeps_reporting_progress(tmp_path):
    stage = _joint_stage(tmp_path, FakeTopfdProcess("endless", stall_seconds=30),
                         timeout_seconds=1, topfd_timeout_seconds=2, physical_cores=2)
    t0 = time.monotonic()
    result = stage._topfd_artifact({})
    assert time.monotonic() - t0 < 20
    assert result.msalign is None
    assert "after 2 seconds" in result.error
    assert "phase: MS1 deconvolution started" in result.error, "the receipt names the phase"
    assert "% finished" in result.error, "the receipt names the last progress seen"
    assert "MS1 scans" in result.error, "the receipt carries the estimate it was launched with"


def test_partial_products_survive_a_stalled_deconvolution(tmp_path):
    stage = _joint_stage(tmp_path, FakeTopfdProcess("silent", stall_seconds=1),
                         topfd_timeout_seconds=60, physical_cores=2)
    result = stage._topfd_artifact({})
    assert result.msalign is None
    kept = [p for p in (stage.work_root / "artifacts" / "topfd").iterdir() if p.is_dir()]
    assert len(kept) == 1 and (kept[0] / "sample_ms1.msalign").exists()
    assert str(kept[0]) in result.error
    assert result.partial_dir == str(kept[0])


def test_unusable_output_is_kept_for_diagnosis(tmp_path):
    class Crashing:
        def run(self, cmd, cwd, timeout):
            (Path(cwd) / "sample_ms1.msalign").write_text("BEGIN IONS\n")
            return ToppicRunResult(returncode=3)

    stage = _joint_stage(tmp_path, Crashing(), physical_cores=2)
    result = stage._topfd_artifact({})
    assert result.msalign is None and "rc=3" in result.error
    kept = [p for p in (stage.work_root / "artifacts" / "topfd").iterdir() if p.is_dir()]
    assert len(kept) == 1 and (kept[0] / "sample_ms1.msalign").exists()
    assert str(kept[0]) in result.error


def test_runner_reports_the_stall_as_a_timeout_the_callers_already_handle(tmp_path):
    runner = SubprocessToppicRunner(sys.executable, stall_seconds=1)
    with pytest.raises(subprocess.TimeoutExpired) as info:
        runner.run(["engine", "-c", "import time; time.sleep(30)"], tmp_path, 30)
    assert info.value.idle_seconds >= 1 and info.value.elapsed < 20
    assert json.loads((tmp_path / "stage-diagnostics.json").read_text())["status"] == "stalled"


def test_file_growth_counts_as_progress_when_stdout_is_silent(tmp_path):
    script = ("import time\n"
              "for i in range(12):\n"
              "    time.sleep(0.25); open('out.txt', 'a').write('x')\n")
    runner = SubprocessToppicRunner(sys.executable, stall_seconds=1)
    res = runner.run(["engine", "-c", script], tmp_path, 30)
    assert res.returncode == 0


# ── the estimate ────────────────────────────────────────────────────────────

def test_estimate_scales_with_the_ms1_scan_count():
    from topdown_agent.runtime.experimentalist.stages.execute import topfd_estimate_seconds
    lo, hi = topfd_estimate_seconds(5760)
    assert 2000 <= lo <= 2600 and 4500 <= hi <= 6000
    assert topfd_estimate_seconds(0) == (0.0, 0.0)


def test_ms1_scans_are_counted_from_the_mzml(tmp_path):
    from topdown_agent.service.facts import count_ms_scans
    path = _mzml(tmp_path, ms1=3, ms2=2)
    assert count_ms_scans(path, 1) == 3 and count_ms_scans(path, 2) == 2


def test_launch_log_and_diagnostics_carry_the_estimate(tmp_path, caplog):
    import logging
    stage = _joint_stage(tmp_path, RecordingTopfd(), physical_cores=2)
    with caplog.at_level(logging.INFO, logger="topdown_agent.runtime.experimentalist.stages.execute"):
        stage._topfd_artifact({})
    assert any("3 MS1 scans" in r.getMessage() for r in caplog.records)


# ── threads ─────────────────────────────────────────────────────────────────

def _threads(cmd: list[str]) -> str:
    return cmd[cmd.index("--thread-number") + 1]


async def test_single_process_stages_use_every_physical_core(tmp_path):
    topfd, toppic = RecordingTopfd(), RecordingToppic()
    stage = _joint_stage(tmp_path, topfd, toppic, physical_cores=4)
    await stage.bootstrap(RunState(run_id="r", cycle_id=0))
    assert _threads(topfd.calls[0]) == "4" and _threads(toppic.calls[0]) == "4"


async def test_concurrent_candidates_split_the_physical_cores(tmp_path):
    topfd, toppic = RecordingTopfd(), RecordingToppic()
    stage = _joint_stage(tmp_path, topfd, toppic, physical_cores=4)
    prior = StageOutput(proposals=[
        {"proposal_id": "p1", "op_type": "submit_trial",
         "config": {"topfd": {"ms_one_sn_ratio": 2.0}, "toppic": {}}},
        {"proposal_id": "p2", "op_type": "submit_trial",
         "config": {"topfd": {"ms_one_sn_ratio": 4.0}, "toppic": {}}},
    ])
    await stage.run(RunState(run_id="r", cycle_id=1), prior)
    assert [_threads(c) for c in topfd.calls] == ["2", "2"]
    assert [_threads(c) for c in toppic.calls] == ["2", "2"]


async def test_an_explicit_thread_count_is_left_alone(tmp_path):
    topfd, toppic = RecordingTopfd(), RecordingToppic()
    stage = _joint_stage(tmp_path, topfd, toppic, physical_cores=4,
                         extra_args=("--thread-number", "3"), topfd_extra_args=("--thread-number", "1"))
    await stage.bootstrap(RunState(run_id="r", cycle_id=0))
    assert topfd.calls[0].count("--thread-number") == 1 and _threads(topfd.calls[0]) == "1"
    assert toppic.calls[0].count("--thread-number") == 1 and _threads(toppic.calls[0]) == "3"


def test_physical_cores_count_smt_siblings_once():
    from topdown_agent.runtime.experimentalist.stages.execute import _physical_cores_from_cpuinfo
    text = "".join(
        f"processor\t: {cpu}\nphysical id\t: 0\ncore id\t: {cpu % 4}\n\n" for cpu in range(8))
    assert _physical_cores_from_cpuinfo(text, allowed=None) == 4
    assert _physical_cores_from_cpuinfo(text, allowed={0, 1, 4, 5}) == 2
    assert _physical_cores_from_cpuinfo("processor\t: 0\n\n", allowed=None) == 0


# ── the operator's knobs ────────────────────────────────────────────────────

def test_topfd_limits_are_configurable_like_the_search_limit():
    from topdown_agent.cli.run import (
        resolve_topfd_extra_args, resolve_topfd_stall_seconds, resolve_topfd_timeout,
        resolve_toppic_extra_args,
    )
    assert resolve_topfd_timeout(env={}) == 6 * 3600
    assert resolve_topfd_timeout(env={"TOPFD_TIMEOUT_SECONDS": "900"}) == 900
    assert resolve_topfd_stall_seconds(env={}) == 20 * 60
    assert resolve_topfd_stall_seconds(env={"TOPFD_STALL_SECONDS": "0"}) == 20 * 60
    assert resolve_topfd_extra_args(env={}) == ()
    assert resolve_topfd_extra_args(env={"TOPFD_THREADS": "3"}) == ("--thread-number", "3")
    assert resolve_toppic_extra_args(env={}) == ()


# ── what counts as progress, and what the stop leaves behind ────────────────

def test_the_same_line_redrawn_is_not_progress(tmp_path):
    """A tool that keeps redrawing one percentage has stopped advancing; the
    stall window ends it rather than the total cap."""
    script = ("import sys, time\n"
              "print('MS1 feature detection started', flush=True)\n"
              "while True:\n"
              "    time.sleep(0.2)\n"
              "    sys.stdout.write('\\rProcessing feature 240300 ... 40% finished'); sys.stdout.flush()\n")
    runner = SubprocessToppicRunner(sys.executable, stall_seconds=1)
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as info:
        runner.run(["engine", "-c", script], tmp_path, 8)
    assert info.value.idle_seconds is not None and info.value.idle_seconds >= 1
    assert time.monotonic() - t0 < 6
    assert info.value.last_progress == "Processing feature 240300 ... 40% finished"
    assert json.loads((tmp_path / "stage-diagnostics.json").read_text())["status"] == "stalled"


def test_the_estimate_names_the_reference_host_not_an_internal_run(tmp_path, caplog):
    import logging
    stage = _joint_stage(tmp_path, FakeTopfdProcess("silent", stall_seconds=1),
                         topfd_timeout_seconds=60, physical_cores=2)
    with caplog.at_level(logging.INFO, logger="topdown_agent.runtime.experimentalist.stages.execute"):
        result = stage._topfd_artifact({})
    estimate = [r.getMessage() for r in caplog.records if "MS1 scans" in r.getMessage()]
    assert estimate and all("reference host" in m and "g6diagT" not in m for m in estimate)
    assert "rate measured on the reference host" in result.error and "g6diagT" not in result.error


def test_a_stall_leaves_no_unretrieved_reader_exception(tmp_path, caplog):
    import gc
    import logging
    runner = SubprocessToppicRunner(sys.executable, stall_seconds=1)
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        with pytest.raises(subprocess.TimeoutExpired):
            runner.run(["engine", "-c", "import time; time.sleep(30)"], tmp_path, 30)
        gc.collect()
    noise = [r.getMessage() for r in caplog.records if "never retrieved" in r.getMessage()]
    assert not noise, noise

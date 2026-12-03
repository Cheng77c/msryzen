"""Index isolation at the actual AutoSearch and service execution seams."""
from __future__ import annotations

import asyncio
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path, PureWindowsPath

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.execution.staging_io import _prepare_inputs
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS


def inputs(tmp_path: Path) -> tuple[Path, Path]:
    shared = tmp_path / "shared"
    shared.mkdir()
    db = shared / "db.fasta"
    db.write_text(">p\nMEYP\n", encoding="utf-8")
    ms = tmp_path / "s_ms2.msalign"
    ms.write_text("BEGIN IONS\nSPECTRUM_ID=1\nEND IONS\n", encoding="utf-8")
    return db, ms


class IndexRunner:
    """Models a tool that creates its index beside the database it receives."""

    def __init__(self, *, readonly=None, interrupted=False, barrier=None):
        self.readonly = readonly
        self.interrupted = interrupted
        self.barrier = barrier
        self.paths = []
        self.arguments = []
        self.lock = threading.Lock()

    def run(self, cmd, cwd, timeout):
        db = Path(cmd[-2])
        if not db.is_absolute():
            db = Path(cwd) / db
        with self.lock:
            self.paths.append(db)
            self.arguments.append(cmd[-2])
        if self.barrier:
            self.barrier.wait(timeout=10)
        if db.parent == self.readonly:
            return ToppicRunResult(1, stdout="index directory cannot be created: read-only")
        if not db.is_file() or db.read_text(encoding="utf-8") != ">p\nMEYP\n":
            return ToppicRunResult(1, stdout="database is missing or has changed")
        idx = db.with_name(db.name + "_idx")
        try:
            idx.mkdir()
        except FileExistsError:
            return ToppicRunResult(1, stdout="index directory already exists")
        (idx / "partial").write_text("index", encoding="utf-8")
        if self.interrupted:
            self.interrupted = False
            return ToppicRunResult(1, stdout="interrupted during index creation")
        stem = Path(cmd[-1]).stem
        (Path(cwd) / f"{stem}_toppic_proteoform.tsv").write_text(
            "Data file name\tProtein accession\tProteoform-level Q-value\n"
            "s\tP1\t0.005\n", encoding="utf-8")
        return ToppicRunResult(0, stdout="ok")


def trial(db, ms, root, runner):
    stage = ExecuteStage(fasta_path=db, msalign_path=ms, work_root=root,
                         runner=runner, physical_cores=1)
    return stage._run_trial({"toppic": {}}, "full", root / "baseline", 0, "baseline", reps=1)[0]


def test_readonly_source_search_and_resume(tmp_path):
    db, ms = inputs(tmp_path)
    sentinel = db.parent / "another-person.txt"
    sentinel.write_text("keep", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in db.parent.iterdir()}
    runner = IndexRunner(readonly=db.parent)
    for _ in range(2):  # a new executor using the same baseline directory
        result = trial(db, ms, tmp_path / "run", runner)
        assert result.returncode == 0, result.stderr
        assert result.proteoform_pass_count == 1
    assert len(set(runner.paths)) == 2
    assert all(not p.is_symlink() and p.parent != db.parent and not p.samefile(db)
               for p in runner.paths)
    assert {p.name: p.read_bytes() for p in db.parent.iterdir()} == before


def test_interrupted_index_is_left_alone_and_resume_succeeds(tmp_path):
    db, ms = inputs(tmp_path)
    runner = IndexRunner(interrupted=True)
    first = trial(db, ms, tmp_path / "run", runner)
    assert first.returncode == 1
    old = runner.paths[0].with_name(runner.paths[0].name + "_idx") / "partial"
    assert old.read_text() == "index"
    resumed = trial(db, ms, tmp_path / "run", runner)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.proteoform_pass_count == 1
    assert runner.paths[0] != runner.paths[1]
    assert old.read_text() == "index"
    assert db.read_text() == ">p\nMEYP\n"


@pytest.mark.asyncio
async def test_bootstrap_restarts_after_interrupted_index(tmp_path):
    db, ms = inputs(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    runner = IndexRunner(interrupted=True)
    first = ExecuteStage(fasta_path=db, msalign_path=ms, work_root=root,
                         runner=runner, physical_cores=1)
    with pytest.raises(RuntimeError, match="baseline search failed"):
        await first.bootstrap(RunState(run_id="run", cycle_id=0))
    old_index = runner.paths[0].with_name(runner.paths[0].name + "_idx")
    resumed = ExecuteStage(fasta_path=db, msalign_path=ms, work_root=root,
                           runner=runner, physical_cores=1)
    result = await resumed.bootstrap(RunState(run_id="run", cycle_id=0))
    assert result["baseline_pfm"] == 1
    assert runner.paths[0] != runner.paths[1]
    assert (old_index / "partial").read_text() == "index"


def test_two_tasks_using_one_database_do_not_share_an_index(tmp_path):
    db, ms = inputs(tmp_path)
    runner = IndexRunner(barrier=threading.Barrier(2))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(trial, db, ms, tmp_path / f"run-{n}", runner) for n in range(2)]
        results = [f.result(timeout=20) for f in futures]
    assert [r.returncode for r in results] == [0, 0], [r.stderr for r in results]
    assert [r.proteoform_pass_count for r in results] == [1, 1]
    assert len(set(runner.paths)) == 2
    assert not db.with_name(db.name + "_idx").exists()


@pytest.mark.asyncio
async def test_active_private_database_is_not_reaped_by_another_run(tmp_path):
    db, ms = inputs(tmp_path)
    root = tmp_path / "node"
    started, release = tmp_path / "started", tmp_path / "release"
    script = (
        "import pathlib,sys,time\n"
        "db,started,release=map(pathlib.Path,sys.argv[1:])\n"
        "started.write_text('started')\n"
        "while not release.exists(): time.sleep(0.01)\n"
        "assert db.read_text() == '>p\\nMEYP\\n'\n"
    )
    spec = replace(TOOL_SPECS["toppic"], tty_output=False, outputs=(), expected_output_patterns=(),
                   build_command=lambda params, paths, out: [sys.executable, "-c", script,
                       str(next(p for p in paths if p.suffix == ".fasta")), str(started), str(release)])
    specs = (InputSpec(path=str(ms), input_type=InputType.PRIMARY, name=ms.name),
             InputSpec(path=str(db), input_type=InputType.EXTERNAL, name=db.name))
    running = asyncio.create_task(run_tool_process(spec, specs, root,
                                  {"binary_path": sys.executable, "run_id": "first"},
                                  ToolServiceConfig()))
    try:
        async def wait_started():
            while not started.exists():
                await asyncio.sleep(0.01)
        await asyncio.wait_for(wait_started(), 10)
        await asyncio.to_thread(_prepare_inputs, spec, specs, root, None, run_id="second")
    finally:
        release.write_text("continue", encoding="utf-8")
    result = await asyncio.wait_for(running, 20)
    assert result.status == "completed", (result.error_message, result.log_tail)
    assert db.read_text() == ">p\nMEYP\n"


def test_failed_search_reports_database_and_index_context(tmp_path, caplog, monkeypatch):
    db, ms = inputs(tmp_path)
    (db.parent / (db.name + "_idx")).mkdir()
    runner = IndexRunner(readonly=db.parent)
    real_access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode, **kw:
                        False if Path(path) == db.parent and mode == os.W_OK
                        else real_access(path, mode, **kw))
    # Force a genuine tool-side failure after input preparation.
    runner.run = lambda cmd, cwd, timeout: ToppicRunResult(1, stdout="index cannot be created")
    result = trial(db, ms, tmp_path / "run", runner)
    text = result.stderr + "\n" + caplog.text
    assert "source" in text and "writable" in text and "False" in text
    assert "index" in text and "True" in text


def test_windows_locked_index_is_bypassed_with_relative_ascii_path(tmp_path, monkeypatch):
    db, ms = inputs(tmp_path)
    renamed = db.with_name("蛋白质库.fasta")
    db.rename(renamed)
    db = renamed
    runner = IndexRunner()
    first = trial(db, ms, tmp_path / "run", runner)
    assert first.returncode == 0
    old_index = runner.paths[0].with_name(runner.paths[0].name + "_idx")
    original_rmdir = Path.rmdir

    def windows_locked(path):
        if path == old_index:
            raise PermissionError("directory is open")
        return original_rmdir(path)

    monkeypatch.setattr(Path, "rmdir", windows_locked)
    again = trial(db, ms, tmp_path / "run", runner)
    assert again.returncode == 0, again.stderr
    assert (old_index / "partial").read_text() == "index"
    assert all(not PureWindowsPath(arg).is_absolute() and arg.isascii()
               for arg in runner.arguments)


@pytest.mark.asyncio
async def test_noise_baseline_also_stages_the_database(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist import noise_baseline

    db, ms = inputs(tmp_path)
    runner = IndexRunner(readonly=db.parent)
    monkeypatch.setattr(noise_baseline, "_parse_pfm", lambda *args: 1)
    await noise_baseline.measure_noise_baseline(
        fasta_path=db, msalign_path=ms, work_root=tmp_path / "noise",
        params={}, runner=runner, output_dir=tmp_path / "out", n_reps=2)
    assert len(set(runner.paths)) == 2
    assert all(p.parent != db.parent and not p.is_symlink() for p in runner.paths)
    assert not db.with_name(db.name + "_idx").exists()


def test_attempt_directory_link_cannot_write_outside_the_run(tmp_path):
    db, ms = inputs(tmp_path)
    root, other = tmp_path / "run", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (other / "keep").write_text("owner data", encoding="utf-8")
    try:
        (root / "baseline").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("directory links are unavailable")
    result = trial(db, ms, root, IndexRunner())
    assert result.returncode != 0
    assert {p.name for p in other.iterdir()} == {"keep"}
    assert (other / "keep").read_text() == "owner data"


@pytest.mark.asyncio
async def test_proposal_path_cannot_escape_the_run(tmp_path):
    db, ms = inputs(tmp_path)
    root, other = tmp_path / "run", tmp_path / "other"
    other.mkdir()
    (other / "keep").write_text("owner data", encoding="utf-8")
    stage = ExecuteStage(fasta_path=db, msalign_path=ms, work_root=root,
                         runner=IndexRunner(), physical_cores=1)
    try:
        await stage.run(RunState(run_id="run", cycle_id=1), StageOutput(proposals=[{
            "proposal_id": "../../other", "op_type": "submit_toppic", "op_args": {},
        }]))
    except (OSError, RuntimeError):
        pass
    assert {p.name for p in other.iterdir()} == {"keep"}
    assert (other / "keep").read_text() == "owner data"

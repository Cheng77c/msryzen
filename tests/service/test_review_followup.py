"""Neutral reproductions retained from the first implementation review."""
import csv
import io
import json
import shutil
import threading
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import bounded_walk as bw, library_conversion as conversion, submit_guard


@pytest.mark.parametrize("layout", ["directory", "directory_link"])
def test_checkpoint_preserves_other_location(tmp_path, layout):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    source = source_table(workspace)
    output = workspace / "converted.tsv"
    directory = conversion.state_dir(output)
    if layout == "directory_link":
        directory.symlink_to(elsewhere, target_is_directory=True)
    else:
        directory.mkdir()
        elsewhere = directory
    original = elsewhere / "transitions.part"
    original.write_text("existing unrelated content")
    try:
        conversion.convert_library(source, output, rt_unit="minutes")
    except (OSError, ValueError):
        pass
    assert original.exists() and original.read_text() == "existing unrelated content"
    assert not output.exists()


def _checkpoint(tmp_path, monkeypatch):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    monkeypatch.setattr(conversion, "_BATCH_ROWS", 1)
    def interrupt(report):
        raise RuntimeError("neutral interruption")
    with pytest.raises(RuntimeError, match="neutral interruption"):
        conversion.convert_library(source, output, on_progress=interrupt)
    return source, output


@pytest.mark.parametrize("name", ["lock", "ledger.sqlite3", "ledger.sqlite3-journal",
    "transitions.part", "progress.json", "progress.tmp", "publication.json", "receipt.pending"])
def test_resume_rejects_linked_state_files(tmp_path, monkeypatch, name):
    source, output = _checkpoint(tmp_path, monkeypatch)
    state_file = conversion.state_dir(output) / name
    original = tmp_path / "unrelated.txt"
    original.write_bytes(state_file.read_bytes() if state_file.exists() else b"unrelated contents")
    state_file.unlink(missing_ok=True)
    state_file.symlink_to(original)
    before = {p.name: p.read_bytes() for p in conversion.state_dir(output).iterdir() if p.is_file()}
    with pytest.raises((OSError, ValueError)):
        conversion.convert_library(source, output, resume=True)
    assert original.read_bytes() == before[name]
    assert not output.exists()


def test_resume_checks_ownership_before_progress_write(tmp_path, monkeypatch):
    source, output = _checkpoint(tmp_path, monkeypatch)
    another = tmp_path / "another.tsv"
    shutil.copytree(conversion.state_dir(output), conversion.state_dir(another))
    before = (conversion.state_dir(another) / "progress.json").read_bytes()
    with pytest.raises((OSError, ValueError)):
        conversion.convert_library(source, another, resume=True)
    assert (conversion.state_dir(another) / "progress.json").read_bytes() == before


def test_incomplete_size_cannot_pass_disk_guard(tmp_path, monkeypatch):
    directory = root = tmp_path / "instrument.d"
    directory.mkdir()
    for _ in range(34):
        root = root / "segment"
        root.mkdir()
    (root / "block.bin").write_bytes(b"x" * 4096)
    monkeypatch.setattr(submit_guard.shutil, "disk_usage", lambda _: SimpleNamespace(free=2048))
    with pytest.raises(bw.TraversalIncomplete):
        submit_guard._size(str(directory))
    issues = submit_guard.check_disk(tmp_path, [str(directory)], min_free_bytes=0, probe_bytes=1)
    assert any(issue.code == "INPUT_SIZE_INCOMPLETE" for issue in issues), issues


@pytest.mark.parametrize("protein", ["ProteinId", "ProteinID", "ProteinIds", "Protein.Ids"])
def test_generic_protein_id_and_uniprot_accession_are_distinct(tmp_path, protein):
    source = source_table(tmp_path, changes={protein: ["group_alpha", "group_beta"],
                                           "UniprotID": ["P01234", "Q01234"]})
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output, rt_unit="minutes")
    with output.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert rows[0][protein] == "group_alpha" and rows[0]["UniprotID"] == "P01234"


@pytest.mark.parametrize("mode", ["metadata", "paths"])
def test_inventory_transfers_paths_in_bounded_batches(tmp_path, monkeypatch, mode):
    for index in range(1000):
        (tmp_path / f"ordinary-{index:04}.txt").write_text("data")
    wire = io.StringIO()
    monkeypatch.setattr(bw.sys, "stdout", wire)
    bw._inventory_main({"root": str(tmp_path), "inventory": mode,
                        "since": 0, "limits": asdict(bw.WalkLimits())})
    frames = [json.loads(line) for line in wire.getvalue().splitlines()]
    paths = [path for frame in frames for path in frame.get("paths", [])]
    assert len(paths) == 1000 and len(set(paths)) == 1000
    assert max(len(frame.get("paths", [])) for frame in frames) <= 256
    assert len(frames) < 32, "ordinary inventories must use bounded bulk transfers"
    assert frames[-1]["end"] and frames[-1]["report"]["stop_reason"] == "complete"


async def test_inventory_still_observes_cancellation_within_a_batch(tmp_path):
    for index in range(600):
        (tmp_path / f"ordinary-{index:04}.txt").write_text("data")
    cancel = threading.Event()
    paths = bw.rglob(tmp_path, isolated=True, cancel=cancel)
    next(paths)
    cancel.set()
    with pytest.raises(bw.TraversalIncomplete, match="cancelled"):
        list(paths)


@pytest.mark.parametrize("extra,canonical", [("DecoyFlag", "Decoy"),
    ("Protein.Names", "ProteinName"), ("ProteinNames", "ProteinName"),
    ("LabeledSequence", "ModifiedPeptide"), ("TransitionMz", "ProductMz")])
def test_unconfirmed_aliases_stay_independent_scalar_columns(tmp_path, extra, canonical):
    changes = {extra: ["extra_alpha", "extra_beta"]}
    if canonical == "ProteinName":
        changes[canonical] = ["name_alpha", "name_beta"]
    source = source_table(tmp_path, changes=changes)
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output)
    with output.open() as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    assert row[extra] == "extra_alpha" and canonical in row



async def test_two_inventory_sessions_reuse_and_shutdown(tmp_path, monkeypatch):
    import asyncio
    from topdown_agent.service import bounded_walk as bw
    from topdown_agent.runtime import task_lifecycle
    started = []
    original = bw._start_inventory
    def record():
        process = original(); started.append(process); return process
    monkeypatch.setattr(bw, '_start_inventory', record)
    ready = [asyncio.Event(), asyncio.Event()]
    observed = [[], []]
    roots = [tmp_path/'one', tmp_path/'two']
    for index, root in enumerate(roots):
        root.mkdir(); (root/f'only-{index}.txt').write_text('data')
    @bw.inventory_session
    async def job(index):
        for _ in range(4):
            result = await bw.to_thread(lambda: list(bw.rglob(roots[index])))
            observed[index].append([p.name for p in result])
        ready[index].set()
        await asyncio.Event().wait()
    tasks = [task_lifecycle.track(asyncio.create_task(job(i))) for i in range(2)]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in ready)), 10)
        assert observed == [[['only-0.txt']]*4, [['only-1.txt']]*4]
        assert len(started) == 2 and all(p.poll() is None for p in started)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError): await tasks[0]
        assert sum(p.poll() is None for p in started) == 1
        assert not tasks[1].done()
        assert await task_lifecycle.drain()
        assert tasks[1].cancelled()
        assert all(p.poll() is not None for p in started)
    finally:
        for task in tasks:
            if not task.done(): task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)



def test_conversion_and_verification_agree_on_parent_directory_alias(tmp_path):
    source = source_table(tmp_path)
    actual = tmp_path / "actual"
    actual.mkdir()
    (tmp_path / "shortcut").symlink_to(actual, target_is_directory=True)
    output = tmp_path / "shortcut" / "converted.tsv"
    conversion.convert_library(source, output)
    assert conversion.verify_conversion(source, output)["verified"]


@pytest.mark.parametrize("attempt", ["new", "different_source"])
def test_cli_declined_attempt_preserves_existing_state(tmp_path, attempt):
    import subprocess
    import sys
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    conversion.convert_library(source, output)
    directory = conversion.state_dir(output)
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    arguments = [sys.executable, "-m", "topdown_agent.service.library_conversion", str(source), str(output)]
    if attempt == "different_source":
        other = tmp_path / "another.data"
        shutil.copyfile(source, other)
        arguments[-2] = str(other)
        arguments.append("--resume")
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()} == before

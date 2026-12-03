"""Tests for topdown_agent.common.atomic."""
from __future__ import annotations

import errno
import json
import os
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO, cast

import pytest

from topdown_agent.common import atomic
from topdown_agent.common.atomic import (
    StateFileWriteError,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)


class _FailingWriteFile:
    """File-object wrapper that injects OSError on write or flush while still closing."""

    def __init__(self, inner: BinaryIO, fail_method: str) -> None:
        self._inner = inner
        self._fail_method = fail_method

    def __enter__(self) -> _FailingWriteFile:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc: object) -> bool | None:
        return self._inner.__exit__(*exc)

    def write(self, data: bytes) -> int:
        if self._fail_method == "write":
            raise OSError("simulated write failure")
        return self._inner.write(data)

    def flush(self) -> None:
        if self._fail_method == "flush":
            raise OSError("simulated flush failure")
        self._inner.flush()

    def fileno(self) -> int:
        return self._inner.fileno()

    def close(self) -> None:
        self._inner.close()


def test_atomic_write_creates_and_overwrites_file(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state.txt"
    write_bytes_atomic(target, b"first")
    assert target.read_bytes() == b"first"

    write_text_atomic(target, "second-café-αβγ")
    assert target.read_text(encoding="utf-8") == "second-café-αβγ"


def test_atomic_write_failure_before_replace_preserves_target_and_deletes_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"original-content")

    def fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated os.replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(StateFileWriteError) as exc_info:
        write_bytes_atomic(target, b"new-content")

    assert exc_info.value.path == target
    assert target.read_bytes() == b"original-content"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_concurrent_threads_no_temp_collision(tmp_path: Path) -> None:
    target = tmp_path / "concurrent.txt"
    payload_a = ("A" * 128) + "\n"
    payload_b = ("B" * 128) + "\n"

    def writer(payload: str) -> None:
        for _ in range(40):
            write_text_atomic(target, payload)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(writer, payload_a)
        f2 = pool.submit(writer, payload_b)
        f1.result()
        f2.result()

    assert target.read_text(encoding="utf-8") in {payload_a, payload_b}
    assert list(tmp_path.iterdir()) == [target]


def test_write_json_atomic_raises_on_unserializable_and_preserves_target(tmp_path: Path) -> None:
    target = tmp_path / "data.json"
    write_json_atomic(target, {"ok": True, "label": "café-µ"})
    before = target.read_text(encoding="utf-8")
    assert "café-µ" in before

    with pytest.raises(StateFileWriteError):
        write_json_atomic(target, {"bad": object()})

    assert target.read_text(encoding="utf-8") == before
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_write_fsync_failure_deletes_temp_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"original-content")

    def fail_fsync(_fd: int) -> None:
        raise OSError("simulated os.fsync failure")

    monkeypatch.setattr(os, "fsync", fail_fsync)

    with pytest.raises(StateFileWriteError) as exc_info:
        write_bytes_atomic(target, b"new-content")

    assert exc_info.value.path == target
    assert target.read_bytes() == b"original-content"
    assert not list(tmp_path.glob(".*.tmp"))
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("fail_method", ["fdopen", "write", "flush"])
def test_atomic_write_temp_stream_failure_deletes_temp_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_method: str
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"original-content")
    real_fdopen = os.fdopen

    def patched_fdopen(fd: int, mode: str = "r") -> object:
        if fail_method == "fdopen":
            raise OSError("simulated os.fdopen failure")
        inner = cast(BinaryIO, real_fdopen(fd, mode))
        return _FailingWriteFile(inner, fail_method)

    monkeypatch.setattr(os, "fdopen", patched_fdopen)

    with pytest.raises(StateFileWriteError) as exc_info:
        write_bytes_atomic(target, b"new-content")

    assert exc_info.value.path == target
    assert target.read_bytes() == b"original-content"
    assert not list(tmp_path.glob(".*.tmp"))
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("stage", ["body", "fsync", "replace"])
def test_stream_failure_preserves_target_and_original_exception(tmp_path, monkeypatch, stage):
    target = tmp_path / "state.json"
    target.write_bytes(b"original")
    failure = OSError(errno.ENOSPC, "simulated disk full")

    def fail(*args):
        raise failure

    if stage != "body":
        monkeypatch.setattr(os, stage, fail)
    with pytest.raises(OSError) as caught, atomic.atomic_write(target) as stream:
        stream.write(b"replacement")
        if stage == "body":
            raise failure

    assert caught.value is failure
    assert target.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("streamed", [True, False], ids=["stream", "commit"])
def test_atomic_write_uses_held_directory_after_rename(tmp_path, monkeypatch, streamed):
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "moved"
    target = parent / "output"
    temporary = parent / "ready"
    if not streamed:
        temporary.write_bytes(b"data")
    dfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    real_open, real_fsync = os.open, os.fsync
    synced = []

    def open_relative(path, flags, mode=0o777, *, dir_fd=None):
        assert dir_fd == dfd and Path(path).name == os.fspath(path)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def record_sync(fd):
        synced.append(fd)
        real_fsync(fd)

    with ExitStack() as handles, monkeypatch.context() as patch:
        handles.callback(os.close, dfd)
        parent.rename(moved)
        parent.mkdir()
        target.write_bytes(b"unrelated")
        patch.setattr(os, "open", open_relative)
        patch.setattr(os, "fsync", record_sync)
        if streamed:
            with atomic.atomic_write(target, dst_dir_fd=dfd) as stream:
                stream.write(b"data")
        else:
            atomic.commit_atomic(temporary, target, dst_dir_fd=dfd)

    assert synced[-1] == dfd
    assert target.read_bytes() == b"unrelated"
    assert (moved / target.name).read_bytes() == b"data"
    assert sorted(p.name for p in moved.iterdir()) == [target.name]


def test_atomic_write_with_held_directory_does_not_recreate_parent(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "output"
    moved = tmp_path / "moved"
    dfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        parent.rename(moved)
        with atomic.atomic_write(target, dst_dir_fd=dfd) as stream:
            stream.write(b"data")
    finally:
        os.close(dfd)

    assert not parent.exists()
    assert (moved / target.name).read_bytes() == b"data"


def test_state_file_write_error_preserves_enospc(tmp_path, monkeypatch):
    from topdown_agent.service.staging import is_out_of_space

    failure = OSError(errno.ENOSPC, "simulated disk full")

    def fail_replace(src, dst):
        raise failure

    monkeypatch.setattr(os, "replace", fail_replace)
    target = tmp_path / "state.json"
    with pytest.raises(StateFileWriteError) as caught:
        write_bytes_atomic(target, b"new")

    assert isinstance(caught.value, OSError)
    assert caught.value.errno == errno.ENOSPC
    assert is_out_of_space(caught.value)
    assert str(caught.value) == f"atomic write failed for {target}: OSError: {failure}"
    assert caught.value.__cause__ is failure


def test_atomic_stream_permissions_follow_create_mode_and_umask(tmp_path):
    expected = tmp_path / "expected"
    expected.write_bytes(b"data")
    private = tmp_path / "private"
    public = tmp_path / "public"
    with atomic.atomic_write(private) as stream:
        stream.write(b"data")
    with atomic.atomic_write(public, mode=0o666) as stream:
        stream.write(b"data")

    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    assert stat.S_IMODE(public.stat().st_mode) == stat.S_IMODE(expected.stat().st_mode)


def test_digest_cache_rewrite_keeps_normal_creation_mode(tmp_path):
    from topdown_agent.runtime.identity import DigestCache

    path = tmp_path / "digests.jsonl"
    key = json.dumps([str(tmp_path / "gone"), 1, 2, 3, 4])
    path.write_text(json.dumps([key, "a" * 64]) + "\n", encoding="utf-8")
    expected_mode = stat.S_IMODE(path.stat().st_mode)

    assert DigestCache(path).get(key) is None
    assert path.read_bytes() == b""
    assert stat.S_IMODE(path.stat().st_mode) == expected_mode


def test_digest_cache_rewrite_failure_logs_and_preserves_cache(tmp_path, monkeypatch, caplog):
    from topdown_agent.runtime import identity

    path = tmp_path / "digests.jsonl"
    key = json.dumps([str(tmp_path / "gone"), 1, 2, 3, 4])
    identity.DigestCache(path).put(key, "a" * 64)
    before = path.read_bytes()

    def fail_replace(src, dst):
        raise OSError(errno.ENOSPC, "simulated disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    assert identity.DigestCache(path).get(key) is None
    assert path.read_bytes() == before
    assert any(r.name == identity.__name__ and r.levelname == "WARNING" for r in caplog.records)


def test_tool_supply_cache_write_failure_logs_a_warning(tmp_path, caplog):
    from topdown_agent.service import tool_supply

    root = tmp_path / "registry"
    root.write_text("regular file", encoding="utf-8")

    tool_supply._write_cache(tool_supply.Snapshot((), True, 0.0, 0.0), root)

    assert any(r.name == tool_supply.__name__ and r.levelname == "WARNING" for r in caplog.records)


def test_run_mirror_serializes_paths_and_preserves_the_prior_record_on_sync_failure(tmp_path, monkeypatch):
    from topdown_agent.runtime import run_records

    path = tmp_path / "status.json"
    run_records.write_json_atomic(path, {"input": tmp_path / "input"})
    before = path.read_text()
    assert before == json.dumps({"input": str(tmp_path / "input")}, indent=2)

    def fail_sync(fd):
        raise OSError(errno.ENOSPC, "simulated disk full")

    monkeypatch.setattr(os, "fsync", fail_sync)
    run_records.write_json_atomic(path, {"input": tmp_path / "updated"})
    assert path.read_text() == before


def test_result_record_returns_false_when_directory_sync_fails(tmp_path, monkeypatch):
    from topdown_agent.runtime import run_records

    real_fsync = os.fsync

    def fail_directory_sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "simulated directory sync failure")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_directory_sync)
    assert run_records.write_result_record(tmp_path, "r1", {"path": tmp_path}) is False


def test_sample_annotations_keep_normal_creation_mode(tmp_path):
    from topdown_agent.runtime.sample_derive import write_files

    reference = tmp_path / "reference"
    reference.write_text("text")
    output = tmp_path / "annotation.tsv"
    write_files({output: "annotation\n"})
    assert output.read_text() == "annotation\n"
    assert stat.S_IMODE(output.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


async def test_artifact_snapshots_and_writeback_keep_normal_creation_mode(tmp_path):
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
    from topdown_agent.runtime.artifact_store import ArtifactStore
    from topdown_agent.workspace import Workspace

    class Adapter:
        async def get_workspace_for_thread(self, thread_id):
            return Workspace(workspace_root=str(tmp_path))

        async def path_context(self, thread_id, *, elevated_paths=()):
            from topdown_agent.workspace.paths import path_context

            return await path_context(thread_id, jobs.database, elevated_paths=elevated_paths)

    source = tmp_path / "notes.md"
    source.write_text("initial content\n")
    expected_mode = stat.S_IMODE(source.stat().st_mode)
    source.chmod(0o640)
    jobs = await make_job_store(tmp_path)
    try:
        await seed_thread(jobs, "thread", tmp_path)
        store = ArtifactStore(jobs)
        tools = {tool.name: tool for tool in build_artifact_tools(Adapter(), artifact_store=store)}
        config = {"configurable": {"thread_id": "thread"}}
        created = json.loads(await tools["create_artifact"].ainvoke({"path": source.name, "title": "Notes"}, config))
        artifact_id = created["data"]["artifact_id"]
        edited = json.loads(await tools["edit_artifact"].ainvoke({
            "artifact_id": artifact_id, "old_string": "initial", "new_string": "edited",
        }, config))
        assert edited["ok"] is True
        versions = await store.list_versions(artifact_id)
        assert len(versions) == 2
        assert all(stat.S_IMODE(Path(version.path).stat().st_mode) == expected_mode for version in versions)
        assert source.read_text() == "edited content\n"
        assert stat.S_IMODE(source.stat().st_mode) == expected_mode
    finally:
        await jobs.close()


async def test_artifact_writeback_failure_logs_and_preserves_source(tmp_path, monkeypatch, caplog):
    from hashlib import sha256

    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.runtime import artifact_store

    source = tmp_path / "notes.md"
    source.write_bytes(b"original")
    snapshot = tmp_path / "snapshot.md"
    snapshot.write_bytes(b"edited")

    def fail_write(*args, **kwargs):
        raise OSError(errno.ENOSPC, "simulated disk full")

    jobs = await make_job_store(tmp_path)
    try:
        await seed_thread(jobs, "thread", tmp_path)
        store = artifact_store.ArtifactStore(jobs)
        artifact = await store.register(
            thread_id="thread", title="Notes", kind="markdown", mime="text/markdown",
            path=snapshot, sha256=sha256(b"edited").hexdigest(), bytes=6,
            source_path=source, source_state="bound",
        )
        monkeypatch.setattr(artifact_store, "atomic_write", fail_write)
        status = await store.sync_source(
            artifact.artifact_id, workspace_root=tmp_path, extra_shas=[sha256(b"original").hexdigest()],
        )
    finally:
        await jobs.close()

    assert status == "failed"
    assert source.read_bytes() == b"original"
    assert snapshot.read_bytes() == b"edited"
    assert any(r.name == artifact_store.__name__ and r.levelname == "WARNING" for r in caplog.records)


@pytest.mark.parametrize("prior", [False, True], ids=["new", "retry"])
def test_compare_rolls_back_first_file_when_second_replace_fails(tmp_path, monkeypatch, prior):
    from topdown_agent.runtime import compare

    doc = {"compare_id": "cmp", "members": [], "baseline": "base", "dataset_check": {"detail": "same"},
           "metrics": [], "steps": [], "overlap": [], "warnings": []}
    target = tmp_path / ".run" / "compare" / "cmp"
    if prior:
        target.mkdir(parents=True)
        (target / "compare.json").write_text("old json")
        (target / "compare.md").write_text("old markdown")
    real_replace = os.replace

    def fail_second(source, destination, **kwargs):
        if Path(destination).name == "compare.md":
            raise OSError(errno.ENOSPC, "simulated disk full")
        real_replace(source, destination, **kwargs)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError) as caught:
        compare.write_files(doc, tmp_path)
    assert caught.value.errno == errno.ENOSPC
    remaining = {p.name: p.read_text() for p in target.iterdir()}
    assert remaining == ({"compare.json": "old json", "compare.md": "old markdown"} if prior else {})


def test_compare_never_recreates_a_deleted_group(tmp_path, monkeypatch):
    from topdown_agent.runtime import compare, deletion_gate

    group = tmp_path / "group"
    group.mkdir()
    doc = {"compare_id": "cmp", "members": [], "baseline": "base", "dataset_check": {"detail": "same"},
           "metrics": [], "steps": [], "overlap": [], "warnings": []}

    def delete_after_preparing(_):
        if (group / ".run").exists():
            shutil.rmtree(group)

    monkeypatch.setattr(deletion_gate, "ensure_not_deleting", delete_after_preparing)
    with pytest.raises(FileNotFoundError):
        compare.write_files(doc, group)
    assert not group.exists()


async def test_hardlink_publish_disk_full_returns_file_tool_fs_error(tmp_path, monkeypatch):
    from tests.helpers.state import make_thread_store, seed_thread
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools.file_ops import build_file_tools
    from topdown_agent.workspace import WorkspaceResolver

    peer = tmp_path / "peer.txt"
    target = tmp_path / "target.txt"
    peer.write_text("original content\n")
    os.link(peer, target)
    real_replace = os.replace

    def fail_publish(source, destination, **kwargs):
        if destination == target:
            raise OSError(errno.ENOSPC, "simulated disk full")
        real_replace(source, destination, **kwargs)

    threads = await make_thread_store(tmp_path)
    try:
        await seed_thread(threads, "thread", tmp_path)
        adapter = AgentAdapter(None, None, tmp_path)
        adapter._resolver = WorkspaceResolver(threads)
        writer = next(tool for tool in build_file_tools(adapter) if tool.name == "write_file")
        monkeypatch.setattr(os, "replace", fail_publish)
        result = json.loads(await writer.ainvoke(
            {"file_path": target.name, "text": "replacement content\n"},
            {"configurable": {"thread_id": "thread"}},
        ))
        assert result["error_code"] == "FS_ERROR"
        assert target.read_text() == peer.read_text() == "original content\n"
        assert not list(tmp_path.glob(".td-write-*.tmp"))
    finally:
        await threads.close()

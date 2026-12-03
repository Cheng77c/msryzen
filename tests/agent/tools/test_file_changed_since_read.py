import asyncio
import errno
import hashlib
import json
import os
import sys
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import file_ops
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.workspace import layout


@pytest.fixture
async def tools(tmp_path, file_workspace):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    config = await file_workspace(adapter)
    return {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}


async def test_edit_refuses_external_change_until_reread(tmp_path, tools):
    target = tmp_path / "notes.txt"
    target.write_text("first line\noriginal\n")
    args = {"file_path": target.name, "old_string": "first", "new_string": "second"}
    assert "original" in await tools["read_file"].ainvoke({"file_path": target.name})
    writer = await asyncio.create_subprocess_exec(
        sys.executable, "-c",
        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('first line\\nexternal\\n')",
        str(target),
    )
    assert await writer.wait() == 0
    failure = await tools["edit_file"].ainvoke(args)
    assert failure.startswith("{"), failure
    receipt = json.loads(failure)
    assert receipt["ok"] is False
    assert receipt["error_code"] == "FILE_CHANGED_SINCE_READ"
    assert receipt["next_step"] == "Read the file again, then reapply the edit."
    assert target.read_text() == "first line\nexternal\n"
    assert "external" in await tools["read_file"].ainvoke({"file_path": target.name})
    assert (await tools["edit_file"].ainvoke(args)).startswith("Edited ")
    assert target.read_text() == "second line\nexternal\n"
    updated = await tools["edit_file"].ainvoke(args | {"old_string": "second", "new_string": "third"})
    assert updated.startswith("Edited ")
    assert target.read_text() == "third line\nexternal\n"


@pytest.mark.parametrize("append", [False, True])
async def test_new_write_refuses_a_name_created_during_open(tmp_path, tools, monkeypatch, append):
    target = tmp_path / "new.txt"
    real_open = os.open
    racing_open_called = False

    def racing_open(path, flags, *args, **kwargs):
        nonlocal racing_open_called
        if os.fspath(path) == str(target) and flags & os.O_CREAT:
            racing_open_called = True
            target.write_text("other writer")
            assert flags & os.O_EXCL
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    result = await tools["write_file"].ainvoke({"file_path": target.name, "text": "agent", "append": append})
    assert racing_open_called
    assert json.loads(result)["ok"] is False
    assert target.read_text() == "other writer"


async def test_write_establishes_fingerprint_for_later_write_and_edit(tmp_path, tools):
    target = tmp_path / "a.txt"
    first = await tools["write_file"].ainvoke({"file_path": "a.txt", "text": "one\ntwo\n"})
    assert first.startswith("File written")
    target.write_text("one\nTHEIRS\n")

    edited = await tools["edit_file"].ainvoke({"file_path": "a.txt", "old_string": "one", "new_string": "1"})
    assert json.loads(edited)["error_code"] == "FILE_CHANGED_SINCE_READ"
    written = await tools["write_file"].ainvoke({"file_path": "a.txt", "text": "mine\n"})
    assert json.loads(written)["error_code"] == "FILE_CHANGED_SINCE_READ"
    appended = await tools["write_file"].ainvoke({"file_path": "a.txt", "text": "more\n", "append": True})
    assert json.loads(appended)["error_code"] == "FILE_CHANGED_SINCE_READ"
    assert target.read_text() == "one\nTHEIRS\n"


async def test_read_growing_log_returns_content_and_requires_reread_before_edit(tmp_path, tools):
    log = tmp_path / "run.log"
    log.write_text("header_0\n" + "line\n" * 2_000_000)
    writer = await asyncio.create_subprocess_exec(
        sys.executable, "-c",
        "import time,sys\nf=open(sys.argv[1],'a',buffering=1)\n"
        "for i in range(5000):\n f.write('x\\n'); time.sleep(0.002)\n",
        str(log),
    )
    try:
        for _ in range(10):
            read_out = await tools["read_file"].ainvoke({"file_path": "run.log", "limit": 20})
            assert "FILE_CHANGED_SINCE_READ" not in read_out
            assert "header_0" in read_out
    finally:
        if writer.returncode is None:
            writer.terminate()
        await writer.wait()

    blocked = await tools["edit_file"].ainvoke(
        {"file_path": "run.log", "old_string": "header_0", "new_string": "header_1"}
    )
    assert json.loads(blocked)["error_code"] == "FILE_CHANGED_SINCE_READ"
    assert "header_0" in await tools["read_file"].ainvoke({"file_path": "run.log", "limit": 20})
    assert (await tools["edit_file"].ainvoke(
        {"file_path": "run.log", "old_string": "header_0", "new_string": "header_1"}
    )).startswith("Edited")


@pytest.mark.parametrize("how", ["move", "delete", "external_rm"])
async def test_recreate_after_read_then_remove(tmp_path, tools, how):
    target = tmp_path / "a.txt"
    target.write_text("x\n")
    assert "x" in await tools["read_file"].ainvoke({"file_path": "a.txt"})
    if how == "move":
        moved = await tools["move_file"].ainvoke({"source_path": "a.txt", "destination_path": "b.txt"})
        assert moved.startswith("Moved")
    elif how == "delete":
        assert (await tools["file_delete"].ainvoke({"file_path": "a.txt"})).startswith("Deleted")
    else:
        target.unlink()
    recreated = await tools["write_file"].ainvoke({"file_path": "a.txt", "text": "new\n"})
    assert recreated.startswith("File written"), recreated
    assert "new" in await tools["read_file"].ainvoke({"file_path": "a.txt"})


@pytest.mark.parametrize("tool_name", ["copy_file", "move_file"])
async def test_new_transfer_refuses_a_name_created_concurrently(tmp_path, tools, monkeypatch, tool_name):
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("agent")
    real_open = os.open
    raced = False

    def racing_open(path, flags, *args, **kwargs):
        nonlocal raced
        if os.fspath(path) == str(dst) and flags & os.O_CREAT:
            raced = True
            dst.write_text("other writer")
            assert flags & os.O_EXCL
        return real_open(path, flags, *args, **kwargs)

    real_rename = file_ops.fs.rename_noreplace

    def racing_rename(source, dest, *args, **kwargs):
        nonlocal raced
        if os.fspath(dest) == str(dst):
            raced = True
            dst.write_text("other writer")
        return real_rename(source, dest, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    monkeypatch.setattr(file_ops.fs, "rename_noreplace", racing_rename)
    result = await tools[tool_name].ainvoke({"source_path": src.name, "destination_path": dst.name})
    assert raced
    assert json.loads(result)["ok"] is False
    assert dst.read_text() == "other writer"


def _exdev(*args, **kwargs):
    raise OSError(errno.EXDEV, "cross-device")


async def test_move_falls_back_to_exclusive_copy_on_exdev(tmp_path, tools, monkeypatch):
    src = tmp_path / "src.txt"
    src.write_text("agent")
    monkeypatch.setattr(file_ops.fs, "rename_noreplace", _exdev)
    opened = []
    real_open = os.open

    def spy_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(tmp_path / "dst.txt") and flags & os.O_CREAT:
            opened.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    moved = await tools["move_file"].ainvoke({"source_path": "src.txt", "destination_path": "dst.txt"})
    assert moved.startswith("Moved"), moved
    assert (tmp_path / "dst.txt").read_text() == "agent" and not src.exists()
    assert opened and all(f & os.O_CREAT and f & os.O_EXCL for f in opened)


async def test_move_fallback_never_overwrites_an_existing_name(tmp_path, tools, monkeypatch):
    src = tmp_path / "src.txt"
    dst = tmp_path / "dst.txt"
    src.write_text("agent")
    monkeypatch.setattr(file_ops.fs, "rename_noreplace", _exdev)
    real_open = os.open

    def racing_open(path, flags, *args, **kwargs):
        if os.fspath(path) == str(dst) and flags & os.O_CREAT:
            dst.write_text("other writer")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    result = await tools["move_file"].ainvoke({"source_path": "src.txt", "destination_path": "dst.txt"})
    assert json.loads(result)["ok"] is False
    assert dst.read_text() == "other writer" and src.read_text() == "agent"


async def test_corrupt_fingerprint_store_and_unwritable_state_dir(tmp_path, tools, caplog, monkeypatch):
    from topdown_agent.workspace import ledger

    target = tmp_path / "d.txt"
    target.write_text("x\n")
    state_dir = layout.thread_state_dir(tmp_path, "file-tools")
    fp = state_dir / layout.READ_FINGERPRINTS_NAME
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text("{")

    blocked = await tools["edit_file"].ainvoke({"file_path": "d.txt", "old_string": "x", "new_string": "y"})
    assert json.loads(blocked)["error_code"] == "FILE_CHANGED_SINCE_READ"
    assert (await tools["write_file"].ainvoke({"file_path": "new.txt", "text": "y"})).startswith("File written")

    fp.write_text("{")
    caplog.clear()
    read_out = await tools["read_file"].ainvoke({"file_path": "d.txt"})
    assert "x" in read_out
    assert any(rec.levelname == "WARNING" for rec in caplog.records)
    edited = await tools["edit_file"].ainvoke({"file_path": "d.txt", "old_string": "x", "new_string": "y"})
    assert edited.startswith("Edited")

    def deny_save(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(ledger, "save_fingerprint", deny_save)
    caplog.clear()
    read_ro = await tools["read_file"].ainvoke({"file_path": "d.txt"})
    assert "y" in read_ro
    assert any(rec.levelname == "WARNING" for rec in caplog.records)


async def test_large_file_reread_skips_sha256_when_stat_matches(tmp_path, tools, monkeypatch):
    big = tmp_path / "big.txt"
    big.write_text("line content\n" * 100_000)
    assert big.stat().st_size > 1024 * 1024

    digest_calls = 0
    real_digest = hashlib.file_digest

    def spy_digest(fileobj, digest, *args, **kwargs):
        nonlocal digest_calls
        digest_calls += 1
        return real_digest(fileobj, digest, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", spy_digest)
    assert "line content" in await tools["read_file"].ainvoke({"file_path": "big.txt", "offset": 1, "limit": 20})
    assert digest_calls == 1
    assert "line content" in await tools["read_file"].ainvoke({"file_path": "big.txt", "offset": 21, "limit": 20})
    assert digest_calls == 1
    with big.open("a", encoding="utf-8") as fh:
        fh.write("more\n")
    assert "line content" in await tools["read_file"].ainvoke({"file_path": "big.txt", "offset": 41, "limit": 20})
    assert digest_calls == 2

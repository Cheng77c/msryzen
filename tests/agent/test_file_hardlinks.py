"""File tools replace one name without changing its other hard links."""

import asyncio
import json
import os
import shutil
import stat
import struct
import time
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import _apply_edit, build_file_tools


async def _tools(workspace, file_workspace):
    adapter = AgentAdapter(Mock(), Mock(), workspace)
    config = await file_workspace(adapter)
    return {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}


@pytest.mark.parametrize(
    "name,params,expected",
    [
        ("write_file", {"text": "new contents"}, "new contents"),
        ("write_file", {"text": " plus", "append": True}, "old contents plus"),
        ("edit_file", {"old_string": "old", "new_string": "new"}, "new contents"),
    ],
)
@pytest.mark.parametrize("via_symlink", [False, True])
async def test_write_and_edit_replace_only_the_resolved_name(
        tmp_path, name, params, expected, via_symlink, file_workspace):
    ws = tmp_path / "workspace"
    ws.mkdir()
    tools = await _tools(ws, file_workspace)
    plain = ws / "plain.txt"
    plain.write_text("old contents")
    result = await tools[name].ainvoke({"file_path": "plain.txt", **params})
    assert not result.startswith("{"), result
    assert plain.read_text() == expected

    peer = tmp_path / "peer.txt"
    peer.write_text("old contents")
    peer.chmod(0o640)
    target = ws / "linked.txt"
    os.link(peer, target)
    alias = ws / "alias.txt"
    if via_symlink:
        alias.symlink_to(target.name)
    selected = alias.name if via_symlink else target.name
    result = await tools[name].ainvoke({"file_path": selected, **params})
    assert not result.startswith("{"), result
    assert target.read_text() == expected
    assert peer.read_text() == "old contents"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert target.stat().st_ino != peer.stat().st_ino
    if via_symlink:
        assert alias.is_symlink() and os.readlink(alias) == target.name


async def test_failed_rename_keeps_original_and_cleans_temporary_file(tmp_path, monkeypatch, file_workspace):
    ws = tmp_path / "workspace"
    ws.mkdir()
    target = ws / "file.txt"
    target.write_text("old contents")
    peer = tmp_path / "peer.txt"
    os.link(target, peer)
    tool = (await _tools(ws, file_workspace))["write_file"]
    original_replace = os.replace

    def fail_replace(source, destination, *args, **kwargs):
        if os.fspath(destination) == str(target):
            raise OSError("rename unavailable")
        return original_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_replace)
    result = await tool.ainvoke({"file_path": "file.txt", "text": "replacement"})
    # The raw OSError text stays in the log; the receipt is the fixed internal-error envelope.
    assert json.loads(result)["error_code"] == "INTERNAL_ERROR", result
    assert target.read_text() == "old contents"
    assert peer.read_text() == "old contents"
    assert sorted(p.name for p in ws.iterdir()) == ["file.txt"]


def test_shared_edit_helper_follows_a_symlink_without_writing_through(tmp_path):
    peer = tmp_path / "peer.txt"
    target = tmp_path / "target.txt"
    alias = tmp_path / "alias.txt"
    peer.write_text("old contents")
    os.link(peer, target)
    alias.symlink_to(target.name)
    _apply_edit(alias, "old", "new")
    assert alias.is_symlink()
    assert target.read_text() == "new contents"
    assert peer.read_text() == "old contents"


async def test_replacement_preserves_an_existing_posix_acl(tmp_path, file_workspace):
    if not hasattr(os, "setxattr"):
        pytest.skip("POSIX ACLs are unavailable")
    ws = tmp_path / "workspace"
    ws.mkdir()
    peer = tmp_path / "peer.txt"
    peer.write_text("original")
    target = ws / "linked.txt"
    os.link(peer, target)
    entries = [(1, 6, 0xffffffff), (2, 4, 12345), (4, 4, 0xffffffff),
               (16, 4, 0xffffffff), (32, 0, 0xffffffff)]
    acl = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)
    try:
        os.setxattr(target, "system.posix_acl_access", acl)
    except OSError as exc:
        pytest.skip(f"POSIX ACLs are unavailable: {exc}")
    tool = (await _tools(ws, file_workspace))["write_file"]
    result = await tool.ainvoke({"file_path": "linked.txt", "text": "updated"})
    assert not result.startswith("{"), result
    assert "system.posix_acl_access" in os.listxattr(target)
    assert os.getxattr(target, "system.posix_acl_access") == acl
    assert peer.read_text() == "original"


async def test_concurrent_appends_keep_every_update(tmp_path, monkeypatch, file_workspace):
    ws = tmp_path / "workspace"
    ws.mkdir()
    peer = tmp_path / "peer.txt"
    peer.write_text("original\n")
    target = ws / "linked.txt"
    os.link(peer, target)
    tool = (await _tools(ws, file_workspace))["write_file"]
    original_copy = shutil.copyfileobj

    def delayed_copy(source, destination, *args, **kwargs):
        time.sleep(0.05)
        return original_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfileobj", delayed_copy)
    results = await asyncio.gather(*(
        tool.ainvoke({"file_path": "linked.txt", "text": f"line-{i}\n", "append": True})
        for i in range(8)
    ))
    assert all(not result.startswith("{") for result in results), results
    assert peer.read_text() == "original\n"
    lines = target.read_text().splitlines()
    assert lines[0] == "original" and sorted(lines[1:]) == [f"line-{i}" for i in range(8)]

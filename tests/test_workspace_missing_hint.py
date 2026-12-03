"""A path that does not exist is reported with the names that do (AG-1 / I1)."""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest

from tests.test_workspace import classify_read
from topdown_agent.workspace import Workspace, WorkspaceError


@pytest.fixture()
def ws(tmp_path: Path) -> Workspace:
    root = tmp_path / "ws"
    (root / "数据").mkdir(parents=True)
    (root / "数据" / "pxd000001.mzML").write_text("x")
    (root / "库").mkdir()
    (root / "notes.txt").write_text("x")
    (root / "a" / "b" / "c" / "d").mkdir(parents=True)
    (root / "a" / "b" / "c" / "d" / "deep.mzML").write_text("x")
    return Workspace(workspace_root=str(root))


def _msg(fn, path: str) -> str:
    with pytest.raises(WorkspaceError) as e:
        fn(path)
    return str(e.value)


def test_missing_path_lists_root_entries_and_same_named_files(ws: Workspace) -> None:
    msg = _msg(partial(classify_read, ws.root), "data/pxd000001.mzML")
    assert msg.startswith("Path 'data/pxd000001.mzML' does not exist")
    assert str(ws.root) not in msg
    assert "数据/" in msg and "库/" in msg and "notes.txt" in msg
    assert "same-named files: 数据/pxd000001.mzML" in msg


def test_hint_is_facts_only_and_does_not_widen_access(ws: Workspace, tmp_path: Path) -> None:
    # The listed same-named file is not opened on the caller's behalf.
    with pytest.raises(WorkspaceError):
        classify_read(ws.root, "data/pxd000001.mzML")
    # Reading outside the workspace is allowed (L9-W3, L2 §7.1 tier 3); the hint widens
    # nothing past that: a credential location outside is still refused.
    outside = tmp_path / ".ssh" / "synthetic.txt"
    outside.parent.mkdir()
    outside.write_text("fixture")
    with pytest.raises(WorkspaceError, match="Read denied: credential or secret location"):
        classify_read(ws.root, str(outside))


def test_only_three_levels_are_searched(ws: Workspace) -> None:
    assert "same-named" not in _msg(partial(classify_read, ws.root), "deep.mzML")


def test_entries_are_capped_at_twenty(tmp_path: Path) -> None:
    root = tmp_path / "many"
    root.mkdir()
    for i in range(30):
        (root / f"f{i:02d}.txt").write_text("x")
    msg = _msg(partial(classify_read, root), "nope.txt")
    assert "f19.txt" in msg and "f20.txt" not in msg and "+10 more" in msg


def test_same_named_files_are_capped_at_five(tmp_path: Path) -> None:
    root = tmp_path / "dups"
    for i in range(8):
        (root / f"d{i}").mkdir(parents=True)
        (root / f"d{i}" / "x.mzML").write_text("x")
    msg = _msg(partial(classify_read, root), "x.mzML")
    assert msg.count("x.mzML", msg.index("same-named")) == 5


def test_existing_path_is_unchanged(ws: Workspace) -> None:
    assert classify_read(ws.root, "数据/pxd000001.mzML").name == "pxd000001.mzML"


@pytest.mark.asyncio
async def test_read_file_and_list_directory_errors_carry_the_same_facts(ws: Workspace, tmp_path: Path) -> None:
    from unittest.mock import Mock

    from tests.helpers.state import make_thread_store, seed_thread
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.agent.tools.file_ops import build_file_tools
    from topdown_agent.workspace import WorkspaceResolver

    store = await make_thread_store(tmp_path)
    await seed_thread(store, "t", ws.root)
    adapter = AgentAdapter(Mock(), Mock(), ws.root, resolver=WorkspaceResolver(store))
    tools = {t.name: t for t in build_file_tools(adapter)}
    cfg = {"configurable": {"thread_id": "t"}}
    out = json.loads(await tools["read_file"].coroutine(config=cfg, file_path="data/pxd000001.mzML"))["message"]
    assert "same-named files: 数据/pxd000001.mzML" in out and "数据/" in out
    out = json.loads(await tools["list_directory"].coroutine(config=cfg, dir_path="data"))["message"]
    assert "数据/" in out
    await store.close()


def test_hint_names_the_root_the_listed_files_are_relative_to(ws: Workspace) -> None:
    """R1-AGENT4 (truncated #1): the absolute path had a wrong directory name, the hint
    listed `数据/sample.mzML` only, and the agent resent the same wrong path."""
    msg = _msg(partial(classify_read, ws.root), "/somewhere/wrong/数据/pxd000001.mzML")
    assert "relative to the workspace root" in msg
    assert str(ws.root) not in msg
    assert "same-named" not in _msg(partial(classify_read, ws.root), "deep.mzML")


def test_near_miss_names_in_the_same_directory_are_listed(ws: Workspace) -> None:
    msg = _msg(partial(classify_read, ws.root), "数据/pxd000001_v2.mzML")
    assert "closest existing files in 数据/: pxd000001.mzML" in msg


def test_near_miss_listing_is_bounded_and_stays_in_one_directory(ws: Workspace) -> None:
    d = Path(ws.root) / "many"
    d.mkdir()
    for i in range(12):
        (d / f"sample_{i:02d}.raw").write_text("x")
    (Path(ws.root) / "sample_zz.raw").write_text("x")
    msg = _msg(partial(classify_read, ws.root), "many/sample_xx.raw")
    listed = msg.split("closest existing files in many/: ")[1].split(";")[0].split(", ")
    assert len(listed) == 3 and all(n.startswith("sample_") and n != "sample_zz.raw" for n in listed)


def test_no_near_miss_line_when_nothing_is_similar(ws: Workspace) -> None:
    assert "closest existing files" not in _msg(partial(classify_read, ws.root), "数据/zzzzqqq.bin")


def _closest(root: Path, path: str) -> str:
    from topdown_agent.workspace import _closest_in_same_dir
    return _closest_in_same_dir(root, path)


def test_near_miss_never_looks_outside_the_workspace(ws: Workspace, tmp_path: Path) -> None:
    root = Path(ws.root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sample_a.raw").write_text("x")
    (root / "sample_b.raw").write_text("x")
    assert _closest(root, "sample_a.rax") == "; closest existing files in ./: sample_b.raw"
    assert _closest(root, str(outside / "sample_a.rax")) == ""
    assert _closest(root, "../outside/sample_a.rax") == ""
    (root / "link").symlink_to(outside, target_is_directory=True)
    assert _closest(root, "link/sample_a.rax") == ""


def test_near_miss_skips_dot_names_and_directories(ws: Workspace) -> None:
    root = Path(ws.root)
    (root / "sample_a.raw").write_text("x")
    (root / ".sample_b.raw").write_text("x")
    (root / "sample_c.raw").mkdir()
    assert _closest(root, "sample_a.rax") == "; closest existing files in ./: sample_a.raw"
    hidden = root / ".hid"
    hidden.mkdir()
    (hidden / "sample_h.raw").write_text("x")
    assert _closest(root, ".hid/sample_h.rax") == ""
    assert _closest(root, "数据/.hid/sample_h.rax") == ""


def test_near_miss_scan_is_bounded(ws: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent import workspace as wsmod
    root = Path(ws.root)
    big = root / "big"
    big.mkdir()
    for i in range(6):
        (big / f"f{i}.raw").write_text("x")
    names = set()
    import difflib
    monkeypatch.setattr(difflib, "get_close_matches",
                        lambda word, pool, **k: names.update(pool) or [])
    monkeypatch.setattr(wsmod, "_CLOSE_DIR_SCAN_MAX", 4)
    _closest(root, "big/f9.raw")
    assert len(names) == 4

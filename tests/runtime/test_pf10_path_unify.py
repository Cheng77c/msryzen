"""PF-10: api/runtime containment checks go through ``path_bounds`` (one rule).

Each site is exercised with the same three cases: a sibling that shares a string prefix
(``ws2`` against ``ws``), a symlink that leaves the root, and the plain inside case.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from tests._links import symlink_or_skip
from topdown_agent import path_bounds
from topdown_agent.api import workspace_file
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.memory.path_scope import Category, classify_path
from topdown_agent.runtime.session_data import within_norm
from topdown_agent.runtime.thread_store import locate, realpaths
from topdown_agent.workspace import layout
from tests.helpers.state import make_job_store, seed_thread


# ── the library rule ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("root,cand,expected", [
    ("C:\\Data\\b", "C:\\Data\\b", True),
    ("C:\\Data\\b", "c:\\data\\B\\x.txt", True),          # case-insensitive
    ("C:\\Data\\b", "C:/Data/b/x.txt", True),             # either separator
    ("C:\\Data\\b", "C:\\Data\\b2", False),               # sibling with the same prefix
    ("C:\\Data\\b", "C:\\Data\\b2\\x.txt", False),
    ("C:\\Data\\b\\", "C:\\Data\\b\\x", True),            # trailing separator on the root
    ("C:\\Data\\b", "D:\\Data\\b\\x", False),
])
def test_str_within_windows_rule(root, cand, expected):
    assert path_bounds.str_within(root, cand, windows=True) is expected


@pytest.mark.parametrize("root,cand,expected", [
    ("/a/b", "/a/b", True),
    ("/a/b", "/a/b/c", True),
    ("/a/b", "/a/b2", False),
    ("/a/b", "/a/B/c", False),                            # POSIX is case-sensitive
    ("/a/b/", "/a/b/c", True),
])
def test_str_within_posix_rule(root, cand, expected):
    assert path_bounds.str_within(root, cand, windows=False) is expected


def test_within_norm_uses_the_same_rule():
    assert within_norm("c:\\data\\b", "c:\\data\\b\\x", windows=True)
    assert not within_norm("c:\\data\\b", "c:\\data\\b2", windows=True)
    assert not within_norm("/a/b", "/a/b2", windows=False)


def test_contains_resolved_does_not_resolve_the_candidate(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "ws-other"
    outside.mkdir()
    assert path_bounds.contains_resolved(root, root / "a.txt")
    assert not path_bounds.contains_resolved(root, outside / "a.txt")
    link = root / "link"
    symlink_or_skip(link, outside)
    # is_within follows the link and refuses; contains_resolved judges the text it is given
    assert not path_bounds.is_within(root, link / "a.txt")
    assert path_bounds.contains_resolved(root, link / "a.txt")


# ── api/workspace_file._authorized ───────────────────────────────────────────

def test_workspace_file_authorized_refuses_sibling_prefix_and_accepts_inside(tmp_path):
    ws = tmp_path / "ws"
    sib = tmp_path / "ws2"
    ws.mkdir()
    sib.mkdir()
    (ws / "a.txt").write_text("x")
    (sib / "a.txt").write_text("x")
    assert workspace_file._authorized((ws / "a.txt").resolve(), str(ws), [])
    assert not workspace_file._authorized((sib / "a.txt").resolve(), str(ws), [])


def test_workspace_file_open_refuses_symlink_out(tmp_path):
    ws = tmp_path / "ws"
    out = tmp_path / "out"
    ws.mkdir()
    out.mkdir()
    (out / "s.txt").write_text("secret")
    symlink_or_skip(ws / "l.txt", out / "s.txt")
    with pytest.raises(workspace_file._Refused) as exc:
        workspace_file._open_authorized(str(ws / "l.txt"), str(ws), [])
    assert exc.value.status == 403


# ── runtime/artifact_store ───────────────────────────────────────────────────

async def _bound(store: ArtifactStore, path: Path, snapshot: Path):
    """An artifact whose snapshot (in the workspace) is bound to the source ``path``."""
    data = path.read_bytes()
    rec = await store.register(thread_id="t", title="r", kind="text", mime="text/plain",
                               path=snapshot, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    await store.bind_source(rec.artifact_id, source_path=path)
    return rec


async def test_sync_source_outside_for_sibling_prefix_and_snapshot_dir(tmp_path):
    store = ArtifactStore(await make_job_store(tmp_path))
    ws = tmp_path / "ws"
    await seed_thread(store._job_store, "t", ws)
    sib = tmp_path / "ws2"
    (ws / layout.ARTIFACTS_DIR).mkdir(parents=True)
    sib.mkdir()
    inside = ws / "a.txt"
    inside.write_text("one")
    other = sib / "a.txt"
    other.write_text("one")
    snap = ws / layout.ARTIFACTS_DIR / "s.txt"
    snap.write_text("one")
    try:
        for path, want in ((other, "outside"), (snap, "outside")):
            rec = await _bound(store, path, snap)
            assert await store.sync_source(rec.artifact_id, workspace_root=ws) == want
        rec = await _bound(store, inside, snap)
        assert await store.sync_source(rec.artifact_id, workspace_root=ws) != "outside"
    finally:
        await store._job_store.close()


async def test_is_tool_output_sibling_prefix_and_symlink(tmp_path):
    job_store = await make_job_store(tmp_path)
    store = ArtifactStore(job_store)
    out_dir = tmp_path / "jobs" / "n1"
    out_dir.mkdir(parents=True)
    sib = tmp_path / "jobs" / "n12"
    sib.mkdir()
    (out_dir / "f").write_text("x")
    (sib / "f").write_text("x")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "f").write_text("x")
    symlink_or_skip(out_dir / "ln", elsewhere)
    try:
        await _insert_output_dir(job_store, out_dir)
        assert await store.is_tool_output(out_dir / "f")
        assert not await store.is_tool_output(sib / "f")
        assert not await store.is_tool_output(out_dir / "ln" / "f")
    finally:
        await job_store.close()


async def _insert_output_dir(job_store, out_dir):
    await seed_thread(job_store, "t1")
    reals = await realpaths([str(out_dir)])
    async with job_store.transaction() as db:
        in_root, in_rel = await locate(db, "t1", "x", reals)
        out_root, out_rel = await locate(db, "t1", str(out_dir), reals)
        await db.execute("INSERT INTO lineage_roots (root_id, thread_id, input_root_id, input_rel, created_at)"
                         " VALUES ('r1', 't1', ?, ?, 'x')", (in_root, in_rel))
        await db.execute(
            "INSERT INTO nodes (node_id, root_id, tool, status, submitted_at, params_json, params_fingerprint,"
            " output_root_id, output_rel) VALUES ('n1', 'r1', 'topfd', 'COMPLETED', 'x', '{}', 'x', ?, ?)",
            (out_root, out_rel))


# ── runtime/memory ───────────────────────────────────────────────────────────

def test_path_scope_sibling_prefix_is_out_of_scope_and_symlink_escape_is_refused(tmp_path):
    mem = tmp_path / "mem"
    mem.mkdir()
    ws = tmp_path / "ws"
    (ws / ".td_memory").mkdir(parents=True)
    sib = tmp_path / "mem2"
    sib.mkdir()
    assert classify_path(str(sib / "x.md"), workspace_root=str(ws), memory_root=mem) == Category.OUT_OF_SCOPE
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    symlink_or_skip(mem / "ln", elsewhere)
    assert classify_path(str(mem / "ln" / "x.md"), workspace_root=str(ws), memory_root=mem) == Category.OUT_OF_SCOPE
    assert classify_path(str(mem / "x.md"), workspace_root=str(ws), memory_root=mem) == Category.MEMORY_GLOBAL


# ── fix round 1 (cx review) ──────────────────────────────────────────────────

def test_posix_backslash_is_part_of_a_name_not_a_separator():
    assert not path_bounds.str_within("/a/mem\\", "/a/mem/x", windows=False)
    assert path_bounds.str_within("/a/mem\\", "/a/mem\\/x", windows=False)
    assert path_bounds.str_within("/a/mem\\", "/a/mem\\", windows=False)


def test_trailing_separator_on_either_side_is_equivalent():
    assert path_bounds.str_within("/a/b/", "/a/b", windows=False)
    assert path_bounds.str_within("/a/b", "/a/b/", windows=False)
    assert path_bounds.str_within("C:\\Data\\b\\", "C:\\Data\\b", windows=True)
    assert path_bounds.str_within("C:\\Data\\b", "C:/Data/b/", windows=True)
    assert not path_bounds.str_within("/a/b/", "/a/b2", windows=False)
    assert path_bounds.str_within("/", "/x", windows=False)
    assert path_bounds.str_within("C:\\", "C:\\x", windows=True)


def test_memory_scope_root_that_is_itself_a_link_does_not_adopt_the_target(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    mem = tmp_path / "mem"
    mem.mkdir()
    other = tmp_path / "other_session"
    other.mkdir()
    (other / "secret.md").write_text("x")
    symlink_or_skip(ws / ".td_memory", other)
    got = classify_path(str(other / "secret.md"), workspace_root=str(ws), memory_root=mem)
    assert got == Category.OUT_OF_SCOPE
    got = classify_path(str(ws / ".td_memory" / "secret.md"), workspace_root=str(ws), memory_root=mem)
    assert got == Category.OUT_OF_SCOPE          # resolves into the other session's directory

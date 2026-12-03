"""P0-11 path safety: the helpers added to path_bounds (DEC-016 item 6) and S12
(cleanup_queue entries that must be refused). Windows behaviour is simulated;
real-machine checks are G1-10."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from topdown_agent import path_bounds as pb
from topdown_agent.runtime import deletion_gate, session_data as sd, session_delete as sdel
from tests.runtime._session_seed import ins, queue, snapshot_tree, write
from tests.helpers.state import make_job_store


def tree(root: Path) -> Path:
    write(root / "a" / "f.txt")
    write(root / "a" / "b" / "g.txt")
    (root / "empty").mkdir()
    return root


def test_is_within_nofollow_judges_a_leaf_link_by_where_it_sits(tmp_path):
    root = tmp_path / "root"
    (root / "d").mkdir(parents=True)
    outside = write(tmp_path / "outside" / "x")
    (root / "d" / "link").symlink_to(outside)
    assert pb.is_within_nofollow(root, root / "d" / "link")          # the link is in the root
    assert not pb.is_within(root, root / "d" / "link")                # is_within follows it out
    assert not pb.is_within_nofollow(root, root)                      # never the root itself
    assert pb.is_within_nofollow(root, root, allow_root=True)
    assert not pb.is_within_nofollow(root, root.parent)
    assert not pb.is_within_nofollow(root, root / ".." / "outside" / "x")
    assert not pb.is_within_nofollow(root, tmp_path / "root-sibling" / "x")   # prefix is not containment


def test_a_link_in_the_middle_that_leads_out_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = write(tmp_path / "outside" / "x")
    (root / "out").symlink_to(outside.parent, target_is_directory=True)
    assert not pb.is_within_nofollow(root, root / "out" / "x")
    res = pb.safe_rmtree(root / "out" / "x", [root])
    assert res.refused and outside.exists()


def test_safe_rmtree_removes_a_tree_and_only_inside_roots(tmp_path):
    root = tree(tmp_path / "root")
    other = tree(tmp_path / "other")
    res = pb.safe_rmtree(root / "a", [root])
    assert res.done and not (root / "a").exists() and (root / "empty").exists()
    res = pb.safe_rmtree(other / "a", [root])                         # outside
    assert not res.done and res.refused and (other / "a" / "f.txt").exists()
    res = pb.safe_rmtree(root, [root])                                # the root itself
    assert res.refused and root.exists()
    assert pb.safe_rmtree(root / "never-existed", [root]).done        # already gone = done


def test_safe_rmtree_never_follows_links(tmp_path):
    raw = tree(tmp_path / "raw")
    root = tmp_path / "root"
    write(root / "run" / "keep-not.txt")
    (root / "run" / "ln_dir").symlink_to(raw, target_is_directory=True)
    (root / "run" / "ln_file").symlink_to(raw / "a" / "f.txt")
    (root / "run" / "ln_dangling").symlink_to(tmp_path / "nowhere")
    before = snapshot_tree(raw)
    res = pb.safe_rmtree(root / "run", [root])
    assert res.done and not (root / "run").exists()
    assert snapshot_tree(raw) == before


def test_a_queue_path_that_is_itself_a_link_removes_only_the_link(tmp_path):
    raw = tree(tmp_path / "raw")
    root = tmp_path / "root"
    root.mkdir()
    (root / "ln").symlink_to(raw, target_is_directory=True)
    before = snapshot_tree(raw)
    assert pb.safe_rmtree(root / "ln", [root]).done
    assert not (root / "ln").is_symlink() and snapshot_tree(raw) == before


def test_junction_is_treated_as_a_link(tmp_path, monkeypatch):
    """Windows junctions are not symlinks: ``os.path.isjunction`` says so. Simulated here;
    the removal call for a junction (rmdir on the link) is checked with a directory."""
    d = tmp_path / "root" / "j"
    d.mkdir(parents=True)
    assert not pb.is_link_or_junction(d)
    monkeypatch.setattr(os.path, "isjunction", lambda p: str(p) == str(d), raising=False)
    assert pb.is_link_or_junction(d)
    # a "junction" (empty dir here) is removed with rmdir and its (absent) target is never walked
    assert pb.safe_rmtree(d, [tmp_path / "root"]).done and not d.exists()


def test_a_busy_file_is_retried_three_times_then_reported(tmp_path, monkeypatch):
    root = tree(tmp_path / "root")
    busy = root / "a" / "f.txt"
    real = os.unlink
    calls, sleeps = [], []

    def locked(p, *a, **k):
        if str(p) == str(busy):
            calls.append(p)
            raise PermissionError(13, "in use")
        return real(p, *a, **k)
    monkeypatch.setattr(os, "unlink", locked)
    res = pb.safe_rmtree(root / "a", [root], retries=3, delay=1.0, sleep=sleeps.append)
    assert not res.done and res.locked == [str(busy)]
    assert sleeps == [1.0, 1.0, 1.0]                      # 3 retries, 1 s apart
    assert len(calls) >= 4                                # first try + 3 retries (+ the chmod retry)
    assert busy.exists() and not (root / "a" / "b" / "g.txt").exists()   # the rest went
    monkeypatch.setattr(os, "unlink", real)
    assert pb.safe_rmtree(root / "a", [root]).done        # next start


def test_a_read_only_file_is_chmodded_and_removed(tmp_path, monkeypatch):
    root = tree(tmp_path / "root")
    ro = root / "a" / "f.txt"
    os.chmod(ro, 0o444)
    real = os.unlink
    monkeypatch.setattr(os, "unlink", lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(13, "ro"))
                        if str(p) == str(ro) and not (os.stat(p).st_mode & 0o200) else real(p, *a, **k))
    assert pb.safe_rmtree(root / "a", [root]).done


def test_prune_empty_dirs_keeps_anything_with_a_file(tmp_path):
    root = tmp_path / "root"
    (root / "jobs" / "t" / "td" / "r1").mkdir(parents=True)
    (root / "jobs" / "t" / "bu").mkdir()
    assert pb.prune_empty_dirs(root / "jobs" / "t", [root / "jobs"])
    assert not (root / "jobs" / "t").exists() and (root / "jobs").exists()
    write(root / "jobs" / "u" / "td" / "r" / "stray.txt")
    assert not pb.prune_empty_dirs(root / "jobs" / "u", [root / "jobs"])
    assert (root / "jobs" / "u" / "td" / "r" / "stray.txt").exists()
    assert not pb.prune_empty_dirs(root / "jobs", [root / "jobs"])      # a root is never pruned
    assert (root / "jobs").exists()


# ── S12 ──────────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def store(tmp_path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def test_s12_queue_entries_outside_their_root_are_refused_and_recorded(tmp_path, store, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    root = tmp_path / "proj" / ".msryzen" / "runs"
    write(root / "ok" / "f.txt")
    victim_dir = tmp_path / "victim"
    victim = write(victim_dir / "precious.txt", b"keep")
    link_dir = root / "via_link"
    link_dir.parent.mkdir(parents=True, exist_ok=True)
    link_dir.symlink_to(victim_dir, target_is_directory=True)
    leaf_link = root / "leaf_link"
    leaf_link.symlink_to(victim)
    bad = {
        "outside": str(victim),
        "the root": str(root),
        "above the root": str(root.parent),
        "dotdot": str(root / ".." / ".." / "victim" / "precious.txt"),
        "through a link": str(link_dir / "precious.txt"),
        "sibling with same prefix": str(tmp_path / "proj" / ".msryzen" / "runs2" / "x"),
    }
    forged_root = tmp_path / "forged"
    write(forged_root / "keepme" / "f.txt")
    for why, path in bad.items():
        await queue(store, "T", tmp_path, path, "product_runs")
    await queue(store, "T", tmp_path, leaf_link, "product_runs")
    # a path whose bound is no .msryzen/runs directory
    await queue(store, "T", tmp_path, forged_root / "keepme", "product_runs")
    before = snapshot_tree(tmp_path / "victim")
    sv = sdel.Services(store, sleep=lambda s: None)

    left, notes = await sdel.remove_queued_paths(sv, "T")

    assert left == 0 and len(notes) == len(bad) + 1
    assert (forged_root / "keepme" / "f.txt").exists()
    assert snapshot_tree(tmp_path / "victim") == before and victim.read_bytes() == b"keep"
    assert (root / "ok" / "f.txt").exists()                   # untouched: not queued
    assert not leaf_link.is_symlink()                                 # a leaf link is just a link: removed
    rows = await sd.queue_rows(store, "T")
    assert len(rows) == len(bad) + 1
    async with store.read() as db:
        async with db.execute("SELECT last_error FROM cleanup_queue WHERE thread_id='T'") as cur:
            errs = [r[0] for r in await cur.fetchall()]
    assert all(e.startswith("REFUSED") for e in errs)
    # refused rows are not retried (attempts stay 1) and do not block completion
    left2, _ = await sdel.remove_queued_paths(sv, "T")
    assert left2 == 0
    async with store.read() as db:
        async with db.execute("SELECT MAX(attempts) FROM cleanup_queue") as cur:
            assert (await cur.fetchone())[0] == 1

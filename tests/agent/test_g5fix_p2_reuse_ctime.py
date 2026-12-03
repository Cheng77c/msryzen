"""FIX-P2 ① (G5-2 trace review, cluster REUSE_MISMATCH): a reused step's input that only had
another name linked to it (or unlinked from it) since the run started is not "changed".

``link()``/``unlink()`` move the ctime of the inode every name of it shares. Staging links
inputs into node directories (``copy_staged_inputs`` tools, MaxQuant, spectra dirs), and the
e2e fixtures share one inode across every workspace (nlink=306 on A100), so the ctime of a
user's file moved after every run while its bytes and mtime never did — and every later reuse
was refused with "input ... changed after the run started" (it-fdr-tighten r1-r3,
b0-tpl-lfq-v2, b4-missing-then-switch, it-add-sample, ms-missing-topdown).

What still counts as changed (⑰ cases below): a moved mtime; a ctime-only move whose content is
no longer the one recorded when the run started (a rewrite that put the mtime back); a ctime-only
move on a run with no recorded digest to compare against.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from tests.agent.test_scope_reuse_compare import adapter, canvas, preview, seed, store  # noqa: F401
from topdown_agent.agent.adapter import ReuseMismatchError
from topdown_agent.runtime import identity as identity_mod


async def _record_identity(store, raw: Path) -> None:
    """The step identity a run stores when it starts: its inputs' digests (P2-M2)."""
    import json
    ident = {"schema": 1, "tool": "msconvert",
             "inputs": [{"role": [0, "primary", "x", None, None, None],
                         "ref": os.path.realpath(raw), "sha256": identity_mod.digest_path(raw)[0],
                         "size": raw.stat().st_size}]}
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET identity = ? WHERE node_id = 'nodeA'", (json.dumps(ident),))
    assert (await store.get_node_identity("nodeA"))["inputs"][0]["sha256"]


async def _seeded(store, tmp_path: Path, *, digest: bool = True) -> tuple[Path, float]:
    raw = tmp_path / "x.raw"
    raw.write_bytes(b"spectra-1")
    past = time.time() - 3600
    os.utime(raw, (past, past))                    # the data was made long before the run
    started = time.time() - 60
    await seed(store, raw=raw, started=started)
    if digest:
        await _record_identity(store, raw)
    return raw, started


@pytest.mark.asyncio
async def test_a_hard_link_made_after_the_run_started_is_not_a_change(adapter, store, tmp_path):
    raw, _ = await _seeded(store, tmp_path)
    os.link(raw, tmp_path / "staged-copy.raw")     # what staging does; ctime moves, bytes do not
    assert os.stat(raw).st_ctime > time.time() - 30
    out = await preview(adapter, canvas())
    assert out["reused"]["A"] == "latest"


@pytest.mark.asyncio
async def test_a_staged_link_removed_after_the_run_is_not_a_change(adapter, store, tmp_path):
    raw, _ = await _seeded(store, tmp_path)
    staged = tmp_path / "staged-copy.raw"
    os.link(raw, staged)
    os.unlink(staged)
    out = await preview(adapter, canvas())
    assert out["reused"]["A"] == "latest"


# ⑰: the same ctime-only signature, but the bytes are not the ones the run read ----------------

@pytest.mark.asyncio
async def test_a_rewrite_that_put_the_mtime_back_is_still_a_change(adapter, store, tmp_path):
    raw, _ = await _seeded(store, tmp_path)
    st = raw.stat()
    raw.write_bytes(b"spectra-2")                  # same size, other bytes
    os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns))   # cp -p / touch -r: mtime restored
    assert raw.stat().st_mtime_ns == st.st_mtime_ns
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, canvas())
    assert "x.raw" in str(exc.value) and "changed after the run started" in str(exc.value)


@pytest.mark.asyncio
async def test_without_a_recorded_digest_a_ctime_move_still_counts(adapter, store, tmp_path):
    raw, _ = await _seeded(store, tmp_path, digest=False)
    os.link(raw, tmp_path / "staged-copy.raw")
    with pytest.raises(ReuseMismatchError):
        await preview(adapter, canvas())


@pytest.mark.asyncio
async def test_a_moved_mtime_counts_even_with_the_same_bytes(adapter, store, tmp_path):
    raw, _ = await _seeded(store, tmp_path)
    now = time.time()
    os.utime(raw, (now, now))
    with pytest.raises(ReuseMismatchError):
        await preview(adapter, canvas())


# the automatic "latest" reuse reads the same rule (dag_runner._still_valid) ----------------------

def _node(raw: Path, started: float, out: Path):
    from datetime import datetime, timezone
    from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()  # noqa: E731
    return NodeFact(node_id="n", root_id="r", parent_node_id=None, job_group_id="g", tool="msconvert",
                    status="COMPLETED", params={}, started_at=iso(started), finished_at=iso(started + 1),
                    output_files=[str(out)],
                    inputs=[InputSpec(path=str(raw), input_type=InputType.PRIMARY, name="x")])


def _spec():
    class S:
        version = None
    return S()


def test_still_valid_reads_a_link_only_ctime_move_by_the_recorded_digest(tmp_path):
    from topdown_agent.runtime.dag_runner import _still_valid
    raw = tmp_path / "x.raw"
    raw.write_bytes(b"spectra-1")
    past = time.time() - 3600
    os.utime(raw, (past, past))
    started = time.time() - 60
    out = tmp_path / "x.mzML"
    out.write_bytes(b"product")
    os.utime(out, (started + 1, started + 1))
    node = _node(raw, started, out)
    ident = {"inputs": [{"ref": os.path.realpath(raw), "sha256": identity_mod.digest_path(raw)[0]}]}
    os.link(raw, tmp_path / "staged.raw")
    assert _still_valid(node, [str(raw)], _spec(), ident) is True
    assert _still_valid(node, [str(raw)], _spec(), None) is False       # nothing to compare: changed
    st = raw.stat()
    raw.write_bytes(b"spectra-2")
    os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert _still_valid(node, [str(raw)], _spec(), ident) is False      # other bytes: changed


def test_a_rewrite_in_the_same_timestamp_tick_as_a_cached_digest_is_still_a_change(tmp_path):
    """DEC-177 ① (review A, repro_a_digestcache.py): the ctime-only branch digested through the
    shared DigestCache, keyed by (size, mtime, inode, ctime). A same-size rewrite that put the
    mtime back within the same coarse ctime tick as the digest the link step cached read back the
    old digest — "unchanged" in 213 of 300 trials. The branch now reads the bytes every time."""
    from topdown_agent.runtime.dag_runner import input_changed_since
    missed = 0
    for i in range(60):
        d = tmp_path / f"t{i}"
        d.mkdir()
        f = d / "in.mzML"
        f.write_bytes(b"A" * 4096)
        past = time.time() - 3600
        os.utime(f, (past, past))
        digests = {os.path.realpath(f): identity_mod.digest_path(f)[0]}
        started = time.time() - 0.5
        os.link(f, d / "staged.mzML")
        assert input_changed_since(f, started, digests) is False     # warms the cache
        with open(f, "r+b") as fh:
            fh.write(b"B" * 4096)
        os.utime(f, (past, past))
        missed += not input_changed_since(f, started, digests)
    assert missed == 0, f"{missed}/60 same-size rewrites with the mtime put back read as unchanged"

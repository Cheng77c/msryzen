"""Real-bwrap and layout Mount-table boundary tests for .msryzen subdirectories."""
from __future__ import annotations

import shutil
from dataclasses import replace

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.service.sandbox import DEFAULT_DENY_WRITE, DEFAULT_DENY_WRITE_WORKSPACE
from topdown_agent.workspace import layout

requires_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


def test_deny_write_excludes_rw_and_tmp_layout_dirs():
    for ro in (".msryzen/state/registry", ".msryzen/state/threads", ".msryzen/memory", ".msryzen/artifacts"):
        assert ro in DEFAULT_DENY_WRITE
    assert ".msryzen/memory" not in DEFAULT_DENY_WRITE_WORKSPACE
    for rw in (".msryzen/toolpacks", ".msryzen/integrations", ".msryzen/runs", ".msryzen/scratch"):
        assert rw not in DEFAULT_DENY_WRITE
        assert rw not in DEFAULT_DENY_WRITE_WORKSPACE


@requires_bwrap
@pytest.mark.asyncio
async def test_e2e_msryzen_ro_rw_and_scratch_session_isolation(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    out_a = await run_sandboxed(
        "(echo x > .msryzen/state/x) 2>/dev/null && echo STATE_W || echo STATE_RO; "
        "(echo x > .msryzen/memory/x) 2>/dev/null && echo MEM_W || echo MEM_RO; "
        "(echo x > .msryzen/artifacts/x) 2>/dev/null && echo ART_W || echo ART_RO; "
        "(echo x > .msryzen/toolpacks/x) && echo TP_RW; "
        "(echo x > .msryzen/integrations/x) && echo INT_RW; "
        "(echo x > .msryzen/runs/x) && echo RUNS_RW; "
        "echo secretA > /tmp/t",
        workspace=str(ws), thread_id="sess-a",
    )
    for token in ("STATE_RO", "MEM_RO", "ART_RO", "TP_RW", "INT_RW", "RUNS_RW"):
        assert token in out_a, out_a
    for bad in ("STATE_W", "MEM_W", "ART_W"):
        assert bad not in out_a, out_a
    assert (ws / ".msryzen/scratch/sess-a/t").read_text().strip() == "secretA"

    out_b = await run_sandboxed(
        "cat /tmp/t 2>/dev/null && echo LEAK_TMP || echo NO_TMP; "
        "cat .msryzen/scratch/sess-a/t 2>/dev/null && echo LEAK_DIR || echo NO_DIR; "
        "ls -A .msryzen/scratch",
        workspace=str(ws), thread_id="sess-b",
    )
    assert "NO_TMP" in out_b and "NO_DIR" in out_b, out_b
    assert "LEAK_TMP" not in out_b and "LEAK_DIR" not in out_b
    assert "secretA" not in out_b and "sess-a" not in out_b


@requires_bwrap
@pytest.mark.asyncio
async def test_e2e_cannot_rename_msryzen_state_to_forge_registry_or_written(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".msryzen/state/registry").mkdir(parents=True)
    (ws / ".msryzen/state/registry/seed.json").write_text("seed")
    (ws / ".msryzen/state/threads/t1").mkdir(parents=True)
    out = await run_sandboxed(
        "mv .msryzen/state .msryzen/x 2>/dev/null && echo MOVED || echo MV_BLOCKED; "
        "mkdir -p .msryzen/state/registry .msryzen/state/threads/t1 2>/dev/null; "
        "(echo forged > .msryzen/state/registry/fake.json) 2>/dev/null && echo REG_W || echo REG_RO; "
        "(echo forged > .msryzen/state/threads/t1/written.jsonl) 2>/dev/null && echo LEDGER_W || echo LEDGER_RO",
        workspace=str(ws), thread_id="t1",
    )
    assert "MV_BLOCKED" in out and "REG_RO" in out and "LEDGER_RO" in out, out
    assert (ws / ".msryzen/state/registry/seed.json").read_text() == "seed"
    assert not (ws / ".msryzen/x").exists()
    assert not (ws / ".msryzen/state/registry/fake.json").exists()
    assert not (ws / ".msryzen/state/threads/t1/written.jsonl").exists()


@requires_bwrap
@pytest.mark.asyncio
async def test_mutating_layout_entry_to_rw_turns_ro_guard_red(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    mutated = tuple(
        replace(d, bash=layout.Mount.RW) if d.rel == "memory" else d
        for d in layout.DIRS
    )
    monkeypatch.setattr(layout, "DIRS", mutated)
    assert ".msryzen/memory" not in layout.bash_deny_write()
    out = await run_sandboxed(
        "(echo x > .msryzen/memory/x) 2>/dev/null && echo MEM_WRITABLE || echo MEM_RO",
        workspace=str(ws), thread_id="t1",
    )
    assert "MEM_WRITABLE" in out and (ws / ".msryzen/memory/x").read_text().strip() == "x"


@requires_bwrap
@pytest.mark.asyncio
async def test_layout_switch_off_skips_layout_creation_and_ro_mounts(tmp_path, monkeypatch):
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import sandbox

    ws = tmp_path / "ws"
    ws.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    deny_write = [".mcp.json"]
    assert sandbox._layout_active(deny_write) is False
    assert sandbox._layout_active(list(DEFAULT_DENY_WRITE)) is True

    leased = sandbox.lease_mount_points(allow_write=[str(ws)], deny_write=deny_write)
    try:
        assert not (ws / layout.PRODUCT_DIR).exists()
        assert sandbox._layout_mounts([str(ws)], deny_write, str(ws / layout.SCRATCH_DIR / "t1"), str) == ([], [], [])
        bwrap = shutil.which("bwrap")
        assert bwrap is not None
        argv = sandbox.build_bwrap_argv(
            bwrap=bwrap, command="true", allow_write=[str(ws)], deny_read=[], deny_write=deny_write,
            cwd=str(ws), empty_dir=str(empty),
        )
        assert not any(layout.PRODUCT_DIR in arg for arg in argv)
    finally:
        sandbox.release_mount_points(leased)

    (ws / layout.MEMORY_DIR).mkdir(parents=True)
    monkeypatch.setattr(bash_ops, "DEFAULT_DENY_WRITE", tuple(deny_write))
    out = await run_sandboxed(
        "(echo x > .msryzen/memory/x) && echo OFF_WRITABLE",
        workspace=str(ws), thread_id="t1",
    )
    assert "OFF_WRITABLE" in out and (ws / ".msryzen/memory/x").read_text().strip() == "x"

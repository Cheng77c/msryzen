"""Session deletion owns exactly the selected thread's workspace state."""
from dataclasses import replace

import pytest

from tests.helpers.state import make_thread_store, seed_thread
from tests.runtime import test_session_delete as common
from tests.runtime._session_seed import NOW, queue, snapshot_tree, write
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout

A, B = common.A, common.B
env = common.env
store = common.store
services = common.services


async def test_delete_sweep_with_string_root(store):
    workspace = await seed_thread(store, A)
    sweep_root = workspace / layout.PRODUCT_RUNS_DIR
    run_dir = sweep_root / "sweep-1"
    write(run_dir / "runner.log", b"log")
    async with store.database.write() as tx:
        await tx.execute(
            "INSERT INTO sweep_runs (run_id, thread_id, config_json, state, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_dir.name, A, "{}", "COMPLETED", NOW),
        )

    sv = services(store, sweep_outputs_root=str(sweep_root), inline_wait=30)
    preview = await sdel.preview(sv, A)
    assert preview["will_delete"]["autosearch_dirs"] == [{"path": str(run_dir), "bytes": 3}]
    assert preview["will_delete"]["output_dirs"] == []
    assert preview["will_delete"]["total_bytes"] == 3
    assert (await sdel.delete(sv, A)).status == "deleted"
    assert not run_dir.exists()


async def test_delete_thread_state_keeps_shared_files(store, tmp_path):
    threads = await make_thread_store(tmp_path)
    ws = await seed_thread(threads, A)
    await seed_thread(threads, B, ws)
    await threads.close()
    sv = services(store, inline_wait=30)
    preview = (await sdel.preview(sv, A))["will_delete"]
    state = ws / ".msryzen/state/threads"
    write(state / A / "tool-results/one.txt", b"archive")
    write(state / A / "written.jsonl", b"ledger")
    kept = [state / B / "tool-results/one.txt", ws / ".msryzen/state/registry/mcp.json",
            ws / ".msryzen/memory/project.md", ws / ".msryzen/toolpacks/pack/1.0/suite.yml", ws / "customer.tsv"]
    for path in kept:
        write(path, b"keep")
    before = snapshot_tree(ws)
    with_archive = (await sdel.preview(sv, A))["will_delete"]
    assert with_archive == {**preview, "total_bytes": preview["total_bytes"] + 13}
    assert (await sdel.delete(sv, A)).status == "deleted"
    assert not (state / A).exists()
    assert snapshot_tree(ws) == {
        path: data for path, data in before.items() if not path.startswith(f".msryzen/state/threads/{A}")
    }


@pytest.mark.parametrize("root", ["/", ".", ".msryzen/state"])
def test_thread_state_cleanup_refuses_widened_roots(tmp_path, root):
    ws = tmp_path / "ws"
    state = ws / ".msryzen/state/threads" / A
    assert not sdel._root_shape_ok(A, "thread_state", str(ws / root), str(state))


async def test_thread_state_cleanup_unlinks_only_the_thread_link(store, tmp_path):
    ws = tmp_path / "ws"
    root = ws / ".msryzen/state/threads"
    root.mkdir(parents=True)
    outside = write(tmp_path / "outside/sample.tsv", b"keep")
    link = root / A
    link.symlink_to(outside.parent, target_is_directory=True)
    await queue(store, A, root, link, "thread_state")
    assert await sdel.remove_queued_paths(services(store), A) == (0, [])
    assert not link.is_symlink()
    assert outside.read_bytes() == b"keep"


async def test_thread_state_cleanup_refuses_a_linked_parent(store, tmp_path):
    outside = write(tmp_path / "outside" / A / "sample.tsv", b"keep")
    root = tmp_path / "ws/.msryzen/state/threads"
    root.parent.mkdir(parents=True)
    root.symlink_to(outside.parent.parent, target_is_directory=True)
    await queue(store, A, root, root / A, "thread_state")
    left, notes = await sdel.remove_queued_paths(services(store), A)
    assert left == 0
    assert notes and "REFUSED" in notes[0]
    assert outside.read_bytes() == b"keep"


async def test_delete_thread_scratch_keeps_shared_files(store, tmp_path):
    threads = await make_thread_store(tmp_path)
    ws = await seed_thread(threads, A)
    await seed_thread(threads, B, ws)
    await threads.close()
    sv = services(store, inline_wait=30)
    preview = (await sdel.preview(sv, A))["will_delete"]
    scratch = ws / ".msryzen/scratch"
    write(scratch / A / "scratch.txt", b"temp")
    write(scratch / A / "nested/tmp.bin", b"data12")
    kept = [
        scratch / B / "keep.txt",
        ws / ".msryzen/state/registry/mcp.json",
        ws / ".msryzen/memory/project.md",
        ws / ".msryzen/toolpacks/pack/1.0/suite.yml",
        ws / "customer.tsv",
    ]
    for path in kept:
        write(path, b"keep")
    before = snapshot_tree(ws)
    with_scratch = (await sdel.preview(sv, A))["will_delete"]
    assert with_scratch == {**preview, "total_bytes": preview["total_bytes"] + 10}
    assert (await sdel.delete(sv, A)).status == "deleted"
    assert not (scratch / A).exists()
    assert scratch.is_dir()
    assert snapshot_tree(ws) == {
        path: data for path, data in before.items()
        if not path.startswith(f".msryzen/state/threads/{A}")
        and not path.startswith(f".msryzen/scratch/{A}")
    }


@pytest.mark.parametrize("root", ["/", ".", ".msryzen", ".msryzen/state/threads"])
def test_thread_scratch_cleanup_refuses_widened_roots(tmp_path, root):
    ws = tmp_path / "ws"
    target = ws / ".msryzen/scratch" / A
    assert not sdel._root_shape_ok(A, "thread_scratch", str(ws / root), str(target))


async def test_thread_scratch_cleanup_unlinks_only_the_thread_link(store, tmp_path):
    ws = tmp_path / "ws"
    root = ws / ".msryzen/scratch"
    root.mkdir(parents=True)
    outside = write(tmp_path / "outside/sample.tsv", b"keep")
    link = root / A
    link.symlink_to(outside.parent, target_is_directory=True)
    await queue(store, A, root, link, "thread_scratch")
    assert await sdel.remove_queued_paths(services(store), A) == (0, [])
    assert not link.is_symlink()
    assert outside.read_bytes() == b"keep"


async def test_thread_scratch_cleanup_refuses_a_linked_parent(store, tmp_path):
    outside = write(tmp_path / "outside" / A / "sample.tsv", b"keep")
    root = tmp_path / "ws/.msryzen/scratch"
    root.parent.mkdir(parents=True)
    root.symlink_to(outside.parent.parent, target_is_directory=True)
    await queue(store, A, root, root / A, "thread_scratch")
    left, notes = await sdel.remove_queued_paths(services(store), A)
    assert left == 0
    assert notes and "REFUSED" in notes[0]
    assert outside.read_bytes() == b"keep"


async def test_scratch_deletion_follows_layout_deleted_with_session(store, tmp_path, monkeypatch):
    threads = await make_thread_store(tmp_path)
    ws = await seed_thread(threads, A)
    await threads.close()
    scratch_a = ws / ".msryzen/scratch" / A / "scratch.txt"
    payload = b"keep-when-disabled"
    write(scratch_a, payload)
    sv = services(store, inline_wait=30)
    with_default = (await sdel.preview(sv, A))["will_delete"]["total_bytes"]
    mutated = tuple(
        replace(d, deleted_with_session=False) if d.rel == "scratch" else d
        for d in layout.DIRS
    )
    monkeypatch.setattr(layout, "DIRS", mutated)
    without_scratch = (await sdel.preview(sv, A))["will_delete"]["total_bytes"]
    assert without_scratch == with_default - len(payload)
    assert (await sdel.delete(sv, A)).status == "deleted"
    assert scratch_a.read_bytes() == payload

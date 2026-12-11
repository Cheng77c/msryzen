"""Session deletion derives file stores from layout and removes .msryzen/runs/<run_id>."""
from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers.state import seed_thread
from tests.runtime import test_session_delete as common
from tests.runtime._session_seed import NOW, queue, snapshot_tree, write
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout

A, B = common.A, common.B
FakeSweepManager = common.FakeSweepManager
env = common.env
store = common.store
services = common.services


async def _seed_layout_session(store) -> dict[str, object]:
    ws = await seed_thread(store, A)
    await seed_thread(store, B, ws)

    run_a = "run-layout-a"
    run_b = "run-layout-b"
    dag_a = "dag-layout-a"
    sweep_a = "sweep-layout-a"
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, state, submitted_at) VALUES (?, 'bash', ?, 'COMPLETED', ?)",
            (run_a, A, NOW),
        )
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, state, submitted_at) VALUES (?, 'bash', ?, 'COMPLETED', ?)",
            (run_b, B, NOW),
        )
        await tx.execute(
            "INSERT INTO roots (root_id, kind, abs_path, workspace_id, origin, created_at) "
            "SELECT 'w-ws', 'workspace', ?, NULL, NULL, ? WHERE NOT EXISTS "
            "(SELECT 1 FROM roots WHERE kind = 'workspace' AND abs_path = ?)",
            (str(ws), NOW, str(ws)),
        )
        await tx.execute(
            "INSERT INTO lineage_roots "
            "(root_id, input_root_id, input_rel, created_at, thread_id, tree_generation) "
            "VALUES ('lr-a', (SELECT root_id FROM roots "
            "WHERE kind = 'workspace' AND abs_path = ?), 'raw/sample.mzML', ?, ?, 1)",
            (str(ws), NOW, A),
        )
        await tx.execute(
            "INSERT INTO nodes (node_id, root_id, tool, status, submitted_at, params_json, params_fingerprint, "
            "output_root_id, output_rel, parent_version) VALUES "
            "('node-dag-a', 'lr-a', 'toppic', 'COMPLETED', ?, '{}', 'fp-dag', "
            "(SELECT root_id FROM roots WHERE kind = 'workspace' AND abs_path = ?), ?, 0)",
            (NOW, str(ws), f"{layout.PRODUCT_RUNS_DIR}/{dag_a}/step"),
        )
        await tx.execute(
            "INSERT INTO sweep_runs "
            "(run_id, thread_id, config_json, state, outputs_root_id, outputs_rel, created_at) "
            "VALUES (?, ?, '{}', 'COMPLETED', "
            "(SELECT root_id FROM roots WHERE kind = 'workspace' AND abs_path = ?), ?, ?)",
            (sweep_a, A, str(ws), f"{layout.PRODUCT_RUNS_DIR}/{sweep_a}", NOW),
        )
        await tx.execute(
            "INSERT INTO artifacts (artifact_id, version, thread_id, title, kind, mime, snapshot_rel, "
            "sha256, bytes, source_state, created_at) VALUES "
            "('art-a', 1, ?, 'A', 'txt', 'text/plain', ?, 'sa', 4, 'none', ?), "
            "('art-b', 1, ?, 'B', 'txt', 'text/plain', ?, 'sb', 4, 'none', ?)",
            (A, f"{layout.ARTIFACTS_DIR}/art-a/v1-a.txt", NOW, B, f"{layout.ARTIFACTS_DIR}/art-b/v1-b.txt", NOW),
        )

    owned = [
        write(ws / layout.PRODUCT_RUNS_DIR / run_a / "stdout.log", b"run-a-bytes"),
        write(ws / layout.PRODUCT_RUNS_DIR / dag_a / "step/out.tsv", b"dag-a"),
        write(ws / layout.PRODUCT_RUNS_DIR / sweep_a / "runner.log", b"sweep-a"),
        write(ws / layout.SCRATCH_DIR / A / "tmp.bin", b"scratch-a"),
        write(ws / layout.THREADS_DIR / A / "tool-results/c1.txt", b"result-a"),
        write(ws / layout.THREADS_DIR / A / "written.jsonl", b"{}\n"),
        write(ws / layout.ARTIFACTS_DIR / "art-a/v1-a.txt", b"arta"),
    ]
    preserved = [
        write(ws / "customer.tsv", b"col1\tcol2\n1\t2\n"),
        write(ws / "raw/sample.mzML", b"<mzML/>"),
        write(ws / layout.MEMORY_DIR / "project.md", b"# mem"),
        write(ws / layout.TOOLPACK_DRAFTS_DIR / "pack/1.0/suite.yml", b"id: pack\n"),
        write(ws / layout.PRODUCT_DIR / "integrations/tool/check.json", b"{}"),
        write(ws / layout.REGISTRY_DIR / "mcp.json", b"{}"),
        write(ws / layout.PRODUCT_RUNS_DIR / run_b / "stdout.log", b"run-b-keep"),
        write(ws / layout.SCRATCH_DIR / B / "tmp.bin", b"scratch-b"),
        write(ws / layout.THREADS_DIR / B / "tool-results/c1.txt", b"result-b"),
        write(ws / layout.ARTIFACTS_DIR / "art-b/v1-b.txt", b"artb"),
    ]
    return {"ws": ws, "run_a": run_a, "dag_a": dag_a, "sweep_a": sweep_a, "owned": owned, "preserved": preserved}


async def test_session_delete_layout_removes_owned_dirs_and_keeps_shared_sha(store) -> None:
    seeded = await _seed_layout_session(store)
    ws = seeded["ws"]
    assert isinstance(ws, Path)
    before = snapshot_tree(ws)
    sv = services(store, inline_wait=30)

    preview = await sdel.preview(sv, A)
    w = preview["will_delete"]
    output_paths = {item["path"] for item in w["output_dirs"]}
    autosearch_paths = {item["path"] for item in w["autosearch_dirs"]}
    sweep_path = str(ws / layout.PRODUCT_RUNS_DIR / str(seeded["sweep_a"]))
    assert str(ws / layout.PRODUCT_RUNS_DIR / str(seeded["run_a"])) in output_paths
    assert str(ws / layout.PRODUCT_RUNS_DIR / str(seeded["dag_a"])) in output_paths
    assert sweep_path not in output_paths
    assert autosearch_paths == {sweep_path}
    assert [item["bytes"] for item in w["autosearch_dirs"]] == [len(b"sweep-a")]
    assert w["total_bytes"] == (
        sum(item["bytes"] for item in w["output_dirs"] + w["artifact_dirs"] + w["uploads"])
        + len(b"sweep-a")
        + len(b"scratch-a")
        + len(b"result-a")
        + len(b"{}\n")
    )

    outcome = await sdel.delete(sv, A)
    assert outcome.status == "deleted"
    assert not (ws / layout.PRODUCT_RUNS_DIR / str(seeded["run_a"])).exists()
    assert not (ws / layout.PRODUCT_RUNS_DIR / str(seeded["dag_a"])).exists()
    assert not (ws / layout.PRODUCT_RUNS_DIR / str(seeded["sweep_a"])).exists()
    assert not (ws / layout.SCRATCH_DIR / A).exists()
    assert not (ws / layout.THREADS_DIR / A).exists()
    assert not (ws / layout.ARTIFACTS_DIR / "art-a").exists()

    removed_prefixes = (
        f"{layout.PRODUCT_RUNS_DIR}/{seeded['run_a']}",
        f"{layout.PRODUCT_RUNS_DIR}/{seeded['dag_a']}",
        f"{layout.PRODUCT_RUNS_DIR}/{seeded['sweep_a']}",
        f"{layout.SCRATCH_DIR}/{A}",
        f"{layout.THREADS_DIR}/{A}",
        f"{layout.ARTIFACTS_DIR}/art-a",
    )
    expected_after = {
        rel: meta
        for rel, meta in before.items()
        if not any(rel == prefix or rel.startswith(prefix + "/") for prefix in removed_prefixes)
    }
    assert snapshot_tree(ws) == expected_after


@pytest.mark.parametrize("root_suffix", ["/", ".", ".msryzen", ".msryzen/state/threads"])
def test_session_delete_layout_product_runs_refuses_widened_roots(tmp_path: Path, root_suffix: str) -> None:
    ws = tmp_path / "ws"
    valid_root = ws / layout.PRODUCT_RUNS_DIR
    valid_root.mkdir(parents=True)
    target = valid_root / "run-1"
    assert sdel._root_shape_ok(A, "product_runs", str(valid_root), str(target))
    assert not sdel._root_shape_ok(A, "product_runs", str(ws / root_suffix), str(target))


async def test_session_delete_layout_product_runs_symlink_safety(store, tmp_path: Path) -> None:
    outside = write(tmp_path / "outside/keep.txt", b"keep")
    runs_root = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR
    runs_root.mkdir(parents=True)
    leaf = runs_root / "run-leaf"
    leaf.symlink_to(outside.parent, target_is_directory=True)
    await queue(store, A, runs_root, leaf, "product_runs")
    assert await sdel.remove_queued_paths(services(store), A) == (0, [])
    assert not leaf.is_symlink()
    assert outside.read_bytes() == b"keep"

    linked_parent = tmp_path / "ws2" / layout.PRODUCT_RUNS_DIR
    linked_parent.parent.mkdir(parents=True)
    linked_parent.symlink_to(outside.parent.parent, target_is_directory=True)
    await queue(store, B, linked_parent, linked_parent / "outside", "product_runs")
    left, notes = await sdel.remove_queued_paths(services(store), B)
    assert left == 0 and notes and "REFUSED" in notes[0]
    assert outside.read_bytes() == b"keep"


async def test_session_delete_layout_runs_follows_deleted_with_session(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = await seed_thread(store, A)
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, state, submitted_at) "
            "VALUES ('run-keep', 'bash', ?, 'COMPLETED', ?)",
            (A, NOW),
        )
    run_file = write(ws / layout.PRODUCT_RUNS_DIR / "run-keep" / "out.txt", b"keep-run")
    sv = services(store, inline_wait=30)
    with_default = (await sdel.preview(sv, A))["will_delete"]["total_bytes"]
    mutated = tuple(replace(d, deleted_with_session=False) if d.rel == "runs" else d for d in layout.DIRS)
    monkeypatch.setattr(layout, "DIRS", mutated)
    without_runs = (await sdel.preview(sv, A))["will_delete"]["total_bytes"]
    assert without_runs == with_default - len(b"keep-run")
    assert (await sdel.delete(sv, A)).status == "deleted"
    assert run_file.read_bytes() == b"keep-run"


async def test_session_delete_layout_resumed_product_runs_kills_sweep_runner(store) -> None:
    ws = await seed_thread(store, A)
    sweep_dir = write(ws / layout.PRODUCT_RUNS_DIR / "sweep-resumed" / "runner.log", b"log").parent
    await sd.mark_pending(store, A)
    async with store.transaction() as tx:
        await tx.execute("UPDATE pending_deletions SET stage = 'db_deleted' WHERE thread_id = ?", (A,))
    await queue(store, A, sweep_dir.parent, sweep_dir, "product_runs")
    sm = FakeSweepManager()
    await sdel.resume_pending(services(store, get_sweep_manager=lambda: sm), wait=True)
    assert sm.killed == [str(sweep_dir)]
    assert not sweep_dir.exists()


@pytest.mark.parametrize("link_level", ["artifacts", "msryzen"])
async def test_session_delete_layout_refuses_symlinked_artifact_roots_and_preserves_outside(
    store, tmp_path: Path, link_level: str,
) -> None:
    ws = await seed_thread(store, A, tmp_path / f"ws-{link_level}")
    ws.mkdir(parents=True, exist_ok=True)
    if link_level == "artifacts":
        outside = write(tmp_path / "outside" / "art-ext" / "v1-secret.txt", b"keep-outside")
        (ws / layout.PRODUCT_DIR).mkdir(parents=True, exist_ok=True)
        (ws / layout.ARTIFACTS_DIR).symlink_to(outside.parent.parent, target_is_directory=True)
    else:
        outside = write(tmp_path / "outside" / "artifacts" / "art-ext" / "v1-secret.txt", b"keep-outside")
        (ws / layout.PRODUCT_DIR).symlink_to(outside.parent.parent.parent, target_is_directory=True)
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO artifacts (artifact_id, version, thread_id, title, kind, mime, snapshot_rel, "
            "sha256, bytes, source_state, created_at) VALUES "
            "('art-ext', 1, ?, 'A', 'txt', 'text/plain', ?, 's', 12, 'none', ?)",
            (A, f"{layout.ARTIFACTS_DIR}/art-ext/v1-secret.txt", NOW),
        )

    art_root = ws / layout.ARTIFACTS_DIR
    art_target = art_root / "art-ext"
    sv = services(store, inline_wait=30)
    out = await sdel.delete(sv, A)
    assert outside.read_bytes() == b"keep-outside"
    assert not sdel._root_shape_ok(A, "artifact_snapshots", str(art_root), str(art_target))
    assert out.refused and "REFUSED" in out.refused[0]["reason"]
    st = await sdel.status(sv, A)
    assert st["refused"] and "REFUSED" in st["refused"][0]["reason"]


async def test_session_delete_layout_resumed_ordinary_product_run_does_not_call_kill_sweeps_or_stick(
    store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await seed_thread(store, A)
    await seed_thread(store, B, ws)
    plain_dir = write(ws / layout.PRODUCT_RUNS_DIR / "run-ordinary" / "stdout.log", b"ok").parent
    sweep_dir = write(ws / layout.PRODUCT_RUNS_DIR / "sweep-pid" / "runner.pid", b"99999").parent
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, state, submitted_at) "
            "VALUES ('run-ordinary', 'bash', ?, 'COMPLETED', ?)",
            (A, NOW),
        )

    real_cleanup = sdel._cleanup
    monkeypatch.setattr(sdel, "_cleanup", lambda *a, **kw: (_ for _ in ()).throw(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await sdel.delete(services(store, get_sweep_manager=lambda: None, inline_wait=30), A)
    monkeypatch.setattr(sdel, "_cleanup", real_cleanup)
    common.deletion_gate.clear()
    await sdel.resume_pending(services(store, get_sweep_manager=lambda: None), wait=True)
    assert not plain_dir.exists()
    assert await sd.list_pending(store) == []
    assert (await sdel.status(services(store), A))["state"] == "deleted"

    await sd.mark_pending(store, B)
    async with store.transaction() as tx:
        await tx.execute("UPDATE pending_deletions SET stage = 'db_deleted' WHERE thread_id = ?", (B,))
    await queue(store, B, sweep_dir.parent, sweep_dir, "product_runs")
    sm = FakeSweepManager()
    await sdel.resume_pending(services(store, get_sweep_manager=lambda: sm), wait=True)
    assert sm.killed == [str(sweep_dir)] and not sweep_dir.exists()


async def test_session_delete_layout_collect_checks_product_run_for_off_event_loop(
    store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await seed_thread(store, A)
    sweep_dir = write(ws / layout.PRODUCT_RUNS_DIR / "sweep-thread" / "runner.log", b"log").parent
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO sweep_runs "
            "(run_id, thread_id, config_json, state, outputs_root_id, outputs_rel, created_at) "
            "VALUES ('sweep-thread', ?, '{}', 'COMPLETED', "
            "(SELECT workspace_root_id FROM threads WHERE thread_id = ?), ?, ?)",
            (A, A, f"{layout.PRODUCT_RUNS_DIR}/sweep-thread", NOW),
        )

    loop_tid = threading.get_ident()
    call_tids: list[int] = []
    orig = layout.is_product_run_for

    def spy(path, run_id: str) -> bool:
        call_tids.append(threading.get_ident())
        return orig(path, run_id)

    monkeypatch.setattr(layout, "is_product_run_for", spy)
    inv = await sd.collect(store, A)
    assert call_tids and all(tid != loop_tid for tid in call_tids)
    assert any(it.path == str(sweep_dir) and it.root_kind == "product_runs" for it in inv.items)


async def test_session_delete_layout_sweep_null_outputs_rel_prefers_thread_workspace(
    store, tmp_path: Path,
) -> None:
    """When sweep_runs.outputs_rel is NULL on a non-default workspace, preview must fall back
    to the thread's workspace PRODUCT_RUNS_DIR before sweep_outputs_root."""
    custom_ws = tmp_path / "custom-ws"
    default_runs = tmp_path / "default-ws" / layout.PRODUCT_RUNS_DIR
    default_runs.mkdir(parents=True)
    ws = await seed_thread(store, A, custom_ws)
    sweep_dir = write(ws / layout.PRODUCT_RUNS_DIR / "sweep-null-rel" / "runner.log", b"null-rel").parent
    async with store.transaction() as tx:
        await tx.execute(
            "INSERT INTO sweep_runs "
            "(run_id, thread_id, config_json, state, outputs_root_id, outputs_rel, created_at) "
            "VALUES ('sweep-null-rel', ?, '{}', 'COMPLETED', NULL, NULL, ?)",
            (A, NOW),
        )

    sv = services(store, inline_wait=30, sweep_outputs_root=str(default_runs))
    preview = await sdel.preview(sv, A)
    w = preview["will_delete"]
    assert [item["path"] for item in w["autosearch_dirs"]] == [str(sweep_dir)]
    assert w["output_dirs"] == []
    assert w["total_bytes"] == len(b"null-rel")

    outcome = await sdel.delete(sv, A)
    assert outcome.status == "deleted" and not sweep_dir.exists()

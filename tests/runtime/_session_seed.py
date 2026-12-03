"""Seeding a conversation the way production shapes it, for the P0-11 tests.

Rows go in with plain SQL (the JobStore API cannot make a node of another
conversation's parent or a stale RUNNING node, which are cases deletion has to get
right); every NOT NULL column the caller does not name is filled from the schema,
so the helper survives added columns. Paths are stored as a ``roots`` row plus a
relative path, the way the stores write them.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from topdown_agent.workspace import layout

NOW = "2026-10-03T00:00:00+00:00"


def ins(c: sqlite3.Connection, table: str, **vals):
    cols = {r[1]: r for r in c.execute(f"PRAGMA table_info({table})")}
    row = dict(vals)
    for name, (_cid, _n, typ, notnull, default, pk) in cols.items():
        if name in row or default is not None or not notnull:
            continue
        row[name] = 0 if "INT" in (typ or "").upper() or "REAL" in (typ or "").upper() else (
            "[]" if name.endswith("_json") else NOW if name.endswith("_at") else "x")
    keys = list(row)
    c.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})",
              [row[k] for k in keys])


def write(path: Path, data: bytes = b"data") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def root(c: sqlite3.Connection, root_id: str, abs_path: Path | str, workspace_id: str | None = None,
         origin: str = "auto") -> str:
    """A ``roots`` row (a workspace root, or an external root of ``workspace_id``); idempotent."""
    kind = "external" if workspace_id else "workspace"
    c.execute("INSERT OR IGNORE INTO roots (root_id, kind, abs_path, workspace_id, origin, created_at) "
              "VALUES (?, ?, ?, ?, ?, ?)",
              (root_id, kind, str(abs_path), workspace_id, origin if workspace_id else None, NOW))
    return root_id


def rel(base: Path, path: Path) -> str:
    return "" if path == base else str(path.relative_to(base))


def seed_session(db: Path, thread_id: str, base: Path, *, uploads: Path, raw: Path,
                 tag: str = "a", n_nodes: int = 5, with_sweep: bool = True,
                 with_goal: bool = True, with_run_wake: bool = True,
                 upload_names: tuple[str, ...] = ("in.mzML",)) -> dict:
    """A conversation with a project, ``n_nodes`` runs, an artifact, a graph doc of
    2 tabs, a staged symlink to ``raw`` (raw data), an upload, an AutoSearch run,
    a goal and a run_wake obligation. Returns the paths that matter.

    The project is the workspace root ``w-<tag>``; the upload batch is its external root
    ``x-<tag>``; every stored path is a root id plus a path relative to it."""
    proj = base / f"proj-{tag}"
    runs_root = proj / layout.PRODUCT_RUNS_DIR
    c = sqlite3.connect(db)
    c.execute("PRAGMA foreign_keys=ON")
    ws = root(c, f"w-{tag}", proj)
    ins(c, "threads", thread_id=thread_id, workspace_root_id=ws, created_at=NOW)
    up_paths = [write(uploads / f"batch-{tag}" / name, b"U" * 100) for name in upload_names]
    up = root(c, f"x-{tag}", up_paths[0].parent, ws)
    root_id = f"root-{tag}"
    ins(c, "lineage_roots", root_id=root_id, input_root_id=up, input_rel=up_paths[0].name,
        created_at=NOW, thread_id=thread_id, tree_generation=1)
    out_dirs, node_ids = [], []
    for i in range(n_nodes):
        nid = f"node-{tag}-{i}"
        od = runs_root / f"20261003T0000-{tag}{i}"
        write(od / "result.tsv", b"R" * 1000)
        write(od / "run.log", b"log")
        if i == 0:
            (od / "staged_raw").symlink_to(raw)
        out_dirs.append(od)
        node_ids.append(nid)
        ins(c, "nodes", node_id=nid, root_id=root_id, tool="toppic", status="COMPLETED",
            submitted_at=NOW, params_json=json.dumps({"input": str(up_paths[0])}),
            params_fingerprint=f"fp{i}", output_root_id=ws, output_rel=rel(proj, od), parent_version=0,
            parent_node_id=node_ids[i - 1] if i else None)
        ins(c, "node_runs", run_id=f"run-{tag}-{i}", node_id=nid, version=1, status="COMPLETED",
            submitted_at=NOW, output_root_id=ws, output_rel=rel(proj, od), params_json="{}",
            params_fingerprint=f"fp{i}")
        ins(c, "node_inputs", node_id=nid, ordinal=0, role="primary", name="in",
            input_root_id=up, input_rel=up_paths[0].name, format="mzML", is_required=1)
        ins(c, "node_outputs", node_id=nid, ordinal=0, output_root_id=ws,
            output_rel=rel(proj, od / "result.tsv"), is_partial=0)
    ins(c, "recent_user_ops", thread_id=thread_id, op="run", node_id=node_ids[0], at=NOW,
        detail_json="{}")
    ins(c, "graph_docs", thread_id=thread_id, doc_json=json.dumps({"tabs": [{"id": "a"}, {"id": "b"}]}),
        updated_at=NOW, version=1)
    art_dir = proj / layout.ARTIFACTS_DIR / f"art-{tag}"
    write(art_dir / "v1-report.md", b"# r")
    ins(c, "artifacts", artifact_id=f"art-{tag}", version=1, thread_id=thread_id, title="t",
        kind="md", mime="text/markdown", snapshot_rel=rel(proj, art_dir / "v1-report.md"), sha256="s",
        bytes=3, created_at=NOW, source_root_id=ws, source_rel="report.md", source_state="bound")
    write(proj / "report.md", b"live user file")
    sweep_dir = None
    if with_sweep:
        sweep_dir = runs_root / f"autosearch-{tag}"
        write(sweep_dir / "config.yaml", b"x")
        write(sweep_dir / "runner.log", b"x")
        ins(c, "sweep_runs", run_id=f"autosearch-{tag}", config_json="{}", state="COMPLETED",
            created_at=NOW, thread_id=thread_id, outputs_root_id=ws, outputs_rel=rel(proj, sweep_dir))
        ins(c, "sweep_cycles", run_id=f"autosearch-{tag}", cycle_id=1, started_at=NOW, status="ok",
            stage_outputs_json="{}")
        ins(c, "sweep_proposals", proposal_id=f"p-{tag}", run_id=f"autosearch-{tag}", cycle_id=1,
            stage="s", op_type="o", op_args_json="{}", rationale="r", risk_assessment_json="{}",
            decision="accepted")
        ins(c, "cycle_stage_outputs", run_id=f"autosearch-{tag}", cycle_id=1, stage_order=0,
            stage_name="s", summary="s", metadata_json="{}", fallback_used=0, emitted_at=NOW)
    if with_run_wake:
        ins(c, "wake_outbox", notice_id=f"job-{tag}", thread_id=thread_id, event="final",
            facts_json=json.dumps({"job_id": f"job-{tag}", "thread_id": thread_id}))
    goal_id = None
    if with_goal:
        goal_id = f"g-{tag}"
        ins(c, "goal", goal_id=goal_id, thread_id=thread_id, objective="o", status="active",
            active_since=NOW, created_at=NOW, updated_at=NOW)
    c.commit()
    c.close()
    run_wake_file = None
    return {"proj": proj, "out_dirs": out_dirs, "node_ids": node_ids, "uploads": up_paths,
            "art_dir": art_dir, "sweep_dir": sweep_dir, "goal": goal_id, "run_wake": run_wake_file,
            "layer": out_dirs[0] if out_dirs else layout.thread_state_dir(proj, thread_id),
            "root_id": root_id, "ws_root": ws, "up_root": up}


def counts(db: Path) -> dict[str, int]:
    c = sqlite3.connect(db)
    out = {}
    for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY 1"):
        if name == "sqlite_sequence":
            continue
        out[name] = c.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
    c.close()
    return out


def snapshot_tree(root: Path) -> dict[str, tuple]:
    """relative path -> (kind, size, sha1-ish content) for every entry under root, links not followed."""
    import hashlib

    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for n in dirnames + filenames:
            p = Path(dirpath) / n
            rel = str(p.relative_to(root))
            if p.is_symlink():
                out[rel] = ("link", os.readlink(p))
            elif p.is_dir():
                out[rel] = ("dir",)
            else:
                out[rel] = ("file", p.stat().st_size, hashlib.sha1(p.read_bytes()).hexdigest())
    return out


async def queue(store, thread_id: str, base: Path, path: Path | str, root_kind: str, *,
                last_error: str | None = None) -> None:
    """A ``cleanup_queue`` row for ``path`` (spelled as given, ``..`` kept) under a root at ``base``."""
    prefix = str(base) + os.sep
    assert str(path).startswith(prefix), path
    async with store.transaction() as db:
        await db.execute("INSERT OR IGNORE INTO roots (root_id, kind, abs_path, created_at) "
                         "VALUES (?, 'workspace', ?, ?)", (f"w-queue-{abs(hash(str(base)))}", str(base), NOW))
        await db.execute(
            "INSERT INTO cleanup_queue (thread_id, target_root_id, target_rel, root_kind, attempts, "
            "created_at, last_error) VALUES (?, (SELECT root_id FROM roots WHERE kind = 'workspace' "
            "AND abs_path = ?), ?, ?, 0, ?, ?)",
            (thread_id, str(base), str(path)[len(prefix):], root_kind, NOW, last_error))

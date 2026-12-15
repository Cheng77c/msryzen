"""Everything a conversation owns, in one place (P0-11, DEC-016 items 6-9).

Deleting a conversation and the guard tests that keep the deletion complete
read the SAME inventory:

* ``DB_ENTRIES``  — every ``jobs.db`` table that holds a conversation's rows, with
  the WHERE that selects them, in an order that is safe for the foreign keys
  (children first). Generated from the table registry ``db.tables`` (L8 §5.1).
* ``FILE_STORES`` — every kind of file or process the conversation leaves behind,
  and the name of the function in ``session_delete`` that removes it.
* ``NOT_DELETED`` — what is deliberately kept, with the reason.

A new table that is not registered in ``db.tables`` makes
``tests/invariants/test_schema_inventory.py`` fail; a new per-conversation file store
not listed here makes ``tests/runtime/test_session_data_coverage.py`` fail.

``collect`` reads what a deletion would touch (the preview and the real thing
use it), ``delete_rows`` removes the rows and queues the paths in one transaction.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from topdown_agent.config.settings import studio_workspace
from topdown_agent.db.tables import TABLES, session_tables
from topdown_agent.path_bounds import is_link_or_junction, is_within_nofollow, str_within
from topdown_agent.repos import deletion
from topdown_agent.repos.threads import locate, realpaths, root_join
from topdown_agent.workspace import layout
from topdown_agent.workspace.layout import ARTIFACTS_DIR, PRODUCT_RUNS_DIR, existing_thread_cleanup_dirs

# ── registry ─────────────────────────────────────────────────────────────────

_ROOTS = "SELECT root_id FROM lineage_roots WHERE thread_id = :t"
_NODES = f"SELECT node_id FROM nodes WHERE root_id IN ({_ROOTS})"
_RUNS = "SELECT run_id FROM sweep_runs WHERE thread_id = :t"


@dataclass(frozen=True)
class DbEntry:
    table: str
    where: str          # selects this conversation's rows; ``:t`` is the thread id
    why: str


#: Deletion order, children first (no foreign key has ON DELETE CASCADE and
#: ``foreign_keys`` is ON): the ``session`` entries of the table registry.
DB_ENTRIES: tuple[DbEntry, ...] = tuple(
    DbEntry(spec.name, spec.delete_where or "", spec.why) for spec in session_tables())

#: Tables that are not a conversation's data (roots and projects are shared, sample
#: manifests belong to the project, the deletion bookkeeping is cleared by the
#: orchestrator at the end, tombstones are kept for good).
NOT_SESSION_TABLES: dict[str, str] = {spec.name: spec.why for spec in TABLES if spec.scope != "session"}


@dataclass(frozen=True)
class FileStore:
    name: str
    remover: str        # attribute of topdown_agent.runtime.session_delete
    what: str


_LAYOUT_STORES: dict[str, tuple[str, str]] = {
    "state/threads": ("thread_state", "the conversation's workspace state directory"),
    "artifacts": ("artifact_snapshots", f"<project>/{ARTIFACTS_DIR}/<id>/"),
    "runs": ("product_runs", f"<workspace>/{PRODUCT_RUNS_DIR}/<run>/"),
    "scratch": ("thread_scratch", "the conversation's workspace scratch directory"),
}

_NON_LAYOUT_STORES: tuple[FileStore, ...] = (
    FileStore("demo_workspace", "remove_queued_paths", "managed demo workspace"),
    FileStore("uploads", "remove_queued_paths", "uploaded files only this conversation referenced"),
    FileStore("loaded_skills", "remove_loaded_skills", "<state dir>/loaded-skills/<thread hash>[--<scope hash>].json"),
    FileStore("langgraph_thread", "remove_langgraph_thread",
              "LangGraph thread record, its runs and checkpoints.db rows"),
    FileStore("kernel", "remove_kernel", "the conversation's Python kernel process"),
)


def file_stores() -> tuple[FileStore, ...]:
    """Per-conversation file stores, deriving layout-managed entries from ``layout.DIRS``."""
    return _NON_LAYOUT_STORES + tuple(
        FileStore(_LAYOUT_STORES[e.rel][0], "remove_queued_paths", _LAYOUT_STORES[e.rel][1])
        for e in layout.deleted_with_session_dirs() if e.rel in _LAYOUT_STORES)


FILE_STORES: tuple[FileStore, ...] = file_stores()

#: The demo-mode owner map (written by ``api/demo_owner.py``); deletion forgets the thread's row.
DEMO_OWNER_DB = "demo_owner.sqlite3"

#: State-directory users, keyed by their source file.
STATE_DIR_USERS: dict[str, str] = {
    "agent/__init__.py": "checkpoints.db — removed through the LangGraph thread delete",
    "agent/checkpointer.py": "checkpoints.db — removed through the LangGraph thread delete",
    "agent/goal_store.py": "goals live in SQLite — removed by delete_rows via DB_ENTRIES",
    "agent/tools/_winshell.py": "shims/python3 — one forwarder for the whole install, nothing per conversation",
    "agent/tools/knowledge.py": "loaded-skills/ — FileStore 'loaded_skills'",
    "workspace/review_snapshot_paths.py": "completion_reviews/ — diagnostic snapshots",
    "workspace/read_roots.py": "lists protected paths only (the demo folder browser hides them)",
    "api/deps.py": "path resolution only",
    "api/threads.py": "lists protected paths only (a demo workspace may not be one of them)",
    "cli/run.py": "the AutoSearch command line opens the state database through db.bootstrap",
    "config/settings.py": "the state directory setting itself",
    "api/demo_presets.py": "checks that the state database exists",
    "api/demo_owner.py": ("demo_owner.sqlite3 — demo-mode thread id to visitor token map; no conversation content; "
                          "the thread's row is removed with the conversation (session_delete.remove_demo_owner)"),
    "repos/artifacts.py": "read-only queries of the state database",
    "runtime/demo_sessions.py": "read-only queries of the state database",
    "api/diagnostics.py": "tmp/ — diagnostic zip spool removed after download",
    "api/system.py": "lists and removes old state databases after confirmation",
    "runtime/state_db.py": "the state directory and database paths themselves",
    "db/bootstrap.py": "db-v{N}/ and backend.lock — the database itself, removed with its rows",
    "db/backup.py": "release backups are rotated separately from conversation deletion",
    "api/model_config.py": "config/models.yaml and secrets/models/ — global, not per conversation",
    "config/preflight.py": "loads config/models.yaml and secrets/models/ at startup",
    "runtime/memory/boundary.py": "memory — per workspace, not per conversation",
    "runtime/memory_paths.py": "memory — per workspace, not per conversation",
    "runtime/presets/store.py": "presets — global user presets, not per conversation",
    "service/sandbox.py": "lists protected paths only",
    "service/toolsandbox_host.py": ("protected-path boundary checks and global symlink-ledger HMAC key "
                                    "under secrets/models/ — global, not per conversation"),
    "service/toolsandbox_mounts.py": "protected and colocated state-directory boundary checks only",
    "runtime/session_data.py": "this inventory",
    "runtime/session_delete.py": "the deletion flow",
}

NOT_DELETED: dict[str, str] = {
    "raw_data": "original data files the user attached or exposed (never touched)",
    "project_files": f"anything in a project folder outside {PRODUCT_RUNS_DIR}/ and {ARTIFACTS_DIR}/<id>/",
    "artifact_live_files": "artifacts.source_path, the file the artifact was published from",
    "shared_uploads": "uploaded files that another conversation also references",
    "legacy_data_dirs": "old database directories have their own confirmed deletion",
    "backups": "release backups have their own retention policy",
    "memory": "user memory is stored per workspace",
    "memory/user": "user-level memory is managed separately from conversations",
    "presets": "global and workspace presets are managed separately from conversations",
}


# ── coverage guards (used by tests/runtime/test_session_data_coverage.py) ─────

# A use of the state-directory helpers: ``studio_db_path`` / ``studio_state_dir`` by any
# use, ``state_dir()`` / ``data_dir()`` (``runtime/state_db``) as a call without arguments
# or an imported name. Same-named functions with arguments (a converter's own
# ``state_dir(output)``) are not this directory.
_STATE_DIR_USE = re.compile(
    r"\b(?:studio_db_path|studio_state_dir)\b"
    r"|\b(?:state_dir|data_dir)\(\s*\)"
    r"|^\s*from\s+\S+\s+import\s+[^\n]*\b(?:state_dir|data_dir)\b",
    re.MULTILINE)


def uncovered_state_users(package_root) -> list[str]:
    """Source files (relative to the package) that use the state or data directory
    (``_STATE_DIR_USE``) without being listed in ``STATE_DIR_USERS``: they may keep
    per-conversation files there."""
    root = Path(package_root)
    out = []
    for f in root.rglob("*.py"):
        rel = f.relative_to(root).as_posix()
        if rel in STATE_DIR_USERS:
            continue
        try:
            if _STATE_DIR_USE.search(f.read_text(encoding="utf-8")):
                out.append(rel)
        except OSError:
            pass
    return sorted(out)


def unwired_file_stores() -> list[str]:
    """File stores whose remover does not exist in ``session_delete``."""
    from topdown_agent.runtime import session_delete

    return sorted(fs.name for fs in FILE_STORES
                  if not callable(session_delete.REMOVERS.get(fs.remover)))


def uncovered_layout_dirs() -> list[str]:
    """Layout dirs marked ``deleted_with_session`` without a store mapping and shape guard."""
    from topdown_agent.runtime import session_delete
    return [e.rel for e in layout.deleted_with_session_dirs()
            if e.rel not in _LAYOUT_STORES or not session_delete.supports_kind(_LAYOUT_STORES[e.rel][0])]


# ── what a deletion would touch ──────────────────────────────────────────────


@dataclass
class CleanupItem:
    path: str
    root_kind: str       # a FileStore name
    root: str            # the directory the path must be strictly inside


@dataclass
class Inventory:
    thread_id: str
    counts: dict[str, int] = field(default_factory=dict)
    node_count: int = 0
    run_count: int = 0                      # nodes that ran a tool
    workflow_count: int = 0                 # tabs of the graph document
    autosearch_count: int = 0
    items: list[CleanupItem] = field(default_factory=list)
    skipped_paths: list[dict] = field(default_factory=list)   # {path, reason}
    shared_uploads: list[dict] = field(default_factory=list)  # {path, referenced_by}
    blockers: list[dict] = field(default_factory=list)        # {code, detail}
    sizes: dict[str, int] = field(default_factory=dict)       # path -> bytes
    sweeps: list[dict] = field(default_factory=list)          # {run_id, outputs_dir, state}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _upload_root() -> Path:
    override = os.environ.get("UPLOAD_DIR")
    return Path(override) if override else studio_workspace() / "uploads"


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk_strings(v)


def _strings_of(blob: Any) -> list[str]:
    """Every string in a column that holds JSON, or the text itself if it does not parse."""
    if not isinstance(blob, str) or not blob:
        return []
    try:
        return list(_walk_strings(json.loads(blob)))
    except ValueError:
        return [blob]


def _is_windows() -> bool:
    return os.name == "nt"


def norm_path(text: str, windows: bool | None = None) -> str:
    """One spelling per file, for comparing paths from different rows (DEC-041 item 2).

    Windows: no ``\\\\?\\`` prefix, case folded, ``/`` and ``\\`` alike, and (on a real
    Windows) 8.3 short names expanded by ``realpath``. POSIX: ``normpath``."""
    import ntpath

    cleaned = _clean_path(text, windows)
    return ntpath.normcase(cleaned) if (_is_windows() if windows is None else windows) else cleaned


def _clean_path(text: str, windows: bool | None = None) -> str:
    """Normalise device prefixes and separators without case-folding."""
    import ntpath

    win = _is_windows() if windows is None else windows
    if not win:
        return os.path.normpath(text)
    t = text
    if t.startswith("\\\\?\\UNC\\"):
        t = "\\\\" + t[8:]
    elif t.startswith("\\\\?\\") or t.startswith("\\\\.\\"):
        t = t[4:]
    t = ntpath.normpath(t)
    if _is_windows() and "~" in t:        # only a real Windows can expand 8.3 short names, and only a ~ can be one
        try:
            t = os.path.realpath(t)
        except OSError:
            pass
    return t


def _normalise_refs(raw_refs: list[tuple[str, str]]) -> dict[str, set[str]]:
    """``{normalised absolute path: owners}`` (runs in a thread, with no lock held). Each distinct
    string is normalised once."""
    cache: dict[str, str | None] = {}
    out: dict[str, set[str]] = {}
    for owner, text in raw_refs:
        if text not in cache:
            cache[text] = norm_path(text) if _is_abs(text) else None
        n = cache[text]
        if n is not None:
            out.setdefault(n, set()).add(owner)
    return out


def _is_abs(text: str, windows: bool | None = None) -> bool:
    import ntpath

    win = _is_windows() if windows is None else windows
    return ntpath.isabs(text) if win else os.path.isabs(text)


def _sep(windows: bool | None = None) -> str:
    return "\\" if (_is_windows() if windows is None else windows) else "/"


def within_norm(item: str, ref: str, windows: bool | None = None) -> bool:
    """``ref`` is ``item`` or lies under it (both already ``norm_path``-ed)."""
    return str_within(item, ref, windows=_is_windows() if windows is None else windows)


def covering_dir_index(rows: list[tuple[str, str]],
                       windows: bool | None = None) -> dict[str, dict[str, set[str]]]:
    """``{normalised directory: {owner: {the directory as stored}}}`` from ``(thread, realpath)``."""
    index: dict[str, dict[str, set[str]]] = {}
    for owner, path in rows:
        if _is_abs(path, windows):
            index.setdefault(norm_path(path, windows), {}).setdefault(owner, set()).add(path)
    return index


def covering_detail(index: dict[str, dict[str, set[str]]], path: str, windows: bool | None = None,
                    *, resolve: bool = True) -> list[tuple[str, str]]:
    """``[(owner, directory as stored)]`` of every indexed directory ``path`` equals or lies under.

    ``path`` is resolved first (a link that leads out of the directory is not inside it);
    blocking, call off the loop. ``resolve=False`` is for tests that model the other
    platform's spelling."""
    import ntpath
    win = _is_windows() if windows is None else windows
    if not index or not _is_abs(path, windows):
        return []
    try:
        current = norm_path(os.path.realpath(path) if resolve else path, windows)
    except OSError:
        return []
    parent_of = ntpath.dirname if win else os.path.dirname
    found: list[tuple[str, str]] = []
    while True:
        for owner, stored in index.get(current, {}).items():
            found.extend((owner, e) for e in sorted(stored))
        parent = parent_of(current)
        if parent == current or not parent:
            return sorted(found)
        current = parent


def covering_owners(index: dict[str, dict[str, set[str]]], path: str, windows: bool | None = None,
                    *, resolve: bool = True) -> set[str]:
    """Owners of an indexed directory that ``path`` equals or lies under (see ``covering_detail``)."""
    return {o for o, _ in covering_detail(index, path, windows, resolve=resolve)}


def _upload_entry(
    upload_root: Path | str, text: str, windows: bool | None = None, *, preserve_case: bool = False,
) -> str | None:
    """``<root>/<batch>/<name>`` (normalised unless ``preserve_case``) inside ``upload_root``."""
    if not isinstance(text, str) or not text or not _is_abs(text, windows):
        return None
    choose = _clean_path if preserve_case else norm_path
    root, ref = choose(str(upload_root), windows), choose(text, windows)
    norm_root, norm_ref = norm_path(root, windows), norm_path(ref, windows)
    if not within_norm(norm_root, norm_ref, windows) or norm_ref == norm_root:
        return None
    sep = _sep(windows)
    root_parts = [p for p in root.split(sep) if p]
    rel = [p for p in ref.split(sep) if p][len(root_parts):]
    if len(rel) < 2 or rel[0] == ".chunks":
        return None
    return root.rstrip("\\/") + sep + rel[0] + sep + rel[1]


def _upload_display_entry(upload_root: Path | str, text: str, windows: bool | None = None) -> str | None:
    """Top upload entry like :func:`_upload_entry`, preserving original path casing."""
    return _upload_entry(upload_root, text, windows, preserve_case=True)


def _resolve_upload_entries(
    ref_owners: dict[str, set[str]],
    raw_refs: list[tuple[str, str]],
    workspaces: list[str | None],
    upload_root: Path | str,
) -> tuple[dict[str, tuple[str, str, str, str] | None], dict[str, str]]:
    """Resolve canonical/display upload entries and original-case reference spelling."""
    raw_display = {norm_path(t): _clean_path(t) for _, t in reversed(raw_refs) if _is_abs(t)}
    root_map = {norm_path(d): d for w in reversed(workspaces) if w for d in (_clean_path(str(Path(w) / "uploads")),)}
    global_disp = _clean_path(str(upload_root))
    candidates = [
        *((nr, dr, "workspace_uploads") for nr, dr in sorted(root_map.items(), key=lambda kv: -len(kv[0]))),
        (norm_path(global_disp), global_disp, "uploads"),
    ]
    result: dict[str, tuple[str, str, str, str] | None] = {}
    for ref in ref_owners:
        hit = next(((nr, dr, k) for nr, dr, k in candidates if within_norm(nr, ref)), None)
        entry = _upload_entry(hit[0], ref) if hit else None
        shown = (_upload_display_entry(hit[1], raw_display.get(ref, ref)) or entry) if (hit and entry) else None
        result[ref] = (entry, shown, hit[1], hit[2]) if hit and entry and shown else None
    return result, raw_display


@dataclass
class _Rows:
    """What ``collect`` reads under the database lock, paths already absolute."""
    node_ids: set[str] = field(default_factory=set)
    run_dirs: list[str] = field(default_factory=list)
    workspace: str | None = None
    demo_workspace: str | None = None
    other_workspaces: list[tuple[str, str]] = field(default_factory=list)
    art_rows: list[tuple[str, str]] = field(default_factory=list)      # (artifact_id, snapshot path)
    sweeps: list[tuple[str, str | None, str]] = field(default_factory=list)
    raw_refs: list[tuple[str, str]] = field(default_factory=list)      # (owner thread, path text)
    #: ``(other thread, directory)`` whose contents another conversation holds, kept on deletion.
    covering_dirs: list[tuple[str, str]] = field(default_factory=list)
    table_run_ids: list[str] = field(default_factory=list)


def _q(db: Any, thread_id: str):
    async def q(sql: str, params: dict | None = None) -> list[tuple]:
        async with db.execute(sql, params if params is not None else {"t": thread_id}) as cur:
            return [tuple(r) for r in await cur.fetchall()]
    return q


def _joined(rows: list[tuple]) -> list[tuple]:
    """Rows ending in ``(abs_path, rel)`` with those two folded into one path (None stays None)."""
    return [(*r[:-2], None if r[-2] is None else root_join(r[-2], r[-1])) for r in rows]


async def _read_own(q, inv: Inventory, rows: _Rows) -> None:
    """Counts and the conversation's own paths."""
    for e in DB_ENTRIES:
        inv.counts[e.table] = (await q(f"SELECT COUNT(*) FROM {e.table} WHERE {e.where}"))[0][0]
    node_rows = await q(f"SELECT node_id, tool FROM nodes WHERE root_id IN ({_ROOTS})")
    rows.node_ids = {r[0] for r in node_rows}
    inv.node_count = len(node_rows)
    inv.run_count = sum(1 for r in node_rows if r[1])
    for table, where in (("nodes", f"root_id IN ({_ROOTS})"), ("node_runs", f"node_id IN ({_NODES})")):
        rows.run_dirs += [r[0] for r in _joined(await q(
            f"SELECT x.abs_path, t.output_rel FROM {table} t JOIN roots x ON x.root_id = t.output_root_id "
            f"WHERE t.{where}"))]
    doc = await q("SELECT doc_json FROM graph_docs WHERE thread_id = :t")
    if doc:
        try:
            inv.workflow_count = len(json.loads(doc[0][0]).get("tabs") or [])
        except (ValueError, AttributeError, TypeError):
            inv.workflow_count = 1
    workspaces = await q("SELECT t.thread_id, x.abs_path FROM threads t "
                         "JOIN roots x ON x.root_id = t.workspace_root_id", {})
    rows.workspace = next((w for t, w in workspaces if t == inv.thread_id), None)
    rows.other_workspaces = [(t, w) for t, w in workspaces if t != inv.thread_id]
    demo = await q("SELECT x.abs_path FROM demo_sessions d JOIN roots x ON x.root_id = d.workspace_root_id "
                   "WHERE d.thread_id = :t")
    rows.demo_workspace = demo[0][0] if demo else None
    if rows.workspace:
        rows.art_rows = [(a, root_join(rows.workspace, rel)) for a, rel in await q(
            "SELECT DISTINCT artifact_id, snapshot_rel FROM artifacts WHERE thread_id = :t")]
    rows.sweeps = [(r, d, st) for r, st, d in _joined(await q(
        "SELECT s.run_id, s.state, x.abs_path, s.outputs_rel FROM sweep_runs s "
        "LEFT JOIN roots x ON x.root_id = s.outputs_root_id WHERE s.thread_id = :t"))]
    inv.autosearch_count = len(rows.sweeps)
    rows.table_run_ids = [v for r in await q(
        "SELECT run_id, job_group_id FROM runs WHERE thread_id = :t") for v in r if v]


async def _read_blockers(q, inv: Inventory, node_ids: set[str]) -> None:
    """Another conversation's node built on one of ours blocks the deletion."""
    if node_ids:
        for node_id, par, pars in await q(
                f"SELECT node_id, parent_node_id, parent_node_ids FROM nodes "
                f"WHERE node_id NOT IN ({_NODES}) AND (parent_node_id IS NOT NULL "
                f"OR parent_node_ids IS NOT NULL)"):
            hit = sorted(({par} | set(_strings_of(pars))) & node_ids)
            if hit:
                inv.blockers.append({"code": "CROSS_SESSION_REFERENCE", "node_id": node_id,
                                     "references": hit,
                                     "detail": f"node {node_id} of another conversation "
                                               f"uses {hit[0]} as its parent"})
        for (node_id, src) in await q(
                f"SELECT node_id, source_node_id FROM node_inputs "
                f"WHERE source_node_id IN ({_NODES}) AND node_id NOT IN ({_NODES})"):
            inv.blockers.append({"code": "CROSS_SESSION_REFERENCE", "node_id": node_id,
                                 "references": [src],
                                 "detail": f"node {node_id} of another conversation "
                                           f"reads an output of {src}"})
    for (node_id,) in await q(
            f"SELECT node_id FROM nodes WHERE sweep_run_id IN ({_RUNS}) "
            f"AND node_id NOT IN ({_NODES})"):
        inv.blockers.append({"code": "CROSS_SESSION_REFERENCE", "node_id": node_id,
                             "references": [],
                             "detail": f"node {node_id} of another conversation belongs "
                                       "to one of this conversation's AutoSearch runs"})


async def _read_refs(q, rows: _Rows) -> None:
    """Who refers to which path, by anything that can name one. Only READ
    here: the strings are normalised after the database lock is released."""
    def note(owner: str, text: Any) -> None:
        if isinstance(text, str) and text and len(text) < 4096:
            rows.raw_refs.append((owner, text))

    for tid, path in _joined(await q(
            "SELECT l.thread_id, x.abs_path, l.input_rel FROM lineage_roots l "
            "JOIN roots x ON x.root_id = l.input_root_id", {})):
        note(tid, path)
    for tid, path in _joined(await q(
            "SELECT l.thread_id, x.abs_path, i.input_rel FROM node_inputs i "
            "JOIN nodes n ON n.node_id = i.node_id JOIN lineage_roots l ON l.root_id = n.root_id "
            "JOIN roots x ON x.root_id = i.input_root_id", {})):
        note(tid, path)
    blobs = await q("SELECT l.thread_id, n.params_json FROM nodes n "
                    "JOIN lineage_roots l ON l.root_id = n.root_id", {})
    blobs += await q("SELECT thread_id, doc_json FROM graph_docs", {})
    blobs += await q("SELECT thread_id, config_json FROM sweep_runs", {})
    for tid, blob in blobs:
        for text in _strings_of(blob):
            note(tid, text)
    for tid, path in _joined(await q(
            "SELECT a.thread_id, x.abs_path, a.source_rel FROM artifacts a "
            "JOIN roots x ON x.root_id = a.source_root_id", {})):
        note(tid, path)
    # The data directories the user added to every conversation's workspace (L9 §3.2):
    # an upload another conversation reaches through one is that conversation's data too.
    # Automatic roots are not counted: they hold the directory of one referenced file,
    # and that file is already a reference of its own.
    rows.covering_dirs = [tuple(r) for r in await q(
        "SELECT t.thread_id, x.abs_path FROM threads t JOIN roots x "
        "ON x.workspace_id = t.workspace_root_id AND x.kind = 'external' AND x.origin = 'user'", {})]


async def collect(store: Any, thread_id: str, *, sweep_outputs_root: str | Path | None = None,
                  with_sizes: bool = True) -> Inventory:
    """Read what deleting ``thread_id`` would remove and what it would keep.

    Reads only. Paths are taken from the rows now, because after the rows are
    deleted nothing says where the files were."""
    inv = Inventory(thread_id)
    upload_root = _upload_root()
    rows = _Rows()
    async with store.read() as db:
        q = _q(db, thread_id)
        await _read_own(q, inv, rows)
        await _read_blockers(q, inv, rows.node_ids)
        await _read_refs(q, rows)
    run_dirs, workspace, demo_workspace = rows.run_dirs, rows.workspace, rows.demo_workspace
    other_workspaces, art_rows, sweeps = rows.other_workspaces, rows.art_rows, rows.sweeps
    raw_refs, covering_rows = rows.raw_refs, rows.covering_dirs
    ref_owners = await asyncio.to_thread(_normalise_refs, raw_refs)

    if demo_workspace:
        from topdown_agent.runtime.demo_presets import MANAGED_DIRECTORY

        candidate = Path(demo_workspace)
        if (candidate.name == thread_id and candidate.parent.name == MANAGED_DIRECTORY
                and workspace == demo_workspace):
            for other_id, other_path in other_workspaces:
                if other_path and (str_within(demo_workspace, other_path)
                                   or str_within(other_path, demo_workspace)):
                    inv.blockers.append({"code": "CROSS_SESSION_REFERENCE", "thread_id": other_id,
                                         "detail": "another conversation uses this demo workspace"})
            for ref, owners in ref_owners.items():
                if str_within(demo_workspace, ref) and any(owner != thread_id for owner in owners):
                    inv.blockers.append({"code": "CROSS_SESSION_REFERENCE",
                                         "detail": "another conversation references a demo file"})
            inv.items.append(CleanupItem(demo_workspace, "demo_workspace", str(candidate.parent)))
        else:
            inv.blockers.append({"code": "CROSS_SESSION_REFERENCE",
                                 "detail": "the demo workspace record does not match its conversation"})

    # Files. Paths first, sizes after (off the event loop).
    prod_runs: dict[str, str] = {}
    if workspace:
        for kind, path in await asyncio.to_thread(
                existing_thread_cleanup_dirs, workspace, thread_id, rows.table_run_ids):
            if kind == "product_runs":
                prod_runs[str(path)] = str(path.parent)
            else:
                inv.items.append(CleanupItem(str(path), kind, str(path.parent)))
    for d in dict.fromkeys(run_dirs):
        if (pr := layout.product_run_under(d)) is not None:
            if layout.is_deleted_with_session("runs"):
                prod_runs.setdefault(pr[1], pr[0])
        else:
            inv.skipped_paths.append({"path": d, "reason": f"not under {PRODUCT_RUNS_DIR}/<run>/"})
    fallback_root = (
        Path(workspace) / PRODUCT_RUNS_DIR
        if workspace
        else (Path(sweep_outputs_root) if sweep_outputs_root else None)
    )
    sweep_targets = [(r, out or (str(fallback_root / r) if fallback_root else None), st)
                     for r, out, st in sweeps]
    prod_sweeps = await asyncio.to_thread(
        lambda: {(d, r) for r, d, _ in sweep_targets if d and layout.is_product_run_for(d, r)}
    ) if any(d for _, d, _ in sweep_targets) else set()
    for run_id, d, state in sweep_targets:
        inv.sweeps.append({"run_id": run_id, "outputs_dir": d, "state": state})
        if (d, run_id) in prod_sweeps:
            if d and layout.is_deleted_with_session("runs"):
                prod_runs.setdefault(d, str(Path(d).parent))
        else:
            inv.skipped_paths.append({"path": d or run_id, "reason": f"AutoSearch directory not under {PRODUCT_RUNS_DIR}/<run>/"})
    inv.items.extend(CleanupItem(path, "product_runs", parent) for path, parent in prod_runs.items())
    seen_art: set[str] = set()
    art_parts = PurePosixPath(ARTIFACTS_DIR).parts
    if layout.is_deleted_with_session("artifacts"):
        for art_id, path in art_rows:
            d = str(Path(path).parent) if path else ""
            if d in seen_art:
                continue
            parent_parts = Path(d).parent.parts
            if path and Path(d).name == art_id and parent_parts[-len(art_parts):] == art_parts:
                seen_art.add(d)
                inv.items.append(CleanupItem(d, "artifact_snapshots", str(Path(d).parent)))
            else:
                inv.skipped_paths.append({"path": path, "reason": f"artifact snapshot not under {ARTIFACTS_DIR}/<id>/"})
    # Uploads: a file only this conversation refers to goes; one another refers to stays.
    upload_refs: dict[str, set[str]] = {}
    entry_display: dict[str, str] = {}
    entry_roots: dict[str, tuple[str, str]] = {}
    entries, raw_display = await asyncio.to_thread(
        _resolve_upload_entries, ref_owners, raw_refs, [workspace, *(w for _, w in other_workspaces)], upload_root,
    )  # realpath may touch the filesystem
    for ref, owners in ref_owners.items():
        if candidate := entries[ref]:
            entry, shown, root, kind = candidate
            entry_display.setdefault(entry, shown)
            entry_roots.setdefault(entry, (root, kind))
            upload_refs.setdefault(entry, set()).update(owners)
    # A DIRECTORY another conversation holds (``_Rows.covering_dirs``) also refers to
    # everything inside it. The directories are indexed once by normalised path; each
    # candidate is resolved (a link that leads out of the directory is not inside it) and
    # its ancestors looked up, so the cost is depth, not the number of directories.
    covering_index = covering_dir_index([(t, f) for t, f in covering_rows if t != thread_id])

    def _covering(paths: list[str]) -> dict[str, list[tuple[str, str]]]:
        return {p: d for p in paths if (d := covering_detail(covering_index, p))}
    upload_exposed = await asyncio.to_thread(
        _covering, [e for e, o in upload_refs.items() if thread_id in o])
    for entry, detail in upload_exposed.items():
        upload_refs[entry] |= {t for t, _ in detail}
    for entry in sorted(e for e, owners in upload_refs.items() if thread_id in owners):
        display = entry_display.get(entry, entry)
        others = sorted(upload_refs[entry] - {thread_id})
        if others:
            row = {"path": display, "referenced_by": others}
            if entry in upload_exposed:
                row["exposed_by"] = [{"session": t, "exposure": e} for t, e in upload_exposed[entry]]
            inv.shared_uploads.append(row)
        else:
            root, kind = entry_roots[entry]
            inv.items.append(CleanupItem(display, kind, root))
    # Anything else another conversation refers to inside a directory we would delete
    # blocks the deletion (run outputs, artifact snapshots, AutoSearch directories).
    others_refs = [(r, o - {thread_id}) for r, o in ref_owners.items() if o - {thread_id}]
    item_norms = await asyncio.to_thread(lambda: {it.path: norm_path(it.path) for it in inv.items})
    for it in inv.items:
        if it.root_kind in ("uploads", "workspace_uploads"):
            continue
        item_n = item_norms[it.path]
        for r, owners in others_refs:
            if within_norm(item_n, r):
                shown_r = raw_display.get(r, r)
                inv.blockers.append({
                    "code": "CROSS_SESSION_REFERENCE", "kind": "path", "path": shown_r,
                    "item": it.path, "sessions": sorted(owners),
                    "detail": f"{', '.join(sorted(owners))} refers to {shown_r}, inside {it.path}"})

    # ...and a directory another conversation holds that CONTAINS the item holds files that
    # conversation uses: such an item is kept and listed like a shared upload, the rest is
    # deleted. It is not a blocker: two conversations holding one directory, each with runs
    # in it, would block each other for good.
    covered = await asyncio.to_thread(
        lambda: {it.path: covering_detail(covering_index, it.path) for it in inv.items
                 if it.root_kind not in ("uploads", "workspace_uploads")})
    kept = {path for path, detail in covered.items() if detail}
    for it in (it for it in inv.items if it.path in kept):
        detail = covered[it.path]
        inv.shared_uploads.append({
            "path": it.path, "referenced_by": sorted({t for t, _ in detail}),
            "exposed_by": [{"session": t, "exposure": e} for t, e in detail],
            "kind": it.root_kind})
    inv.items = [it for it in inv.items if it.path not in kept]

    def _sizes() -> None:
        for it in inv.items:
            inv.sizes[it.path] = tree_size(it.path)
    if with_sizes:                      # only the preview shows sizes; a deletion need not walk the trees
        await asyncio.to_thread(_sizes)
    return inv


def tree_size(path: str) -> int:
    """Bytes under ``path``; a link counts as nothing and is never followed."""
    if not os.path.lexists(path):
        return 0
    if is_link_or_junction(path):
        return 0
    if os.path.isfile(path):
        try:
            st = os.lstat(path)
            return st.st_size if st.st_nlink <= 1 else 0
        except OSError:
            return 0
    total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [d for d in dirnames if not is_link_or_junction(os.path.join(dirpath, d))]
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                if not is_link_or_junction(fp):
                    st = os.lstat(fp)
                    if st.st_nlink <= 1:       # a hard link shares its bytes with a file that stays
                        total += st.st_size
            except OSError:
                pass
    return total


def preview_dict(inv: Inventory) -> dict:
    """The two columns of ``GET /threads/{id}/deletion-preview``."""
    sizes = [inv.sizes.get(i.path, 0) for i in inv.items]
    by_kind: dict[str, list[dict]] = {}
    for i in inv.items:
        by_kind.setdefault(i.root_kind, []).append({"path": i.path, "bytes": inv.sizes.get(i.path, 0)})
    sweep_paths = {os.path.normpath(s["outputs_dir"]) for s in inv.sweeps if s.get("outputs_dir")}
    prod_items = by_kind.get("product_runs", [])
    return {
        "thread_id": inv.thread_id,
        "will_delete": {
            "conversation": True,
            "workflows": inv.workflow_count,
            "runs": inv.run_count,
            "nodes": inv.node_count,
            "autosearch_runs": inv.autosearch_count,
            "output_dirs": [item for item in prod_items if os.path.normpath(item["path"]) not in sweep_paths],
            "artifact_dirs": by_kind.get("artifact_snapshots", []),
            "autosearch_dirs": [item for item in prod_items if os.path.normpath(item["path"]) in sweep_paths],
            "uploads": by_kind.get("uploads", []) + by_kind.get("workspace_uploads", []),
            "total_bytes": sum(sizes),
            "rows": {t: n for t, n in inv.counts.items() if n},
        },
        "will_keep": {
            "raw_data": True,
            "shared_files": inv.shared_uploads,
            "skipped_paths": inv.skipped_paths,
        },
        "blockers": inv.blockers,
    }


# ── deleting the rows ────────────────────────────────────────────────────────


class DeletionBlocked(Exception):
    """A rule forbids the deletion; nothing was changed."""

    def __init__(self, code: str, message: str, details: list | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or []


async def delete_rows(store: Any, thread_id: str, inv: Inventory) -> dict[str, int]:
    """In ONE transaction: queue the paths, delete the rows, move the stage on.

    ``inv`` was collected before the runs were stopped; the node set is read
    again here and a node that appeared meanwhile aborts the transaction (the
    submit gate makes that a bug, not a race, but the check is cheap)."""
    deleted: dict[str, int] = {}
    now = utcnow()
    reals = await realpaths(it.path for it in inv.items)
    async with store.transaction() as db:       # lock + BEGIN IMMEDIATE; commit on success, rollback on error
        before = (await (await db.execute(
            f"SELECT COUNT(*) FROM nodes WHERE root_id IN ({_ROOTS})", {"t": thread_id})).fetchone())[0]
        if before != inv.node_count:
            raise DeletionBlocked("CHANGED_DURING_DELETE",
                                  f"the conversation's nodes changed ({inv.node_count} -> {before}) "
                                  "while it was being stopped; nothing was deleted")
        for it in inv.items:       # before the rows go: locate needs the thread's workspace root
            target_root, target_rel = await locate(db, thread_id, it.path, reals)
            await deletion.enqueue(db, thread_id, target_root, target_rel, it.root_kind, now)
        for e in DB_ENTRIES:
            cur = await db.execute(f"DELETE FROM {e.table} WHERE {e.where}", {"t": thread_id})
            deleted[e.table] = cur.rowcount if cur.rowcount is not None else 0
        await deletion.mark_rows_deleted(db, thread_id, now)
    return deleted


# ── the marker and the queue ─────────────────────────────────────────────────


async def mark_pending(store: Any, thread_id: str) -> bool:
    """Insert the 'stopping' marker. False when it was already there."""
    async with store.transaction() as db:
        return await deletion.mark_pending(db, thread_id, utcnow())


async def set_error(store: Any, thread_id: str, error: str | None) -> None:
    async with store.transaction() as db:
        await deletion.set_error(db, thread_id, error)


async def clear_pending(store: Any, thread_id: str) -> None:
    async with store.transaction() as db:
        await deletion.clear_pending(db, thread_id)


async def list_pending(store: Any) -> list[dict]:
    async with store.read() as db:
        async with db.execute(
                "SELECT thread_id, stage, started_at, last_error FROM pending_deletions "
                "ORDER BY started_at") as cur:
            rows = await cur.fetchall()
        out = []
        for tid, stage, started, err in rows:
            async with db.execute("SELECT COUNT(*) FROM cleanup_queue WHERE thread_id = ?", (tid,)) as c2:
                n = (await c2.fetchone())[0]
            out.append({"thread_id": tid, "stage": stage, "started_at": started,
                        "last_error": err, "files_left": n})
        return out


async def save_undo(store: Any, thread_id: str, undo: dict) -> None:
    """Persist what the stop phase did that a refusal must undo, so that a restart in the middle of
    the stop phase does not lose it."""
    async with store.transaction() as db:
        await deletion.save_undo(db, thread_id, undo)


async def get_undo(store: Any, thread_id: str) -> dict:
    async with store.read() as db:
        async with db.execute("SELECT undo_json FROM pending_deletions WHERE thread_id = ?", (thread_id,)) as cur:
            row = await cur.fetchone()
    try:
        return json.loads(row[0]) if row and row[0] else {}
    except ValueError:
        return {}


async def save_refused(store: Any, thread_id: str, refused: list[dict]) -> None:
    async with store.transaction() as db:
        await deletion.save_refused(db, thread_id, refused)


async def get_refused(store: Any, thread_id: str) -> list[dict]:
    async with store.read() as db:
        async with db.execute("SELECT refused_json FROM deleted_threads WHERE thread_id = ?", (thread_id,)) as cur:
            row = await cur.fetchone()
    try:
        return json.loads(row[0]) if row and row[0] else []
    except ValueError:
        return []


async def is_tombstoned(store: Any, thread_id: str) -> bool:
    async with store.read() as db:
        async with db.execute("SELECT 1 FROM deleted_threads WHERE thread_id = ?", (thread_id,)) as cur:
            return await cur.fetchone() is not None


async def list_tombstones(store: Any) -> list[str]:
    async with store.read() as db, db.execute("SELECT thread_id FROM deleted_threads") as cur:
        return [r[0] for r in await cur.fetchall()]


async def get_stage(store: Any, thread_id: str) -> str | None:
    async with store.read() as db:
        async with db.execute("SELECT stage FROM pending_deletions WHERE thread_id = ?", (thread_id,)) as cur:
            row = await cur.fetchone()
    return row[0] if row else None


def cleanup_bound(root_kind: str, path: str) -> str:
    """The directory a queued path must lie strictly inside, by the kind that queued it:
    ``<uploads>/<batch>`` parent for an upload entry, the parent for every other kind."""
    parent = os.path.dirname(os.path.normpath(path))
    if root_kind in ("uploads", "workspace_uploads"):
        return os.path.dirname(parent)
    return parent


async def queue_rows(store: Any, thread_id: str) -> list[dict]:
    """The queued paths of a deletion: ``id``, ``path``, ``root_kind``, ``root`` (the bound
    of ``cleanup_bound``), ``attempts`` and ``last_error``."""
    async with store.read() as db:
        async with db.execute(
                "SELECT q.id, x.abs_path, q.target_rel, q.root_kind, q.attempts, q.last_error "
                "FROM cleanup_queue q JOIN roots x ON x.root_id = q.target_root_id "
                "WHERE q.thread_id = ? ORDER BY q.id", (thread_id,)) as cur:
            rows = await cur.fetchall()
    out = []
    for row_id, root_abs, rel, kind, attempts, last_error in rows:
        path = root_join(root_abs, rel)
        out.append({"id": row_id, "path": path, "root_kind": kind, "root": cleanup_bound(kind, path),
                    "attempts": attempts, "last_error": last_error})
    return out


async def queue_done(store: Any, row_id: int) -> None:
    async with store.transaction() as db:
        await deletion.queue_done(db, row_id)


async def queue_failed(store: Any, row_id: int, error: str) -> None:
    async with store.transaction() as db:
        await deletion.queue_failed(db, row_id, error)


def is_valid_thread_id(thread_id: object) -> bool:
    """The same identifier rule as every other path component (path_bounds)."""
    from topdown_agent.path_bounds import PathBoundsError, check_ident

    try:
        check_ident(thread_id, "thread id")
    except PathBoundsError:
        return False
    return True


__all__ = [
    "DB_ENTRIES", "FILE_STORES", "NOT_DELETED", "NOT_SESSION_TABLES", "STATE_DIR_USERS",
    "DEMO_OWNER_DB", "CleanupItem", "Inventory", "DeletionBlocked", "collect", "delete_rows", "preview_dict",
    "mark_pending", "clear_pending", "list_pending", "get_stage", "queue_rows", "queue_done",
    "queue_failed", "set_error", "tree_size", "is_valid_thread_id", "is_within_nofollow",
]

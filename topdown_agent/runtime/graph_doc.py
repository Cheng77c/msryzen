"""Graph document v3 — one canvas document per thread (tool-layer design §9.1).

Replaces the per-(thread, panel) ``draft_dag_snapshots`` row. Shape::

    {schema_version: 3,
     active_tab_id: str | None,
     panel_active: {"top-down": str | None, "bottom-up": str | None},
     tabs: [{tab_id, panel, title, origin, created_at, updated_at,
             steps, edges, positions, runs, selection, source?, agent_undo?,
             closed_at?}],
     updated_at: str}

``closed_at`` (an ISO timestamp) is the only thing closing a tab does: the tab,
its steps, its run records and products all stay (DEC-027 §1). Reopening a tab
clears the field. Readers that show or run "the tabs" go through
:func:`is_closed` / :func:`open_tabs`; the legacy per-panel views never include a
closed tab, so rolled-back code sees it as deleted while the data is still here.

Transitional, until the workbench merges the two panels: every tab records
the ``panel`` it came from and ``(panel, tab_id)`` is the unique key — both
panels may hold a tab with the same id, and the frontend and the runs rows
reference those ids verbatim, so ids are never rewritten. Per-panel v2 top
level lives in ``panel_active`` / ``panel_updated_at``; ``panel_schema``
remembers a panel last written as v1 so the legacy store API hands back the
shape it was given. Tab contents are kept verbatim (v2 fields and anything
else, e.g. ``pinned_run`` inside steps).
"""
from __future__ import annotations

import copy
import json
import logging
import uuid
from collections import Counter
from collections.abc import Mapping
from typing import Any

from topdown_agent.runtime.dag_normaliser import flatten_to_v1, normalise_draft_dag
from topdown_agent.runtime.models import _utcnow

PANELS = ("top-down", "bottom-up")

logger = logging.getLogger(__name__)

#: `origin` of the one tab per panel that a flat v1 draft write lands in (P0-6c):
#: a v1 write has no tab id, so it must never be written into a user's own tab.
V1_DRAFT_ORIGIN = "v1-draft"

#: `origin` stamped on a tab built from migrated top-down drafts. The migration
#: is idempotent by looking for it, so nothing else may reuse the value.
TD_DRAFT_ORIGIN = "td-draft-migration"


class GraphDocError(ValueError):
    """A graph document failed validation. ``code`` is what the REST layer reports."""

    def __init__(self, *args: Any, code: str = "INVALID_GRAPH_DOC") -> None:
        super().__init__(*args)
        self.code = code


class GraphDocConflict(Exception):
    """A whole-document write lost a race (design §6.2/§6.3).

    Carries the *current* server-side document so the caller can merge and
    retry without a second round-trip — and without the second race that a
    re-GET would open.
    """

    def __init__(self, *, version: int, doc: dict | None) -> None:
        super().__init__(f"graph doc has moved on to version {version}")
        self.version = version
        self.doc = doc


def is_closed(tab: Mapping) -> bool:
    """True when the user closed this tab (it carries a ``closed_at`` mark)."""
    return isinstance(tab, Mapping) and bool(tab.get("closed_at"))


def open_tabs(doc: Mapping | None) -> list[dict]:
    """The tabs of ``doc`` that have not been closed, in document order."""
    return [t for t in ((doc or {}).get("tabs") or []) if isinstance(t, Mapping) and not is_closed(t)]


def empty_doc() -> dict:
    return {
        "schema_version": 3,
        "active_tab_id": None,
        "panel_active": {p: None for p in PANELS},
        "tabs": [],
        "updated_at": _utcnow(),
    }


def _canon(value: Any) -> str:
    """Canonical JSON: equality that tells ``1`` from ``true`` and ignores key order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)


def validate(doc: Any, *, allow: list | tuple = (), check_tabs: bool = True) -> None:
    """Check a whole document. ``allow`` holds records the store already has that
    nothing can identify (legacy, from before the entries checked tabs): a tab equal
    to one of them passes, so such a record never blocks a write that carries it back;
    any other bad tab is refused. ``check_tabs=False`` checks only the document's shape."""
    if not isinstance(doc, dict) or doc.get("schema_version") != 3:
        raise GraphDocError("schema_version must be 3")
    tabs = doc.get("tabs")
    if not isinstance(tabs, list):
        raise GraphDocError("tabs must be a list")
    if not check_tabs:
        return
    seen: set[tuple[str, str]] = set()
    budget = Counter(_canon(a) for a in allow)      # each stored record admits ONE identical copy
    for i, tab in enumerate(tabs):
        if budget[_canon(tab)] > 0:
            budget[_canon(tab)] -= 1
            continue
        if not isinstance(tab, dict) or not isinstance(tab.get("tab_id"), str) or not tab["tab_id"]:
            raise GraphDocError(f"tabs[{i}] needs a non-empty string tab_id", code="INVALID_TAB")
        if tab.get("panel") not in PANELS:
            raise GraphDocError(
                f"tabs[{i}].panel must be one of {PANELS}, got {tab.get('panel')!r}", code="INVALID_TAB"
            )
        if tab.get("closed_at") is not None and not isinstance(tab["closed_at"], str):
            raise GraphDocError(f"tabs[{i}].closed_at must be an ISO string or absent", code="INVALID_TAB")
        key = (tab["panel"], tab["tab_id"])
        if key in seen:
            raise GraphDocError(f"duplicate tab {key[1]!r} in panel {key[0]!r}")
        seen.add(key)


def replace_panel(
    doc: dict, panel: str, raw: dict | None, *, updated_at: str | None = None,
) -> dict:
    """Return a copy of ``doc`` whose ``panel`` tabs come from ``raw`` (a v1 or
    v2 snapshot); ``raw=None`` drops that panel's tabs. The other panel is
    left untouched. A tab already marked closed is not part of what a legacy
    caller can see, so it is kept (unless ``raw`` carries a tab of the same id)."""
    if panel not in PANELS:
        raise GraphDocError(f"panel must be one of {PANELS}, got {panel!r}")
    out = copy.deepcopy(doc)
    now = updated_at or _utcnow()
    closed_kept = [t for t in out.get("tabs", [])
                   if _tab_key(t) is not None and t.get("panel") == panel and is_closed(t)]
    # a record that cannot be identified is not this panel's to replace: it stays
    out["tabs"] = [t for t in out.get("tabs", []) if _tab_key(t) is None or t.get("panel") != panel]
    active = out.setdefault("panel_active", {})
    stamps = out.setdefault("panel_updated_at", {})
    schemas = out.setdefault("panel_schema", {})
    if raw is None:
        active[panel] = None
        stamps.pop(panel, None)
        schemas.pop(panel, None)
    else:
        is_v2 = raw.get("schema_version") == 2 and isinstance(raw.get("tabs"), list)
        snap = normalise_draft_dag(copy.deepcopy(raw))
        for tab in snap["tabs"]:
            tab = {**tab, "panel": panel}
            if "source" in snap:
                tab["source"] = snap["source"]
            out["tabs"].append(tab)
        active[panel] = snap.get("active_tab_id")
        stamps[panel] = now
        schemas[panel] = 2 if is_v2 else 1
    taken = {t.get("tab_id") for t in out["tabs"] if _tab_key(t) is not None and t.get("panel") == panel}
    out["tabs"].extend(t for t in closed_kept if t.get("tab_id") not in taken)
    out["updated_at"] = now
    return out


def check_snapshot_tabs(tabs: Any) -> None:
    """The v2 snapshot entry's check of each tab it carries (the panel is set by the store)."""
    if not isinstance(tabs, list):
        raise GraphDocError("snapshot.tabs must be a list", code="INVALID_TAB")
    seen: set[str] = set()
    for i, tab in enumerate(tabs):
        if not isinstance(tab, dict) or not isinstance(tab.get("tab_id"), str) or not tab["tab_id"]:
            raise GraphDocError(f"tabs[{i}] needs a non-empty string tab_id", code="INVALID_TAB")
        if tab.get("closed_at") is not None and not isinstance(tab["closed_at"], str):
            raise GraphDocError(f"tabs[{i}].closed_at must be an ISO string or absent", code="INVALID_TAB")
        if tab["tab_id"] in seen:
            raise GraphDocError(f"duplicate tab {tab['tab_id']!r}", code="INVALID_TAB")
        seen.add(tab["tab_id"])


def _tab_key(tab: Any) -> tuple[str, str] | None:
    """``(panel, tab_id)`` of a stored tab, or None for a record that cannot be
    told apart (not a dict, no string tab_id, unknown panel, a closed_at that is
    not a string): merging leaves such a record alone instead of failing on it."""
    if not isinstance(tab, dict) or not isinstance(tab.get("tab_id"), str) or not tab["tab_id"]:
        return None
    if tab.get("panel") not in PANELS:
        return None
    if tab.get("closed_at") is not None and not isinstance(tab["closed_at"], str):
        return None
    return tab["panel"], tab["tab_id"]


def _split_unknown(tabs: list) -> tuple[list, list]:
    """``(recognised, unknown)``: records the merge cannot identify are set aside
    and written back verbatim, never merged and never dropped for being absent from
    a write (a warning names them)."""
    known, unknown = [], []
    for t in tabs:
        (known if _tab_key(t) is not None else unknown).append(t)
    if unknown:
        logger.warning("graph doc holds %d tab record(s) that cannot be identified "
                       "(kept as they are, not merged)", len(unknown))
    return known, unknown


def _unknown_not_replaced(unknown: list, written: set) -> list:
    """The unknown records still to carry: one whose (panel, tab_id) a write now
    supplies is replaced by it."""
    return [copy.deepcopy(t) for t in unknown
            if not (isinstance(t, dict) and (t.get("panel"), t.get("tab_id")) in written)]


def merge_unversioned(prev: dict | None, doc: dict) -> dict:
    """An unversioned whole-document write, merged per tab onto the stored one
    (DEC-054): a stored tab the write does not mention is kept; a stored tab that
    is closed keeps its ``closed_at`` (only a versioned write reopens); a write may
    close a tab. Records that cannot be identified are carried over untouched.
    Everything else is the written document, as before."""
    if not prev:
        return doc
    known, unknown = _split_unknown(list(prev.get("tabs") or []))
    stored = {_tab_key(t): t for t in known}
    out = copy.deepcopy(doc)
    # unidentifiable records the write carries back are the stored ones (validate let them
    # through): drop them here, the stored copies are appended below, so nothing doubles
    tabs = [t for t in out.get("tabs") or [] if _tab_key(t) is not None]
    written = set()
    for i, tab in enumerate(tabs):
        key = _tab_key(tab)
        if key is None:
            continue
        written.add(key)
        if key in stored and is_closed(stored[key]):    # a closed tab is changed by a versioned write only
            tabs[i] = copy.deepcopy(stored[key])
    out["tabs"] = [*tabs, *(copy.deepcopy(t) for k, t in stored.items() if k not in written),
                   *_unknown_not_replaced(unknown, written)]
    return out


def merge_panel(doc: dict, panel: str, raw: dict, *, updated_at: str | None = None) -> dict:
    """``replace_panel`` for the unversioned snapshot writers (POST /dag-snapshots,
    /v2), merged per tab like :func:`merge_unversioned`. A v2 snapshot writes the
    tabs it carries and keeps the panel's other stored tabs. A flat v1 draft has no
    tab id: it goes into the panel's own v1-draft tab (created when missing), never
    into a tab of the user's."""
    known, unknown = _split_unknown(list(doc.get("tabs") or []))
    base = {**doc, "tabs": known}
    stored = [t for t in known if t.get("panel") == panel]
    now = updated_at or _utcnow()
    if not (raw.get("schema_version") == 2 and isinstance(raw.get("tabs"), list)):
        out = copy.deepcopy(base)
        target = next((t for t in out["tabs"] if t.get("panel") == panel
                       and t.get("origin") == V1_DRAFT_ORIGIN and not is_closed(t)), None)
        if target is None:
            alone = not any(t.get("panel") == panel and not is_closed(t) for t in out["tabs"])
            target = normalise_draft_dag(copy.deepcopy(raw))["tabs"][0]
            if alone:       # the panel's only tab: legacy readers get the flat v1 shape back
                out.setdefault("panel_schema", {})[panel] = 1
            target.update({"panel": panel, "origin": V1_DRAFT_ORIGIN})
            out["tabs"].append(target)
            out.setdefault("panel_active", {}).setdefault(panel, None)
            if out["panel_active"][panel] is None:
                out["panel_active"][panel] = target["tab_id"]
        target.update({"steps": list(raw.get("steps") or []), "edges": list(raw.get("edges") or []),
                       "selection": list(raw.get("selection") or []), "updated_at": now})
        if "source" in raw:
            target["source"] = raw["source"]
        out.setdefault("panel_updated_at", {})[panel] = now
        out["updated_at"] = now
        out["tabs"].extend(copy.deepcopy(unknown))
        return out
    out = replace_panel(base, panel, raw, updated_at=updated_at)
    closed = {t["tab_id"]: t for t in stored if is_closed(t)}
    present = set()
    for i, tab in enumerate(out["tabs"]):
        if tab.get("panel") == panel:
            present.add(tab.get("tab_id"))
            if tab.get("tab_id") in closed:             # whole: only a versioned write changes it
                out["tabs"][i] = copy.deepcopy(closed[tab["tab_id"]])
    out["tabs"].extend(copy.deepcopy(t) for t in stored if t.get("tab_id") not in present)
    out["tabs"].extend(copy.deepcopy(unknown))
    return out


def normalise_pointers(doc: dict) -> dict:
    """Make ``active_tab_id`` and each ``panel_active`` entry point at an open tab
    (in place; every write goes through this before it is stored). A pointer on a
    closed or missing tab moves to the first open tab of its panel, or is cleared
    when the panel has none. Unset pointers stay unset."""
    tabs = [t for t in doc.get("tabs") or [] if isinstance(t, dict) and isinstance(t.get("tab_id"), str)]
    first_open = {p: next((t["tab_id"] for t in tabs if t.get("panel") == p and not is_closed(t)), None)
                  for p in PANELS}
    open_ids = {(t.get("panel"), t["tab_id"]) for t in tabs if not is_closed(t)}
    panel_active = doc.get("panel_active")
    if isinstance(panel_active, dict):
        for p in PANELS:
            ptr = panel_active.get(p)
            if ptr is not None and (p, ptr) not in open_ids:
                panel_active[p] = first_open[p]
    ptr = doc.get("active_tab_id")
    if ptr is not None and not any(i == ptr for _p, i in open_ids):
        owner = next((t.get("panel") for t in tabs if t["tab_id"] == ptr), None)
        doc["active_tab_id"] = (first_open.get(owner) if owner in first_open else None) \
            or next((first_open[p] for p in PANELS if first_open[p]), None)
    return doc


def panel_view(doc: dict, panel: str) -> dict | None:
    """The v2 snapshot of one panel, or None when it has no open tab (closed
    tabs are left out: to a legacy reader they look deleted)."""
    dicts = [t for t in doc.get("tabs", []) if isinstance(t, dict)]
    tabs = [t for t in dicts if t.get("panel") == panel and not is_closed(t)]
    if not tabs:
        return None
    active = (doc.get("panel_active") or {}).get(panel)
    if active in {t.get("tab_id") for t in dicts
                  if t.get("panel") == panel and is_closed(t)}:
        active = tabs[0].get("tab_id")
    view: dict[str, Any] = {
        "schema_version": 2,
        "active_tab_id": active,
        "tabs": [{k: v for k, v in t.items() if k not in ("panel", "source")} for t in tabs],
    }
    source = next((t["source"] for t in tabs if "source" in t), None)
    if source is not None:
        view["source"] = source
    view["updated_at"] = (doc.get("panel_updated_at") or {}).get(panel) or doc.get("updated_at")
    return copy.deepcopy(view)


def legacy_panel_view(doc: dict, panel: str) -> dict | None:
    """What the per-panel store API returns: the v2 view, flattened to v1 for
    a panel last written as v1 (its callers index ``steps`` directly)."""
    view = panel_view(doc, panel)
    if view is not None and (doc.get("panel_schema") or {}).get(panel) == 1:
        return flatten_to_v1(view, panel=panel)
    return view


def _draft_parents(node: Mapping) -> list[str]:
    """A draft's parent ids. ``parent_node_ids`` is the multi-parent JSON (a
    list, or the raw column's JSON string); ``parent_node_id`` is the single
    column every row has."""
    raw = node.get("parent_node_ids")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if isinstance(raw, list) and raw:
        return [str(p) for p in raw if p]
    one = node.get("parent_node_id")
    return [str(one)] if one else []


def _draft_step_ids(nodes: list[Mapping]) -> dict[str, str]:
    """node_id → step_id: the id's first 8 characters, lengthened on collision
    so two drafts sharing a prefix stay two steps."""
    out: dict[str, str] = {}
    taken: set[str] = set()
    for node in nodes:
        nid = str(node["node_id"])
        candidate = nid
        for size in range(8, len(nid) + 1):
            if nid[:size] not in taken:
                candidate = nid[:size]
                break
        taken.add(candidate)
        out[nid] = candidate
    return out


def from_draft_nodes(nodes: list[Mapping]) -> dict:
    """Turn one thread's unrun ``DRAFT`` nodes into a ``top-down`` tab.

    Steps keep each node's tool and params; a parent link becomes an edge only
    when both ends are in this set, so a draft hanging off an already-run node
    becomes a root of the new tab rather than pointing at a step that does not
    exist. Positions are left empty for the canvas to lay out.
    """
    if not nodes:
        raise GraphDocError("from_draft_nodes needs at least one node")

    by_id = {str(n["node_id"]): n for n in nodes}
    preds = {
        nid: [p for p in _draft_parents(n) if p in by_id]
        for nid, n in by_id.items()
    }

    def sort_key(nid: str) -> tuple[str, str]:
        return (str(by_id[nid].get("submitted_at") or ""), nid)

    # Lineage order, parents first. A cycle cannot come out of the parent
    # columns, but emit the remainder rather than spin if one ever does.
    ordered: list[str] = []
    emitted: set[str] = set()
    remaining = set(by_id)
    while remaining:
        ready = sorted(
            (nid for nid in remaining if all(p in emitted for p in preds[nid])),
            key=sort_key,
        )
        if not ready:
            ready = sorted(remaining, key=sort_key)
        ordered.extend(ready)
        emitted.update(ready)
        remaining -= set(ready)

    step_ids = _draft_step_ids([by_id[nid] for nid in ordered])
    now = _utcnow()
    return {
        "tab_id": f"td-draft-{step_ids[ordered[0]]}",
        "panel": "top-down",
        "title": "TD 草稿",
        "origin": TD_DRAFT_ORIGIN,
        "created_at": now,
        "updated_at": now,
        "steps": [
            {
                "step_id": step_ids[nid],
                "tool": by_id[nid].get("tool"),
                "params": dict(by_id[nid].get("params") or {}),
            }
            for nid in ordered
        ],
        "edges": [
            {"from": step_ids[p], "to": step_ids[nid]}
            for nid in ordered
            for p in preds[nid]
        ],
        "positions": {},
        "runs": [],
        "selection": [],
        "raw_paths": [],
    }


def from_panel_snapshots(snapshots: Mapping[str, dict | None]) -> dict:
    """Merge legacy per-panel snapshots — each carrying its row's
    ``updated_at`` — into one doc stamped with the newer of the two."""
    doc = empty_doc()
    stamps: list[str] = []
    for panel in PANELS:
        raw = snapshots.get(panel)
        if raw is not None:
            doc = replace_panel(doc, panel, raw, updated_at=raw.get("updated_at"))
            stamps.append(doc["updated_at"])
    if stamps:
        doc["updated_at"] = max(stamps)
    return doc


# ── per-tab revisions and field groups (P5-W1, design 2.2) ─────────────────────────────────────

#: Conflict granularity of a per-tab write (DEC-120 Q4): two writers conflict only when they touch
#: the same group.
FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "graph": ("steps", "edges", "positions"),
    "inputs": ("raw_paths", "fasta_path", "annotation_path", "samples"),
    "meta": ("title", "title_by", "template_id", "data_requirements", "dataset_context"),
}
GROUP_OF = {f: g for g, fields in FIELD_GROUPS.items() for f in fields}

#: Not part of a tab's content: bookkeeping the server owns.
_REV_KEYS = ("rev", "group_rev", "updated_at", "epoch")

#: How often each deprecated entrance (PUT without a version, dag-snapshots v1/v2 and its delete)
#: was used since the process started (DEC-120 Q6).
LEGACY_WRITES: Counter = Counter()


def note_legacy_write(entrance: str) -> None:
    LEGACY_WRITES[entrance] += 1
    logger.warning("deprecated graph-doc entrance %r used (%d so far); the per-tab PATCH /graph-docs "
                   "replaces it", entrance, LEGACY_WRITES[entrance])


def as_int(value: Any) -> int:
    """A stored revision as an int; a damaged one reads as 0, so one bad record never stops a write."""
    try:
        return max(int(value), 0) if not isinstance(value, bool) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def _content(tab: Mapping) -> dict:
    return {k: v for k, v in tab.items() if k not in _REV_KEYS}


def stamp_revs(prev: Mapping | None, doc: dict) -> dict:
    """Set ``rev`` / ``group_rev`` on every identifiable tab of ``doc`` (in place), from what the
    stored document ``prev`` holds. The one place revisions change, called by the one write point.

    A tab whose content differs from the stored one gets ``rev`` + 1 (a new tab: 1), and every group
    that differs records the new ``rev`` as the revision it last changed at; an unchanged tab keeps
    both. Whatever revisions the writer sent are ignored. A stored tab without ``rev`` (written
    before this existed) counts as 0, and its groups as 0."""
    stored = {_tab_key(t): t for t in (prev or {}).get("tabs") or [] if _tab_key(t) is not None}
    for tab in doc.get("tabs") or []:
        key = _tab_key(tab)
        if key is None:
            continue
        old = stored.get(key)
        if old is None:
            tab["rev"] = 1
            tab["group_rev"] = {g: 1 for g in FIELD_GROUPS}
            tab["epoch"] = uuid.uuid4().hex[:12]      # N1: tells a tab made again from the one a writer saw
            continue
        old_rev = as_int(old.get("rev"))
        if "epoch" in old:
            tab["epoch"] = old["epoch"]
        else:
            tab.pop("epoch", None)
        old_groups = old.get("group_rev") if isinstance(old.get("group_rev"), dict) else {}
        if _canon(_content(tab)) == _canon(_content(old)):
            if "rev" in old:
                tab["rev"] = old["rev"]
            else:
                tab.pop("rev", None)
            if old_groups:
                tab["group_rev"] = copy.deepcopy(old_groups)
            else:
                tab.pop("group_rev", None)
            continue
        rev = old_rev + 1
        if "epoch" not in old:      # a tab from before epochs gets one when it is next written (a writer
            tab["epoch"] = uuid.uuid4().hex[:12]    # that read it without one sends no base_epoch)
        groups = {g: as_int(old_groups.get(g)) for g in FIELD_GROUPS}
        for g, fields in FIELD_GROUPS.items():
            if any(_canon(tab.get(f)) != _canon(old.get(f)) for f in fields):
                groups[g] = rev
        tab["rev"], tab["group_rev"] = rev, groups
    return doc


def public_doc(doc: dict | None) -> dict | None:
    """The document as readers see it: without the server's op ledger (``applied_ops``)."""
    if doc is None or "applied_ops" not in doc:
        return doc
    return {k: v for k, v in doc.items() if k != "applied_ops"}

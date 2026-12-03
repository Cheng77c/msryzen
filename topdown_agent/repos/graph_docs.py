"""Versioned workbench documents and the patch operation ledger."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.repos._json import dump_json, load_json
from topdown_agent.runtime.graph_doc import GROUP_OF, as_int, public_doc
from topdown_agent.runtime.models import _utcnow


async def get_graph_doc_with_version(db: ReadConn, thread_id: str) -> tuple[dict | None, int]:
    """Read a public document and its version on the same connection handle."""
    return (
        public_doc(await _load_graph_doc_locked(db, thread_id)),
        await _graph_doc_version_locked(db, thread_id),
    )


def live_op_digests(raw: dict | None) -> dict[str, str]:
    """Return the digests of the document's unexpired recorded operations."""
    ledger = _live_ledger((raw or {}).get("applied_ops"), _utcnow())
    return {k: v["d"] for k, v in ledger.items() if isinstance(v.get("d"), str)}


def prepare_graph_doc(doc: dict) -> dict:
    """Validate the incoming document and stamp it before the write transaction."""
    from topdown_agent.runtime.graph_doc import PANELS, validate

    validate(doc, check_tabs=False)
    updated_at = _utcnow()
    return {
        **doc,
        "updated_at": updated_at,
        "panel_updated_at": {p: updated_at for p in PANELS},
    }


async def save_graph_doc(
    db: WriteTx, thread_id: str, doc: dict, *, base_version: int | None, tab_premise: dict | None,
) -> int:
    """Write a prepared document, validating its version or single-tab premise."""
    from topdown_agent.runtime.graph_doc import GraphDocConflict, _tab_key, merge_unversioned, validate

    current_version = await _graph_doc_version_locked(db, thread_id)
    prev = await _load_graph_doc_locked(db, thread_id)
    # records already stored that nothing can identify pass when carried back
    validate(doc, allow=[t for t in (prev or {}).get("tabs") or [] if _tab_key(t) is None])
    if tab_premise is not None:
        doc = _apply_tab_premise(prev, doc, tab_premise, current_version, doc["updated_at"])
        validate(doc, allow=[t for t in (prev or {}).get("tabs") or [] if _tab_key(t) is None])
    elif base_version is not None and base_version != current_version:
        raise GraphDocConflict(version=current_version, doc=public_doc(prev))
    elif base_version is None:
        doc = merge_unversioned(prev, doc)
    return await _write_graph_doc_locked(db, thread_id, doc)


def _apply_tab_premise(
    prev: dict | None, doc: dict, premise: dict, version: int, updated_at: str,
) -> dict:
    """The stored document with only the premise's tab replaced by ``doc``'s (see
    ``save_graph_doc``); raises ``GraphDocConflict`` when that tab moved on."""
    from topdown_agent.runtime.graph_doc import (
        GraphDocConflict,
        GraphDocError,
        as_int,
        empty_doc,
        public_doc,
    )

    panel, tab_id = premise["panel"], premise["tab_id"]

    def find(d: dict | None) -> dict | None:
        return next((t for t in (d or {}).get("tabs") or []
                     if isinstance(t, dict) and t.get("panel") == panel and t.get("tab_id") == tab_id), None)

    stored, planned = find(prev), find(doc)
    if planned is None:
        raise GraphDocError(f"tab_premise names {tab_id!r}, which the document does not hold")
    if premise.get("new"):
        moved = stored is not None
    else:
        moved = (stored is None or stored.get("epoch") != premise.get("epoch")
                 or as_int(stored.get("rev")) != as_int(premise.get("rev")))
    if moved:
        raise GraphDocConflict(version=version, doc=public_doc(prev))
    merged = copy.deepcopy(prev) if prev is not None else empty_doc()
    merged["tabs"] = [planned if (t.get("panel"), t.get("tab_id")) == (panel, tab_id) else t
                      for t in merged.get("tabs") or []]
    if stored is None:
        merged["tabs"].append(planned)
    merged["agent_tab_id"] = doc.get("agent_tab_id")
    merged["updated_at"] = updated_at
    merged.setdefault("panel_updated_at", {})[panel] = updated_at
    return merged


async def save_draft_dag_snapshot(db: WriteTx, thread_id: str, panel: str, dag: dict) -> str:
    """Merge a panel's draft into the thread's document and return its timestamp."""
    from topdown_agent.runtime.graph_doc import empty_doc, merge_panel

    doc = await _load_graph_doc_locked(db, thread_id)
    doc = merge_panel(doc if doc is not None else empty_doc(), panel, dag)
    updated_at = doc["updated_at"]
    await _write_graph_doc_locked(db, thread_id, doc)
    return updated_at


async def delete_draft_dag_snapshot(db: WriteTx, thread_id: str, panel: str) -> bool:
    """Drop the tabs for a panel and report whether there were any."""
    from topdown_agent.runtime.graph_doc import PANELS, legacy_panel_view, replace_panel

    doc = await _load_graph_doc_locked(db, thread_id)
    if doc is None or panel not in PANELS or legacy_panel_view(doc, panel) is None:
        return False
    await _write_graph_doc_locked(db, thread_id, replace_panel(doc, panel, None))
    return True


async def update_graph_tab(db: WriteTx, thread_id: str, panel: str, tab_id: str, fields: dict) -> bool:
    """Patch an open tab under the caller's transaction, preserving sample references."""
    from topdown_agent.runtime.graph_doc import is_closed

    def same(old: object, new: object) -> bool:
        return (old or []) == new if isinstance(new, list) else old == new

    doc = await _load_graph_doc_locked(db, thread_id)
    if doc is None:
        return False
    tab = next((t for t in doc.get("tabs", [])
                if t.get("tab_id") == tab_id and t.get("panel") == panel), None)
    if tab is None or is_closed(tab):
        return False
    if tab.get("samples") is not None:
        fields = {k: v for k, v in fields.items() if k != "raw_paths"}
    if all(same(tab.get(k), v) for k, v in fields.items()):
        return True
    now = _utcnow()
    tab.update(fields)
    tab["updated_at"] = now
    doc["updated_at"] = now
    doc.setdefault("panel_updated_at", {})[panel] = now
    await _write_graph_doc_locked(db, thread_id, doc)
    return True


async def patch_graph_doc(
    db: WriteTx, thread_id: str, ops: list[dict], *, digests: list[str],
    checked: dict | None, replays: set[str] | None,
) -> PatchResult:
    """Check the tab premises, apply the operations and persist their replay ledger."""
    from topdown_agent.runtime.graph_doc import empty_doc

    stored = await _load_graph_doc_locked(db, thread_id)
    if checked is not None:
        prechecked = [o for o in ops if not replays or o["op_id"] not in replays]
        if doc_stamps(stored, prechecked) != checked:
            raise PatchPrecheckStale()
    doc = stored if stored is not None else empty_doc()
    now = _utcnow()
    ledger = _live_ledger(doc.get("applied_ops"), now)
    outcomes, replayed, touched = _apply_ordered_ops(doc, ops, digests, replays, ledger, now)
    while len(ledger) > _LEDGER_MAX:
        ledger.pop(next(iter(ledger)))
    if touched:
        doc["updated_at"] = now
        for panel in touched:
            doc.setdefault("panel_updated_at", {})[panel] = now
        version = await _write_graph_doc_locked(db, thread_id, doc, applied_ops=ledger)
    elif stored is not None and any(i not in replayed for i in range(len(ops))):
        version = await _write_graph_doc_locked(
            db, thread_id, doc, applied_ops=ledger, bump=False)
    else:
        version = await _graph_doc_version_locked(db, thread_id)
    after = await _load_graph_doc_locked(db, thread_id) if (touched or stored) else None
    return PatchResult(version, doc, after, outcomes, replayed)


def _apply_ordered_ops(
    doc: dict, ops: list[dict], digests: list[str], replays: set[str] | None, ledger: dict, now: str,
) -> tuple[list[dict | None], list[int], set[str]]:
    from topdown_agent.runtime.graph_doc import GraphDocError

    outcomes: list[dict | None] = [None] * len(ops)
    replayed: list[int] = []
    conflicted: set[tuple[str, str]] = set()
    touched: set[str] = set()
    for i in sorted(range(len(ops)), key=lambda i: PATCH_ORDER[ops[i]["op"]]):
        o = ops[i]
        if _DEDUP_OPS and o["op_id"] in ledger:
            old_digest = ledger[o["op_id"]].get("d")
            if _CHECK_DIGEST and old_digest is not None and old_digest != digests[i]:
                raise GraphDocError(
                    f"ops[{i}].op_id {o['op_id']!r} was already used for a different op",
                    code="OP_ID_CONFLICT")
            outcomes[i] = ledger[o["op_id"]]
            replayed.append(i)
            if outcomes[i]["o"] == "conflict" and o["op"] != "close":
                conflicted.add((o["panel"], o.get("tab_id") or o["tab"]["tab_id"]))
            continue
        if replays and o["op_id"] in replays:
            # the caller skipped its content checks for this op as a replay, and it no
            # longer is one (the entry aged out): check again from the start
            raise PatchPrecheckStale()
        outcome, did_change = _apply_patch_op(doc, o, conflicted, now)
        outcomes[i] = ledger[o["op_id"]] = {**outcome, "at": now, "d": digests[i]}
        if did_change:
            touched.add(o["panel"])
    return outcomes, replayed, touched


@dataclass(frozen=True)
class PatchResult:
    """The data needed to build the API response after the transaction exits."""

    version: int
    doc: dict
    after: dict | None
    outcomes: list[dict | None]
    replayed: list[int]

    def response(self, ops: list[dict]) -> dict:
        """Report operation outcomes and the final public document."""
        by_key = {(t.get("panel"), t.get("tab_id")): t for t in (self.after or self.doc).get("tabs") or []
                  if isinstance(t, dict)}
        applied, conflicts = [], []
        for i, (o, out) in enumerate(zip(ops, self.outcomes, strict=False)):
            if out["o"] == "applied":
                applied.append(i)
                continue
            key = (o["panel"], o.get("tab_id") or (o.get("tab") or {}).get("tab_id"))
            conflicts.append({"op": i, "op_id": o["op_id"], "reason": out["reason"],
                              **({"groups": out["groups"]} if out.get("groups") else {}),
                              "current_tab": copy.deepcopy(by_key.get(key))})
        return {"version": self.version, "applied": applied, "conflicts": conflicts,
                "replayed": sorted(self.replayed),
                "doc": public_doc(self.after if self.after is not None else self.doc)}


async def _load_graph_doc_locked(
    db: ReadConn | WriteTx, thread_id: str,
) -> dict | None:
    cursor = await db.execute(
        "SELECT doc_json FROM graph_docs WHERE thread_id = ?", (thread_id,),
    )
    row = await cursor.fetchone()
    return None if row is None else load_json(row["doc_json"], None)


async def _graph_doc_version_locked(
    db: ReadConn | WriteTx, thread_id: str,
) -> int:
    """Return the stored version or 0 for a missing document."""
    cursor = await db.execute(
        "SELECT version FROM graph_docs WHERE thread_id = ?", (thread_id,),
    )
    row = await cursor.fetchone()
    return 0 if row is None else int(row["version"])


async def _write_graph_doc_locked(
    db: WriteTx, thread_id: str, doc: dict, *,
    applied_ops: dict | None = None, bump: bool = True,
) -> int:
    """THE write point of ``graph_docs``: every entrance ends here (a guard test scans for any
    other INSERT/UPDATE). Writes the doc and returns its new version. EVERY write bumps it —
    the agent's per-panel writes too, or a browser holding the version it
    read before an agent edit would still overwrite that edit. ``bump=False`` is only for
    recording the op ledger of a patch that changed nothing.

    Pointers (``active_tab_id``, ``panel_active``) are moved off a closed or
    missing tab first, in place, for every writer. Each tab's ``rev`` / ``group_rev``
    is then set from the stored document, and ``applied_ops`` (the op_id ledger of
    PATCH /graph-docs) is carried over from it unless the patch passes a new one: no writer can
    send either of them."""
    from topdown_agent.runtime.graph_doc import normalise_pointers, stamp_revs

    normalise_pointers(doc)
    prev = await _load_graph_doc_locked(db, thread_id)
    stamp_revs(prev, doc)
    ledger = applied_ops if applied_ops is not None else (prev or {}).get("applied_ops")
    if ledger:
        doc["applied_ops"] = ledger
    else:
        doc.pop("applied_ops", None)
    cursor = await db.execute(
        """
        INSERT INTO graph_docs (thread_id, doc_json, updated_at, version)
        VALUES (?, ?, ?, 1)
        ON CONFLICT(thread_id) DO UPDATE SET
            doc_json = excluded.doc_json,
            updated_at = excluded.updated_at,
            version = graph_docs.version + ?
        RETURNING version
        """,
        (thread_id, dump_json(doc), doc["updated_at"], 1 if bump else 0),
    )
    row = await cursor.fetchone()
    return int(row["version"])


# Invariant tests disable each guard to verify the corresponding failure.
_DEDUP_OPS = True
_CHECK_PREMISE = True
_CHECK_DIGEST = True

_LEDGER_MAX = 256
_LEDGER_HOURS = 24
PATCH_ORDER = {"create_tab": 0, "close": 1, "reopen": 1, "set_fields": 2, "exclude": 2}


def check_patch_ops(ops: Any) -> list[dict]:
    """Validate the patch operations, raising GraphDocError for an invalid request."""
    from topdown_agent.runtime.graph_doc import PANELS, GraphDocError

    if not isinstance(ops, list):
        raise GraphDocError("ops must be a list")
    seen_ids: set[str] = set()
    for i, o in enumerate(ops):
        if not isinstance(o, dict) or o.get("op") not in PATCH_ORDER:
            raise GraphDocError(f"ops[{i}].op must be one of {sorted(PATCH_ORDER)}")
        if not isinstance(o.get("op_id"), str) or not o["op_id"]:
            raise GraphDocError(f"ops[{i}] needs a non-empty op_id")
        if o["op_id"] in seen_ids:      # The second op would be mistaken for a replay.
            raise GraphDocError(f"ops[{i}].op_id {o['op_id']!r} is used twice in one request", code="OP_ID_CONFLICT")
        seen_ids.add(o["op_id"])
        if o.get("panel") not in PANELS:
            raise GraphDocError(f"ops[{i}].panel must be one of {PANELS}")
        if o["op"] == "create_tab":
            if not isinstance(o.get("tab"), dict) or o["tab"].get("tab_id") in (None, "") \
                    or not isinstance(o["tab"].get("tab_id"), str) or o["tab"].get("panel", o["panel"]) != o["panel"]:
                raise GraphDocError(f"ops[{i}].tab needs a string tab_id of the op's panel", code="INVALID_TAB")
        elif not isinstance(o.get("tab_id"), str) or not o["tab_id"]:
            raise GraphDocError(f"ops[{i}] needs a tab_id")
        if o["op"] == "set_fields":
            if not isinstance(o.get("fields"), dict) or not o["fields"]:
                raise GraphDocError(f"ops[{i}].fields must be a non-empty object")
            bad = sorted(k for k in o["fields"] if k not in GROUP_OF)
            if bad:
                raise GraphDocError(f"ops[{i}].fields {bad} cannot be written with set_fields "
                                    f"(allowed: {sorted(GROUP_OF)})")
            if isinstance(o.get("base_rev"), bool) or not isinstance(o.get("base_rev"), int):
                raise GraphDocError(f"ops[{i}].base_rev must be an integer")
            if o.get("base_epoch") is not None and not isinstance(o["base_epoch"], str):
                raise GraphDocError(f"ops[{i}].base_epoch must be a string")
        if o["op"] == "exclude" and (
            not isinstance(o.get("samples"), list)
            or not all(isinstance(x, str) for x in o["samples"])
            or not isinstance(o.get("run"), dict)
        ):
            raise GraphDocError(f"ops[{i}] needs samples (a list of keys) and run {{manifest_id, version}}")
    return ops


def op_digest(o: dict) -> str:
    """Hash the operation as submitted to distinguish replays from reused IDs."""
    raw = json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class PatchPrecheckStale(Exception):
    """The tabs an API-layer pre-check read changed before the write transaction began."""


def _tab_stamp(doc: dict | None, panel: str, tab_id: Any) -> tuple:
    t = next((t for t in (doc or {}).get("tabs") or [] if isinstance(t, dict)
              and t.get("panel") == panel and t.get("tab_id") == tab_id), None)
    return (None,) if t is None else (t.get("epoch"), t.get("rev"), json.dumps(t.get("group_rev"), sort_keys=True))


def patch_op_tab_key(o: dict) -> tuple[str, Any]:
    """Identify the panel and tab an operation targets."""
    return o["panel"], (o["tab"].get("tab_id") if o["op"] == "create_tab" else o["tab_id"])


def _precheck_reads_tab(o: dict) -> bool:
    """Does the API pre-check read this op's tab? Only to label steps and check sample references:
    ``set_fields`` of ``steps`` / ``samples``, ``create_tab`` with ``samples``. A title or positions
    write reads nothing, so another writer changing the tab meanwhile cannot make it stale."""
    if o["op"] == "set_fields":
        return "steps" in o["fields"] or "samples" in o["fields"]
    return o["op"] == "create_tab" and o["tab"].get("samples") is not None


def doc_stamps(doc: dict | None, ops: list[dict]) -> dict:
    """What a pre-check read of ``doc`` depended on: the revision stamp of every tab whose content
    the pre-check read for ``ops``."""
    return {k: _tab_stamp(doc, *k) for k in {patch_op_tab_key(o) for o in ops if _precheck_reads_tab(o)}}


def _live_ledger(raw: Any, now: str) -> dict:
    """The op ledger without entries older than 24 hours (a damaged entry is dropped)."""
    if not isinstance(raw, dict):
        return {}
    limit = _parse_iso(now) - timedelta(hours=_LEDGER_HOURS)
    out = {}
    for k, v in raw.items():
        try:
            if isinstance(v, dict) and v.get("o") in ("applied", "conflict") and _parse_iso(v["at"]) >= limit:
                out[k] = v
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _apply_patch_op(doc: dict, o: dict, conflicted: set, now: str) -> tuple[dict, bool]:
    """Judge and apply one op on ``doc`` (in place). Returns ``(outcome, changed)``; raises
    ``GraphDocError`` for a deterministic rejection."""
    from topdown_agent.runtime.graph_doc import GraphDocError, _canon, is_closed

    kind, panel = o["op"], o["panel"]
    tabs = doc.setdefault("tabs", [])

    def find(tab_id: str) -> dict | None:
        return next((t for t in tabs if isinstance(t, dict) and t.get("panel") == panel
                     and t.get("tab_id") == tab_id), None)

    def conflict(reason: str, key: tuple, **extra: Any) -> tuple[dict, bool]:
        conflicted.add(key)
        return {"o": "conflict", "reason": reason, **extra}, False

    done: tuple[dict, bool] = ({"o": "applied"}, False)

    if kind == "create_tab":
        tab = copy.deepcopy(o["tab"])
        tab["panel"] = panel
        for k in ("rev", "group_rev", "closed_at"):
            tab.pop(k, None)
        key = (panel, tab["tab_id"])
        if key in conflicted:
            return conflict("after_conflict", key)
        if find(tab["tab_id"]) is not None:
            return conflict("exists", key)
        tabs.append(tab)
        return {"o": "applied"}, True

    tab_id = o["tab_id"]
    key = (panel, tab_id)
    tab = find(tab_id)
    if kind == "close":
        if tab is None or is_closed(tab):
            return done
        tab["closed_at"] = now
        tab["updated_at"] = now
        return {"o": "applied"}, True
    if kind == "reopen":
        if tab is None or not is_closed(tab):
            return done
        tab.pop("closed_at", None)
        tab["updated_at"] = now
        return {"o": "applied"}, True

    if tab is None:
        raise GraphDocError(f"no tab {tab_id!r} in panel {panel!r}", code="TAB_MISSING")
    if key in conflicted:
        return conflict("after_conflict", key)
    if is_closed(tab):
        return conflict("tab_closed", key)

    if kind == "set_fields":
        groups = sorted({GROUP_OF[k] for k in o["fields"]})
        if _CHECK_PREMISE:
            rev_of = tab.get("group_rev") if isinstance(tab.get("group_rev"), dict) else {}
            hit = [g for g in groups if as_int(rev_of.get(g)) > o["base_rev"]]
            # N1: a base the tab never had (rev behind it) or a tab deleted and made again: stale writer
            if "rev" in tab and o["base_rev"] > as_int(tab["rev"]):      # (a tab made by this request has none yet)
                return conflict("group_changed", key, groups=groups)
            if o.get("base_epoch") is not None and tab.get("epoch") not in (None, o["base_epoch"]):
                return conflict("tab_recreated", key, groups=groups)
            if hit:
                return conflict("group_changed", key, groups=hit)
        before = _canon({k: tab.get(k) for k in o["fields"]})
        tab.update(copy.deepcopy(o["fields"]))
        if _canon({k: tab.get(k) for k in o["fields"]}) == before:
            return done
        tab["updated_at"] = now
        return {"o": "applied"}, True

    # Only exclude from the run the caller saw.
    ref = tab.get("samples") if isinstance(tab.get("samples"), dict) else None
    run = o["run"]
    if ref is None or ref.get("manifest_id") != run.get("manifest_id") or ref.get("version") != run.get("version"):
        return conflict("run_changed", key)
    excluded = list(ref.get("excluded") or [])
    known = {e.casefold() for e in excluded if isinstance(e, str)}
    for key_ in o["samples"]:
        if key_.casefold() not in known:
            excluded.append(key_)
            known.add(key_.casefold())
    if excluded == (ref.get("excluded") or []):
        return done
    tab["samples"] = {**ref, "excluded": excluded}
    tab["updated_at"] = now
    return {"o": "applied"}, True

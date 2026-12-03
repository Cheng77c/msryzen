"""Compare tabs (or nodes) of one conversation: ``GET /dag-compare`` (P4-B1, design 3).

What it gives, and what it refuses to give:

* **metrics** — result counts normalised to one definition each (tool.yaml ``compare.metrics``,
  a new tool declares its rows). A difference is given only when every member's number has the
  same basis: same scope, same cut (FDR / E-value), same method, a fact read in full, a fact
  whose products are still as they were. Otherwise the numbers stand side by side with
  ``comparable: false`` and the reasons, and no difference.
* **params_diff** — the parameters each run was actually executed with (the execution
  record's ``params_effective``, else the plan's ``param_record.effective``); resource
  parameters and per-node output paths are listed under ``ignored_params``, not dropped.
  Unknown is ``None`` + ``PARAMS_UNKNOWN``, never "same".
* **overlap** — how many identifications two members share, by a key per product type
  (tool.yaml ``compare.overlap``). Counts must add up: shared + only-one = that member's total,
  and the total is the member's metric. If they do not (or the table is too big to read: more than
  ``OVERLAP_ROW_CAP`` rows) the item is ``complete: false`` and carries no counts.

A step run per sample (``step[shard]`` nodes) is compared by the run's ``facts_batch.json`` total;
without that file it is not compared (``SHARDED_NO_BATCH``). A member without a step the others
share gets a ``STEP_MISSING`` cell. A parameter a binding filled from upstream is in ``input_diff``,
not ``params_diff``. With ``write``, products are also re-hashed against the run's manifest.

A step that reused an earlier run (an alias node, or a step a scoped run pinned) is read
through its origin (``node_origin``): its facts, products and identity are the origin's.

``compare.json`` / ``compare.md`` are written under the baseline's run-group directory,
``<group>/.run/compare/<compare_id>/`` (a place session deletion already covers). One bad
step, fact or table is a warning and a ``null``, never a failure of the whole comparison.
All disk reads run in threads (the API event loop is watched by blockbuster).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from topdown_agent import path_bounds
from topdown_agent.runtime import compare_io, param_record, run_io, run_records
from topdown_agent.runtime import identity as identity_mod
from topdown_agent.runtime.node_origin import execution_facts, resolve_origin_safe
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

SCHEMA = 1
MIN_MEMBERS, MAX_MEMBERS = 2, 6
#: A table with more rows than this is not read for overlap (OVERLAP_TOO_LARGE).
OVERLAP_ROW_CAP = 500_000
COMPARE_SUBDIR = "compare"
#: With ``write`` the products are re-hashed against the run's manifest (design 3.4); a node whose
#: recorded products are bigger than this is checked by stat only.
DIGEST_BYTES_CAP = 256 * 1024 * 1024
_PANELS = ("top-down", "bottom-up")


class CompareError(Exception):
    """A request the comparison cannot be made for (carries the HTTP status and a code)."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# ── what is compared ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Metric:
    """One row of a tool.yaml ``compare.metrics``."""
    metric: str            # normalised name
    level: str
    fact: str              # key in the node's facts
    value: str             # key in that fact holding the number
    definition: str
    scopes: tuple[str, ...] | None = None   # which fact scope this row is the metric of


# ── members ─────────────────────────────────────────────────────────────────

@dataclass
class _Ref:
    label: str
    tool: str | None
    node: Any = None                   # the node the member's step is
    via: str = "own"                   # own | alias | pinned | latest
    status: str = "NOT_RUN"
    origin: Any = None                 # NodeFact | None
    facts: dict | None = None
    identity: dict | None = None
    params: dict | None = None
    params_source: str | None = None
    stale: list[str] = field(default_factory=list)
    error: str | None = None
    shards: list["_Ref"] = field(default_factory=list)   # a step run per sample: its shard refs
    batch: dict | None = None                             # that step's entry of facts_batch.json
    via_reuse: bool = False                               # the shards are those a run reused

    @property
    def params_node(self) -> Any:
        """The node whose record explains ``params``: the origin, or a sharded step's first shard's."""
        return self.origin or next((x.origin for x in self.shards if x.origin is not None), None)


@dataclass
class _Member:
    key: str
    title: str = ""
    tab: dict | None = None
    run: dict | None = None
    group_dir: Path | None = None
    steps: dict[str, _Ref] = field(default_factory=dict)
    dataset: dict | None = None
    raw_digest: str | None = None
    plans: dict[str, dict] = field(default_factory=dict)   # job_group_id -> frozen plan
    pinned_by: dict[str, str] = field(default_factory=dict)  # step id -> time of the run whose pin it holds
    batch: dict | None = None            # the chosen run's facts_batch.json (P4-A2): totals, completeness, exclusions


def _scrub(value: Any) -> Any:
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {str(k): _scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_scrub(v) for v in value]
    return value


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data (no NaN, no objects): what a file and the API both carry."""
    return json.loads(json.dumps(_scrub(value), default=str, allow_nan=False))


def _label(node: Any) -> str | None:
    v = (getattr(node, "metadata", None) or {}).get("workflow_step_id")
    return v if isinstance(v, str) and v else None


def _by_label(nodes: Iterable[Any]) -> dict[str, Any]:
    """The newest node of each step label (a retry's older one does not count)."""
    out: dict[str, Any] = {}
    for n in sorted(nodes, key=lambda n: (str(getattr(n, "submitted_at", "") or ""), n.node_id)):
        lab = _label(n)
        if lab:
            out[lab] = n
    return out


async def _plan_of(store: Any, member: _Member, group: str | None) -> dict:
    if not group:
        return {}
    if group not in member.plans:
        plan: dict = {}
        try:
            row = await store.get_run(job_group_id=group)
            plan = await store.get_run_plan(row["run_id"]) if row else {}
        except Exception:  # noqa: BLE001 - a plan that cannot be read is an unknown, not a failure
            logger.warning("compare: plan of %s unreadable", group, exc_info=True)
        member.plans[group] = plan
    return member.plans[group]


async def _fill_reused_shards(store: Any, member: _Member, sid: str, entry: dict, row_time: str,
                              only_missing: bool) -> None:
    """A per-sample step the run reused: one bare ref holding the shard nodes it reused. The
    shards only describe it (basis, parameters, status); the totals come from facts_batch.json,
    which reads the same shards through the run's own record. Never the first shard alone."""
    have = member.steps.get(sid)
    own = [r for k, r in member.steps.items() if k.startswith(f"{sid}[") and r.node is not None]
    if own and (only_missing or max(str(getattr(r.node, "submitted_at", "") or "") for r in own) >= row_time):
        return                                  # the tab's own shards (still `sid[shard]` entries) are as new
    if have is not None and (have.node is not None or have.shards):
        if only_missing:
            return
        held = member.pinned_by.get(sid)
        if held is not None and held >= row_time:
            return
    ref = _Ref(sid, None, via="latest" if entry.get("source") == "latest" else "pinned", via_reuse=True)
    for shard, e in sorted(entry["shards"].items()):
        node = await store.get_node(str(e.get("node_id"))) if isinstance(e, dict) and e.get("node_id") else None
        if node is not None:
            ref.tool = ref.tool or node.tool
            ref.shards.append(_Ref(f"{sid}[{shard}]", node.tool, node, via=ref.via))
    if not ref.shards:                          # every source is gone: P4-A2 says origin_missing too
        ref.tool, ref.status, ref.error = (have.tool if have else None), "ORIGIN_MISSING", "ORIGIN_MISSING"
    member.steps[sid] = ref
    member.pinned_by[sid] = row_time


async def _fill_reused(store: Any, member: _Member, group: str, row_time: str,
                       only_missing: bool) -> None:
    """Steps the run reused without a node of its own (``plan.reused``: pinned or latest)."""
    plan = await _plan_of(store, member, group)
    reused = plan.get("reused")
    if not isinstance(reused, dict):
        return
    for sid, entry in reused.items():
        if isinstance(entry, dict) and isinstance(entry.get("shards"), dict) and entry["shards"]:
            await _fill_reused_shards(store, member, str(sid), entry, row_time, only_missing)
            continue
        node_id = entry.get("node_id") if isinstance(entry, dict) else None
        if not node_id:
            continue
        have = member.steps.get(str(sid))
        if have is not None and have.node is not None:
            if only_missing:
                continue
            held = member.pinned_by.get(str(sid))
            if held is not None:
                if held >= row_time:               # a pin of a newer (or the same) run holds
                    continue
            elif str(getattr(have.node, "submitted_at", "") or "") >= row_time:
                continue
        node = await store.get_node(str(node_id))
        if node is None:
            continue
        source = entry.get("source") if entry.get("source") in ("pinned", "latest") else "pinned"
        member.steps[str(sid)] = _Ref(str(sid), node.tool, node, via=source)
        member.pinned_by[str(sid)] = row_time


def _dataset_from_batch(m: _Member) -> None:
    """The manifest and what was left out, as P4-A2 settled it (facts_batch.json)."""
    bds = (m.batch or {}).get("dataset")
    if isinstance(bds, dict):
        m.dataset = {"manifest_id": bds.get("manifest_id"), "version": bds.get("version"),
                     "excluded": sorted(str(x) for x in (bds.get("excluded") or ()))}


async def _beside_members(members: list[_Member], ws_root: Path | None = None) -> None:
    """A run whose sources are all gone has no node to find its folder by: it sits beside the
    other members' run folders (one output root)."""
    from topdown_agent.runtime.facts_batch import _find_group_dir

    for m in members:
        group = (m.run or {}).get("job_group_id")
        for o in members:
            if m.group_dir is not None or not group or o.group_dir is None:
                continue
            m.group_dir = await asyncio.to_thread(
                beneath_io.call_with_anchor, ws_root, _find_group_dir, str(o.group_dir.parent), group,
                workspace_root=ws_root)
            if m.group_dir is not None:
                m.batch = await asyncio.to_thread(
                    beneath_io.call_with_anchor, ws_root, _read_json, m.group_dir,
                    f"{run_records.RUN_SUBDIR}/facts_batch.json")
                _dataset_from_batch(m)


async def _reused_group_dir(
    store: Any, member: _Member, group: str, ws_root: Path | None = None,
) -> Path | None:
    """The folder of a run that has no node of its own: it sits beside the run folders of the
    nodes it reused (one output root holds them all)."""
    from topdown_agent.runtime.facts_batch import _find_group_dir

    reused = (await _plan_of(store, member, group)).get("reused")
    for entry in (reused.values() if isinstance(reused, dict) else ()):
        if not isinstance(entry, dict):
            continue
        ids = [entry.get("node_id"), *((e or {}).get("node_id") for e in (entry.get("shards") or {}).values()
                                       if isinstance(e, dict))]
        for nid in filter(None, ids):
            node = await store.get_node(str(nid))
            if node is not None and node.output_dir:
                found = await asyncio.to_thread(
                    beneath_io.call_with_anchor, ws_root, _find_group_dir,
                    str(Path(node.output_dir).parent.parent), group, workspace_root=ws_root)
                if found is not None:
                    return found
    return None


async def _load_tab_member(
    store: Any, thread_id: str, tab: dict, group: str | None, *, ws_root: Path | None = None,
) -> _Member:
    tab_id, panel = str(tab.get("tab_id")), str(tab.get("panel") or "")
    m = _Member(key=tab_id, title=str(tab.get("title") or ""), tab=tab)
    for s in tab.get("steps") or ():
        if isinstance(s, dict) and s.get("step_id"):
            m.steps[str(s["step_id"])] = _Ref(str(s["step_id"]), s.get("tool"))
    runs = await store.list_tab_runs(thread_id=thread_id, panel=panel, tab_id=tab_id, limit=20)
    if group:
        row = await store.get_tab_run_by_group(group)
        if row is None or row.get("thread_id") != thread_id or row.get("tab_id") != tab_id:
            raise CompareError(400, "RUN_NOT_OF_TAB", f"run {group} is not a run of tab {tab_id}")
        nodes = await store.list_nodes_by_job_group(group)
        for lab, n in _by_label(nodes).items():
            m.steps[lab] = _Ref(lab, n.tool, n)
        await _fill_reused(store, m, group, "", only_missing=True)
        chosen = group
    else:
        # the live view: each step's newest node (as /dag-tab-status), a step a later run only
        # pinned is that pinned node
        for n in await store.list_latest_nodes_by_tab(thread_id=thread_id, tab_id=tab_id, panel=panel):
            lab = _label(n)
            if lab:
                m.steps[lab] = _Ref(lab, n.tool, n)
        for row in runs:
            await _fill_reused(store, m, row["job_group_id"], str(row.get("submitted_at") or ""),
                               only_missing=False)
        chosen = runs[0]["job_group_id"] if runs else None
    if chosen:
        # where the files go and where the run's facts_batch.json is: the directory of a node this
        # run made itself, else (a run that reused everything) the run's folder beside its sources'
        nodes = await store.list_nodes_by_job_group(chosen)
        d = next((n.output_dir for n in nodes if getattr(n, "output_dir", None)), None)
        m.group_dir = Path(d).parent if d else await _reused_group_dir(store, m, chosen, ws_root=ws_root)
        if m.group_dir is not None:
            m.batch = await asyncio.to_thread(
                beneath_io.call_with_anchor, ws_root, _read_json, m.group_dir,
                f"{run_records.RUN_SUBDIR}/facts_batch.json")
        run_row = await store.get_run(job_group_id=chosen)
        if run_row:
            m.run = {"job_group_id": chosen, "state": run_row.get("state"),
                     "submitted_at": run_row.get("submitted_at")}
            try:
                samples = (await _plan_of(store, m, chosen)).get("samples")
                if isinstance(samples, dict):      # no batch file: which samples were left out is unknown
                    m.dataset = {"manifest_id": samples.get("manifest_id"), "version": samples.get("version"),
                                 "excluded": None}
                _dataset_from_batch(m)
            except Exception:  # noqa: BLE001
                m.dataset = None
    _group_shards(m)
    raw = [str(p).replace("\\", "/") for p in (tab.get("raw_paths") or ()) if isinstance(p, str)]
    if raw:
        m.raw_digest = hashlib.sha256("\n".join(sorted(raw)).encode()).hexdigest()[:16]
    return m


def _group_shards(m: _Member) -> None:
    """A step run per sample has nodes labelled ``step[shard]`` and the tab's bare ``step``
    has none of its own: the bare step becomes one ref holding its shards (compared by the
    run's batch total, not shard by shard). A step that also has a node of its own stays."""
    for lab in [k for k in m.steps if "[" in k]:
        base = lab.partition("[")[0]
        bare = m.steps.get(base)
        if bare is not None and bare.node is not None:
            continue
        shard = m.steps.pop(lab)
        if bare is None:
            bare = m.steps[base] = _Ref(base, shard.tool)
        bare.tool = bare.tool or shard.tool
        if not bare.via_reuse:                       # a step reused whole keeps the shards it reused
            bare.shards.append(shard)


async def _load_node_member(store: Any, thread_id: str, node_id: str) -> _Member:
    node = await store.get_node(node_id)
    if node is None:
        raise CompareError(404, "NODE_NOT_FOUND", f"node {node_id} not found")
    if await store.get_root_thread(node.root_id) != thread_id:
        raise CompareError(404, "NODE_NOT_FOUND", f"node {node_id} is not of conversation {thread_id}")
    m = _Member(key=node_id, title=str(node.tool or ""))
    m.steps[str(node.tool)] = _Ref(str(node.tool), node.tool, node)
    if node.output_dir:
        m.group_dir = Path(node.output_dir).parent
    return m


# ── reading one step ────────────────────────────────────────────────────────

def _read_json(root: Path, rel: str) -> dict | None:
    return run_io.read_json_beneath(root, rel)


def _stale_reasons(facts: dict, *, node_dir: str | None = None) -> list[str]:
    """Facts whose source files are no longer as they were when read (size / mtime)."""
    out: list[str] = []
    roots = (node_dir, Path(node_dir).parent) if node_dir else ()
    for name, fact in facts.items():
        files = ((fact.get("source") or {}).get("files") if isinstance(fact, dict) else None) or ()
        for f in files:
            if not isinstance(f, dict) or "size" not in f:
                continue                      # no stat at read time: nothing to compare with
            try:
                root, rel = run_io.beneath_loc(str(f["path"]), roots)
                st = beneath_io.stat_beneath(root, rel)
            except (OSError, beneath_io.BeneathPathError):
                out.append(f"{name}:missing:{Path(str(f['path'])).name}")
                continue
            if st.st_size != f["size"] or st.st_mtime_ns != f.get("mtime_ns", st.st_mtime_ns):
                out.append(f"{name}:changed:{Path(str(f['path'])).name}")
    return out


def _disk_facts_and_stale(node_dir: str | None, db_facts: dict | None) -> tuple[dict | None, list[str]]:
    facts = db_facts
    if facts is None and node_dir:
        facts = _read_json(Path(node_dir), f"{run_records.RUN_SUBDIR}/facts.json")
    return facts, (_stale_reasons(facts, node_dir=node_dir) if facts else [])


def _manifest_stale(node_dir: str | None, rel: Any, *, workspace_root: Path | None = None) -> list[str]:
    """``["manifest:changed"]`` when a product no longer has the digest the run recorded at its
    close (a product no fact reads included). Sync."""
    manifest = (
        run_records.read_manifest(node_dir, rel, workspace_root=workspace_root)
        if node_dir and isinstance(rel, str) else None
    )
    if manifest is None:
        return []
    total = sum(int(e.get("size") or 0) for e in manifest.get("outputs") or () if e.get("sha256"))
    if total > DIGEST_BYTES_CAP or identity_mod.outputs_match_manifest(
        manifest, roots=(node_dir,), workspace_root=workspace_root,
    ):
        return []
    return ["manifest:changed"]


async def _describe(
    store: Any, ref: _Ref, verify: bool = False, *, ws_root: Path | None = None,
) -> None:
    """Fill ``ref`` from its origin node. Any failure is ``ref.error``, not an exception."""
    if ref.node is None:
        return
    try:
        ref.status = str(ref.node.status)
        origin = await resolve_origin_safe(store, ref.node)
        if ref.via in ("own", "alias"):
            ref.via = origin.via
        ref.origin = origin.node
        if origin.node is None:
            ref.error = "ORIGIN_MISSING"
            return
        on = origin.node
        ref.facts, ref.stale = await asyncio.to_thread(
            beneath_io.call_with_anchor, ws_root, _disk_facts_and_stale, on.output_dir, execution_facts(on))
        try:
            ref.identity = await store.get_node_identity(on.node_id)
        except Exception:  # noqa: BLE001 - identity unknown, never "same"
            ref.identity = None
        meta = on.metadata or {}
        execution = meta.get("execution") if isinstance(meta.get("execution"), dict) else {}
        if verify:
            ref.stale += await asyncio.to_thread(
                beneath_io.call_with_anchor, ws_root, _manifest_stale, on.output_dir, execution.get("manifest"),
                workspace_root=ws_root)
        if isinstance(execution.get("params_effective"), dict):
            ref.params, ref.params_source = dict(execution["params_effective"]), "params_effective"
        elif isinstance((meta.get("param_record") or {}).get("effective"), dict):
            ref.params, ref.params_source = dict(meta["param_record"]["effective"]), "param_record"
    except Exception as exc:  # noqa: BLE001 - one unreadable step must not fail the comparison
        logger.warning("compare: step %s unreadable", ref.label, exc_info=True)
        ref.error = f"STEP_UNREADABLE:{type(exc).__name__}"


async def _describe_sharded(
    store: Any, member: _Member, ref: _Ref, verify: bool, *, ws_root: Path | None = None,
) -> None:
    """A step run per sample: every shard is read; its status is the worst of theirs, its
    parameters the first shard's, and the run's facts_batch.json (P4-A2) gives the totals."""
    for sh in ref.shards:
        await _describe(store, sh, verify, ws_root=ws_root)
    ref.shards.sort(key=lambda r: r.label)
    bad = next((r.status for r in ref.shards if r.status != "COMPLETED"), None)
    ref.status = bad or "COMPLETED"
    first = next((r for r in ref.shards if r.params is not None), None)
    if first is not None:
        ref.params, ref.params_source = first.params, first.params_source
    ref.stale = [x for r in ref.shards for x in r.stale]
    steps = (member.batch or {}).get("steps")
    if isinstance(steps, list):
        ref.batch = next((e for e in steps if isinstance(e, dict) and e.get("step_id") == ref.label), None)


# ── alignment ───────────────────────────────────────────────────────────────

def _align(base: _Member, others: list[_Member]) -> tuple[list[tuple[str, dict[str, _Ref]]], list[dict]]:
    """``[(align_key, {member key: ref})]`` for the baseline's steps with a counterpart.

    A pair is a step with the same id and tool; failing that, the one step of that tool each
    side has left. Everything else is reported (STEP_UNMATCHED), never guessed."""
    matched: dict[str, dict[str, _Ref]] = {lab: {base.key: r} for lab, r in base.steps.items()}
    warnings: list[dict] = []
    for m in others:
        pair: dict[str, _Ref] = {}
        for lab, r in base.steps.items():
            o = m.steps.get(lab)
            if o is not None and o.tool == r.tool:
                pair[lab] = o
        used = {o.label for o in pair.values()}
        free_b = [r for lab, r in base.steps.items() if lab not in pair]
        free_o = [r for lab, r in m.steps.items() if lab not in used]
        for r in free_b:
            cb = [x for x in free_b if x.tool == r.tool]
            co = [x for x in free_o if x.tool == r.tool]
            if len(cb) == 1 and len(co) == 1:
                pair[r.label] = co[0]
                used.add(co[0].label)
        for lab in m.steps:
            if lab not in used:
                warnings.append({"code": "STEP_UNMATCHED",
                                 "message": f"step {lab} of {m.key} has no counterpart in {base.key}"})
        for lab, o in pair.items():
            matched[lab][m.key] = o
    out = []
    for lab, per in matched.items():
        if len(per) > 1:
            out.append((lab, per))
        else:
            warnings.append({"code": "STEP_UNMATCHED",
                             "message": f"step {lab} of {base.key} has no counterpart in the other members"})
    return out, warnings


# ── metrics ─────────────────────────────────────────────────────────────────

def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


_BASIS_KEYS = ("scope", "method", "column", "decoy_status", "decoy_tag_source", "basis")


def _cell(ref: _Ref | None, row: Metric) -> dict:
    if ref is None:
        return {"value": None, "reason": "STEP_MISSING"}
    if ref.error:
        return {"value": None, "reason": ref.error.split(":")[0]}
    if ref.shards:
        return _sharded_cell(ref, row)
    if ref.node is None:
        return {"value": None, "reason": "STEP_NOT_RUN"}
    if ref.status != "COMPLETED":
        return {"value": None, "reason": "STEP_NOT_COMPLETED"}
    if ref.facts is None:
        return {"value": None, "reason": "NO_FACTS"}
    fact = ref.facts.get(row.fact)
    value = fact.get(row.value) if isinstance(fact, dict) else None
    if not _number(value):
        return {"value": None, "reason": "FACT_ABSENT"}
    cov = fact.get("coverage") if isinstance(fact.get("coverage"), dict) else {}
    cut = {k: fact[k] for k in ("fdr", "evalue", "q_threshold") if k in fact}
    # a fact's own files (size / mtime), or the run's manifest digests (any product)
    stale = [s for s in ref.stale if s.startswith(f"{row.fact}:") or s.startswith("manifest:")]
    return {"value": value, "cut": cut or None, **{k: fact.get(k) for k in _BASIS_KEYS},
            "coverage": {"complete": cov.get("complete"), "why": cov.get("why")},
            "facts_stale": bool(stale)}


def _sharded_cell(ref: _Ref, row: Metric) -> dict:
    """A step run per sample: the run's batch total (facts_batch.json), on the basis its
    shards agree on. No batch, or shards that do not agree, gives no number."""
    if ref.status != "COMPLETED":
        return {"value": None, "reason": "STEP_NOT_COMPLETED"}
    cells = [_cell(sh, row) for sh in ref.shards]
    gap = next((c for c in cells if c.get("value") is None), None)
    if gap is not None:
        return {"value": None, "reason": gap["reason"]}
    lead = cells[0]
    meta = lambda c: json.dumps({k: c.get(k) for k in (*_BASIS_KEYS, "cut")}, sort_keys=True)  # noqa: E731
    if any(meta(c) != meta(lead) for c in cells):
        return {"value": None, "reason": "SHARDS_DIFFER"}
    fact = ((ref.batch or {}).get("facts") or {}).get(row.fact)
    total = ((fact or {}).get("additive") or {}).get(row.value)
    if not _number(total):
        return {"value": None, "reason": "SHARDED_NO_BATCH"}
    complete = bool(fact.get("complete"))                  # as P4-A2 judged it, not recounted here
    return {**lead, "value": total, "shards": fact.get("shards_counted"),
            "excluded": sorted(str(x) for x in ref.batch.get("excluded") or ()),
            "coverage": {"complete": complete, "why": None if complete else "batch"},
            "facts_stale": any(c["facts_stale"] for c in cells)}


def _comparable(cells: dict[str, dict]) -> list[str]:
    """Why these numbers may not be subtracted; empty when they may."""
    reasons: list[str] = []
    live = [c for c in cells.values() if c.get("value") is not None]
    if len(live) < len(cells):
        reasons.append("MEMBER_WITHOUT_VALUE")
    for name, code in (("scope", "SCOPE_DIFFERS"), ("cut", "CUT_DIFFERS"),
                       ("method", "METHOD_DIFFERS"), ("column", "COLUMN_DIFFERS"),
                       ("decoy_status", "DECOY_STATUS_DIFFERS"),
                       ("decoy_tag_source", "DECOY_TAG_SOURCE_DIFFERS"), ("basis", "BASIS_DIFFERS"),
                       ("excluded", "SAMPLES_DIFFER")):
        # a sharded cell has the samples it left out, a plain one does not: compare only where both do
        if len({json.dumps(c.get(name), sort_keys=True) for c in live if name != "excluded" or name in c}) > 1:
            reasons.append(code)
    if any(c["coverage"]["complete"] is False for c in live):
        reasons.append("COVERAGE_PARTIAL")
    elif any(c["coverage"]["complete"] is not True for c in live):
        reasons.append("COVERAGE_UNKNOWN")
    if any(c["facts_stale"] for c in live):
        reasons.append("FACTS_STALE")
    return reasons


def _metrics_for(align_key: str, per: dict[str, _Ref], base_key: str, tool: str | None
                 ) -> tuple[list[dict], list[dict]]:
    out, warnings = [], []
    for raw in compare_io.declared_compare(tool).get("metrics") or ():
        row = Metric(**{**raw, "scopes": tuple(raw["scopes"]) if raw.get("scopes") else None})
        cells = {k: _cell(r, row) for k, r in per.items()}
        # a fact the tool wrote for none of the members is not this metric's business
        if all(c["value"] is None and c["reason"] in ("FACT_ABSENT", "NO_FACTS", "STEP_NOT_RUN",
                                                       "STEP_MISSING", "SHARDED_NO_BATCH")
               for c in cells.values()):
            continue
        # a TopPIC fact is the FDR metric or the E-value one by what its table says; the lead
        # is the baseline's (else the first) number, a member that differs is SCOPE_DIFFERS
        lead = next((cells[k] for k in (base_key, *cells) if cells[k].get("value") is not None), None)
        if row.scopes and (lead is None or lead.get("scope") not in row.scopes):
            continue
        reasons = _comparable(cells)
        entry: dict[str, Any] = {
            "metric": row.metric, "level": row.level, "definition": row.definition,
            "step": align_key, "tool": tool, "comparable": not reasons,
            "per_member": cells, "delta_vs_baseline": None}
        if reasons:
            entry["reasons"] = reasons
        else:
            base = cells[base_key]["value"]
            entry["delta_vs_baseline"] = {k: c["value"] - base for k, c in cells.items() if k != base_key}
        if "COVERAGE_PARTIAL" in reasons:
            warnings.append({"code": "FACT_COVERAGE_PARTIAL",
                             "message": f"{row.metric} of step {align_key}: a fact was not read in full"})
        if "FACTS_STALE" in reasons:
            warnings.append({"code": "FACTS_STALE",
                             "message": f"{row.metric} of step {align_key}: a product changed after its fact was read"})
        out.append(entry)
    return out, warnings


# ── parameters ──────────────────────────────────────────────────────────────

_MISSING = object()


def _under(value: Any, directory: str | None) -> bool:
    """``value`` is a path inside ``directory`` (each node's own output directory differs by design)."""
    if not directory or not isinstance(value, str):
        return False
    return path_bounds.str_within(directory, value)


def _label_by(member: _Member, ref: _Ref, param: str) -> str | None:
    """Who set ``param`` of this run: the plan's label (user / agent / template), a system
    override of the execution, else ``default`` (the graph did not set it)."""
    group = getattr(ref.params_node, "job_group_id", None)
    step = ref.label.partition("[")[0]
    by = ((((member.plans.get(group or "") or {}).get("params") or {}).get("steps") or {})
          .get(step, {}).get("by") or {})
    if isinstance(by, dict) and by.get(param):
        return str(by[param])
    for o in reversed(((getattr(ref.params_node, "metadata", None) or {}).get("param_record") or {}).get("overrides") or ()):
        if isinstance(o, dict) and o.get("k") == param and o.get("by"):
            return str(o["by"])
    return "default"


def _recorded(ref: _Ref, reason: str) -> set[str]:
    """Parameters the node's record says were set for ``reason`` (RESOURCE_CAP, BOUND_INPUT)."""
    rec = (getattr(ref.params_node, "metadata", None) or {}).get("param_record") or {}
    return {str(o.get("k")) for o in rec.get("overrides") or ()
            if isinstance(o, dict) and o.get("reason") == reason}


def _explicit(member: _Member, ref: _Ref) -> set[str]:
    """Parameters the graph set on purpose (a user, the agent or a template named them)."""
    group = getattr(ref.params_node, "job_group_id", None)
    step = ref.label.partition("[")[0]
    by = ((((member.plans.get(group or "") or {}).get("params") or {}).get("steps") or {})
          .get(step, {}).get("by") or {})
    return {str(k) for k, v in by.items() if v in param_record.GRAPH_LABELS} if isinstance(by, dict) else set()


def _params_diff(bm: _Member, b: _Ref, om: _Member, o: _Ref
                 ) -> tuple[list[dict] | None, list[dict], list[dict], str | None]:
    """``(params_diff, ignored_params, input_diff, source)``; the diff is None when either side
    is unknown. A parameter a binding filled with an upstream product (BOUND_INPUT) is an
    input, not a setting: it goes to ``input_diff``, so params_diff holds only what was set."""
    if b.params is None or o.params is None:
        return None, [], [], None
    out, ignored, inputs = [], [], []
    # an input only where each run's own record says a binding filled it; a value one side set
    # (a user's override beats the binding) is a setting, so it is a params_diff entry
    bound = _recorded(b, param_record.BOUND_INPUT) & _recorded(o, param_record.BOUND_INPUT)
    capped = _recorded(b, param_record.RESOURCE_CAP) | _recorded(o, param_record.RESOURCE_CAP)
    for name in sorted({*b.params, *o.params}):
        va, vb = b.params.get(name, _MISSING), o.params.get(name, _MISSING)
        if va is not _MISSING and vb is not _MISSING and param_record.same(va, vb):
            continue
        if va is _MISSING and vb is _MISSING:
            continue
        why = None
        if name in identity_mod.RESOURCE_PARAMS:
            why = "RESOURCE_PARAM"
        elif name in param_record.NOT_IDENTITY:
            why = "NOT_PART_OF_RUN"
        elif name in capped:
            why = param_record.RESOURCE_CAP
        elif (_under(va, getattr(b.params_node, "output_dir", None))
              or _under(vb, getattr(o.params_node, "output_dir", None))):
            why = "OUTPUT_PATH"
        if why:
            ignored.append({"param": name, "why": why})
            continue
        item = {"param": name, "baseline": None if va is _MISSING else va,
                "other": None if vb is _MISSING else vb}
        if name in bound:
            inputs.append(item)
            continue
        out.append({**item, "kind": "added" if va is _MISSING else "removed" if vb is _MISSING else "changed",
                    "by": {"baseline": _label_by(bm, b, name), "other": _label_by(om, o, name)}})
    return out, ignored, inputs, o.params_source if o.params_source == b.params_source else "mixed"


def _missing_ref(label: str) -> _Ref:
    """The cell of a member that has no counterpart of this step (design 3.2: every member has one)."""
    return _Ref(label, None, status="STEP_MISSING", error="STEP_MISSING")


def _step_entry(align_key: str, per: dict[str, _Ref], members: dict[str, _Member],
                base_key: str) -> tuple[dict, list[dict]]:
    base = per[base_key]
    warnings: list[dict] = []
    entry_members = []
    diff: list[dict] = []
    unknown: list[str] = []
    ignored: list[dict] = []
    inputs: list[dict] = []
    drifts: list[dict] = []
    for key, r in per.items():
        on = getattr(r.origin, "node_id", None)
        same_node = key != base_key and on is not None and on == getattr(base.origin, "node_id", None)
        ik = (r.identity or {}).get("key") if isinstance(r.identity, dict) else None
        bk = (base.identity or {}).get("key") if isinstance(base.identity, dict) else None
        same_ident = bool(key != base_key and ik and bk and ik == bk) or same_node
        entry_members.append({
            "tab_id": key, "step_id": r.label, "node_id": getattr(r.node, "node_id", None),
            "origin_node_id": on, "via": r.via, "status": r.status, "identity_key": ik,
            "same_node_as_baseline": None if key == base_key else same_node,
            "same_identity_as_baseline": None if key == base_key else same_ident,
            "facts_stale": bool(r.stale), "stale_reasons": list(r.stale),
            **({"shards": len(r.shards)} if r.shards else {})})
        if key == base_key or r.error == "STEP_MISSING":
            continue
        if r.stale:
            warnings.append({"code": "FACTS_STALE", "message": f"step {align_key}: facts of {key} are stale"})
        if same_node:
            continue                                # the very same node: nothing can differ
        pd, ig, inp, src = _params_diff(members[base_key], base, members[key], r)
        ignored += [{**i, "member": key} for i in ig]
        inputs += [{**i, "member": key} for i in inp]
        if pd is None:
            unknown.append(key)
            warnings.append({"code": "PARAMS_UNKNOWN",
                             "message": f"step {align_key}: the parameters of {key} or the baseline are unknown"})
            continue
        diff += [{**d, "member": key, "source": src} for d in pd]
        if same_ident and pd:
            warnings.append({"code": "IDENTITY_PARAMS_DISAGREE",
                             "message": f"step {align_key}: identical identity but differing parameters in {key}"})
        if not same_ident and base.identity and r.identity:
            explicit = _explicit(members[key], r)
            moved = {i["param"] for i in inp}          # bound upstream paths are not a parameter drift
            drifts += [{**d, "member": key} for d in identity_mod.drift(base.identity, r.identity, explicit)
                       if d.get("param") not in moved]
    if any(r.shards and r.batch is None for r in per.values()):
        warnings.append({"code": "SHARDED_NO_BATCH",
                         "message": f"step {align_key} runs per sample and a member has no facts_batch.json: "
                                    "a per-sample step is compared by its batch total only, so it is not compared"})
    return {"align_key": align_key, "tool": base.tool, "per_member": entry_members,
            "params_diff": None if unknown else diff, "ignored_params": ignored,
            "input_diff": inputs, "drift": drifts}, warnings


# ── the comparison ──────────────────────────────────────────────────────────

def _dataset_check(members: list[_Member]) -> tuple[dict, list[dict]]:
    sets = [m.dataset for m in members]
    if all(s is not None for s in sets) and any(s["excluded"] is None for s in sets):
        # which samples were left out is read only from facts_batch.json; a member without it
        # leaves that open (the manifest alone can still tell two datasets apart)
        if len({(s["manifest_id"], s["version"]) for s in sets}) > 1:
            return ({"same": False, "basis": "manifest", "detail": "样本清单版本不一致"},
                    [{"code": "DATASET_DIFFERS", "message": "样本清单版本不一致"}])
        return ({"same": None, "basis": "manifest", "detail": "排除项未知（缺少 facts_batch.json）"},
                [{"code": "DATASET_UNKNOWN", "message": "a member has no facts_batch.json: the samples it left out are unknown"}])
    if all(s is not None for s in sets):
        same = all(json.dumps(s, sort_keys=True) == json.dumps(sets[0], sort_keys=True) for s in sets)
        basis, detail = "manifest", "样本清单版本与排除项" + ("一致" if same else "不一致")
    elif all(m.raw_digest for m in members):
        same = len({m.raw_digest for m in members}) == 1
        basis, detail = "raw_paths", "原始文件路径集合" + ("一致" if same else "不一致")
    else:
        return ({"same": None, "basis": "unknown", "detail": "没有可比对的数据集记录"},
                [{"code": "DATASET_UNKNOWN", "message": "the members' datasets cannot be compared"}])
    warnings = [] if same else [{"code": "DATASET_DIFFERS", "message": detail}]
    return {"same": same, "basis": basis, "detail": detail}, warnings


def _compare_id(members: list[_Member], aligned: list[tuple[str, dict[str, _Ref]]]) -> str:
    body = [[m.key, (m.run or {}).get("job_group_id"),
             sorted((lab, getattr(per[m.key].origin, "node_id", None) or getattr(per[m.key].node, "node_id", None)
                     or ",".join(sorted(str(getattr(x.node, "node_id", "")) for x in per[m.key].shards)))
                    for lab, per in aligned if m.key in per)] for m in members]
    return "cmp_" + hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


async def _describe_members(
    store: Any, members: list[_Member], verify: bool, ws_root: Path | None,
) -> None:
    """Fill every member's step refs with disk facts, manifest checks, and params."""
    for m in members:
        for ref in m.steps.values():
            if ref.shards:
                await _describe_sharded(store, m, ref, verify, ws_root=ws_root)
            else:
                await _describe(store, ref, verify, ws_root=ws_root)


async def build_compare(store: Any, thread_id: str, *, tab_ids: list[str] | None = None,
                        node_ids: list[str] | None = None, runs: list[str] | None = None,
                        baseline: str | None = None, verify_digests: bool = False) -> tuple[dict, Path | None]:
    """The comparison document and the directory its files belong in (None: no place known).

    Raises ``CompareError`` for a request that cannot be answered."""
    if bool(tab_ids) == bool(node_ids):
        raise CompareError(400, "BAD_MEMBERS", "give either tab_ids or node_ids, not both and not neither")
    keys = list(dict.fromkeys(tab_ids or node_ids or ()))
    if len(keys) != len(tab_ids or node_ids or ()):
        raise CompareError(400, "BAD_MEMBERS", "a member is named twice")
    if not MIN_MEMBERS <= len(keys) <= MAX_MEMBERS:
        raise CompareError(400, "BAD_MEMBERS", f"{MIN_MEMBERS}-{MAX_MEMBERS} members are compared, got {len(keys)}")
    if runs is not None and (not tab_ids or len(runs) != len(keys)):
        raise CompareError(400, "BAD_RUNS", "runs aligns by position with tab_ids")
    ws_root = await run_io.resolve_workspace_root(store, thread_id)
    members: list[_Member] = []
    if tab_ids:
        from topdown_agent.runtime.graph_doc import is_closed

        doc = await store.get_graph_doc(thread_id)
        tabs = {str(t.get("tab_id")): t for t in (doc or {}).get("tabs") or () if isinstance(t, dict)}
        for i, tid in enumerate(keys):
            tab = tabs.get(tid)
            if tab is None:
                raise CompareError(404, "TAB_NOT_FOUND", f"tab {tid} not found in conversation {thread_id}")
            if is_closed(tab):
                raise CompareError(404, "TAB_CLOSED", f"tab {tid} is closed")
            if tab.get("panel") not in _PANELS:
                raise CompareError(400, "BAD_PANEL", f"tab {tid} has no panel")
            members.append(await _load_tab_member(
                store, thread_id, tab, (runs[i] or None) if runs else None, ws_root=ws_root))
    else:
        for nid in keys:
            members.append(await _load_node_member(store, thread_id, nid))
        if len({m.steps[next(iter(m.steps))].tool for m in members}) != 1:
            raise CompareError(400, "BAD_MEMBERS", "node_ids must all be nodes of one tool")
    await _beside_members(members, ws_root)
    by_key = {m.key: m for m in members}
    base_key = baseline or keys[0]
    if baseline is None and tab_ids:
        # a variant is compared with the tab it was cloned from, when that is a member
        for m in members:
            v = ((m.tab or {}).get("variant_of") or {}).get("tab_id")
            if v in by_key and m.key != v:
                base_key = v
                break
    if base_key not in by_key:
        raise CompareError(400, "BAD_BASELINE", f"baseline {base_key} is not a member")
    base = by_key[base_key]
    others = [m for m in members if m.key != base_key]
    await _describe_members(store, members, verify_digests, ws_root)
    aligned, warnings = _align(base, others)
    aligned = [(lab, {m.key: per.get(m.key) or _missing_ref(lab) for m in members}) for lab, per in aligned]
    steps, metrics, overlap = [], [], []
    for lab, per in aligned:
        entry, w = _step_entry(lab, per, by_key, base_key)
        steps.append(entry)
        warnings += w
        ms, w = _metrics_for(lab, per, base_key, per[base_key].tool)
        metrics += ms
        warnings += w
        ov, w = await compare_io.overlap_for(
            lab, per, base_key, ms, row_cap=OVERLAP_ROW_CAP, workspace_root=ws_root)
        if ov is not None:
            overlap.append(ov)
        warnings += w
    dataset_check, w = _dataset_check(members)
    warnings += w
    doc_out = {
        "schema": SCHEMA, "compare_id": _compare_id(members, aligned), "thread_id": thread_id,
        "baseline": base_key,
        "members": [{"tab_id": m.key, "title": m.title,
                     "variant_of": (m.tab or {}).get("variant_of") or None,
                     "run": m.run, "dataset": m.dataset, "raw_paths_digest": m.raw_digest}
                    for m in members],
        "dataset_check": dataset_check, "steps": steps, "metrics": metrics, "overlap": overlap,
        "warnings": _dedupe(warnings)}
    return _plain(doc_out), base.group_dir


def _dedupe(warnings: list[dict]) -> list[dict]:
    seen, out = set(), []
    for w in warnings:
        k = (w["code"], w["message"])
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


# ── files ───────────────────────────────────────────────────────────────────

render_md = compare_io.render_md


def write_files(doc: dict, group_dir: Path) -> dict[str, str]:
    """``compare.json`` and ``compare.md`` under ``<group_dir>/.run/compare/<id>/``. Sync."""
    return compare_io.write_files(
        doc, group_dir, compare_subdir=COMPARE_SUBDIR, render_fn=render_md,
    )


async def compare(store: Any, thread_id: str, *, write: bool = True, **kw: Any) -> dict:
    """``build_compare`` and, with ``write``, the two files; the document carries ``files``."""
    doc, group_dir = await build_compare(store, thread_id, verify_digests=write, **kw)
    files = None
    if write:
        if group_dir is None:
            doc["warnings"].append({"code": "COMPARE_FILE_NOT_WRITTEN",
                                    "message": "the baseline has no run directory to keep the files in"})
        else:
            ws_root = await run_io.resolve_workspace_root(store, thread_id)
            try:
                files = await asyncio.to_thread(beneath_io.call_with_anchor, ws_root, write_files, doc, group_dir)
            except Exception as exc:  # noqa: BLE001 - the answer does not depend on its copy
                logger.warning("compare files not written under %s", group_dir, exc_info=True)
                doc["warnings"].append({"code": "COMPARE_FILE_NOT_WRITTEN",
                                        "message": f"could not write the files ({type(exc).__name__})"})
    return {**doc, "files": files}


async def write_for_variant(store: Any, thread_id: str, tab_id: str) -> dict | None:
    """After a variant tab's run ended: compare it with the tab it was cloned from, when that
    one has a finished run. Returns the answer, or None when there is nothing to compare.
    Never raises: the comparison is an addition to the run, not a condition of it."""
    try:
        from topdown_agent.runtime import deletion_gate

        deletion_gate.ensure_not_deleting(thread_id)
        doc = await store.get_graph_doc(thread_id)
        tabs = {str(t.get("tab_id")): t for t in (doc or {}).get("tabs") or () if isinstance(t, dict)}
        parent = ((tabs.get(tab_id) or {}).get("variant_of") or {}).get("tab_id")
        if not parent or parent not in tabs or tab_id not in tabs:
            return None
        row = await store.list_tab_runs(
            thread_id=thread_id, panel=str(tabs[parent].get("panel")), tab_id=str(parent), limit=20)
        if not any(r.get("aggregate_status") == "COMPLETED" for r in row):
            return None
        return await compare(store, thread_id, tab_ids=[parent, tab_id], baseline=parent, write=True)
    except Exception:  # noqa: BLE001
        logger.warning("variant compare for %s not written", tab_id, exc_info=True)
        return None

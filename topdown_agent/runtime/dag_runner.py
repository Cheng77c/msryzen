"""Production DAG runner: execute a WorkflowTemplate via JobManager.

Generalises the hardcoded ``JobManager.submit_pipeline`` pattern to any
``templates/`` YAML template (78 official + future ``templates/custom/``).
Each template step becomes a NodeFact under one ``job_group_id`` so the
existing lineage UI renders the workflow as a tree.

Reuses two helpers ported from ``scripts/e2e/run_subprocess.py``:
- ``_topological_order`` — DAG → linear iteration order
- ``_collect_input_paths`` — resolve a step's input file paths from
  upstream step outputs + template-level dataset inputs

Sequential execution: each step ``await``-s the previous before submitting.
DAG branches are still walked in topological order; we don't parallelise
diamonds yet (78 templates run linearly in practice).
"""
from __future__ import annotations

from topdown_agent.runtime.task_lifecycle import track

import asyncio
import contextlib
import json
import logging
import os
import re
import stat
import uuid
from dataclasses import dataclass, field
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

from topdown_agent.path_bounds import path_key, resolve_within
from topdown_agent.runtime import integrity_marks, param_record, resource_gate, run_io
from topdown_agent.runtime import identity as identity_mod, run_records
from topdown_agent.runtime.run_io import fanout_saw as _fanout_saw
from topdown_agent.runtime.identity import build_identity, same_identity
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.models import InputSpec, InputType, compute_params_fingerprint
from topdown_agent.runtime.run_naming import group_dirname, step_dirname
from topdown_agent.runtime import sample_derive, samples as sample_mod
from topdown_agent.runtime import decision as decision_mod, verify_step as verify_mod
from topdown_agent.runtime.sharding import has_key_prefix, select_shard, shard_key, shard_key_clashes, shard_keys, shard_of
from topdown_agent.service import beneath_io
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs.fields import capable
from topdown_agent.workspace import layout

logger = logging.getLogger(__name__)


# ── Result types ──────────────────────────────────────────────────────────────


# What tools print when an mzML binary array cannot be decoded — OpenMS
# ("zlib::inflate failed"), MaxQuant ("unsupported compression method"),
# MSFragger (MZMLPeaksDecoder stack trace), Sage ("error decoding base64",
# "deflate decompression error"), msconvert ("zlib error").
_DECODE_FAILURE = re.compile(
    r"zlib|inflate|deflate|base64|compress|decod|Parsing error", re.IGNORECASE)


async def _damaged_input_note(input_paths: list[str], node: Any) -> str | None:
    """Name the damaged mzML inputs of a failed step, when its log looks like a
    decoding failure. The agent otherwise read each tool's wording literally
    ("does not support this compression", "the file is truncated") when one
    spectrum of the export was damaged."""
    text = f"{node.error_message or ''}\n{getattr(node, 'log_tail', '') or ''}"
    if not _DECODE_FAILURE.search(text):
        return None
    mzmls = [p for p in input_paths if str(p).lower().endswith(".mzml")]
    if not mzmls:
        return None
    from topdown_agent.runtime import mzml_integrity

    try:
        damaged, unfinished = await asyncio.to_thread(mzml_integrity.check_inputs, mzmls)
    except Exception:
        logger.exception("mzML integrity scan failed")
        return None
    notes = []
    if damaged:
        notes.append("damaged input: " + "; ".join(r.describe() for r in damaged))
    if unfinished:
        # Say so rather than stay silent: a scan that ran out of time is not a
        # clean bill of health for the part it did not reach.
        names = ", ".join(Path(r.path).name for r in unfinished[:5])
        more = f" and {len(unfinished) - 5} more" if len(unfinished) > 5 else ""
        notes.append(f"not fully checked within the time limit: {names}{more} — "
                     "damage may be in the unchecked part")
    return " | ".join(notes) or None


@dataclass
class StepRun:
    step_id: str
    tool: str
    node_id: str
    status: str  # COMPLETED / FAILED / CANCELED / SUBMIT_FAILED
    output_dir: str
    output_files: list[str] = field(default_factory=list)
    error: str | None = None
    # Not run again: an earlier identical run of this thread (node_id is its).
    reused: bool = False
    error_code: str | None = None


@dataclass
class WorkflowRef:
    """Top-level handle returned by submit_workflow.

    Mirrors JobManager.JobRef shape (job_id + node_id) so existing
    callers / frontend treats workflows like single jobs. The list of
    per-step NodeFacts is exposed for fine-grained UI."""
    job_group_id: str
    template_id: str
    output_dir: str
    head_node_id: str | None       # First step's node — for tree root rendering
    tail_node_id: str | None       # Last successful step
    steps: list[StepRun] = field(default_factory=list)
    terminal_psm: str | None = None
    failed_at: str | None = None   # step_id of failed step, if any
    # What stopped the run, as facts (P3-A4; ``decision.needs_decision`` reads them, never a label):
    shard_failures: list[dict[str, Any]] = field(default_factory=list)   # failed sample shards
    other_failures: list[str] = field(default_factory=list)              # failures that are not
    skipped_for_partial: list[str] = field(default_factory=list)         # steps not run for them
    sharded_ok: dict[str, int] = field(default_factory=dict)             # step -> shards that finished
    verify_warnings: list[dict[str, Any]] = field(default_factory=list)
    verify_failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed_at is None


# ── DAG helpers (ported from scripts/e2e/run_subprocess.py) ──────────────────


def _topological_order(steps: list[Any], edges: list[Any]) -> list[Any]:
    """Steps in DAG topological order (parents before children).

    Each step must have a unique ``step_id``. Each edge has ``src`` / ``dst``
    naming the parent / child step_ids.
    """
    by_id = {s.step_id: s for s in steps}
    incoming: dict[str, list[str]] = {s.step_id: [] for s in steps}
    for e in edges:
        incoming[e.dst].append(e.src)
    pending = dict(incoming)
    order: list[Any] = []
    ready = [sid for sid, ps in pending.items() if not ps]
    while ready:
        ready.sort()
        sid = ready.pop(0)
        order.append(by_id[sid])
        for child, parents in pending.items():
            if sid in parents:
                parents.remove(sid)
                if not parents and child not in [s.step_id for s in order]:
                    ready.append(child)
    if len(order) != len(steps):
        raise ValueError("DAG cycle or unresolved deps")
    return order


def _resolve_bindings(
    bindings: tuple[Any, ...],
    outputs_by_step: dict[str, list[str]],
    raw_files: list[str],
    fasta_path: str | None,
    samples: Any = None,
    roles: Iterable[Any] = (),
    all_candidates: bool = False,
    edges: Iterable[Any] = (),
    steps: Iterable[Any] = (),
    defer_workflow: bool = False,
) -> list[str]:
    """Resolve declared `inputs:` bindings, in declaration order.

    A binding says which artifact fills which role, so a step is no longer
    limited to whatever its predecessors happened to emit: `workflow.raw`
    hands it the original runs (DIA-NN quantifies those, not the pseudo-DDA
    spectra its predecessor produced), and `<step>.<suffix>` picks one
    artifact out of a step that writes several.
    """
    from topdown_agent.service.binding import (
        AmbiguousInputError, _Candidate, _ambiguity, _preferred_candidates,
    )

    paths: list[tuple[str, Any, Any]] = []
    roles = tuple(roles)
    for b in bindings:
        if b.source == "workflow.raw":
            from topdown_agent.service.binding import selected_raw_files
            picked = selected_raw_files(b, raw_files, samples)
        elif b.source == "workflow.fasta":
            picked = [fasta_path] if fasta_path else []
        else:
            outs = outputs_by_step.get(b.step_source or "", [])
            suffix = b.suffix
            picked = (
                [p for p in outs if p.lower().endswith(suffix.lower())]
                if suffix else list(outs)
            )
        role = next((slot for slot in roles if slot.role == b.name), None)
        exts = tuple(str(e).lower() for e in getattr(role, "extensions", ()) or ())
        if exts:
            picked = [p for p in picked if str(p).lower().endswith(exts)]
        for path in picked:
            slot = role or next((s for s in roles if getattr(s, "extensions", ())
                                 and path.lower().endswith(tuple(e.lower() for e in s.extensions))), None)
            paths.append((path, b, slot))
    removed: set[int] = set()
    if not all_candidates:
        for slot in roles:
            multiple = getattr(slot, "multiple", False)
            occurrences = [(i, _Candidate(path, "file", b.step_source, 1))
                           for i, (path, b, assigned) in enumerate(paths) if assigned is slot]
            preferred = _preferred_candidates([c for _, c in occurrences], tuple(edges), tuple(steps))
            deferred = defer_workflow and all(c.source is None for c in preferred)
            if len(preferred) > 1 and not deferred and not multiple:
                raise AmbiguousInputError(slot.role, _ambiguity(slot.role, preferred))
            if preferred:
                selected = {c.path for c in (preferred if multiple else preferred[:1])}
                kept: set[str] = set()
                for i, candidate in occurrences:
                    if candidate.path in selected and candidate.path not in kept:
                        kept.add(candidate.path)
                    else:
                        removed.add(i)
    result: list[str] = []
    for i, (path, _binding, _slot) in enumerate(paths):
        if i not in removed and path not in result:
            result.append(path)
    return result


def _resolve_step(
    template: Any,
    step: Any,
    produced: dict[str, list[str]],
    raw_files: list[str],
    fasta_path: str | None,
    annotation_path: str | None,
    specs: Mapping[str, Any],
    strict_single: bool = False,
    samples: Any = None,
    sample_key: str | None = None,
    defer_workflow: bool | None = None,
) -> Any:
    """Bind one step's typed input slots — the default path (design §7.4).

    The runner's half of ``service.binding.resolve``: it supplies the
    workflow's own inputs and the products of the steps that have already run,
    and turns a required slot nothing filled into the same ``ValueError`` the
    by-name path raised, so the step settles SUBMIT_FAILED with a reason that
    names the slot instead of dying inside the tool's own validator.

    Returns the whole ``Resolution``, not just the files: the caller also needs
    the parameters the bindings set (`as: param:X`) and which step they came
    from, for the node's ``resolved_inputs``.

    A slot nothing filled is logged, not raised. The tool's own
    ``validate_inputs`` names the missing input and is the one that knows
    whether it was really required — a second judgement here would be free to
    disagree with it, which is the rule ``_fill_declared_roles`` already
    follows. ``MISSING_INPUT`` is preflight's to report (design §9.5), before
    anything is submitted.
    """
    from topdown_agent.service.binding import resolve

    workflow_inputs = {
        "raw": list(raw_files),
        "fasta": [fasta_path] if fasta_path else [],
        "annotation": [annotation_path] if annotation_path else [],
    }
    resolution = resolve(template, step, produced, workflow_inputs, specs, strict_single,
                         samples=samples, sample_key=sample_key, defer_workflow=defer_workflow)
    for gap in resolution.missing:
        if gap["reason"].startswith(("[AMBIGUOUS_INPUT]", "[PAIRING_MULTIPLE]")):
            raise ValueError(gap["reason"])
        logger.info("%s: no candidate for slot %s — %s; leaving it to %s's own "
                    "input validation", step.step_id, gap["role"], gap["reason"],
                    step.tool)
    return resolution


def _shared_product(path: str, spec: Any) -> bool:
    """Resources shared across samples must not be claimed by a matching file stem."""
    from topdown_agent.service.binding import artifact_type

    if path.lower().endswith((".fasta", ".fa", ".fas")):
        return True
    kind = artifact_type(path, getattr(spec, "outputs", ()) or ())
    return kind == "annotation_tsv" or kind.startswith(("fasta.", "speclib")) or kind == "fasta"


def shard_raw_files(raw_files: Iterable[str], shard_id: str, shard_ids: Iterable[str]) -> list[str]:
    """Select the workflow spectra belonging to a named shard."""
    ids = list(shard_ids)
    return [p for p in raw_files if (owner := shard_of(Path(p), ids)) == shard_id
            or (owner is None and has_key_prefix(shard_id, shard_key(Path(p).name)))]


def step_input_paths(
    template: Any, step: Any, spec: Any, produced: dict[str, list[str]],
    raw_files: list[str], fasta_path: str | None, annotation_path: str | None,
    specs: Mapping[str, Any],
    strict_single: bool = False,
    samples: Any = None,
    sample_key: str | None = None,
    shard_id: str | None = None,
    shard_ids: Iterable[str] = (),
    paired_sources: Iterable[str] = (),
    defer_workflow: bool | None = None,
) -> tuple[Any, list[str]]:
    """Resolve inputs, restricting only the sample dimension for a root shard.

    Runtime, preflight, and the Windows approval use the same resolver.
    A shard preserves shared resources and the original binding order.
    """
    if shard_id is not None:
        ids = list(shard_ids)
        by_step = {s.step_id: specs.get(s.tool) for s in template.steps}
        sources = {src for b in getattr(step, "inputs", ()) or ()
                   if (src := getattr(b, "step_source", None))} - set(paired_sources)
        needs_pairing = any(not _shared_product(p, by_step.get(sid))
                            for sid in sources for p in produced.get(sid, ()))
        if needs_pairing:
            if samples is not None and sample_key is not None:
                stems = sample_mod.input_stems(raw_files, samples, {})

                def belongs(path: str) -> bool:
                    kind, owner = sample_mod.attribute(Path(path).name, stems)
                    return kind != sample_mod.OWNED or owner == sample_key
            else:
                def belongs(path: str) -> bool:
                    return shard_of(Path(path), ids) in (None, shard_id)

            produced = {sid: ([p for p in paths
                               if _shared_product(p, by_step.get(sid)) or belongs(p)]
                              if sid in sources else paths)
                        for sid, paths in produced.items()}
        if samples is None:
            raw_files = shard_raw_files(raw_files, shard_id, ids)
    if samples is not None and sample_key is not None:
        extras = [p for p in raw_files if samples.key_of_file(p) is None]
        if not extras:
            raw_files = [samples.files[sample_key]]
        else:
            stems = samples.input_name_stems
            selected = [samples.files[sample_key]]
            for path in extras:
                kind, owner = sample_mod.attribute(Path(path).name, stems)
                if owner == sample_key or (kind == sample_mod.SHARED and len(samples.keys) == 1):
                    selected.append(path)
            raw_files = selected
    if getattr(spec, "inputs", ()):
        resolution = _resolve_step(
            template, step, produced, raw_files, fasta_path, annotation_path, specs,
            strict_single, samples=samples, sample_key=sample_key, defer_workflow=defer_workflow,
        )
        return resolution, list(resolution.input_files)
    return None, _collect_input_paths(
        step, list(template.edges), produced, raw_files, fasta_path, spec, samples=samples,
        steps=template.steps, defer_workflow=defer_workflow,
    )


def chain_fasta(
    template: Any, fasta_path: str | None,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    specs: Mapping[str, Any] | None = None,
) -> Any:
    """step_id -> the FASTA that step reads (PD-5 B). A run-level FASTA is the one
    library of the run. Without one, a step reads the library its chain names
    (``nearest_databases``, from the parameters the run will use: the caller's
    ``overrides`` over the step's own)."""
    from topdown_agent.templates.semantic_preflight import (
        fasta_database_steps, nearest_databases)

    first = next((db for _sid, db in fasta_database_steps(template, overrides, specs)), None)
    if fasta_path or not first:
        return lambda _step_id: fasta_path
    near = nearest_databases(template, specs if specs is not None else TOOL_SPECS, overrides)
    return lambda step_id: (near.get(step_id) or [first])[0]


def step_params(
    step: Any, overrides: Mapping[str, Mapping[str, Any]], resolution: Any,
) -> tuple[dict[str, Any], tuple[str, str] | None]:
    """(the step's parameters, the database a binding injected or None)."""
    db_inject: tuple[str, str] | None = None
    params = {**(step.params or {}), **(overrides.get(step.step_id, {}))}
    if resolution is not None:
        # A slot declared `as: param:X` is passed as a parameter, not as
        # an input file (MSFragger reads its database that way). The
        # binding wins over the template's value — that is §7.4 rule 6,
        # and it is what keeps a target-only DB out of the search — but
        # an explicit caller override still beats it: that is the
        # deliberate escape hatch.
        caller = overrides.get(step.step_id, {})
        for record in resolution.bindings:
            name = record.get("param")
            if not name or name in caller:
                continue
            params[name] = record["files"][0]
            if name == "database_path":
                db_inject = (record["source_step"] or "", record["files"][0])
    return params, db_inject


def fans_out_inputs(spec: Any, params: Mapping[str, Any]) -> bool:
    """Whether a root step of this tool runs once per workflow input — not
    when its parameters ask it to combine them into one product."""
    return bool(getattr(spec, "auto_fanout_inputs", False)) and not any(
        params.get(name) for name in getattr(spec, "fanout_blocked_by_params", ()))


def _uses_workflow_raws(step: Any, spec: Any) -> bool:
    """Whether an unfilled declared slot can take workflow spectra."""
    from topdown_agent.service.artifact_types import satisfies
    from topdown_agent.service.binding import _RAW_TYPES

    bindings = tuple(getattr(step, "inputs", ()) or ())
    if any(b.source == "workflow.raw" for b in bindings):
        return True
    slots = tuple(getattr(spec, "inputs", ()) or ())
    if slots:
        occupied = {b.name for b in bindings}
        return any(slot.role not in occupied
                   and any(satisfies(kind, slot.type) for kind in _RAW_TYPES.values())
                   for slot in slots)
    if bindings:
        return False
    roles = tuple(getattr(spec, "input_roles", ()) or ())
    return not roles or any(not role.extensions
                            or any(ext.lower() in _RAW_TYPES for ext in role.extensions)
                            for role in roles)


def root_fanout_axes(
    template: Any, step: Any, spec: Any, produced: dict[str, list[str]],
    raw_files: list[str], fasta_path: str | None, annotation_path: str | None,
    specs: Mapping[str, Any], samples: Any = None, selected_keys: set[str] | None = None,
    owners: Mapping[str, str] | None = None, binding_samples: Any = None,
) -> dict[str, list[str]]:
    """Find the sample axis without treating shared inputs as shards."""
    from topdown_agent.service.binding import _RAW_TYPES

    selection_samples = binding_samples if binding_samples is not None else samples
    candidates = _collect_input_paths(
        step, list(template.edges), produced, raw_files, fasta_path, spec, samples=selection_samples,
        all_binding_candidates=True, steps=template.steps)
    if samples is not None:
        axis_files = [p for p in raw_files if samples.key_of_file(p) is not None]
    else:
        spectra = [p for p in raw_files if Path(p).suffix.lower() in _RAW_TYPES]
        axis_files = spectra or raw_files
    raws: list[str] = []
    for raw in axis_files:
        key = samples.key_of_file(raw) if samples is not None else None
        if selected_keys is not None and key not in selected_keys:
            continue
        try:
            resolution, paths = step_input_paths(
                template, step, spec, produced, [raw], fasta_path, annotation_path,
                specs, samples=selection_samples)
            bound = [p for record in resolution.bindings for p in record["files"]] if resolution else []
            used = raw in paths or raw in bound
        except ValueError:
            used = raw in _collect_input_paths(
                step, list(template.edges), produced, [raw], fasta_path, spec, samples=selection_samples,
                all_binding_candidates=True, steps=template.steps)
        if used and raw not in raws:
            raws.append(raw)

    if raws or _uses_workflow_raws(step, spec):
        # A format mismatch must reach preflight and the tool's validator; it
        # must not silently remove that sample from the fan-out.
        raws = list(dict.fromkeys(
            raw for raw in axis_files
            if selected_keys is None or (samples is not None and samples.key_of_file(raw) in selected_keys)))

    by_step = {s.step_id: specs.get(s.tool) for s in template.steps}
    source_of = {path: sid for sid, paths in produced.items() for path in paths}
    products = [p for p in candidates if p not in raw_files
                and not _shared_product(p, by_step.get(source_of.get(p)))]
    if samples is not None:
        groups: dict[str, list[str]] = {k: [] for k in samples.keys
                                        if selected_keys is None or k in selected_keys}
        if raws:
            for path in raws:
                key = samples.key_of_file(path)
                if key in groups:
                    groups[key].append(path)
        elif products:
            stems = sample_mod.input_stems(raw_files, samples, owners or {})
            for path in products:
                kind, key = sample_mod.attribute(Path(path).name, stems)
                key = (owners or {}).get(path) or (key if kind == sample_mod.OWNED else None)
                if key in groups:
                    groups[key].append(path)
            # Missing or unowned products are reported by the pairing and
            # binding checks for the affected shards.
            return groups
        return {key: paths for key, paths in groups.items() if paths}

    axis = raws or products
    if len(axis) < 2:
        return {}
    keys = shard_keys(Path(p) for p in axis)
    return {key: [p for p in axis if shard_key(Path(p).name) == key] for key in keys}


# A product written this long after its run finished was changed afterwards.
_PRODUCT_SETTLE_SECONDS = 120.0


def _latest_times(path: Path) -> tuple[float, float]:
    """The latest mtime and the latest ctime of a file, or of anything inside a
    directory (a Bruker ``.d`` changes inside while its own mtime stays put)."""
    st = path.stat()
    mtime, ctime = st.st_mtime, st.st_ctime
    if path.is_dir():
        for child in path.rglob("*"):
            cs = child.lstat()
            mtime, ctime = max(mtime, cs.st_mtime), max(ctime, cs.st_ctime)
    return mtime, ctime


def _latest_change(path: Path) -> float:
    """The latest mtime or ctime of a file, or of anything inside a directory.
    ctime also catches a replacement whose mtime was preserved (``cp -p``, ``touch -r``)."""
    return max(_latest_times(path))


def recorded_digests(identity: Any) -> dict[str, str]:
    """``{real path: sha256}`` of the inputs a stored step identity recorded when its run
    started (P2-M2); empty for a run that has none."""
    out: dict[str, str] = {}
    entries = identity.get("inputs") if isinstance(identity, dict) else None
    for e in entries if isinstance(entries, list) else ():
        if isinstance(e, dict) and isinstance(e.get("ref"), str) and e.get("sha256"):
            out.setdefault(e["ref"], str(e["sha256"]))
    return out


def input_changed_since(path: Path, started: float, digests: Mapping[str, str]) -> bool:
    """Whether the input at ``path`` changed after a run that started at ``started``.

    A moved mtime is a change. A moved ctime alone is ambiguous: a rewrite that put the mtime
    back (``cp -p``, ``touch -r``) moves it, and so does linking another name to the same inode
    or unlinking one — which staging does to inputs (hard links into node directories) and which
    moves the ctime every name of that inode shows. There the content decides: the input is
    unchanged only if it still has the digest recorded when the run started (``digests``,
    see ``recorded_digests``); with no recorded digest it counts as changed, as before.
    Blocking IO; raises OSError when the input is gone."""
    mtime, ctime = _latest_times(path)
    if mtime >= started:
        return True
    if ctime < started:
        return False
    recorded = digests.get(os.path.realpath(path))
    if not recorded:
        return True
    # The bytes themselves, not the shared digest cache: its key (size, mtime, inode, ctime) is
    # what this branch already knows to be unreliable — a same-size rewrite that put the mtime
    # back within one coarse ctime tick of a cached digest reads back the old one (DEC-177).
    got = identity_mod.digest_path(path, identity_mod.DigestCache())
    return got is None or got[0] != recorded


def _still_valid(node: Any, wanted: list[str], spec: Any, identity: Any = None) -> bool:
    """Whether ``node``'s products still stand for a run on ``wanted`` now: the
    same version, not on a partial batch, no input changed since it started
    (``input_changed_since``, against ``identity``, the node's stored step identity),
    every product there and untouched since it finished. Blocking IO."""
    from datetime import datetime

    meta = node.metadata or {}
    if (sorted(i.path for i in node.inputs) != sorted(wanted) or not node.output_files
            or not node.started_at or not node.finished_at or meta.get("partial_batch")
            or meta.get("tool_version", spec.version) != spec.version):
        return False
    started = datetime.fromisoformat(node.started_at).timestamp()
    finished = datetime.fromisoformat(node.finished_at).timestamp()
    try:
        digests = recorded_digests(identity)
        if any(input_changed_since(Path(p), started, digests) for p in wanted):
            return False
        for out in map(Path, node.output_files):
            st = run_io.stat_output_beneath(out)
            if st is None or (stat.S_ISREG(st.st_mode) and st.st_size == 0) or (
                    st.st_mtime > finished + _PRODUCT_SETTLE_SECONDS):
                return False
    except OSError:
        return False
    return True


async def _node_tab(store: Any, node: Any) -> str | None:
    """The tab a node was run for: its own record, else the run (job group) that made it."""
    tab = (node.metadata or {}).get("tab_id")
    if tab:
        return str(tab)
    if node.job_group_id:
        run = await store.get_tab_run_by_group(node.job_group_id)
        if run and run.get("tab_id"):
            return str(run["tab_id"])
    return None


async def _node_anchor(job_manager: JobManager, node: Any) -> Any:
    """Resolve trusted workspace anchor for validating *node* products."""
    return (await job_manager._trusted_anchor(node.root_id, node.output_dir)
            if hasattr(job_manager, "_trusted_anchor") else getattr(job_manager, "_workspace_root", None))


async def _products_intact(job_manager: JobManager, node: Any) -> bool:
    """Whether the products of ``node`` (or of the run an alias points at) still
    have the digests its run manifest recorded when it closed. A run with no
    manifest (an older one) has nothing to check against and passes."""
    origin = node
    reused_from = (node.metadata or {}).get("reused_from")
    if not node.output_dir and reused_from:
        origin = await job_manager.job_store.get_node(reused_from) or node
    execution = (origin.metadata or {}).get("execution") or {}
    if not origin.output_dir or not execution.get("manifest"):
        return True
    anc = await _node_anchor(job_manager, origin)
    manifest = await asyncio.to_thread(
        beneath_io.call_with_anchor, anc, run_records.read_manifest, origin.output_dir, execution["manifest"])
    if manifest is None:
        return True
    return await asyncio.to_thread(
        beneath_io.call_with_anchor, anc, identity_mod.outputs_match_manifest,
        manifest, roots=(origin.output_dir,), workspace_root=anc)


async def _join_in_flight(
    job_manager: JobManager, thread_id: str, tool: str, spec: Any,
    params: dict[str, Any], input_specs: list[InputSpec], identity: dict[str, Any] | None,
) -> Any | None:
    """Wait for an identical run of this thread already under way — another
    workflow's step (staged by the same rules as this one), same tool,
    parameters and inputs in order — and return it
    if it completed and still stands (the same checks as reusing a finished
    run). Two workflows started minutes apart ran the same flashdeconv on the
    same file side by side (cai2019 goal run): reuse only saw finished runs."""
    if (not thread_id or any(s.staged_as for s in input_specs)
            or not (identity or {}).get("key")
            or any(params.get(k) for k in getattr(spec, "reuse_blocked_by_params", ()))):
        return None
    wanted = [(s.path, s.name) for s in input_specs]
    try:
        active = await job_manager.job_store.list_active_runs(
            thread_id, tool, None)
    except Exception:
        logger.exception("looking up in-flight %s runs failed", tool)
        return None
    for node in active:
        if ([(i.path, i.name) for i in node.inputs] != wanted
                or not (node.metadata or {}).get("workflow_step_id")
                or not same_identity(
                    await job_manager.job_store.get_node_identity(node.node_id), identity)):
            continue
        # Its watcher is registered only once the tool has been started; give
        # that a moment. None after that: nobody supervises it (a restart).
        watcher = job_manager._watchers.get(node.node_id)
        for _ in range(50):
            if watcher is not None:
                break
            await asyncio.sleep(0.1)
            watcher = job_manager._watchers.get(node.node_id)
        if watcher is None:
            return None
        # asyncio.wait, not await: that run being cancelled must not cancel this one.
        await asyncio.wait({watcher})
        done = await job_manager.job_store.get_node(node.node_id)
        anc = await _node_anchor(job_manager, done) if done is not None else None
        if (done is not None and done.status == "COMPLETED"
                and await asyncio.to_thread(
                    beneath_io.call_with_anchor, anc, _still_valid, done, [p for p, _ in wanted], spec,
                    await job_manager.job_store.get_node_identity(done.node_id))
                and await _products_intact(job_manager, done)
                and not await integrity_marks.reuse_refusal(
                    job_manager.job_store, done, workspace_root=anc)):
            return done
        return None
    return None


async def _reusable_run(
    job_manager: JobManager, thread_id: str, tool: str, spec: Any,
    params: dict[str, Any], input_specs: list[InputSpec], identity: dict[str, Any] | None,
) -> Any | None:
    """The thread's latest completed run of this tool with the same step
    identity (tool, version, binary, effective parameters, every input's role,
    path and content digest) — its products all still there and untouched since
    it finished — or None. A run without a known identity is never reused."""
    if not thread_id or not (identity or {}).get("key") or any(
            params.get(k) for k in spec.reuse_blocked_by_params):
        return None
    try:
        prior = await job_manager.job_store.list_completed_runs(
            thread_id, tool, None)
    except Exception:
        logger.exception("looking up reusable %s runs failed", tool)
        return None
    wanted = [s.path for s in input_specs]
    for node in prior:
        stored = await job_manager.job_store.get_node_identity(node.node_id)
        if not same_identity(stored, identity):
            continue
        anc = await _node_anchor(job_manager, node)
        if (await asyncio.to_thread(beneath_io.call_with_anchor, anc, _still_valid, node, wanted, spec, stored)
                and await _products_intact(job_manager, node)
                and not await integrity_marks.reuse_refusal(
                    job_manager.job_store, node, workspace_root=anc)):
            return node
    return None


def _collect_input_paths(
    step: Any,
    edges: list[Any],
    outputs_by_step: dict[str, list[str]],
    raw_files: list[str],
    fasta_path: str | None,
    spec: Any,
    samples: Any = None,
    all_binding_candidates: bool = False,
    steps: Iterable[Any] = (),
    defer_workflow: bool | None = None,
) -> list[str]:
    """Collect this step's input paths the by-name way.

    The remaining fallback, for a tool whose spec declares no typed slots at
    all: a declarative toolpack derives ``input_roles`` from ``command.inputs``
    but no ``inputs:`` types, so there is nothing for ``binding.resolve`` to
    bind. Everything else goes through ``_resolve_step``.

    Root steps (no incoming edges) draw from the workflow's user inputs:
    - a tool that DECLARES its input slots (``spec.input_roles``) → each slot
      filled from the user inputs it says it accepts
    - ``philosopher-database`` → fasta_path
    - everything else → raw_files (mzML/raw)

    The middle line is the historical one and it binds by tool NAME, which only
    ever worked for tools someone had edited this file for. A search engine a
    customer integrates needs a spectrum file *and* a database, and
    ``supported_input_extensions`` — a flat union — cannot express that, so the
    name rule silently handed it the mzML alone. Declared slots can express it;
    tools that declare none keep the old two lines exactly.

    Non-root steps draw from upstream NodeFact.output_files, filtered by
    ``spec.supported_input_extensions`` to keep the right artifact per
    consumer (e.g. percolator wants .pin, peptideprophet wants .pep.xml).
    """
    bindings = tuple(getattr(step, "inputs", ()) or ())
    defer = getattr(spec, "auto_fanout_inputs", False) if defer_workflow is None else defer_workflow
    if bindings:
        return _resolve_bindings(bindings, outputs_by_step, raw_files, fasta_path, samples=samples,
                                 roles=getattr(spec, "input_roles", ()) or (),
                                 all_candidates=all_binding_candidates, edges=edges,
                                 steps=steps,
                                 defer_workflow=defer)

    parents = [e.src for e in edges if e.dst == step.step_id]
    if not parents:
        declared = tuple(getattr(spec, "input_roles", ()) or ())
        if declared:
            return _fill_declared_roles(
                declared, [*raw_files] + ([fasta_path] if fasta_path else []),
                defer_workflow=defer)
        if capable(spec, "decoy_database_producer"):
            return [fasta_path] if fasta_path else []
        return list(raw_files)

    declared = tuple(getattr(spec, "input_roles", ()) or ())
    if declared:
        # A declaring tool mid-DAG usually needs more than its parents produce:
        # a search engine downstream of a decoy step gets the database from the
        # parent and the spectra from the workflow. Parent outputs come first
        # in the pool so the produced database wins over the user's plain one.
        upstream = [p for pid in parents for p in outputs_by_step.get(pid, [])]
        filled = _fill_declared_roles(
            declared, upstream + [*raw_files] + ([fasta_path] if fasta_path else []),
            sources={p: pid for pid in parents for p in outputs_by_step.get(pid, [])}, edges=edges,
            steps=steps,
            defer_workflow=defer)
        if upstream and not any(p in filled for p in upstream):
            got = ", ".join(Path(p).name for p in upstream)
            want = ", ".join(r.role for r in declared)
            raise ValueError(
                f"{step.step_id}: upstream produced nothing {step.tool} declares a "
                f"slot for (slots: {want}; got {got})"
            )
        return filled

    allowed: tuple[str, ...] = ()
    if spec is not None and spec.supported_input_extensions:
        allowed = tuple(e.lower() for e in spec.supported_input_extensions)

    bundle: list[str] = []
    for parent_id in parents:
        parent_outs = outputs_by_step.get(parent_id, [])
        if allowed:
            matched = [
                p for p in parent_outs
                if any(p.lower().endswith(ext) for ext in allowed)
            ]
            if not matched:
                got = ", ".join(Path(p).name for p in parent_outs) or "no outputs"
                want = ", ".join(allowed)
                raise ValueError(
                    f"{step.step_id}: upstream step '{parent_id}' produced no "
                    f"supported input for {step.tool} (wanted {want}; got {got})"
                )
            bundle.extend(matched)
        else:
            bundle.extend(parent_outs)
    return bundle


def _fill_declared_roles(roles: tuple[Any, ...], pool: list[str], *,
                         sources: Mapping[str, str] | None = None, edges: Iterable[Any] = (),
                         steps: Iterable[Any] = (),
                         defer_workflow: bool = False) -> list[str]:
    """Fill each declared slot from an ordered pool of candidate files.

    A file goes to the first slot whose extensions accept it, so a tool that
    lists ``.fasta`` under two roles does not receive it twice, and a slot that
    is not ``multiple`` takes exactly one — otherwise a search engine sitting
    downstream of a decoy step would receive both the decoyed database and the
    user's plain one, and which of the two it searched would be luck.

    Upstream products take precedence over workflow inputs. An unrelated
    choice for a single-valued role is reported instead of picked by order.

    A slot left empty is NOT reported here: the tool's own ``validate_inputs``
    names the missing role and is the one that knows whether it was required.
    A second judgement here would be free to disagree with it.
    """
    from topdown_agent.service.binding import (
        AmbiguousInputError, _Candidate, _ambiguity, _preferred_candidates,
    )

    picked: list[str] = []
    for role in roles:
        exts = tuple(e.lower() for e in (role.extensions or ()))
        candidates = [_Candidate(path, "file", (sources or {}).get(path), 1) for path in pool
                      if path not in picked and (not exts or path.lower().endswith(exts))]
        candidates = _preferred_candidates(candidates, tuple(edges), tuple(steps))
        if not getattr(role, "multiple", False):
            if len(candidates) > 1 and not (defer_workflow and all(c.source is None for c in candidates)):
                raise AmbiguousInputError(role.role, _ambiguity(role.role, candidates))
            candidates = candidates[:1]
        picked.extend(c.path for c in candidates if c.path not in picked)
    return picked


_STAGE_STEM_RE = re.compile(r"\{stem:(\w+)\}")


def _staged_names(resolution: Any, spec: Any) -> dict[str, str]:
    """Target filenames for the slots that declare ``stage_as`` (design §7.4).

    TopPIC reads its feature table from beside the spectra file and named after
    it, so A3 declared that slot ``stage_as: "{stem:spectra}.feature"`` —
    ``{stem:<role>}`` being the stem of whatever filled that other slot. The
    staging itself is already the runner's (``service/runner.py::_prepare_inputs``
    acts on ``InputSpec.staged_as``); nothing translated the declaration into
    it, so the file was staged under its own name and TopPIC never found it.

    A placeholder naming a slot nothing filled leaves the file unrenamed:
    inventing a stem would put it somewhere the tool is not looking.
    """
    by_role: dict[str, list[str]] = {}
    for record in resolution.bindings:
        by_role.setdefault(record["role"], []).extend(record["files"])

    def stem_of(match: re.Match[str]) -> str:
        source = by_role.get(match.group(1)) or []
        return Path(source[0]).stem if source else match.group(0)

    names: dict[str, str] = {}
    for slot in getattr(spec, "inputs", ()) or ():
        if not slot.stage_as:
            continue
        for path in by_role.get(slot.role, ()):
            name = _STAGE_STEM_RE.sub(stem_of, slot.stage_as)
            if not _STAGE_STEM_RE.search(name):
                names[path] = name
    return names


def _build_input_specs(
    paths: Iterable[str],
    parent_step_ids: list[str],
    node_id_by_step: dict[str, str],
    staged_as: Mapping[str, str] | None = None,
) -> list[InputSpec]:
    """Wrap raw file paths into InputSpec rows. fasta → EXTERNAL; everything
    else → PRIMARY. source_node_id tags upstream lineage when known.
    ``staged_as`` renames a file at staging time (see ``_staged_names``)."""
    specs: list[InputSpec] = []
    # All parents contribute to source_node_id — pick the first parent for
    # the lineage edge; downstream JobManager uses ``parent_node_id`` for
    # the tree edge, while InputSpec.source_node_id is informational.
    src_node = node_id_by_step.get(parent_step_ids[0]) if parent_step_ids else None
    for path in paths:
        suffix = Path(path).suffix.lower()
        is_fasta = suffix in (".fasta", ".fa", ".fas")
        input_type = InputType.EXTERNAL if is_fasta else InputType.PRIMARY
        specs.append(InputSpec(
            path=str(path),
            input_type=input_type,
            name=Path(path).stem,
            source_node_id=src_node,
            staged_as=(staged_as or {}).get(str(path)),
        ))
    return specs


#: Extension -> the slot id this file fills, named as the registry names its
#: `input_roles` (`spectra`, `database`, …). An id, not a label: the frontend
#: both shows it and builds `data-testid="input-row-{role}"` out of it, so a
#: display string here made the test ids language-dependent and left the
#: translation split across two layers. Threads written before this carry the
#: old Chinese values in their stored `resolved_inputs`; they are not migrated
#: and the frontend shows whatever it finds.
_ROLE_BY_EXT: tuple[tuple[tuple[str, ...], str], ...] = (
    ((".mzml", ".mzxml", ".raw", ".d", ".mgf", ".wiff"), "spectra"),
    ((".fas", ".fasta", ".fa"), "database"),
    ((".pin",), "pin"),
    ((".pepxml", ".pep.xml"), "pepxml"),
    ((".tsv",), "psm_tsv"),
)


def _role_for(path: str) -> str | None:
    """The slot id an input file fills, by extension. None when unknown."""
    low = path.lower()
    for exts, role in _ROLE_BY_EXT:
        if any(low.endswith(e) for e in exts):
            return role
    return None


def _attribute_inputs(
    input_paths: list[str],
    outputs_by_step: dict[str, list[str]],
    tool_by_step: dict[str, str],
    db_inject: tuple[str, str] | None,
) -> list[dict]:
    """Group a step's resolved inputs by (source_step, wiring) for the UI.

    Each input file is attributed to the upstream step whose output_files
    contain it (wiring=edge); a path with no producing step is treated as an
    external dataset (wiring=exposure, source null). ``db_inject`` carries the
    database_path that was *parameter-injected* (not in input_paths):
    ``(source_step_id, path)`` — source_step_id "" means a run-level fasta fill
    (rendered as exposure), non-empty means a philosopher-database node
    (wiring=param_injection).
    """
    producer: dict[str, str] = {}
    for sid, outs in outputs_by_step.items():
        for p in outs:
            producer.setdefault(p, sid)

    groups: dict[tuple[str, str], dict] = {}

    def _add(source: str, wiring: str, source_tool: str | None, path: str) -> None:
        key = (source, wiring)
        g = groups.get(key)
        if g is None:
            g = {
                "files": [],
                "source_step_id": source or None,
                "source_tool": source_tool,
                "wiring": wiring,
                "role": _role_for(path),
            }
            groups[key] = g
        if path not in g["files"]:
            g["files"].append(path)
        if g["role"] is not None and _role_for(path) != g["role"]:
            g["role"] = None

    for path in input_paths:
        src = producer.get(path)
        if src is not None:
            _add(src, "edge", tool_by_step.get(src), path)
        else:
            _add("", "exposure", None, path)

    if db_inject is not None:
        src_step, db_path = db_inject
        if src_step:
            _add(src_step, "param_injection", tool_by_step.get(src_step), db_path)
        else:
            _add("", "exposure", None, db_path)

    return list(groups.values())


# ── PSM discovery (terminal_psm hint for UI) ──────────────────────────────────


_PSM_TSV_NAMES = ("psm.tsv",)


def _find_terminal_psm(outputs_by_step: dict[str, list[str]]) -> str | None:
    """Look for a philosopher-style psm.tsv across all step outputs."""
    for outs in outputs_by_step.values():
        for path in outs:
            if Path(path).name in _PSM_TSV_NAMES:
                return path
    return None


# ── Main entry ────────────────────────────────────────────────────────────────


def _continue_manifest(resume: Any, now: str) -> dict[str, Any]:
    """The first pass's run.json, copied, for the second pass to go on writing: the end marks
    gone, the pass listed, the failed entries the user excluded marked."""
    # a copy of the entries (the runner updates them in place), made in pure Python: a JSON round
    # trip would hold the GIL for the whole manifest (125 ms for 48 000 entries) wherever it runs
    prior = resume.prior_manifest
    manifest = {**prior, "steps": [dict(e) for e in prior["steps"]],
                "passes": list(prior.get("passes") or ())}
    for k in ("finished_at", "failed_at", "interrupted"):
        manifest.pop(k, None)
    manifest["passes"].append({
        "pass": resume.pass_no, "started_at": now, "action": resume.action,
        "excluded": list(resume.excluded)})
    labels = set(resume.excluded_labels)
    for entry in manifest["steps"]:
        if entry.get("step_id") in labels:
            entry["excluded"] = True
        elif entry.get("status") == "SKIPPED" and not entry.get("node_id"):
            # a step the first pass skipped (a failed upstream) may run now: its slot is free again,
            # else a restart would read the stale SKIPPED as a failure of a run that completed
            entry["status"] = "PENDING"
            entry.pop("error", None)
    return manifest


def _without_excluded(samples: Any, raw_files: list[str], excluded: set[str]) -> tuple[Any, list[str]]:
    """The sample set and the raw files of a pass without the excluded samples."""
    keep = [k for k in samples.keys if k not in excluded]
    kept = sample_mod.SampleSet.build(
        keep, [samples.files[k] for k in keep], manifest_id=samples.manifest_id,
        version=samples.version, content_hash=samples.content_hash)
    return kept, [p for p in raw_files if samples.key_of_file(p) not in excluded]


async def submit_workflow(
    job_manager: JobManager,
    *,
    template: Any,                       # topdown_agent.templates.WorkflowTemplate
    raw_files: list[str],
    fasta_path: str | None,
    output_root: Path,
    overrides: dict[str, dict[str, Any]] | None = None,
    thread_id: str = "",
    idempotency_key: str | None = None,  # deduplicated upstream on runs.idempotency_key
    job_group_id: str | None = None,
    tab_id: str | None = None,
    annotation_path: str | None = None,
    reused: Mapping[str, Mapping[str, Any]] | None = None,
    specs: Mapping[str, Any] | None = None,
    workspace: str | None = None,
    reuse: bool = True,
    samples: "sample_mod.SampleSet | None" = None,
    resume: "decision_mod.ResumeSeed | None" = None,
    draft_tools: tuple[str, ...] | list[str] = (),
) -> WorkflowRef:
    """Run a workflow template end-to-end via JobManager.submit_step + wait.

    Args:
        job_manager: Already-constructed JobManager (production path).
        template: Parsed WorkflowTemplate (loaded via topdown_agent.templates).
        raw_files: mzML / raw files for the search step's input.
        fasta_path: Protein FASTA for philosopher-database step (if present).
        output_root: Per-workflow directory created under this root.
        overrides: Optional ``step_id → {param: value}`` to override template params.
        thread_id: LangGraph thread id for lineage scoping.
        idempotency_key: Accepted for caller compatibility. Request-level
            deduplication is already enforced via ``runs`` (``uq_runs_idempotency``)
            before ``submit_workflow`` runs.
        resume: the second pass of a run that waited for a decision (P3-A4, ``decision.ResumeSeed``):
            the finished nodes of this very run are taken over, the excluded samples are left out
            of every step, run.json is continued (not rebuilt) and only the missing work runs.
        reuse: False is a forced rerun: no step reuses an earlier or identical
            run, and none waits for one still under way.
        specs: Registry view to resolve step tools against (default: the global
            registry). Pass a thread's view so its workspace packs resolve.
        workspace: The thread's workspace root, handed to ToolService.submit so
            a workspace pack can be loaded for the run.
        reused: ``step_id → {node_id, output_files, source}`` for template steps
            that do not run (dag_plan.plan_scope): a pinned run, or the latest
            completed run of a step outside a scoped run. Their products enter
            the pool as if the step had just finished, so the steps that run
            bind against them through the ordinary rules, and their node is the
            lineage parent of what runs after them.
        samples: the sample manifest's switched-on rows (P3-A2). Given, the run shards by
            ``sample_key`` and pairs by provenance (``map_over: samples``, root fan-out
            by manifest row); None keeps the first-dot rules exactly as they were.

    Returns:
        WorkflowRef with per-step records + terminal psm.tsv hint (if any).
        ``failed_at`` set to the step_id where execution stopped.
    """
    del idempotency_key  # deduplicated upstream via runs.idempotency_key
    overrides = overrides or {}
    reused = reused or {}
    draft_set = frozenset(str(n) for n in draft_tools if isinstance(n, str) and n)
    known_specs = TOOL_SPECS if specs is None else specs

    # Callers (e.g. adapter.submit_dag_oneshot) can pass a pre-generated
    # job_group_id so the value returned to the frontend in pre_ref matches
    # what nodes get tagged with. Fall back to generating one for callers
    # that don't care (legacy/internal entry points).
    if job_group_id is None:
        job_group_id = uuid.uuid4().hex
    base = output_root / group_dirname(template.id, job_group_id)
    # Backstop for the loader's step_id check: a Template built in code or by an
    # older path must not write outside this run's directory.
    resolve_within(output_root, base, "run directory")
    for _step in template.steps:
        resolve_within(base, base / _step.step_id, f"step_id {_step.step_id!r}")
    ws_anc = beneath_io.pick_anchor(workspace, getattr(job_manager, "_workspace_root", None))
    await asyncio.to_thread(beneath_io.call_with_anchor, ws_anc, run_io.ensure_run_base, output_root, base)
    # Per-thread annotation cache so deleting a session cleans up its samples.
    samples_cache = (layout.samples_cache_dir(workspace, thread_id)
                     if workspace and thread_id else output_root.parent / ".samples" / "annotations")
    custom_groups = sample_derive.custom_report_groups(
        (st.tool, {**(st.params or {}), **overrides.get(st.step_id, {})}) for st in template.steps)
    lfq_reports = sample_derive.lfq_report_steps(
        ((st.step_id, st.tool, {**(st.params or {}), **overrides.get(st.step_id, {})})
         for st in template.steps), ((e.src, e.dst) for e in template.edges))

    outputs_by_step: dict[str, list[str]] = {}
    done_in_run: dict[tuple, Any] = {}
    # A shard of this run doing what a sibling already does: it waits for the
    # sibling's result instead of running too (shards start together).
    pending_in_run: dict[tuple, asyncio.Future] = {}
    owned_pending: dict[tuple, tuple] = {}
    identity_lock = asyncio.Lock()
    node_id_by_step: dict[str, str] = {}
    # A pin on ANOTHER tab's node (a clone_tab variant sharing its source's upstream): only a
    # reference, never a lineage edge, so deleting the source tab's node cannot take this tab's
    # nodes and directories with it (P4-B3 DEC-112).
    foreign_pinned: dict[str, str] = {}
    # what each unsharded step read (the owners of its products, P3-A2 pairing by provenance)
    step_inputs: dict[str, list[str]] = {}
    report_nodes: dict[str, Any] = {}
    head_node_id: str | None = None
    tail_node_id: str | None = None
    failed_at: str | None = None

    workflow = WorkflowRef(
        job_group_id=job_group_id,
        template_id=template.id,
        output_dir=str(base),
        head_node_id=None,
        tail_node_id=None,
    )

    # <base>/.run/run.json lists every step and where it ran, for the agent to
    # read with bash (design §10.1). Rewritten as each step settles;
    # best-effort — the database stays the truth.
    from topdown_agent.runtime import run_records
    from topdown_agent.runtime.models import _utcnow

    manifest: dict[str, Any] = {
        "job_group_id": job_group_id,
        "template_id": template.id,
        "started_at": _utcnow(),
        "steps": [{"step_id": s.step_id, "tool": s.tool, "status": "PENDING"}
                  for s in template.steps],
    }
    excluded_samples: set[str] = set()
    resume_shards: dict[tuple[str, str], dict[str, Any]] = {}
    samples_full = samples
    if resume is not None and resume.prior_manifest:
        # the second pass continues the same run.json (design 5.5): its steps stay, the passes
        # are listed, the failed entries the user excluded stay and are marked
        # a large manifest is copied off the event loop (heartbeats must not stall on it)
        manifest = await asyncio.to_thread(_continue_manifest, resume, _utcnow())
    if resume is not None:
        excluded_samples = set(resume.excluded)
        if excluded_samples and samples is not None:
            samples, raw_files = await asyncio.to_thread(
                _without_excluded, samples, raw_files, excluded_samples)
        head_node_id = resume.head_node_id
        for sid_, seed_ in resume.seeds.items():
            if not seed_.get("done"):
                for key_, sh_ in (seed_.get("shards") or {}).items():
                    resume_shards[(sid_, key_)] = sh_
    # Validate selections against the confirmed manifest; this pass's files and shards
    # still use the sample set narrowed by the user's exclusions.
    binding_samples = samples_full if any(
        getattr(b, "sample_keys", None) is not None
        for s in template.steps for b in (getattr(s, "inputs", ()) or ())) else samples
    def _save_wf_manifest() -> None:
        beneath_io.call_with_anchor(ws_anc, run_records.write_run_manifest, base, manifest)

    await asyncio.to_thread(_save_wf_manifest)
    # A cancel that lands before any node exists still has to find this run.json.
    bases = getattr(getattr(job_manager, "pipeline_tables", None), "bases", None)
    if bases is not None:
        bases[job_group_id] = base

    settle_lock = asyncio.Lock()

    async def _note_queued(step_label: str, need: int, *, clear: bool = False) -> None:
        """Say in run.json why a step has not started: it waits for CPU held by
        other runs. A bare PENDING read as a run that never began, and the agent
        submitted the same workflow four more times behind a 128-thread MaxQuant
        (pruk2026 PXD060431). ``clear`` drops the note once the step got its CPU
        or the run was cancelled while it waited; the status is settled as usual.

        The write runs to the end even if the caller is cancelled, and never
        raises: a half-done note would outlive the wait, and an error here must
        not keep the step from its CPU or from giving it back."""
        gate = resource_gate.GATE
        note = (f"queued for CPU since {_utcnow()}: needs {need} of {gate.total} threads, "
                f"{gate.used} in use; it starts by itself when room frees. Not a failure "
                f"— do not submit it again while this run is going.")

        async def write() -> None:
            try:
                async with settle_lock:
                    for entry in manifest["steps"]:
                        if entry["step_id"] != step_label or entry.get("node_id"):
                            continue
                        if clear:
                            entry.pop("waiting", None)
                        elif entry["status"] == "PENDING":
                            entry["waiting"] = note
                    await asyncio.to_thread(_save_wf_manifest)
            except Exception:  # noqa: BLE001 — a note; the database stays the truth
                logger.warning("could not note queued step %s in run.json", step_label, exc_info=True)

        await asyncio.shield(track(asyncio.ensure_future(write())))

    async def _settle(step_run: StepRun) -> None:
        # A step's shards settle concurrently; one at a time keeps a later
        # run.json write from landing before an earlier one.
        async with settle_lock:
            await _settle_one(step_run)

    async def _settle_one(step_run: StepRun) -> None:
        """Record a settled step on the workflow and in run.json. A shard
        (``s1[Q1]``) takes its template step's PENDING slot; later shards
        follow it."""
        workflow.steps.append(step_run)
        entry: dict[str, Any] = {
            "step_id": step_run.step_id, "tool": step_run.tool,
            "status": step_run.status, "node_id": step_run.node_id or None,
            "output_dir": step_run.output_dir, "finished_at": _utcnow(),
        }
        if step_run.error:
            entry["error"] = step_run.error
        if step_run.reused:
            entry["reused"] = "identical earlier run"
        _place(entry)
        await asyncio.to_thread(_save_wf_manifest)

    def _place(entry: dict[str, Any]) -> None:
        """Put a step's entry in run.json: over its own earlier entry, else its
        template step's PENDING slot, else after that step's other shards."""
        entries = manifest["steps"]
        label = entry["step_id"]
        base_id = label.split("[", 1)[0]
        slot = next((i for i, e in enumerate(entries) if e["step_id"] == label
                     or (e["step_id"] == base_id and e["status"] == "PENDING")), None)
        if slot is not None:
            entries[slot] = entry
        else:
            last = max((i for i, e in enumerate(entries)
                        if e["step_id"].split("[", 1)[0] == base_id),
                       default=len(entries) - 1)
            entries.insert(last + 1, entry)

    async def _note_started(step_label: str, tool: str, node_id: str, output_dir: str) -> None:
        """Mark a submitted step RUNNING in run.json. It said PENDING until the
        step settled, so a MaxQuant hours into its run read as never begun and
        the agent started the same workflow again (pruk2026 PXD060431)."""
        try:
            async with settle_lock:
                _place({"step_id": step_label, "tool": tool, "status": "RUNNING",
                        "node_id": node_id, "output_dir": output_dir,
                        "note": "running — its own .run/status.json shows progress; "
                                "do not submit it again while it runs"})
                write = track(asyncio.create_task(asyncio.to_thread(_save_wf_manifest)))
                writes = job_manager.pipeline_tables.manifest_writes.setdefault(job_group_id, set())
                writes.add(write)
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    # Cancelling the coroutine cannot stop its file-writing thread.
                    # Drain it before propagating cancellation to the final settlement.
                    while not write.done():
                        try:
                            await asyncio.shield(write)
                        except asyncio.CancelledError:
                            continue
                    write.result()
                    raise
                finally:
                    writes.discard(write)
                    if not writes:
                        job_manager.pipeline_tables.manifest_writes.pop(job_group_id, None)
        except Exception:  # noqa: BLE001 — a note; the database stays the truth
            logger.warning("could not note started step %s in run.json", step_label,
                           exc_info=True)

    # Auto-wire philosopher-database → consumers that need `database_path`.
    # FragPipe templates set msfragger's `database_path: ""` and rely on the
    # database step's decoy FASTA being injected at run time. We do that by
    # (a) adding a synthetic edge for topo ordering so database runs first,
    # and (b) populating params['database_path'] right before submit.
    # The synthetic edges are kept separate so _collect_input_paths still
    # uses real edges only — adding the .fasta to msfragger's input_files
    # would trip its "input must be mzML" validation.
    from topdown_agent.templates.models import TemplateEdge as _Edge
    db_step_id: str | None = next((s.step_id for s in template.steps
                                   if capable(known_specs.get(s.tool), "decoy_database_producer")), None)

    # A FASTA the agent set on a consumer step's `database_path` param. The
    # database node / decoy-fasta consumers (peptideprophet/philosopher-report/
    # crystalc) expose no fasta *input* param, so the agent routinely puts the
    # fasta here instead — the only fasta-shaped knob the canvas surfaces. Used
    # as the fallback fasta source for both the database step (below) and the
    # db-less consumer chains (in the per-step loop) so a natural canvas run
    # doesn't SUBMIT_FAIL on "input validation failed".
    from topdown_agent.templates.semantic_preflight import fasta_database_steps

    consumer_db_fasta: str | None = next(
        (dbp for _sid, dbp in fasta_database_steps(template, overrides, known_specs)), None)

    # A database step's input FASTA canonically comes from the run-level
    # `fasta_path`. We also override the consumer's database_path with the
    # database step's decoy output, making the agent's value there futile while
    # the database step itself starves. When no run-level fasta was given,
    # derive it from the consumer's database_path — the only fasta the chain
    # names. This holds with or without a database step: a db-less chain's
    # decoy-fasta consumers (philosopher-report) draw it as their workflow
    # FASTA, which is what the old R4 "class 2" fallback did by tool name.
    explicit_fasta = fasta_path
    if not fasta_path and consumer_db_fasta:
        logger.info(
            "no run-level fasta; derived the workflow FASTA from a consumer's "
            "database_path=%s",
            consumer_db_fasta,
        )
        fasta_path = consumer_db_fasta

    _fasta_for = chain_fasta(template, explicit_fasta, overrides, known_specs)

    # Compile every runtime-only dependency once. The same plan is returned by
    # /dag/preflight and the Agent approval card, so hidden wiring is visible
    # before execution and cannot drift from the ordering used here.
    from topdown_agent.runtime.dag_plan import compile_execution_plan

    execution_plan = compile_execution_plan(template, specs=known_specs, raw_paths=raw_files, samples=binding_samples)
    synthetic_edges = [
        _Edge(src=src, dst=dst) for src, dst in execution_plan.synthetic_edges
    ]

    topo_edges = list(template.edges) + synthetic_edges

    tool_by_step = {s.step_id: s.tool for s in template.steps}
    outputs_by_shard: dict[tuple[str, str], list[str]] = {}

    # Steps that failed or were skipped. A failure stops only what depends on
    # it: independent branches still run. Stopping the whole walk at the first
    # failure left seven independent per-file steps unsubmitted because the
    # first file was corrupt (cai2019 td_maturation, 2026-09-25).
    broken: set[str] = set()
    # Steps that ran on fewer shards than their upstream produced (a per-run
    # step that carried on past a failed shard). Only another per-run step may
    # build on them; an aggregating step would silently run on a partial batch.
    partial: set[str] = set()
    node_id_by_shard: dict[tuple[str, str], str] = {}

    def _mark_failed(label: str, step_id: str) -> None:
        nonlocal failed_at
        broken.add(step_id)
        if failed_at is None:
            failed_at = label

    # P5-S2 (DESIGN §3.3): a step that rewrote the user's own data stops the whole run, not
    # only its dependents: nothing not yet started starts, and its sibling shards (the same
    # tool on the user's other files) are cancelled.
    halted: list[str] = []
    integrity_rerun: set[str] = set()

    async def _reuse_refused(prior: Mapping[str, Any]) -> bool:
        from topdown_agent.runtime import auto_resume
        return await auto_resume.reuse_refused(
            job_manager, prior, intact_fn=_products_intact, resuming=resume is not None,
        )

    async def _halt(label: str, step_id: str) -> None:
        if not halted:
            halted.append(f"not run: step {label} rewrote the user's original data (INPUT_MODIFIED_USER); "
                          f"步骤 {label} 改写了用户原始数据，运行已停止，未开始的步骤不再运行")
        for (sid, _key), nid in list(node_id_by_shard.items()):
            if sid == step_id and nid:
                with contextlib.suppress(Exception):
                    await job_manager.cancel(nid, "同一步骤的另一个分片改写了用户原始数据，运行已停止")

    async def _skip_halted(label: str, step_id: str, out: Path) -> None:
        _mark_failed(label, step_id)
        await _settle(StepRun(step_id=label, tool=tool_by_step.get(step_id), node_id="",
                              status="SKIPPED", output_dir=str(out), error=halted[0]))

    def _in_shard_order(step_id: str, shards: list) -> None:
        """Put a step's results back in shard order after its shards finished in
        whatever order: the products handed on, the per-shard map a following
        per-run step enumerates, the settled steps and the run's tail."""
        nonlocal tail_node_id
        rank = {key: i for i, key in enumerate(shards)}
        mine = sorted(((k, v) for k, v in outputs_by_shard.items() if k[0] == step_id),
                      key=lambda kv: rank.get(kv[0][1], len(rank)))
        for k, _ in mine:
            del outputs_by_shard[k]
        outputs_by_shard.update(mine)
        ordered = [f for _, outs in mine for f in outs]
        if ordered:
            outputs_by_step[step_id] = list(dict.fromkeys(ordered))
        labels = {f"{step_id}[{key}]": i for i, key in enumerate(shards)}
        idx = [i for i, r in enumerate(workflow.steps) if r.step_id in labels]
        runs = sorted((workflow.steps[i] for i in idx), key=lambda r: labels[r.step_id])
        for i, r in zip(idx, runs):
            workflow.steps[i] = r
        last = next((node_id_by_shard[(step_id, key)] for key in reversed(shards)
                     if (step_id, key) in node_id_by_shard
                     and (step_id, key) in outputs_by_shard), None)
        if last is not None:
            tail_node_id = last

    async def _refuse_shard_name_clash(step: Any, upstream_ids: set[str]) -> bool:
        """Shards pair with their upstream by key name. When a product of one
        upstream run is named like ANOTHER run of that step — runs `a` and
        `a_Q1` where DIA-Umpire turns `a` into `a_Q1.mzML`, or `a` and `a_ms2`
        where topfd writes `a_ms2.msalign` — the pairing hands a shard the
        wrong run's files or none, and it would quietly process different
        spectra. Refuse the step instead (cx review, pending a pairing by
        provenance)."""
        clashes = sorted(
            f"{Path(out).name} (from run {k}) is named like run {stem}"
            for (sid, k), outs in outputs_by_shard.items() if sid in upstream_ids
            for out in outs
            for stem in [shard_key(Path(out).name)]
            if any(has_key_prefix(stem, other) and len(other) > len(k)
                   for other in {kk for s2, kk in outputs_by_shard if s2 == sid} - {k})
        )
        if not clashes:
            return False
        await _settle(StepRun(
            step_id=step.step_id, tool=step.tool, node_id="",
            status="SUBMIT_FAILED",
            output_dir=str(base / step.step_id),
            error=("ambiguous shard names, not run: " + "; ".join(clashes)
                   + ". Rename the input runs so no run is named like another run's product."),
        ))
        _mark_failed(step.step_id, step.step_id)
        return True

    # ── sample-manifest pairing (P3-A2) ──────────────────────────────────────────────────
    # A step is "keyed" when its shards are the manifest's sample_keys (map_over samples, a root
    # step fanned out over the manifest's files, a per-run step following keyed shards). The mode
    # follows the branch a step takes, never a name that happens to match a sample_key.
    reused = dict(reused)
    if resume is not None:
        for sid_, seed_ in resume.seeds.items():
            if seed_.get("done"):
                reused[sid_] = {**seed_, "source": "resume"}
    sample_keyed: set[str] = set()
    shard_sample: dict[tuple[str, str], str] = {}     # (step, shard) -> the sample it stands for
    rebound: set[str] = set()                          # steps whose reuse was refused
    stem_tables: dict[str, dict[str, Any]] = {}        # unsharded step -> who owns its products
    resume_owners: dict[str, str] = {}                 # owners before this pass's exclusions
    if (resume is not None and excluded_samples and samples_full is not None
            and any(capable(known_specs.get(step.tool), "sample_grouped_report") for step in template.steps)):
        # Excluded shards are absent from seeds, but completed reports still
        # record their inputs. Keep those original owners while classifying groups.
        for fact in await job_manager._store.list_nodes_by_job_group(job_group_id):
            meta = fact.metadata or {}
            sk = meta.get("sample_key")
            if (fact.status == "COMPLETED" and sk in excluded_samples
                    and isinstance(meta.get("workflow_step_id"), str)):
                resume_owners.update({p_: sk for p_ in fact.output_files})

    def _report_table_owners(sid: str, outs: list[str], read: list[str],
                             owner: Mapping[str, str]) -> dict[str, Any]:
        report = report_nodes.get(sid)
        if report is None:
            return {}
        output_dir = report.output_dir or (report.metadata or {}).get("reused_output_dir")
        return sample_mod.report_table_owners(
            outs, read, output_dir, report.params.get("experiments"), owner)

    def _step_keyed(step: Any, spec: Any, parents_: list[str]) -> bool:
        if samples is None:
            return False
        mo = getattr(step, "map_over", None)
        if mo == sample_mod.MAP_OVER_SAMPLES:
            return True
        if mo:
            return False
        if not parents_:
            return (fans_out_inputs(spec, step_params(step, overrides, None)[0])
                    and any(samples.key_of_file(p) for p in raw_files))
        if getattr(spec, "fanout_with_upstream", False):
            sharded_ = {sid for sid, _ in outputs_by_shard}
            sp = [p for p in parents_ if p in sharded_]
            return bool(sp) and all(p in sample_keyed for p in sp)
        return False

    def _ancestors_of(step_id: str) -> set[str]:
        seen: set[str] = set()
        todo = [step_id]
        while todo:
            cur = todo.pop()
            for e in topo_edges:
                if e.dst == cur and e.src not in seen:
                    seen.add(e.src)
                    todo.append(e.src)
        return seen

    def _sample_pairing(step_id: str) -> tuple[dict[str, Any], str | None, dict[str, str]]:
        """Whose each product of the steps before ``step_id`` is, worked out once per step.

        Returns (per, error, owner): ``per[sid]`` is ``{key: files}`` for a step sharded by
        sample, or, for an unsharded one, ``{"owned": {key: files}, "shared": files}``; ``error``
        names products that cannot be tied to one sample (only those of this step's ancestors);
        ``owner`` maps a product file to its sample."""
        anc = _ancestors_of(step_id)
        sharded_ = {sid for sid, _ in outputs_by_shard}
        owner: dict[str, str] = {}
        for (sid, key), outs in outputs_by_shard.items():
            sk = shard_sample.get((sid, key))
            if sk is not None:
                owner.update({o: sk for o in outs})
        per: dict[str, Any] = {}
        unclear: list[str] = []
        unmatched: list[str] = []
        for sid, outs in outputs_by_step.items():
            if sid not in anc:
                continue
            if sid in sharded_:
                groups: dict[str, list[str]] | None = {}
                for (s2, key), souts in outputs_by_shard.items():
                    if s2 != sid:
                        continue
                    sk = shard_sample.get((s2, key))
                    if sk is None:
                        groups = None        # sharded by names of its own: matched by name
                        break
                    groups.setdefault(sk, []).extend(souts)
                per[sid] = groups
                continue
            tbl = stem_tables.get(sid)
            if tbl is None:
                read = step_inputs.get(sid)
                stems = (sample_mod.input_stems(read, samples, owner) if read is not None
                         # a reused step whose reads are unknown: the sample names stand for them
                         else {k: frozenset({k}) for k in samples.keys})
                owned: dict[str, list[str]] = {}
                shared: list[str] = []
                bad: list[str] = []
                lost: list[str] = []
                table_owners = _report_table_owners(sid, outs, read or [], owner)
                for p in outs:
                    if _shared_product(p, known_specs.get(tool_by_step.get(sid))):
                        kind, key = sample_mod.SHARED, None
                    else:
                        kind, key = table_owners.get(p, sample_mod.attribute(Path(p).name, stems))
                    if kind == sample_mod.OWNED:
                        owned.setdefault(key, []).append(p)
                    elif kind == sample_mod.AMBIGUOUS:
                        bad.append(p)
                    else:
                        shared.append(p)
                if len(samples.keys) > 1:
                    lost = sample_mod.unmatched_products(shared, stems)
                tbl = stem_tables[sid] = {"owned": owned, "shared": shared, "bad": bad, "lost": lost}
            per[sid] = tbl
            for key, files in tbl["owned"].items():
                owner.update({f: key for f in files})
            unclear += tbl["bad"]
            unmatched += tbl["lost"]
        error = None
        if unclear:
            error = ("[PAIRING_AMBIGUOUS] cannot tell which sample these files belong to: "
                     + ", ".join(sorted(Path(u).name for u in set(unclear)))
                     + ". Two samples share a file name stem; give them distinct file names.")
        elif unmatched:
            error = ("[PAIRING_UNMATCHED] these files belong to no sample, so no sample can "
                     "take them: " + ", ".join(sorted(Path(u).name for u in set(unmatched)))
                     + ". Their producer read files none of the manifest's rows name.")
        return per, error, owner

    async def _shards_rebound(step_id: str, prior: Mapping[str, Any], keyed: bool) -> list[str]:
        """The keys of a reused step's shards whose recorded sample file is no longer the file
        the manifest names for that key (v2 swapped or replaced it): their products are another
        sample's data under this key. A shard with no recorded file cannot be trusted either."""
        out: list[str] = []
        for key, shard_prior in (prior.get("shards") or {}).items():
            fact = (await job_manager._store.get_node(str(shard_prior["node_id"]))
                    if shard_prior.get("node_id") else None)
            meta = (fact.metadata or {}) if fact is not None else {}
            sk = key
            if not keyed:
                # a shard named by something else (map_over: <step>) answers to the sample it
                # recorded; one that never recorded a sample is not tied to any
                sk = meta.get("sample_key")
                if not sk:
                    continue
            was = meta.get("sample_file")
            now = samples.files.get(sk)
            if not was or now is None or path_key(was) != path_key(now):
                out.append(key)
        return out

    async def _derived_stale(step: Any, prior: Mapping[str, Any]) -> list[str]:
        """The manifest-derived parameters of a reused step that the manifest now gives other values
        for than its recorded run(s) had (a regrouped manifest): its results are for the old groups."""
        ids = [str(v["node_id"]) for v in (prior.get("shards") or {}).values() if v.get("node_id")]
        ids = ids or ([str(prior["node_id"])] if prior.get("node_id") else [])
        mine = {**(step.params or {}), **overrides.get(step.step_id, {})}
        out: list[str] = []
        for nid in ids:
            node = await job_manager._store.get_node(nid)
            if node is not None:
                out += sample_derive.stale_keys(known_specs.get(step.tool), mine, node.params or {}, samples,
                                                custom_groups=custom_groups,
                                                per_run=step.step_id in lfq_reports)
        return out

    # Walk topological order; each step waits for its predecessor.
    for step in _topological_order(list(template.steps), topo_edges):
        if halted:
            await _skip_halted(step.step_id, step.step_id, base / step.step_id)
            continue
        upstream = {e.src for e in topo_edges if e.dst == step.step_id}
        step_parents = [e.src for e in template.edges if e.dst == step.step_id]
        step_keyed = _step_keyed(step, known_specs.get(step.tool), step_parents)
        if step_keyed:
            sample_keyed.add(step.step_id)
        if samples is not None and step.step_id in reused:
            prior_ = reused[step.step_id]
            moved = (_shards_rebound(step.step_id, prior_, step_keyed) if prior_.get("shards")
                     else None)
            stale = (await moved) if moved is not None else []
            stale += await _derived_stale(step, prior_)
            if stale or upstream & rebound:
                # its recorded shards belong to other files than the manifest now names (or an
                # upstream step of them is being run again): run it, do not hand them on
                del reused[step.step_id]
                rebound.add(step.step_id)
                logger.info("step %s: reused shards not trusted (%s)", step.step_id,
                            ", ".join(stale) or "upstream rerun")
        if step.step_id in reused and (
            upstream & integrity_rerun
            or (not reused[step.step_id].get("accepted") and await _reuse_refused(reused[step.step_id]))
        ):
            # P5-S2: its products were rewritten by a later run (or cannot be confirmed), or an
            # upstream step is run again for that reason: run it, do not hand them on.
            del reused[step.step_id]
            integrity_rerun.add(step.step_id)
            logger.info("step %s: reused products not trusted (input integrity)", step.step_id)
        if upstream & integrity_rerun:
            from topdown_agent.runtime import auto_resume
            if auto_resume.drop_stale_shards(resume_shards, step.step_id):
                integrity_rerun.add(step.step_id)
        # A per-run step (fanout_with_upstream, or map_over samples: one shard per sample) behind
        # a sharded upstream lacks only the shard that failed, not the whole step.
        follows_shards = (getattr(known_specs.get(step.tool), "fanout_with_upstream", False)
                          or getattr(step, "map_over", None) == sample_mod.MAP_OVER_SAMPLES)
        if follows_shards:
            # A per-run step behind a fanned-out upstream carries on with the
            # shards that did complete; the failed run is simply absent, and
            # this step is marked partial so no aggregate builds on it.
            upstream_broken = sorted(
                b for b in upstream & broken
                if not any(sid == b for sid, _ in outputs_by_shard))
            if (not upstream_broken and upstream & (broken | partial)
                    and step.step_id not in reused):
                partial.add(step.step_id)
        else:
            upstream_broken = sorted(upstream & (broken | partial))
        if upstream_broken and step.step_id not in reused:
            broken.add(step.step_id)
            await _settle(StepRun(
                step_id=step.step_id, tool=step.tool, node_id="",
                status="SKIPPED",
                output_dir=str(base / step.step_id),
                error="not run: upstream step " + ", ".join(
                    f"{b} ran on a partial batch" if b in partial else f"{b} did not complete"
                    for b in upstream_broken),
            ))
            continue
        if step.step_id in reused:
            prior = reused[step.step_id]
            outputs_by_step[step.step_id] = [
                str(p) for p in prior.get("output_files") or ()]
            if raw_nid := str(prior.get("node_id") or ""):
                usable = await verify_mod.usable_accepted_parent(
                    job_manager._store, raw_nid, accepted=bool(prior.get("accepted")))
                if usable:
                    node_id_by_step[step.step_id] = usable
                if tab_id and prior.get("source") == "pinned":
                    pinned_fact = await job_manager._store.get_node(str(prior["node_id"]))
                    owner = await _node_tab(job_manager._store, pinned_fact) if pinned_fact else None
                    if owner and owner != tab_id:
                        foreign_pinned[step.step_id] = str(prior["node_id"])
                if samples is not None and not prior.get("shards"):
                    # what the earlier run read decides whose its products are (P3-A2 fix1)
                    fact = await job_manager._store.get_node(str(prior["node_id"]))
                    if fact is not None and capable(known_specs.get(step.tool), "sample_grouped_report"):
                        report_nodes[step.step_id] = fact
                    groups = (fact.metadata or {}).get("resolved_inputs") if fact else None
                    if groups:
                        step_inputs[step.step_id] = [
                            f for g in groups for f in (g.get("files") or ())]
            if (prior.get("source") == "resume" and excluded_samples and samples_full is not None
                    and not prior.get("shards") and step.step_id in step_inputs):
                # an unsharded step of this very run that read every sample: what it made for an
                # excluded sample does not go on (design 5.5, owner() filter)
                stems = sample_mod.input_stems(step_inputs[step.step_id], samples_full, resume_owners)
                table_owners = _report_table_owners(
                    step.step_id, outputs_by_step[step.step_id], step_inputs[step.step_id], resume_owners)
                kinds = {p_: table_owners.get(p_, sample_mod.attribute(Path(p_).name, stems))
                         for p_ in outputs_by_step[step.step_id]}
                # Keep the original owners for later reused reports, including
                # members excluded from the inputs of this pass.
                resume_owners.update({p_: k_ for p_, (kind_, k_) in kinds.items()
                                      if kind_ == sample_mod.OWNED})
                outputs_by_step[step.step_id] = [
                    p_ for p_ in outputs_by_step[step.step_id]
                    if kinds[p_] not in
                    {(sample_mod.OWNED, k_) for k_ in excluded_samples}]
            # A fanned-out step reused by a scoped rerun keeps its shards, so a
            # per-run step after it still runs one shard at a time.
            for key, shard_prior in (prior.get("shards") or {}).items():
                outputs_by_shard[(step.step_id, key)] = [
                    str(p) for p in shard_prior.get("output_files") or ()]
                if shard_prior.get("node_id"):
                    node_id_by_shard[(step.step_id, key)] = str(shard_prior["node_id"])
                if samples is not None:
                    # whose shard it is: the key itself, or what the earlier node recorded
                    sk = key if step_keyed else None
                    if sk is None and shard_prior.get("node_id"):
                        fact = await job_manager._store.get_node(str(shard_prior["node_id"]))
                        sk = (fact.metadata or {}).get("sample_key") if fact else None
                    if sk:
                        shard_sample[(step.step_id, key)] = sk
                        resume_owners.update({p_: sk for p_ in outputs_by_shard[(step.step_id, key)]})
            if prior.get("source") != "resume" or prior.get("accepted"):
                st, rk = (("COMPLETED", "accepted") if prior.get("accepted")
                          else ("REUSED", prior.get("source") or "pinned"))
                for entry in manifest["steps"]:
                    if entry["step_id"] == step.step_id:
                        entry.update(status=st, node_id=prior.get("node_id"), reused=rk)
                await asyncio.to_thread(_save_wf_manifest)
            continue
        is_verify = getattr(step, "kind", "tool") == "verify"
        spec = None if is_verify else known_specs.get(step.tool)
        if spec is None and not is_verify:
            await _settle(StepRun(step_id=step.step_id, tool=step.tool, node_id="", status="SUBMIT_FAILED",
                                  output_dir=str(base / step.step_id), error=f"unknown tool: {step.tool}"))
            _mark_failed(step.step_id, step.step_id)
            continue
        from topdown_agent.service.binding import binding_record, step_sample_keys
        try:
            selected_keys = step_sample_keys(step, binding_samples, spec)
        except ValueError as exc:
            await _settle(StepRun(
                step_id=step.step_id, tool=step.tool, node_id="", status="SUBMIT_FAILED",
                output_dir=str(base / step.step_id), error=str(exc)))
            _mark_failed(step.step_id, step.step_id)
            continue
        parents = [e.src for e in template.edges if e.dst == step.step_id]
        # `map_over` fans a step out over the artifacts of an upstream step
        # (DIA-Umpire's _Q1/_Q2/_Q3): FragPipe rescores each separately, and
        # folding them into one execution silently kept only the first.
        shard_ids: list[str] = []
        shards: list[str | None] = [None]
        root_fanout_inputs: dict[str, list[str]] = {}
        if getattr(step, "map_over", None) == sample_mod.MAP_OVER_SAMPLES:
            # One shard per sample of the manifest, keyed by sample_key (P3-A2). A sample an
            # upstream sharded step did not finish is not started: it is missing there, and
            # a step that follows a partial batch is marked partial like any other.
            if samples is None:
                await _settle(StepRun(
                    step_id=step.step_id, tool=step.tool, node_id="",
                    status="SUBMIT_FAILED", output_dir=str(base / step.step_id),
                    error="map_over 'samples' needs a sample manifest, and this run has none"))
                _mark_failed(step.step_id, step.step_id)
                continue
            sharded_parents = {sid for sid, _ in outputs_by_shard if sid in parents}
            shard_ids = [k for k in samples.keys
                         if (selected_keys is None or k in selected_keys)
                         and all((sid, k) in outputs_by_shard for sid in sharded_parents)]
            if not shard_ids:
                await _settle(StepRun(
                    step_id=step.step_id, tool=step.tool, node_id="",
                    status="SUBMIT_FAILED", output_dir=str(base / step.step_id),
                    error="map_over 'samples': no sample has the products of the steps before this one"))
                _mark_failed(step.step_id, step.step_id)
                continue
            if not parents:
                root_fanout_inputs = {k: [samples.files[k]] for k in shard_ids}
            shards = list(shard_ids)
        elif getattr(step, "map_over", None):
            if samples is not None:
                # `map_over: <step id>` still shards by the first dot of a name: dotted sample
                # names would be merged into one shard, so refuse like the preflight does.
                clashes = shard_key_clashes(samples.files.values())
                if clashes:
                    await _settle(StepRun(
                        step_id=step.step_id, tool=step.tool, node_id="",
                        status="SUBMIT_FAILED", output_dir=str(base / step.step_id),
                        error=("[SHARD_KEY_CLASH] " + "; ".join(clashes)
                               + f"; map_over '{step.map_over}' splits by the file name up to its "
                               "first dot, so these samples would be merged into one. Use "
                               "map_over: samples, or rename the runs.")))
                    _mark_failed(step.step_id, step.step_id)
                    continue
            shard_ids = shard_keys(
                [Path(p) for p in outputs_by_step.get(step.map_over, [])]
            )
            if await _refuse_shard_name_clash(step, {step.map_over}):
                continue
            if samples is not None and shard_ids:
                # the shards are named after the products (`A_Q1`), but each product has an
                # owner: keep it, a later per-sample step and A4's exclusion need it
                _, _, owner_ = _sample_pairing(step.step_id)
                from_: dict[str, set[str | None]] = {}
                for p_ in outputs_by_step.get(step.map_over, []):
                    for k_ in shard_keys([Path(p_)]):
                        from_.setdefault(k_, set()).add(owner_.get(p_))
                for k_, owners_ in from_.items():
                    if len(owners_) == 1 and None not in owners_:
                        shard_sample[(step.step_id, k_)] = next(iter(owners_))
            if not shard_ids:
                saw = await asyncio.to_thread(
                    beneath_io.call_with_anchor, ws_anc, _fanout_saw,
                    outputs_by_step.get(step.map_over, []), base / step.map_over,
                )
                await _settle(StepRun(
                    step_id=step.step_id, tool=step.tool, node_id="",
                    status="SUBMIT_FAILED",
                    output_dir=str(base / step.step_id),
                    error=f"map_over '{step.map_over}' produced no shardable artifacts ({saw})",
                ))
                _mark_failed(step.step_id, step.step_id)
                continue
            shards = list(shard_ids)
        elif parents and getattr(spec, "fanout_with_upstream", False) and any(
            sid in parents for sid, _ in outputs_by_shard
        ):
            # One run per shard of a fanned-out upstream (topfd → toppic):
            # the step takes one spectrum file, so it follows the upstream's
            # runs instead of receiving all of them at once.
            # Only shards every sharded parent completed: a parent missing the
            # shard would otherwise hand over its whole, cross-sample output.
            sharded_parents = {sid for sid, _ in outputs_by_shard if sid in parents}
            # shards named by sample_key pair exactly, so the first-dot clash check does not apply
            if not step_keyed and await _refuse_shard_name_clash(step, sharded_parents):
                continue
            shard_ids = [
                key for key in dict.fromkeys(
                    k for sid, k in outputs_by_shard if sid in sharded_parents)
                if all((sid, key) in outputs_by_shard for sid in sharded_parents)
                and (selected_keys is None or all(
                    shard_sample.get((sid, key)) in selected_keys for sid in sharded_parents))
            ]
            if selected_keys is not None and not shard_ids:
                await _settle(StepRun(
                    step_id=step.step_id, tool=step.tool, node_id="", status="SUBMIT_FAILED",
                    output_dir=str(base / step.step_id),
                    error="sample_keys: no sample has the products of the steps before this one"))
                _mark_failed(step.step_id, step.step_id)
                continue
            shards = list(shard_ids)
        elif not parents and fans_out_inputs(spec, step_params(step, overrides, None)[0]):
            owners = {p: shard_sample[(sid, key)]
                      for (sid, key), paths in outputs_by_shard.items()
                      if (sid, key) in shard_sample for p in paths}
            root_fanout_inputs = root_fanout_axes(
                template, step, spec, outputs_by_step, raw_files, _fasta_for(step.step_id),
                annotation_path, known_specs, samples=samples, selected_keys=selected_keys,
                owners=owners, binding_samples=binding_samples)
            if root_fanout_inputs:
                shard_ids = list(root_fanout_inputs)
                shards = list(shard_ids)
        if step_keyed:
            shard_sample.update({(step.step_id, k): k for k in shards if k is not None})
        if shards != [None]:
            # List every shard now, so a cancel that stops the fan-out leaves the
            # ones that never started in run.json (SKIPPED) rather than missing.
            entries = manifest["steps"]
            at = next((i for i, e in enumerate(entries)
                       if e["step_id"] == step.step_id and e["status"] == "PENDING"), None)
            if at is not None:
                entries[at:at + 1] = [{"step_id": f"{step.step_id}[{k}]", "tool": step.tool, "status": "PENDING"}
                                      for k in shards]
                await asyncio.to_thread(_save_wf_manifest)

        pairing: dict[str, Any] = {}
        pairing_error: str | None = None
        if step_keyed and shards != [None]:
            pairing, pairing_error, _ = _sample_pairing(step.step_id)

        async def _run_shard(shard: str | None, *, step: Any = step) -> None:
            try:
                await _run_shard_body(shard)
            finally:
                key = owned_pending.pop((step.step_id, shard), None)
                fut = pending_in_run.get(key) if key is not None else None
                if fut is not None and not fut.done():
                    fut.set_result(None)

        async def _run_shard_body(shard: str | None, *, step=step, parents=parents, is_verify=is_verify) -> None:
            nonlocal head_node_id, tail_node_id
            step_label = step.step_id if shard is None else f"{step.step_id}[{shard}]"
            from topdown_agent.runtime import auto_resume
            raw_seed = resume_shards.get((step.step_id, shard)) if shard is not None else None
            seed, untrusted = await auto_resume.trusted_shard_seed(job_manager, raw_seed, intact_fn=_products_intact)
            if untrusted:
                integrity_rerun.add(step.step_id)
            if seed is not None:
                # finished by the first pass of this run: taken over, not run (design 5.5)
                outputs_by_shard[(step.step_id, shard)] = [str(f) for f in seed.get("output_files") or ()]
                node_id_by_shard[(step.step_id, shard)] = str(seed["node_id"])
                node_id_by_step[step.step_id] = str(seed["node_id"])
                if seed.get("sample_key"):
                    shard_sample[(step.step_id, shard)] = seed["sample_key"]
                prev = outputs_by_step.get(step.step_id, [])
                outputs_by_step[step.step_id] = prev + [
                    f for f in outputs_by_shard[(step.step_id, shard)] if f not in prev]
                tail_node_id = str(seed["node_id"])
                return
            if is_verify:
                if halted:
                    await _skip_halted(step_label, step.step_id, base / step_dirname(step.step_id, shard))
                    return
                nid, ok_v = await verify_mod.run_dag_shard(job_manager, {
                    "template": template, "step": step, "shard": shard, "step_label": step_label, "parents": parents,
                    "output_root": base, "thread_id": thread_id, "job_group_id": job_group_id, "tab_id": tab_id,
                    "step_out": base / step_dirname(step.step_id, shard), "workflow": workflow, "samples": samples,
                    "outputs_by_step": outputs_by_step, "outputs_by_shard": outputs_by_shard,
                    "shard_sample": shard_sample, "node_id_by_step": node_id_by_step, "settle": _settle,
                    "node_id_by_shard": node_id_by_shard, "mark_failed": _mark_failed,
                    "head_missing": head_node_id is None, "workspace_root": ws_anc})
                head_node_id = nid if nid and head_node_id is None else head_node_id
                tail_node_id = nid if ok_v and nid else tail_node_id
                return
            # Pair with the matching shard of every sharded upstream step —
            # tools rarely put the run name in their output files, so matching
            # by filename would hand one shard every sibling's results.
            view = dict(outputs_by_step)
            sample_mode = step_keyed and shard is not None
            if sample_mode:
                # By provenance (P3-A2): a sharded upstream hands over exactly its own shard;
                # an unsharded one (a search that read every file) is split by who its inputs
                # were (worked out once for the step, above). A product nobody can be named
                # for stops the step.
                if pairing_error:
                    await _settle(StepRun(
                        step_id=step_label, tool=step.tool, node_id="",
                        status="SUBMIT_FAILED", output_dir=str(base / step.step_id),
                        error=pairing_error))
                    _mark_failed(step_label, step.step_id)
                    return
                for sid, entry in pairing.items():
                    if sid in {s_ for s_, _ in outputs_by_shard}:
                        if entry is None:
                            # sharded by names of its own (DIA-Umpire's _Q1): the boundary rule
                            view[sid] = [str(p) for p in select_shard(
                                [Path(x) for x in view[sid]], shard, samples.keys)]
                        else:
                            view[sid] = list(entry.get(shard, []))
                    else:
                        view[sid] = [p for p in entry["owned"].get(shard, [])] + list(entry["shared"])
            elif shard is not None and not root_fanout_inputs:
                for (sid, key), outs in outputs_by_shard.items():
                    # shards of a step keyed by sample are named by sample_key, not by a run
                    # name: they are matched below by file name like any other product
                    if key == shard and sid not in sample_keyed:
                        view[sid] = list(outs)
                # Typed slots are mostly single-valued (Percolator takes exactly
                # one .pin), so the shard has to be picked BEFORE binding: an
                # unsharded upstream that wrote one artifact per run — MSFragger
                # writes all three .pin in one go — would otherwise have its
                # first artifact chosen for every shard, and the filter below
                # would leave the other shards with nothing.
                view = {
                    sid: [str(p) for p in select_shard(
                        [Path(x) for x in outs], shard, shard_ids)]
                    for sid, outs in view.items()
                }
            resolution = None
            try:
                resolution, input_paths = step_input_paths(
                    template, step, spec, view, raw_files, _fasta_for(step.step_id),
                    annotation_path, known_specs, strict_single=sample_mode, samples=binding_samples,
                    sample_key=shard if sample_mode else None,
                    shard_id=shard if root_fanout_inputs else None, shard_ids=shard_ids,
                    paired_sources=(sid for sid, entry in pairing.items() if entry is not None),
                    defer_workflow=False,
                )
            except ValueError as exc:
                await _settle(StepRun(
                    step_id=step_label, tool=step.tool, node_id="",
                    status="SUBMIT_FAILED",
                    output_dir=str(base / step.step_id),
                    error=str(exc),
                ))
                _mark_failed(step_label, step.step_id)
                return
            if shard is None:
                step_inputs[step.step_id] = list(input_paths)
            elif not sample_mode and not root_fanout_inputs:
                # The mapped step may not be sharded itself — MSFragger writes
                # all three .pin files in one run — so pair by shard key and
                # keep artifacts that belong to no shard (the FASTA, a library).
                input_paths = [
                    str(p) for p in select_shard(
                        [Path(x) for x in input_paths], shard, shard_ids
                    )
                ]
            # The node each parent ran as for THIS shard, falling back to the
            # step's node for unsharded parents.
            parent_nodes = dict(node_id_by_step)
            if shard is not None:
                # The parent shard whose products this shard actually reads —
                # provenance, not key names: a per-run chain (a → a) and a
                # map_over child (DIA-Umpire run a → a_Q1) both resolve, and a
                # run literally named a_Q1 cannot be mistaken for a's output.
                wanted = set(input_paths)
                matched: set[str] = set()
                for (sid, key), outs in outputs_by_shard.items():
                    if (sid, key) in node_id_by_shard and wanted.intersection(outs):
                        parent_nodes[sid] = node_id_by_shard[(sid, key)]
                        matched.add(sid)
                # A parent whose products this shard did not read directly
                # (it binds the workflow's raw files, say): fall back to the
                # longest parent shard key the child's shard starts with.
                best: dict[str, tuple[int, str]] = {}
                for (sid, key), nid in node_id_by_shard.items():
                    if sample_mode:
                        # exact: `A10` is not a child of `A1`
                        if sid not in matched and key == shard:
                            best[sid] = (len(key), nid)
                        continue
                    if (sid not in matched and shard.startswith(key)
                            and len(key) > best.get(sid, (-1, ""))[0]):
                        best[sid] = (len(key), nid)
                parent_nodes.update({sid: nid for sid, (_, nid) in best.items()})
            input_specs = _build_input_specs(
                input_paths, parents, parent_nodes,
                staged_as=_staged_names(resolution, spec) if resolution else None,
            )
            params, db_inject = step_params(step, overrides, resolution)
            # What the manifest adds for an aggregating step (P3-A3): the report's experiments, the
            # IonQuant annotation per group. A value the caller or the template already set stays.
            derived: dict[str, Any] = {}
            if samples is not None or step.step_id in lfq_reports:
                try:
                    got = sample_derive.derive(known_specs.get(step.tool), params, samples, samples_cache,
                                               custom_groups=custom_groups,
                                               per_run=step.step_id in lfq_reports)
                    if got.files:
                        await asyncio.to_thread(
                            sample_derive.write_files, got.files,
                            root=workspace or output_root.parent, workspace_root=ws_anc)
                except (sample_derive.DeriveError, OSError) as exc:
                    await _settle(StepRun(
                        step_id=step_label, tool=step.tool, node_id="",
                        status="SUBMIT_FAILED", output_dir=str(base / step.step_id), error=str(exc)))
                    _mark_failed(step_label, step.step_id)
                    return
                derived = got.params
                params = {**params, **derived}
            # What the run will really use (P2-Q4): resources capped to this host (PF-33) before the
            # gate, the fingerprint and the command line see them, and the record of every override.
            caller = overrides.get(step.step_id, {})
            eff = param_record.effective(
                spec, graph=step.params or {}, params=params, total=resource_gate.GATE.total,
                bound={**{r["param"]: params[r["param"]] for r in (resolution.bindings if resolution else ())
                          if r.get("param") and r["param"] not in caller}, **derived})
            uncapped = params
            params = eff.run_params
            step_out = base / step_dirname(step.step_id, shard)


            # Lineage parent: the most recent upstream step's node (sequential
            # walk → that's the previous iteration's tail). Fits JobManager's
            # tree-shaped lineage even when the DAG has diamonds (extra inputs
            # still flow via input_specs, only the lineage edge collapses).
            # A reused parent carried in by files alone has no node to hang under.
            parent_for_lineage: str | None = next((parent_nodes[p] for p in parents if p in parent_nodes), None)
            foreign_from = sorted({foreign_pinned[p] for p in parents if p in foreign_pinned})
            if foreign_from and parent_for_lineage in foreign_from:
                parent_for_lineage = None
            if parent_for_lineage is None:
                # A root step hangs under the DATASET node of the run it reads,
                # so the lineage renders "dataset → msconvert → …" and the
                # canvas can group trees by dataset; without it a template
                # submission left orphan roots and the tab header had nothing
                # to group on. The hardcoded pipeline did this with its
                # `spectrum_file`; the equivalent here is whichever workflow
                # input this step actually resolved — so a root that reads only
                # a FASTA (a philosopher-database step) stays unanchored, and a
                # fanned-out root anchors each shard under its own run.
                anchor = next((p for p in input_paths if p in raw_files), None)
                if anchor is None and foreign_from and raw_files:
                    anchor = raw_files[0]       # kept under this run's dataset, not the source tab's node
                if anchor is not None:
                    parent_for_lineage = await job_manager.ensure_dataset_node(
                        anchor, thread_id,
                    )

            # 为 tree_builder 注入工作流标签：
            # - 头节点带 template_id（用于在 YAML 中以 `template:` 标记整棵子树）
            # - 每个节点带 workflow_step_id（用于显示原始 step_id 而非 tool 名）
            # `map_over` is kept so a later scoped rerun can tell a run made over the
            # step's own axis from one made without it (None = made unsharded by axis).
            step_metadata: dict[str, Any] = {"workflow_step_id": step_label,
                                             "map_over": getattr(step, "map_over", None),
                                             "input_bindings": binding_record(getattr(step, "inputs", ()))}
            if selected_keys is not None:
                from topdown_agent.service.binding import selection_record
                step_metadata["input_sample_selection"] = selection_record(step.inputs, binding_samples)
                step_metadata["input_sample_manifest"] = {
                    "manifest_id": samples.manifest_id, "version": samples.version,
                    "content_hash": samples.content_hash}
            if shard is not None and (step.step_id, shard) in shard_sample:
                step_metadata["sample_key"] = shard_sample[(step.step_id, shard)]
            if sample_mode:
                # which file the key named when this ran: a later rerun reuses the shard only
                # if the manifest still binds the key to it
                step_metadata["sample_file"] = samples.files[shard]
            elif "sample_key" in step_metadata and step_metadata["sample_key"] in samples.files:
                step_metadata["sample_file"] = samples.files[step_metadata["sample_key"]]
            if step.step_id in partial:
                step_metadata["partial_batch"] = True
            if getattr(spec, "reuse_completed_runs", False):
                # Parameters are stored as given, before defaults and binary are
                # filled in: the version keeps a run of another build from reuse.
                step_metadata["tool_version"] = spec.version
            if tab_id:
                step_metadata["tab_id"] = tab_id
            if foreign_from:
                step_metadata["pinned_from"] = foreign_from
            if head_node_id is None:
                step_metadata["template_id"] = template.id
            step_metadata["param_record"] = eff.record()
            step_metadata["resolved_inputs"] = _attribute_inputs(
                input_paths=input_paths,
                outputs_by_step=outputs_by_step,
                tool_by_step=tool_by_step,
                db_inject=db_inject,
            )

            # Two steps of this run doing the same thing run once: seven
            # identical flashdeconv root steps each fanned out over the same
            # seven files, 49 runs for 7 results (cai2019 goal run). Built-in
            # tools only: a workspace tool may read its output directory or
            # step name, which differ between the two steps. The key keeps the
            # inputs in order and with the names they are staged under. An
            # identical run of another workflow still under way is waited for.
            # The step's identity (P2-M2): unknown (a digest is missing) or a
            # forced rerun means no reuse and no waiting, of any of the three kinds.
            try:
                # One at a time, first come first served: hashing off the loop
                # must not reorder the steps (shards) that reach here together.
                async with identity_lock:
                    service = getattr(job_manager, "_service", None)
                    runtime = await asyncio.to_thread(identity_mod.resolve_runtime, service, spec)
                    if runtime.params and (eff_cfg := param_record.apply_runtime_params(
                        spec, eff, graph=step.params or {}, params={**uncapped, **runtime.params},
                        total=resource_gate.GATE.total,
                    )) is not None:
                        # The configured parameters are merged after the step's own, so a cap or
                        # derived-parameter change they trigger is part of the record.
                        step_metadata["param_record"] = eff_cfg.record()
                    identity_mod.set_cache_file(
                        Path(job_manager.job_store.db_path).with_name("file_digests.jsonl"))
                    identity = await asyncio.to_thread(
                        build_identity, spec, params, input_specs, runtime)
            except Exception:  # noqa: BLE001
                logger.exception("identity of step %s not computed", step.step_id)
                identity = None
            if identity is not None:
                step_metadata["identity"] = identity
            allow_reuse = reuse and (step.tool not in draft_set)
            can_share = allow_reuse and bool((identity or {}).get("key"))
            same_key = (step.tool, compute_params_fingerprint(params), tuple(
                (s.path, s.staged_as, s.name) for s in input_specs),
                (identity or {}).get("run_key"))
            builtin = TOOL_SPECS.get(step.tool) is spec
            # Two steps of one run share a service, so the program need not be known.
            in_run = builtin and allow_reuse and bool((identity or {}).get("run_key"))
            builtin = builtin and can_share
            prior = done_in_run.get(same_key) if in_run else None
            if prior is None and in_run:
                pending = pending_in_run.get(same_key)
                if pending is not None:
                    done = await asyncio.shield(pending)
                    if done is not None:
                        prior = done
                else:
                    pending_in_run[same_key] = asyncio.get_running_loop().create_future()
                    owned_pending[(step.step_id, shard)] = same_key
            if prior is None and builtin:
                prior = await _join_in_flight(
                    job_manager, thread_id, step.tool, spec, params, input_specs, identity)
            if prior is None and can_share and getattr(spec, "reuse_completed_runs", False):
                prior = await _reusable_run(
                    job_manager, thread_id, step.tool, spec, params, input_specs, identity)
            if prior is not None:
                # A node of this run for the step, pointing at the products it
                # reuses: scoped reruns, the canvas and the run's status find the
                # step by its own label and metadata, not the original's.
                alias_id = await job_manager.record_reused(
                    prior, tool=step.tool, input_specs=input_specs, params=params,
                    parent_node_id=parent_for_lineage, thread_id=thread_id,
                    job_group_id=job_group_id, metadata=step_metadata)
                node_id_by_step[step.step_id] = alias_id
                if shard is None and capable(known_specs.get(step.tool), "sample_grouped_report"):
                    report_nodes[step.step_id] = prior
                if shard is not None:
                    node_id_by_shard[(step.step_id, shard)] = alias_id
                await _settle(StepRun(
                    step_id=step_label, tool=step.tool, node_id=alias_id,
                    status="COMPLETED",
                    output_dir=(prior.output_dir or (prior.metadata or {}).get("reused_output_dir")
                                or str(step_out)),
                    output_files=list(prior.output_files), reused=True,
                ))
                prev = outputs_by_step.get(step.step_id, [])
                outputs_by_step[step.step_id] = prev + [
                    f for f in prior.output_files if f not in prev]
                if shard is not None:
                    outputs_by_shard[(step.step_id, shard)] = list(prior.output_files)
                tail_node_id = alias_id
                return

            if halted:
                await _skip_halted(step_label, step.step_id, step_out)
                return
            if resume is not None:
                from topdown_agent.runtime.auto_resume import prepare_resume_step_dir
                step_out = await asyncio.to_thread(
                    prepare_resume_step_dir, step_out, only_nonempty=True, workspace_root=ws_anc)
            submit_extra: dict[str, Any] = {"draft_tools": [step.tool]} if step.tool in draft_set else {}
            # Wait for room on the host, and hold it while the tool runs.
            gate_label = f"{job_group_id}/{step_label}"
            # The step's node is written first (PENDING, ``queued``) and the gate is awaited
            # inside submit_step, so a step waiting here is visible and cancellable (N25).
            taken: list[int] = []

            async def _admit() -> None:
                dth = getattr(getattr(getattr(job_manager, "_service", None), "config", None), "default_threads", None)
                need = resource_gate.cpu_shares(spec, params, resource_gate.GATE.total, dth)
                queued = not resource_gate.GATE.admits_now(need)
                try:
                    # Inside the try: a cancel can land once the note is on disk but
                    # before this await returns, and the note must not outlive it.
                    if queued:
                        await _note_queued(step_label, need)
                    taken.append(await resource_gate.GATE.acquire(
                        need, label=gate_label, session=thread_id))
                finally:
                    if queued:
                        await _note_queued(step_label, need, clear=True)
            try:
                step_ref = await job_manager.submit_step(
                    admit=_admit,
                    tool=step.tool,
                    input_specs=input_specs,
                    output_dir=str(step_out),
                    params=params,
                    parent_node_id=parent_for_lineage,
                    job_group_id=job_group_id,
                    thread_id=thread_id,
                    metadata=step_metadata,
                    workspace=workspace,
                    **submit_extra,
                )
            except asyncio.CancelledError:
                for t in taken:
                    resource_gate.GATE.release(t, label=gate_label)
                raise
            except Exception as exc:
                for t in taken:
                    resource_gate.GATE.release(t, label=gate_label)
                errs = getattr(exc, "errors", None) or ()
                detail = "; ".join(
                    f"{getattr(e, 'field', '?')}={getattr(e, 'code', '?')}:{getattr(e, 'message', '')}" for e in errs
                )
                logger.exception("submit_step failed for %s | inputs=%s | params=%s | detail=%s",
                                 step.step_id, [s.path for s in input_specs], params, detail)
                await _settle(StepRun(step_id=step_label, tool=step.tool, node_id="", status="SUBMIT_FAILED",
                                      output_dir=str(step_out), error=f"{type(exc).__name__}: {exc} | {detail}"))
                _mark_failed(step_label, step.step_id)
                return

            shares = taken[0]
            node_id_by_step[step.step_id] = step_ref.node_id
            if shard is not None:
                node_id_by_shard[(step.step_id, shard)] = step_ref.node_id
            if head_node_id is None:
                head_node_id = step_ref.node_id

            try:
                await _note_started(step_label, step.tool, step_ref.node_id, str(step_out))
                node = await job_manager._await_node(step_ref.node_id)
            finally:
                resource_gate.GATE.release(shares, label=gate_label)
            error = node.error_message
            if node.status != "COMPLETED":
                damage = await _damaged_input_note(input_paths, node)
                if damage:
                    error = f"{error or 'failed'} | {damage}"
            run = StepRun(
                step_id=step_label, tool=step.tool, node_id=step_ref.node_id,
                status=node.status,
                output_dir=str(step_out),
                output_files=list(node.output_files),
                error=error, error_code=getattr(node, "error_code", None),
            )
            await _settle(run)

            if node.status != "COMPLETED":
                _mark_failed(step_label, step.step_id)
                if getattr(node, "error_code", None) == "INPUT_MODIFIED_USER":
                    await _halt(step_label, step.step_id)
                return

            if shard is None and capable(known_specs.get(step.tool), "sample_grouped_report"):
                report_nodes[step.step_id] = node
            prev = outputs_by_step.get(step.step_id, [])
            outputs_by_step[step.step_id] = prev + [
                f for f in node.output_files if f not in prev
            ]
            if shard is not None:
                outputs_by_shard[(step.step_id, shard)] = list(node.output_files)
            tail_node_id = step_ref.node_id
            done_in_run[same_key] = node
            fut = pending_in_run.get(same_key)
            if fut is not None and not fut.done():
                fut.set_result(node)


        # Shards one at a time until the run has its head node (a shard that
        # fails before submitting sets none), then the rest side by side, each
        # admitted by the resource gate. A step's shards read only upstream
        # products, never each other's.
        if len(shards) > 1:
            rest = list(shards)
            while rest and head_node_id is None:
                await _run_shard(rest.pop(0))
            results = await asyncio.gather(*(_run_shard(s) for s in rest),
                                           return_exceptions=True)
            errors = [r for r in results if isinstance(r, BaseException)]
            if errors:
                raise errors[0]
            _in_shard_order(step.step_id, shards)
        else:
            for shard in shards:
                await _run_shard(shard)

    workflow.head_node_id = head_node_id
    workflow.tail_node_id = tail_node_id
    workflow.failed_at = failed_at
    sample_of = {f"{sid}[{k}]": v for (sid, k), v in shard_sample.items()}
    for r in workflow.steps:
        if r.status in decision_mod.FAILED_STATES and "[" in r.step_id:
            base_id, _, rest_ = r.step_id.partition("[")
            key_ = rest_.rstrip("]")
            workflow.shard_failures.append({
                "step_id": base_id, "label": r.step_id, "shard": key_,
                "sample_key": sample_of.get(r.step_id) or (
                    key_ if samples is not None and key_ in samples.keys else None),
                "node_id": r.node_id or None, "status": r.status, "error_code": r.error_code,
                "error_message": (r.error or "")[:500]})
        elif r.status in decision_mod.FAILED_STATES:
            workflow.other_failures.append(r.step_id)
        elif r.status == "SKIPPED":
            workflow.skipped_for_partial.append(r.step_id.split("[", 1)[0])
    for sid, _ in outputs_by_shard:
        workflow.sharded_ok[sid] = workflow.sharded_ok.get(sid, 0) + 1
    workflow.terminal_psm = _find_terminal_psm(outputs_by_step)
    manifest["finished_at"] = _utcnow()
    for entry in manifest["steps"]:
        entry.setdefault("finished_at", manifest["finished_at"])
    manifest["failed_at"] = failed_at
    await asyncio.to_thread(_save_wf_manifest)
    # The run's counts summed over its samples (P4-A2); never raises.
    from topdown_agent.runtime import facts_batch, provenance
    await facts_batch.write_facts_batch(job_manager._store, job_group_id, base, workspace_root=ws_anc)
    # The workflow's RO-Crate, from the run records just written (design
    # §10.5). write_crate never raises: provenance must not fail the run.
    await asyncio.to_thread(beneath_io.call_with_anchor, ws_anc, provenance.write_crate, base)
    return workflow


__all__ = ["submit_workflow", "WorkflowRef", "StepRun"]

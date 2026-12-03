"""L3-S5: input digest verification, half-baked dir archiving, and startup auto-resume."""
from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import stat
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.repos import threads, wake_outbox
from topdown_agent.runtime import (
    decision_seed,
    deletion_gate,
    identity,
    integrity_marks,
    run_io,
    run_records,
    run_table,
    supervision,
    task_lifecycle,
)
from topdown_agent.runtime.run_naming import group_dirname
from topdown_agent.runtime.task_lifecycle import track
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

MAX_AUTO_RESUME_ATTEMPTS = 3
AUTO_RESUME_ERROR_CODES = frozenset({run_table.BACKEND_SHUTDOWN, run_table.BACKEND_CRASH})


class PlanUnreadableError(ValueError):
    """Raised when a frozen workflow plan snapshot cannot be parsed or validated."""


@dataclass
class PreparedResume:
    """Validated runtime inputs needed to launch a resumed workflow pass."""

    plan: dict[str, Any]
    meta: dict[str, Any]
    ws_root: Path | None
    view: Any
    template: Any
    samples: Any
    seed: Any
    excluded: tuple[str, ...] = ()


def _plan_input_paths(plan: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    for raw in plan.get("abs_raws") or ():
        if isinstance(raw, str) and raw and raw not in paths:
            paths.append(raw)
    for key in ("abs_fasta", "annotation_path"):
        val = plan.get(key)
        if isinstance(val, str) and val and val not in paths:
            paths.append(val)
    return paths


def compute_input_digests(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Compute canonical content digests for all input paths named in ``plan``."""
    entries: dict[str, dict[str, Any] | None] = {}
    for path in _plan_input_paths(plan):
        got = identity.digest_path(path)
        entries[path] = {"sha256": got[0], "size": got[1]} if got is not None else None
    return {"entries": entries}


def changed_inputs(plan: Mapping[str, Any]) -> list[str] | None:
    """Compare recorded ``plan['input_digests']`` against disk; None when unrecorded."""
    digests = plan.get("input_digests")
    if not isinstance(digests, Mapping) or not isinstance(digests.get("entries"), Mapping):
        return None
    changed: list[str] = []
    for path, recorded in digests["entries"].items():
        got = identity.digest_path(str(path))
        current = {"sha256": got[0], "size": got[1]} if got is not None else None
        if current != recorded:
            changed.append(str(path))
    return changed


def _entry_lexists_beneath(root: Path, name: str) -> bool:
    """Return True if *name* exists (including symlink) directly under confined *root*."""
    try:
        beneath_io.stat_entry(root, name, follow=False)
    except FileNotFoundError:
        return False
    return True


def _next_attempt_n(parent_fd: int, stem: str, *, start: int = 1) -> int:
    """Return the first unused attempt suffix number beneath open *parent_fd*."""
    beneath_io.split_rel(f"{stem}.attempt-1")
    n = max(1, start)
    while True:
        try:
            os.stat(f"{stem}.attempt-{n}", dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return n
        n += 1


def next_attempt_dir(step_out: Path, *, start: int = 1) -> Path:
    """Return the first unused ``<step_out>.attempt-<n>`` sibling path from ``start``."""
    beneath_io.split_rel(step_out.name)
    try:
        with beneath_io.open_root(step_out.parent) as pfd:
            n = _next_attempt_n(pfd, step_out.name, start=start)
    except FileNotFoundError:
        n = max(1, start)
    return step_out.with_name(f"{step_out.name}.attempt-{n}")


def _rotate_step_dir(pfd: int, step_out: Path) -> Path:
    """Rotate *step_out* to an unused sibling ``.attempt-<n>`` beneath *pfd* and recreate it."""
    n = 1
    for _ in range(64):
        n = _next_attempt_n(pfd, step_out.name, start=n)
        cand_name = f"{step_out.name}.attempt-{n}"
        n += 1
        try:
            run_io.rename_dir(pfd, step_out.name, pfd, cand_name)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
                continue
            msg = f"failed to archive step directory {step_out}: {exc.strerror or exc}"
            raise OSError(exc.errno, msg, str(step_out)) from exc
        beneath_io.mkdir_p(pfd, step_out.name, mode=0o755)
        return step_out
    raise OSError(errno.EEXIST, f"exhausted attempt archive names for {step_out}", str(step_out))


def _prepare_step_dir_anchored(step_out: Path, *, only_nonempty: bool) -> Path:
    """Archive an existing unfinished step dir within the already-bound anchor."""
    beneath_io.split_rel(step_out.name)
    try:
        with beneath_io.open_root(step_out.parent) as pfd:
            try:
                st = os.stat(step_out.name, dir_fd=pfd, follow_symlinks=False)
            except FileNotFoundError:
                return step_out
            if stat.S_ISLNK(st.st_mode):
                raise beneath_io.BeneathPathError(f"step directory is a symlink: {step_out}")
            if only_nonempty and not beneath_io.listdir(pfd, step_out.name):
                return step_out
            return _rotate_step_dir(pfd, step_out)
    except FileNotFoundError:
        return step_out


def prepare_resume_step_dir(
    step_out: Path, *, only_nonempty: bool = False, workspace_root: str | Path | None = None,
) -> Path:
    """Rotate an existing unfinished step directory to ``.attempt-<n>`` and recreate it."""
    return beneath_io.call_with_anchor(
        workspace_root, _prepare_step_dir_anchored, step_out, only_nonempty=only_nonempty,
    )


async def _ensure_step_process_dead(store: Any, node: Any) -> None:
    """Verify no residual step process is still alive before renaming its directory (C5)."""
    row = await store.get_active_run(node.node_id)
    proc_id = (row or {}).get("identity")
    alive = await supervision.is_alive(proc_id)
    if alive:
        await supervision.terminate_residual(proc_id)
        if await supervision.is_alive(proc_id):
            raise RuntimeError(f"residual step process alive for node {node.node_id}")


async def archive_incomplete_step_dirs(
    store: Any,
    nodes: Sequence[Any],
    *,
    excluded: Collection[str] = (),
    workspace_root: str | Path | None = None,
) -> list[Path]:
    """Archive half-baked directories for steps whose latest node is not COMPLETED."""
    latest: dict[str, Any] = {}
    for node in nodes:
        label = (node.metadata or {}).get("workflow_step_id")
        if isinstance(label, str):
            latest[label] = node
    ws_root = (
        Path(workspace_root) if workspace_root
        else await run_io.resolve_workspace_root(
            store,
            root_id=getattr(nodes[0], "root_id", None) if nodes else None,
            job_group_id=getattr(nodes[0], "job_group_id", None) if nodes else None,
        )
    )
    drop = set(excluded)
    archived: list[Path] = []
    for label, node in latest.items():
        if node.status == "COMPLETED" or not node.output_dir:
            continue
        _, _, rest = label.partition("[")
        shard = rest.rstrip("]") if rest else None
        sk = (node.metadata or {}).get("sample_key")
        if shard and (shard in drop or (sk and sk in drop)):
            continue
        await _ensure_step_process_dead(store, node)
        path = Path(node.output_dir)
        exists = await asyncio.to_thread(
            beneath_io.call_with_anchor, ws_root, _entry_lexists_beneath, path.parent, path.name,
        )
        if exists:
            await asyncio.to_thread(
                prepare_resume_step_dir, path, only_nonempty=False, workspace_root=ws_root,
            )
            archived.append(path)
    return archived


async def cleanup_resumed_step_dirs(
    store: Any, group_id: str, *, excluded: Collection[str] = (), workspace_root: str | Path | None = None,
) -> list[Path]:
    """Archive incomplete step dirs only after a caller has won the resume CAS."""
    ws_root = workspace_root or await run_io.resolve_workspace_root(store, job_group_id=group_id)
    return await archive_incomplete_step_dirs(
        store, await store.list_nodes_by_job_group(group_id), excluded=excluded, workspace_root=ws_root,
    )


def _one_output_exists(p: str, roots: tuple[Any, ...]) -> bool:
    """Return True if *p* exists strictly beneath one of *roots* or its parent."""
    try:
        root, rel = run_io.beneath_loc(p, roots)
        return run_io.exists_beneath(root, rel)
    except beneath_io.BeneathPathError:
        return False


def _trusted_output_files(paths: list[str], out_dir: str | None, ws_anc: Any) -> bool:
    """Verify every recorded product exists strictly beneath node output dir or anchor."""
    roots = tuple(r for r in (out_dir, ws_anc) if r and os.path.lexists(r))
    with beneath_io.anchor_scope(ws_anc):
        return all(_one_output_exists(p, roots) for p in paths)


async def _fact_anchor(job_manager: Any, fact: Any) -> Any:
    """Resolve the preferred trusted workspace anchor for *fact*."""
    resolved = await run_io.resolve_workspace_root(
        job_manager._store,
        root_id=getattr(fact, "root_id", None),
        job_group_id=getattr(fact, "job_group_id", None),
    )
    trusted = getattr(job_manager, "_trusted_anchor", None)
    root_id, out_dir = getattr(fact, "root_id", None), getattr(fact, "output_dir", None)
    anc = await trusted(root_id, out_dir) if callable(trusted) else None
    primary = beneath_io.pick_anchor(resolved, anc)
    return beneath_io.pick_anchor(primary, getattr(job_manager, "_workspace_root", None))


async def node_products_trusted(
    job_manager: Any, fact: Any, *, intact_fn: Callable[[Any, Any], Awaitable[bool]], check_exists: bool,
) -> bool:
    """Verify integrity marks, manifest output digests, and optional file presence for ``fact``."""
    if fact is None:
        return True
    ws_anc = await _fact_anchor(job_manager, fact)
    if await integrity_marks.reuse_refusal(job_manager._store, fact, workspace_root=ws_anc):
        return False
    if not await intact_fn(job_manager, fact):
        return False
    has_manifest = bool(((fact.metadata or {}).get("execution") or {}).get("manifest"))
    if check_exists or has_manifest:
        paths = [str(p) for p in (fact.output_files or ()) if p]
        if paths and not await asyncio.to_thread(
            _trusted_output_files, paths, getattr(fact, "output_dir", None), ws_anc,
        ):
            return False
    return True


async def reuse_refused(
    job_manager: Any, prior: Mapping[str, Any], *,
    intact_fn: Callable[[Any, Any], Awaitable[bool]], resuming: bool,
) -> bool:
    """Return True if any reused node referenced by ``prior`` fails trust/digest/presence checks."""
    ids = [v.get("node_id") for v in (prior.get("shards") or {}).values() if isinstance(v, Mapping)]
    check_exists = prior.get("source") == "resume" or resuming
    for nid in [prior.get("node_id"), *ids]:
        fact = await job_manager._store.get_node(str(nid)) if nid else None
        if not await node_products_trusted(
            job_manager, fact, intact_fn=intact_fn, check_exists=check_exists,
        ):
            return True
    return False


def drop_stale_shards(resume_shards: dict[tuple[str, str], Any], step_id: str) -> bool:
    """Remove all ``resume_shards`` entries for ``step_id``; return True if any were removed."""
    stale_keys = [k for k in resume_shards if k[0] == step_id]
    for k in stale_keys:
        del resume_shards[k]
    return bool(stale_keys)


async def trusted_shard_seed(
    job_manager: Any, seed: Mapping[str, Any] | None, *,
    intact_fn: Callable[[Any, Any], Awaitable[bool]],
) -> tuple[Mapping[str, Any] | None, bool]:
    """Validate a ``resume_shards`` entry; returns ``(seed_or_none, untrusted)``."""
    if seed is None:
        return None, False
    seed_nid = seed.get("node_id")
    fact = await job_manager._store.get_node(str(seed_nid)) if seed_nid else None
    if not await node_products_trusted(job_manager, fact, intact_fn=intact_fn, check_exists=True):
        return None, True
    return seed, False


def read_run_manifest(
    output_dir: str | None, oneshot_id: str, job_group_id: str, *, workspace_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read ``<base>/.run/run.json`` for a run group, or return None."""
    if not output_dir:
        return None
    rel = f"{group_dirname(oneshot_id, job_group_id)}/{run_records.RUN_SUBDIR}/run.json"
    return beneath_io.call_with_anchor(workspace_root, run_io.read_json_beneath, Path(output_dir), rel)


def _expected_shards(
    template: Any, raw_files: list[str], samples: Any, specs: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Estimate expected shard keys per step for partial-shard detection."""
    from topdown_agent.runtime import dag_runner

    expected: dict[str, list[str]] = {}
    sample_keys = list(samples.keys) if samples is not None else []
    parents_by_step: dict[str, list[str]] = {}
    for edge in template.edges:
        parents_by_step.setdefault(edge.dst, []).append(edge.src)
    for step in template.steps:
        spec = specs.get(step.tool)
        if getattr(step, "map_over", None) == "samples" and sample_keys:
            expected[step.step_id] = list(sample_keys)
            continue
        if not parents_by_step.get(step.step_id):
            axes = dag_runner.root_fanout_axes(
                template, step, spec, {}, raw_files, None, None, specs, samples=samples,
            )
            if axes:
                expected[step.step_id] = list(axes)
                continue
        if getattr(spec, "fanout_with_upstream", False):
            inherited = next(
                (expected[pid] for pid in parents_by_step.get(step.step_id, ()) if pid in expected), None,
            )
            if inherited is not None:
                expected[step.step_id] = list(inherited)
    return expected


def parse_resume_plan(run: Mapping[str, Any], meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and decode ``runs.plan_json`` or raise ``PlanUnreadableError``."""
    raw = run.get("plan_json")
    try:
        plan = json.loads(raw) if isinstance(raw, str) and raw else {}
    except ValueError as exc:
        raise PlanUnreadableError(f"damaged plan_json: {exc}") from exc
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list) or not isinstance(plan.get("edges"), list):
        raise PlanUnreadableError("missing frozen workflow steps or edges")
    if not isinstance(plan.get("abs_raws"), list) or not isinstance((meta or {}).get("output_dir"), str):
        raise PlanUnreadableError("missing frozen raw paths or output_dir")
    return plan


async def _resolve_workspace_root(store: Any, thread_id: str | None) -> Path | None:
    if not thread_id or not hasattr(store, "read"):
        return None
    async with store.read() as db:
        record = await threads.get_thread(db, thread_id)
    raw = record.workspace_root if record is not None else None
    return Path(raw) if raw else None


def _build_template(oneshot_id: str, plan: Mapping[str, Any], view: Any) -> Any:
    from topdown_agent.templates.loader import validate as validate_dag

    try:
        return validate_dag(
            {
                "id": oneshot_id,
                "label": f"One-shot DAG {oneshot_id}",
                "description": "Ephemeral DAG submitted from canvas; not persisted",
                "steps": plan["steps"],
                "edges": plan["edges"],
                "schema_version": 1,
                "metadata": {"source": "oneshot"},
            },
            origin="user",
            specs=view.tools,
        )
    except Exception as exc:
        raise PlanUnreadableError(f"invalid frozen template: {exc}") from exc


async def _build_samples(plan: Mapping[str, Any]) -> Any:
    from topdown_agent.runtime.samples import SampleSet

    sm = plan.get("samples") or {}
    if not sm:
        return None
    return await asyncio.to_thread(
        lambda: SampleSet.build(
            sm["enabled"], plan["abs_raws"][: len(sm["enabled"])],
            manifest_id=sm["manifest_id"], version=sm["version"], content_hash=sm["content_hash"],
        )
    )


async def build_resume_context(
    store: Any, run: Mapping[str, Any], *, ws_root: Path | None = None,
) -> PreparedResume:
    """Build validated template, view, samples, seed, and clean incomplete dirs."""
    from topdown_agent.service import registry

    run_id, group_id = str(run["run_id"]), str(run["job_group_id"])
    if "plan_json" not in run and hasattr(store, "read"):
        async with store.read() as db, db.execute("SELECT plan_json FROM runs WHERE run_id = ?", (run_id,)) as cur:
            prow = await cur.fetchone()
        run = {**run, "plan_json": prow["plan_json"] if prow is not None else None}
    meta = await store.get_run_metadata(run_id) or {}
    plan = parse_resume_plan(run, meta)
    if ws_root is None:
        ws_root = await _resolve_workspace_root(store, run.get("thread_id"))
    draft_tools = tuple(meta.get("draft_tools") or plan.get("draft_tools") or ())
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    view = await asyncio.to_thread(registry.draft_view if draft_tools else registry.view, ws_root, **draft_kw)
    oneshot_id = str(meta.get("oneshot_id") or f"oneshot-{group_id}")
    template = _build_template(oneshot_id, plan, view)
    samples = await _build_samples(plan)
    excluded = sorted(run_table.excluded_so_far(await store.get_decisions(run_id)))
    manifest = await asyncio.to_thread(
        read_run_manifest, meta.get("output_dir"), oneshot_id, group_id, workspace_root=ws_root,
    )
    exp_shards = _expected_shards(template, list(plan["abs_raws"]), samples, view.tools)
    seed = await decision_seed.load_seed(
        store, group_id, {"failed": [], "skipped_steps": []}, action="retry_failed",
        excluded=excluded, pass_no=int(run.get("attempt") or 1) + 1, manifest=manifest,
        expected_shards=exp_shards,
    )
    return PreparedResume(
        plan=plan, meta=meta, ws_root=ws_root, view=view,
        template=template, samples=samples, seed=seed, excluded=tuple(excluded),
    )


async def _annotate_outbox(store: Any, run: Mapping[str, Any], updates: Mapping[str, Any]) -> None:
    if not hasattr(store, "transaction"):
        return
    async with store.transaction() as tx:
        ok = await wake_outbox.update_undelivered_facts(
            tx, run_id=str(run["run_id"]), event="interrupted", updates=updates,
        )
    if ok and run.get("thread_id"):
        run_table.kick_outbox(str(run["thread_id"]))


async def mark_resume_impossible(store: Any, run: Mapping[str, Any], reason: str) -> bool:
    """Transition an unresumable INTERRUPTED run to FAILED with error_code RESUME_IMPOSSIBLE."""
    return await store.transition_run(
        run_id=str(run["run_id"]),
        to=run_table.FAILED,
        error_code="RESUME_IMPOSSIBLE",
        error_message=reason[:500],
        expect=run_table.INTERRUPTED,
        expect_rev=run.get("rev"),
    )


async def _settle_completed_nodes(store: Any, group_id: str) -> None:
    try:
        nodes = await store.list_nodes_by_job_group(group_id)
        newest: dict[str, Any] = {}
        for n in nodes:
            if isinstance((label := (n.metadata or {}).get("workflow_step_id")), str):
                newest[label] = n
        marks: dict[str, dict[str, Any]] = {}
        for n in nodes:
            label = (n.metadata or {}).get("workflow_step_id")
            if not isinstance(label, str):
                continue
            if n.status != "COMPLETED" and newest[label].node_id != n.node_id:
                marks[n.node_id] = {"superseded_by": newest[label].node_id}
            if (n.metadata or {}).get("partial_batch") and not (n.metadata or {}).get("partial_resolved"):
                marks.setdefault(n.node_id, {})["partial_resolved"] = True
        await store.merge_node_metadata(marks)
    except Exception:
        logger.exception("could not settle resumed nodes of group %s", group_id)


def _spawn_runtime_pass(
    jm: Any, store: Any, updated: Mapping[str, Any], prep: PreparedResume,
) -> None:
    from topdown_agent.runtime import dag_runner
    from topdown_agent.runtime.tab_summary import aggregate_tab_status, cancelled_tab_status

    run_id, group_id = str(updated["run_id"]), str(updated["job_group_id"])

    async def _run_pass() -> None:
        try:
            await store.mark_pass_started(run_id)
            draft_tools = tuple(prep.meta.get("draft_tools") or prep.plan.get("draft_tools") or ())
            draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
            ref = await dag_runner.submit_workflow(
                jm, template=prep.template, raw_files=list(prep.plan["abs_raws"]),
                fasta_path=prep.plan.get("abs_fasta"), output_root=Path(prep.meta["output_dir"]),
                overrides=prep.plan.get("overrides") or {}, thread_id=str(updated["thread_id"]),
                job_group_id=group_id, tab_id=updated.get("tab_id"), annotation_path=prep.plan.get("annotation_path"),
                reused=dict(prep.plan.get("reused") or {}), specs=prep.view.tools,
                workspace=str(prep.ws_root) if prep.ws_root else None, **draft_kw,
                reuse=not prep.meta.get("force_rerun"), samples=prep.samples, resume=prep.seed,
            )
            status = ref.terminal_status if hasattr(ref, "terminal_status") else (
                "COMPLETED" if getattr(ref, "failed_at", None) is None
                else aggregate_tab_status(s.status for s in getattr(ref, "steps", ()))
            )
            if status == "COMPLETED":
                await _settle_completed_nodes(store, group_id)
            await store.finish_run(run_id, aggregate_status=status)
        except asyncio.CancelledError:
            if task_lifecycle.shutting_down():
                raise
            nodes = await store.list_nodes_by_job_group(group_id)
            await store.finish_run(run_id, aggregate_status=cancelled_tab_status(n.status for n in nodes))
            raise
        except Exception as exc:
            await store.finish_run(run_id, aggregate_status="SUBMIT_FAILED", reason=str(exc)[:500])
            raise

    task = track(asyncio.create_task(_run_pass(), name=f"auto-resume-{group_id}"))
    jm.pipeline_tables.add_task(group_id, task)
    task.add_done_callback(lambda _t: jm.pipeline_tables.preparing.discard(run_id))


async def _launch_runtime_resume(jm: Any, run: Mapping[str, Any]) -> bool:
    """Default pure-runtime resume launcher used when no adapter launcher is supplied."""
    store, run_id = jm._store, str(run["run_id"])
    jm.pipeline_tables.preparing.add(run_id)
    launched = False
    try:
        thread_ws = await _resolve_workspace_root(store, run.get("thread_id"))
        ws_root = beneath_io.pick_anchor(thread_ws, getattr(jm, "_workspace_root", None))
        prep = await build_resume_context(store, run, ws_root=ws_root)
        updated = await store.resume_run(run_id, expect_rev=run.get("rev"), auto=True)
        if updated is None:
            return False
        try:
            await cleanup_resumed_step_dirs(
                store, str(updated["job_group_id"]), excluded=prep.excluded, workspace_root=prep.ws_root,
            )
        except Exception as exc:
            await store.finish_run(run_id, aggregate_status="SUBMIT_FAILED", reason=str(exc)[:500])
            raise
        launched = True
    except (run_table.RunActive, deletion_gate.SessionDeletingError, run_table.BackendStopping):
        return False
    except PlanUnreadableError as exc:
        await mark_resume_impossible(store, run, str(exc))
        return False
    finally:
        if not launched:
            jm.pipeline_tables.preparing.discard(run_id)
    _spawn_runtime_pass(jm, store, updated, prep)
    return True


def _non_auto_notice(
    reason: str, *, attempt: int, error_code: str | None, changed: list[str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "attempt": attempt,
        "resumable": True,
        "interrupt_reason": error_code,
        "reason": reason,
    }
    if changed is not None:
        out["changed_inputs"] = changed
    return out


async def _evaluate_and_resume_one(
    jm: Any, run: Mapping[str, Any], launcher: Callable[..., Awaitable[bool]] | None,
) -> bool:
    store = jm._store
    tid = str(run.get("thread_id") or "")
    if (run.get("kind") or "workflow") != "workflow":
        return False
    if supervision.other_live_owner(run.get("owner_pid"), run.get("owner_ctime")):
        return False
    err_code = run.get("error_code")
    if err_code not in AUTO_RESUME_ERROR_CODES:
        return False
    if tid and (deletion_gate.is_deleting(tid) or deletion_gate.is_deleted(tid)):
        return False
    try:
        meta = await store.get_run_metadata(str(run["run_id"]))
        plan = parse_resume_plan(run, meta)
    except PlanUnreadableError as exc:
        await mark_resume_impossible(store, run, str(exc))
        return False
    attempt = int(run.get("attempt") or 1)
    if attempt >= MAX_AUTO_RESUME_ATTEMPTS:
        await _annotate_outbox(
            store, run,
            _non_auto_notice("Automatic resume limit reached; manual resume or cancellation needed.",
                             attempt=attempt, error_code=err_code),
        )
        return False
    diff = await asyncio.to_thread(changed_inputs, plan)
    if diff is None:
        await _annotate_outbox(
            store, run,
            _non_auto_notice("No recorded input digests; automatic resume skipped.",
                             attempt=attempt, error_code=err_code),
        )
        return False
    if diff:
        await _annotate_outbox(
            store, run,
            _non_auto_notice(f"Workflow inputs changed while stopped: {', '.join(diff)}",
                             attempt=attempt, error_code=err_code, changed=diff),
        )
        return False
    if launcher is not None:
        return await launcher(run)
    return await _launch_runtime_resume(jm, run)


async def resume_startup(
    jm: Any, *, launcher: Callable[..., Awaitable[bool]] | None = None,
) -> list[str]:
    """Auto-resume eligible interrupted workflows after startup recovery (L3 section 4.4)."""
    store = getattr(jm, "_store", None)
    if store is None or not hasattr(store, "list_interrupted_runs") or not hasattr(jm, "pipeline_tables"):
        return []
    resumed: list[str] = []
    for run in await store.list_interrupted_runs():
        try:
            if await _evaluate_and_resume_one(jm, run, launcher):
                resumed.append(str(run["run_id"]))
        except Exception:
            logger.exception("startup auto-resume failed for run %s", run.get("run_id"))
    return resumed


__all__ = [
    "AUTO_RESUME_ERROR_CODES",
    "MAX_AUTO_RESUME_ATTEMPTS",
    "PlanUnreadableError",
    "PreparedResume",
    "archive_incomplete_step_dirs",
    "build_resume_context",
    "changed_inputs",
    "cleanup_resumed_step_dirs",
    "compute_input_digests",
    "mark_resume_impossible",
    "next_attempt_dir",
    "parse_resume_plan",
    "prepare_resume_step_dir",
    "read_run_manifest",
    "resume_startup",
]

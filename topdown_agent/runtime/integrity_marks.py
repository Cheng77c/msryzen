"""What the before/after comparison of a run's inputs leaves in the store (P5-S2, DESIGN §3.3).

The runner says what changed (``result.metadata["input_integrity"]``, service/input_integrity.py);
this module turns it into node marks when the result is booked (``JobManager._finalize_node``,
live or recovered from the result record), and answers whether a marked node may be reused.

- a product rewritten (INPUT_MODIFIED): the node that made it gets ``metadata.invalidated``
  and is never reused again (its products are not what it made); the nodes that read the
  product get a stale reason, the way DEC-083 shows them;
- a product that could not be confirmed (INPUT_UNCONFIRMED): the node gets a stale reason
  and is reused only once its product digests (its run manifest) check out again, which
  clears the reason. A node without a manifest is not reused.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

MODIFIED = "INPUT_MODIFIED"
UNCONFIRMED = "INPUT_UNCONFIRMED"


def _real(path: Any) -> str | None:
    try:
        return os.path.normcase(os.path.realpath(os.fspath(path)))
    except (TypeError, ValueError, OSError):
        return None


def _under(path: str | None, root: str | None) -> bool:
    """Both already real paths: ``path`` is ``root`` or lies under it."""
    from topdown_agent.path_bounds import str_within
    return bool(path and root) and str_within(root, path)


async def apply(store: Any, node: Any, result: Any) -> None:
    """Mark the upstream nodes (and their readers) behind ``result``'s integrity findings."""
    report = (getattr(result, "metadata", None) or {}).get("input_integrity")
    if not isinstance(report, dict):
        return
    findings = [(f, MODIFIED) for f in report.get("changed") or () if isinstance(f, dict)]
    findings += [(f, UNCONFIRMED) for f in report.get("unconfirmed") or () if isinstance(f, dict)]
    findings = [(f, c) for f, c in findings if f.get("origin") == "upstream" and f.get("node_dir")]
    if not findings:
        return
    nodes = await store.list_thread_nodes_of(node.node_id)
    run = getattr(result, "run_id", None) or node.run_id
    # Resolving paths is file IO: off the loop (blockbuster).
    invalidated, stale = await asyncio.to_thread(_plan, node, nodes, findings, run)
    await store.mark_integrity(invalidated, stale)


def _plan(node: Any, nodes: list[Any], findings: list[tuple[dict[str, Any], str]],
          run: Any) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    by_dir: dict[str, Any] = {}
    for n in nodes:
        d = _real(n.output_dir) if n.output_dir else None
        if d and n.node_id != node.node_id and n.status == "COMPLETED":
            by_dir.setdefault(d, n)
    invalidated: dict[str, dict[str, Any]] = {}
    stale: dict[str, list[dict[str, Any]]] = {}
    for f, code in findings:
        owner = by_dir.get(_real(f["node_dir"]) or "")
        name = os.path.basename(str(f.get("path") or "").rstrip("/\\"))
        if owner is None:
            logger.warning("input %s of %s changed (%s) but no node of this thread made it",
                           f.get("path"), node.node_id, code)
            continue
        if code == MODIFIED:
            invalidated[owner.node_id] = {
                "reason": MODIFIED, "run": run, "by_node": node.node_id, "path": f.get("path"),
                "before": f.get("before"), "after": f.get("after")}
            changed = _real(f.get("path"))
            for reader in nodes:
                if reader.node_id in (node.node_id, owner.node_id):
                    continue
                if any(_under(_real(i.path), changed) for i in reader.inputs or ()):
                    stale.setdefault(reader.node_id, []).append({
                        "code": MODIFIED, "run_id": run,
                        "message": f"读过的上游产物 {name} 之后被 {node.tool} 改写，上游已作废；本结果按改写前的内容算出"})
        else:
            stale.setdefault(owner.node_id, []).append({
                "code": UNCONFIRMED, "run_id": run,
                "message": f"产物 {name} 在 {node.tool} 运行后无法确认是否完好，核实前不会被复用"})
    return invalidated, stale


async def _node_ws_root(store: Any, node: Any, workspace_root: Any) -> Any:
    """Resolve trusted workspace root from argument or thread/run/root lookup."""
    if workspace_root is not None:
        return workspace_root
    from topdown_agent.runtime import run_io

    return await run_io.resolve_workspace_root(
        store, root_id=getattr(node, "root_id", None), job_group_id=getattr(node, "job_group_id", None),
    )


async def reuse_refusal(
    store: Any, node: Any, *, workspace_root: Any = None,
) -> str | None:
    """Why ``node`` (or the run it is an alias of) may not be reused, or None.

    Damaged marks count as marks: a value that cannot be read is no proof of anything."""
    from topdown_agent.runtime import identity as identity_mod
    from topdown_agent.runtime import run_records

    origin = node
    reused_from = (node.metadata or {}).get("reused_from")
    if reused_from and not node.output_dir:
        origin = await store.get_node(str(reused_from)) or node
    ws_root = workspace_root
    for n in ([node] if origin is node or origin.node_id == node.node_id else [node, origin]):
        meta = n.metadata or {}
        if "invalidated" in meta:
            return f"节点 {n.node_id} 的产物被后来的运行改写过，已作废"
        reasons = meta.get("stale_reasons")
        if not isinstance(reasons, list):
            continue
        if not any(isinstance(r, dict) and r.get("code") == UNCONFIRMED for r in reasons) \
                and all(isinstance(r, dict) for r in reasons):
            continue
        ws_root = await _node_ws_root(store, n, ws_root)
        execution = meta.get("execution") if isinstance(meta.get("execution"), dict) else {}
        manifest = None
        if n.output_dir and execution.get("manifest"):
            manifest = await asyncio.to_thread(
                run_records.read_manifest, n.output_dir, execution["manifest"], workspace_root=ws_root,
            )
        if not manifest or not (manifest.get("outputs") or ()):
            return f"节点 {n.node_id} 的产物无法确认完好（没有可复核的产物清单）"
        if not await asyncio.to_thread(
            identity_mod.outputs_match_manifest, manifest, roots=(n.output_dir,), workspace_root=ws_root,
        ):
            return f"节点 {n.node_id} 的产物与运行结束时记录的哈希不一致"
        if all(isinstance(r, dict) for r in reasons):
            await store.clear_integrity_marks(n.node_id, frozenset({UNCONFIRMED}))
    return None

"""P3-A4 & L3-S5: build ResumeSeed from a run's own nodes and manifest."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from topdown_agent.runtime.decision import ResumeSeed


def _split(label: str) -> tuple[str, str | None]:
    base, sep, rest = label.partition("[")
    return base, (rest.rstrip("]") if sep else None)


def _scan_nodes(
    nodes: list[Any], drop: set[str],
) -> tuple[str | None, dict[str, Any], set[str], set[str]]:
    latest: dict[str, Any] = {}
    head = None
    for n in nodes:
        if head is None:
            head = n.node_id
        label = (n.metadata or {}).get("workflow_step_id")
        if isinstance(label, str):
            latest[label] = n
    latest_ok: dict[str, Any] = {}
    partial_steps: set[str] = set()
    incomplete: set[str] = set()
    for label, n in latest.items():
        base, shard = _split(label)
        sk = (n.metadata or {}).get("sample_key")
        dropped = shard is not None and (shard in drop or bool(sk and sk in drop))
        if n.status == "COMPLETED":
            latest_ok[label] = n
            if (n.metadata or {}).get("partial_batch") and not (n.metadata or {}).get("partial_resolved"):
                partial_steps.add(base)
        elif not dropped:
            incomplete.add(base)
    return head, latest_ok, partial_steps, incomplete


def _incomplete_manifest_steps(manifest: Any, drop: set[str]) -> set[str]:
    out: set[str] = set()
    if not isinstance(manifest, Mapping):
        return out
    for entry in manifest.get("steps") or ():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("step_id"), str):
            continue
        if entry.get("excluded"):
            continue
        base, shard = _split(entry["step_id"])
        if shard is not None and shard in drop:
            continue
        if entry.get("status") not in ("COMPLETED", "REUSED"):
            out.add(base)
    return out


async def load_seed(
    store: Any,
    job_group_id: str,
    offered: dict[str, Any],
    *,
    action: str,
    excluded: list[str],
    pass_no: int,
    manifest: dict[str, Any] | None,
    expected_shards: Mapping[str, Collection[str]] | None = None,
) -> ResumeSeed:
    """Compute the resume seed from the run's latest step nodes, manifest, and expected shards."""
    nodes = await store.list_nodes_by_job_group(job_group_id)
    drop = set(excluded)
    head, latest_ok, partial_steps, incomplete = _scan_nodes(nodes, drop)
    incomplete |= _incomplete_manifest_steps(manifest, drop)
    failed_bases = {f["step_id"] for f in offered.get("failed", [])}
    skipped = set(offered.get("skipped_steps") or ())
    seeds: dict[str, dict[str, Any]] = {}
    seen: dict[str, set[str]] = {}
    for label, n in latest_ok.items():
        base, shard = _split(label)
        sk = (n.metadata or {}).get("sample_key")
        done = base not in failed_bases and base not in skipped and base not in partial_steps and base not in incomplete
        entry = seeds.setdefault(base, {"done": done, "node_id": n.node_id, "output_files": [], "shards": {}})
        if shard is None:
            entry["node_id"], entry["output_files"] = n.node_id, list(n.output_files)
            seen[base] = set(entry["output_files"])
            continue
        if shard in drop or (sk and sk in drop):
            continue
        entry["shards"][shard] = {"node_id": n.node_id, "output_files": list(n.output_files), "sample_key": sk}
        have = seen.setdefault(base, set(entry["output_files"]))
        fresh = [f for f in n.output_files if f not in have]
        have.update(fresh)
        entry["output_files"] += fresh
    for base, wanted in (expected_shards or {}).items():
        if base in seeds and any(str(s) not in drop and str(s) not in seeds[base]["shards"] for s in wanted):
            seeds[base]["done"] = False
    if action == "accept_and_continue":
        _mark_accepted_steps(seeds, nodes, offered)
    return ResumeSeed(
        seeds=seeds,
        excluded=tuple(sorted(drop)),
        excluded_labels=tuple(f["label"] for f in offered.get("failed", []) if f.get("sample_key") in drop),
        prior_manifest=manifest,
        pass_no=pass_no,
        action=action,
        head_node_id=head,
    )


def _mark_accepted_steps(
    seeds: dict[str, dict[str, Any]],
    nodes: list[Any],
    offered: dict[str, Any],
) -> None:
    accepted = {str(f["step_id"]) for f in (offered.get("failed") or ()) if f.get("step_id")}
    if offered.get("step_id"):
        accepted.add(str(offered["step_id"]))
    for sid in accepted:
        matching = [
            n for n in nodes
            if _split(str((n.metadata or {}).get("workflow_step_id") or ""))[0] == sid
        ]
        latest = matching[-1] if matching else None
        shards: dict[str, dict[str, Any]] = {}
        out_files: list[str] = list(latest.output_files) if latest is not None else []
        for n in matching:
            _, shard = _split(str((n.metadata or {}).get("workflow_step_id") or ""))
            sk = (n.metadata or {}).get("sample_key")
            if shard:
                shards[shard] = {
                    "node_id": n.node_id,
                    "output_files": list(n.output_files),
                    "sample_key": sk,
                }
        seeds[sid] = {
            "done": True,
            "accepted": True,
            "node_id": latest.node_id if latest is not None else "",
            "output_files": out_files,
            "shards": shards,
        }

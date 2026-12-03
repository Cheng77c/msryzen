"""``<group_dir>/.run/facts_batch.json``: one run's result counts summed over its samples
(P4-A2, design 2.8).

Built when a workflow run ends, from the run's own nodes: an alias node (a step that
reused earlier products) is read through its origin (``node_origin``). Only countable
facts are summed (``count``/``rows``, or what a fact lists in its own ``additive``); a
fact that is not additive (a rate, a flag, the distinct proteins) is not given a total.
A sample counts once per (step, fact): a retry's older node or an alias standing next
to its source never doubles it. One bad node or record is a ``missing`` entry, never a
failure of the file. Never raises: the summary is an addition to the run, not a
condition of it.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import str_within
from topdown_agent.runtime import run_io, run_records
from topdown_agent.runtime.node_origin import execution_facts, resolve_origin_safe
from topdown_agent.runtime.sharding import run_stem
from topdown_agent.service import beneath_io, toolsandbox_host
from topdown_agent.service.facts import COUNT_CONTEXT, count_summary, protein_report_counts

logger = logging.getLogger(__name__)

FILE_NAME = "facts_batch.json"
DEFAULT_ADDITIVE = ("count", "rows", "target_at_q", "decoy_at_q")
_DONE_FAILED = {"FAILED", "SUBMIT_FAILED", "CANCELLED", "SKIPPED"}


def batch_path(group_dir: str | Path) -> Path:
    return run_records.run_dir(group_dir) / FILE_NAME


def _split(label: str) -> tuple[str, str | None]:
    base, sep, rest = label.partition("[")
    return base, (rest.rstrip("]") if sep else None)


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _derived_key(node: Any) -> str | None:
    """The sample a node worked on, from its spectra input (never from a database or other input)."""
    for spec in getattr(node, "inputs", None) or ():
        p = getattr(spec, "path", None)
        if p:
            name = str(p).replace("\\", "/").rsplit("/", 1)[-1]
            stem = run_stem(name)
            if stem != name:
                return stem
    return None


def _read_disk_facts(node_dir: str | None) -> dict | None:
    if not node_dir:
        return None
    return run_io.read_json_beneath(Path(node_dir), f"{run_records.RUN_SUBDIR}/facts.json")


def _read_manifest(base: Path) -> dict:
    return run_io.read_json_beneath(Path(base), f"{run_records.RUN_SUBDIR}/run.json") or {}


def _report_scope_root(files: list[str], disk_files: set[str], base: Path, ws_root: Path | None) -> Path:
    """Determine confinement output root for sample protein reports without trusting disk facts."""
    base_abs = os.path.abspath(os.fspath(base))
    in_ws = ws_root is not None and str_within(os.path.abspath(os.fspath(ws_root)), base_abs)
    if not disk_files and not in_ws:
        inferred = toolsandbox_host.infer_output_root(tuple(files), None)
        if inferred is not None:
            return inferred
    return base


def _assert_report_files_confined(files: list[str], roots: tuple[Path, ...]) -> None:
    """Verify every protein report file lies strictly beneath trusted *roots*."""
    for f in files:
        try:
            root, rel = run_io.beneath_loc(f, roots)
            beneath_io.stat_beneath(root, rel)
        except beneath_io.BeneathPathError as exc:
            raise toolsandbox_host.ProgramLocationRefused(str(exc)) from exc


def _protein_reports_confined(
    files: list[str],
    disk_files: set[str],
    base: Path,
    ws_root: Path | None,
    positive_column: str | None,
) -> dict[str, Any]:
    """Verify and aggregate sample ``protein.tsv`` reports under platform anchors."""
    with beneath_io.anchor_scope(ws_root):
        scope_root = _report_scope_root(files, disk_files, base, ws_root)
        roots = tuple(r for r in (ws_root, base, scope_root) if r is not None)
        with toolsandbox_host.host_read_scope(output_root=scope_root, workspace_root=ws_root):
            _assert_report_files_confined(files, roots)
            return protein_report_counts(files, positive_column=positive_column)


async def build_facts_batch(
    store: Any, job_group_id: str, base: Path, *, workspace_root: str | Path | None = None,
) -> dict:
    ws_root = (
        Path(workspace_root) if workspace_root
        else await run_io.resolve_workspace_root(store, job_group_id=job_group_id)
    )
    nodes = await store.list_nodes_by_job_group(job_group_id)      # oldest first: the last one wins
    manifest = await asyncio.to_thread(beneath_io.call_with_anchor, ws_root, _read_manifest, Path(base))
    steps_ = manifest.get("steps")
    entries = [e for e in steps_ if isinstance(e, dict)] if isinstance(steps_, list) else []
    passes = manifest.get("passes")
    # the samples the user left out in the latest decision pass (the frozen plan has only
    # those excluded at submit)
    decided = {str(x) for x in ((passes[-1].get("excluded") if passes and isinstance(passes[-1], dict)
                                 else None) or ())}
    dataset = None
    try:
        run = await store.get_run(job_group_id=job_group_id)
        samples = (await store.get_run_plan(run["run_id"])).get("samples") if run else None
        if isinstance(samples, dict):
            dataset = {k: samples.get(k) for k in ("manifest_id", "version", "excluded")}
            dataset["excluded"] = sorted({str(x) for x in (samples.get("excluded") or ())} | decided)
    except Exception:  # noqa: BLE001 - no run row or plan: dataset stays unknown
        dataset = None
    # An excluded sample is out of every step: its finished upstream shards are listed under
    # `excluded` too and not counted, so no step counts it while another calls it left out.
    left_out = set(decided) | {str(x) for x in ((dataset or {}).get("excluded") or ())}

    steps: dict[str, dict[str, Any]] = {}      # base step id -> working record

    def rec(step_id: str, tool: Any) -> dict[str, Any]:
        return steps.setdefault(step_id, {
            "tool": tool, "labels": set(), "sample_of": {}, "derived": False,
            "facts": {}, "missing": {}, "excluded": set()})

    excluded_labels = {str(e["step_id"]) for e in entries if e.get("excluded") and e.get("step_id")}
    for e in entries:                                   # what the run planned, failures included
        sid, shard = _split(str(e.get("step_id") or ""))
        if not sid:
            continue
        r = rec(sid, e.get("tool"))
        if str(e["step_id"]) in excluded_labels or (shard is not None and shard in left_out):        # left out by the user's decision: not missing
            r["excluded"].add(shard)
            continue
        r["labels"].add(str(e["step_id"]))
        if e.get("status") in _DONE_FAILED and shard is not None:
            r["missing"].setdefault(str(e["step_id"]), (shard, "step_failed"))

    def purge(r: dict, label: str) -> None:
        """The newest attempt of a label decides: older counted facts of it go."""
        for slot in r["facts"].values():
            for k in [k for k, it in slot.items() if it["label"] == label]:
                del slot[k]

    units: list[tuple[str, Any]] = []
    in_group = set()
    for n in nodes:
        label = (n.metadata or {}).get("workflow_step_id")
        if isinstance(label, str):
            units.append((label, n))
            in_group.add(label)
    for e in entries:   # a step reused under a scoped run has no node of its own (design 2.7, row 3)
        label = str(e.get("step_id") or "")
        if (e.get("status") == "REUSED" and e.get("node_id") and label not in in_group
                and label not in excluded_labels and _split(label)[1] not in left_out):
            try:
                prior = await store.get_node(str(e["node_id"]))
            except Exception:  # noqa: BLE001
                prior = None
            r = rec(_split(label)[0], e.get("tool"))
            r["labels"].add(label)
            if prior is None or prior.status != "COMPLETED":
                # this run did not run it: a source that is gone or never finished is a missing origin
                r["missing"][label] = (_split(label)[1], "origin_missing")
            else:
                units.append((label, prior))
    for label, n in units:
        if label in excluded_labels:
            continue
        sid, shard = _split(label)
        r = rec(sid, n.tool)
        r["labels"].add(label)
        sk = (n.metadata or {}).get("sample_key")
        if shard is not None and not sk:
            sk, r["derived"] = _derived_key(n) or shard, True
        r["sample_of"][label] = sk if shard is not None else None
        if shard is not None and (shard in left_out or sk in left_out):
            r["labels"].discard(label)
            r["missing"].pop(label, None)
            r["excluded"].add(sk or shard)
            continue
        try:
            if n.status != "COMPLETED":
                if n.status in _DONE_FAILED:
                    purge(r, label)
                    r["missing"][label] = (sk, "step_failed")
                continue
            r["missing"].pop(label, None)
            origin = await resolve_origin_safe(store, n)
            if origin.node is None:
                purge(r, label)
                r["missing"][label] = (sk, "origin_missing")
                continue
            facts = execution_facts(origin.node)
            from_disk = facts is None
            if from_disk:
                facts = await asyncio.to_thread(
                    beneath_io.call_with_anchor, ws_root, _read_disk_facts, origin.node.output_dir,
                )
            if not facts:
                purge(r, label)
                r["missing"][label] = (sk, "no_facts")
                continue
            counted_any = False
            for key, f in facts.items():
                if not isinstance(f, dict):
                    continue
                add = [k for k in (f.get("additive") if isinstance(f.get("additive"), list)
                                   else DEFAULT_ADDITIVE) if _number(f.get(k))]
                summary = count_summary(key, f)
                if not add and not _number(f.get("proteins")):
                    continue
                counted_any = True
                slot = r["facts"].setdefault(key, {})
                dkey = sk if shard is not None else label          # one per sample (or step)
                prior = slot.get(dkey)
                slot[dkey] = {"node": n.node_id, "label": label, "from_disk": from_disk,
                              "values": {k: f[k] for k in add},
                              "summary": summary,
                              "dropped": (prior["dropped"] + [prior["node"]]) if prior else []}
            if not counted_any:
                purge(r, label)
                r["missing"][label] = (sk, "no_facts")
        except Exception:  # noqa: BLE001 - one bad node is one missing entry
            logger.warning("facts_batch: node %s skipped", getattr(n, "node_id", "?"), exc_info=True)
            r["missing"][label] = (sk, "no_facts")

    out_steps = []
    for sid, r in steps.items():
        if not r["facts"] and not r["missing"] and not r["excluded"]:
            continue
        sharded = any(_split(lb)[1] is not None for lb in r["labels"])
        expected = sum(1 for lb in r["labels"] if _split(lb)[1] is not None) if sharded else 1
        missing = [{"sample_key": sk, "why": why} for _, (sk, why) in sorted(r["missing"].items())]
        facts_out: dict[str, Any] = {}
        for key, slot in r["facts"].items():
            additive: dict[str, Any] = {}
            per_sample: dict[str, Any] = {}
            per_sample_facts: dict[str, Any] = {}
            dropped = []
            for dkey, item in slot.items():
                for k, v in item["values"].items():
                    additive[k] = additive.get(k, 0) + v
                first = next(iter(item["values"].values()), item["summary"].get("proteins"))
                if sharded and dkey is not None:
                    per_sample[str(dkey)] = item["values"].get("count", first)
                per_sample_facts[str(dkey)] = item["summary"]
                dropped += [{"node": d, "same_as": item["node"]} for d in item["dropped"]]
            counted = len(slot)
            summaries = list(per_sample_facts.values())
            context = {k: summaries[0][k] for k in (*COUNT_CONTEXT, "basis", "method")
                       if summaries and k in summaries[0] and all(s.get(k) == summaries[0][k] for s in summaries)}
            if any(any(s.get(k) != summaries[0].get(k) for k in COUNT_CONTEXT) for s in summaries):
                # Raw rows remain additive; filtered counts with different cuts are separate answers.
                additive = {k: v for k, v in additive.items() if k == "rows"}
            facts_out[key] = {
                "additive": additive, "per_sample": per_sample,
                "per_sample_facts": per_sample_facts, **context,
                "shards_counted": counted, "shards_expected": expected,
                "missing": missing,
                "complete": not missing and counted >= expected,
                "dedupe": {"dropped": dropped},
            }
            if key == "proteins":
                facts_out[key].update(await _collect_protein_reports(r["tool"], list(slot.values()), base, ws_root))
        out_steps.append({"step_id": sid, "tool": r["tool"],
                          "sample_key_source": "derived" if r["derived"] else "metadata",
                          "facts": facts_out, "missing": missing,
                          "excluded": sorted(x for x in r["excluded"] if x)})
    return {"schema": 1, "job_group_id": job_group_id, "dataset": dataset, "steps": out_steps}


def _collect_report_files(items: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Collect sample ``protein.tsv`` entries and track whether any came from disk facts."""
    files: dict[str, dict[str, Any]] = {}
    disk_files: set[str] = set()
    entries = (
        (bool(it.get("from_disk")), p, rec)
        for it in items
        for p, rec in it["summary"].get("per_file", {}).items()
    )
    for from_disk, p, record in entries:
        is_sample = record.get("table_level") == "sample"
        if not (is_sample or ("table_level" not in record and Path(p).name == "protein.tsv")):
            continue
        files[p] = record
        if from_disk:
            disk_files.add(p)
    return files, disk_files


async def _collect_protein_reports(
    tool: str, items: list[dict[str, Any]], base: Path, ws_root: Path | None,
) -> dict[str, Any]:
    """Compute sample protein report intersection metrics under host confinement."""
    files, disk_files = _collect_report_files(items)
    columns = {record.get("column") for record in files.values()}
    quantified = columns == {"Total Intensity"}
    if not files or not (quantified or (columns == {None} and _counts_unquantified(tool, "proteins"))):
        return {}
    try:
        return await asyncio.to_thread(
            _protein_reports_confined, list(files), disk_files, base, ws_root,
            "Total Intensity" if quantified else None,
        )
    except (toolsandbox_host.ProgramLocationRefused, beneath_io.BeneathPathError) as exc:
        logger.warning("facts_batch: refused protein reports for %s: %s", tool, exc)
        return {"reports_refused": str(exc)}
    except (OSError, ValueError) as exc:
        logger.warning("facts_batch: protein report read skipped for %s: %s", tool, exc)
        return {}


async def write_facts_batch(
    store: Any, job_group_id: str, base: Path, *, workspace_root: str | Path | None = None,
) -> Path | None:
    """Build and write the summary; None (and a log line) when it could not be."""
    try:
        ws_root = (
            Path(workspace_root) if workspace_root
            else await run_io.resolve_workspace_root(store, job_group_id=job_group_id)
        )
        doc = await build_facts_batch(store, job_group_id, base, workspace_root=ws_root)
        path = batch_path(base)
        await asyncio.to_thread(run_records.write_json_atomic, path, doc, workspace_root=ws_root)
        return path
    except Exception:  # noqa: BLE001 - an addition to the run, not a condition of it
        logger.warning("facts_batch not written for %s", job_group_id, exc_info=True)
        return None


def _find_group_dir(
    output_root: str, job_group_id: str, *, workspace_root: str | Path | None = None,
) -> Path | None:
    from topdown_agent.runtime.run_naming import GROUP_SEG_LEN

    short = job_group_id[:GROUP_SEG_LEN]
    try:
        entries = beneath_io.call_with_anchor(workspace_root, beneath_io.listdir, Path(output_root), ".")
    except (OSError, beneath_io.BeneathPathError):
        return None
    for entry in entries:
        if entry.name == short or entry.name.endswith(f"__{short}"):
            return Path(output_root) / entry.name
    return None


async def batch_path_for_nodes(
    nodes: list, output_root: str = "", job_group_id: str = "", *, workspace_root: str | Path | None = None,
) -> str | None:
    """Where a finished run's summary is, when it exists (for the run report). A run that
    reused every step has no node with a directory: its folder is found under ``output_root``."""
    d = next((n.output_dir for n in nodes if getattr(n, "output_dir", None)), None)
    if d:
        group: Path | None = Path(d).parent
    elif output_root and job_group_id:
        group = await asyncio.to_thread(_find_group_dir, output_root, job_group_id, workspace_root=workspace_root)
    else:
        group = None
    if group is None:
        return None
    rel = f"{run_records.RUN_SUBDIR}/{FILE_NAME}"
    ok = await asyncio.to_thread(beneath_io.call_with_anchor, workspace_root, run_io.is_file_beneath, group, rel)
    return str(batch_path(group)) if ok else None


def _counts_unquantified(tool: str, fact: str) -> bool:
    """Whether a report count is taken from the tool's unquantified tables of ``fact``
    (``facts.<fact>.count_unquantified``, default true)."""
    from topdown_agent.service.specs import TOOL_SPECS
    conf = (getattr(TOOL_SPECS.get(tool), "facts", None) or {}).get(fact) or {}
    return bool(conf.get("count_unquantified", True))

"""Shared utilities, base classes and type aliases for all tool modules.

Imported via ``from topdown_agent.agent.tools._shared import *`` in every
domain module and in ``tools/__init__.py``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, TypedDict, Unpack, cast

from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic.json_schema import SkipJsonSchema

from topdown_agent.agent.tools._schema_validation import (
    assert_unambiguous_enum_fields,
    normalize_literal_case,
    strip_null_defaults,
)
from topdown_agent.agent.tools._availability import offered
from topdown_agent.runtime.models import NodeLineageError
from topdown_agent.workspace import (
    WorkspaceError,
    WorkspaceNotSelectedError,
    WorkspacePathNotFoundError,
)

_log = logging.getLogger(__name__)
_ABS_PATH = re.compile(r"(?<![\w.~:/])/[^\s'\",;:)\]]+")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _emit(event_type: str, **data: Any) -> None:
    try:
        writer = get_stream_writer()
        writer({"event": event_type, **data})
    except Exception:
        pass


def _json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, sort_keys=True)


def model_display_path(raw: str | Path | None, ws_root: str | Path | None) -> str | None:
    """Format workspace paths relatively via display_host; keep external paths absolute."""
    if raw is None:
        return None
    text = str(raw)
    if not text or not ws_root:
        return text
    from topdown_agent.path_bounds import str_within
    from topdown_agent.workspace.paths import PathContext, RootRef, display_host

    for root, candidate in ((Path(str(ws_root)), Path(text)), (Path(str(ws_root)).resolve(), Path(text).resolve())):
        if str_within(str(root), str(candidate)):
            ctx = PathContext("_", RootRef("ws", root), {"ws": root}, cast(Any, None))
            return display_host(candidate, ctx)
    return text


def _read_group_facts(
    nodes: list, origins: dict[str, Any] | None = None,
) -> tuple[list[dict], dict[str, list[str]]]:
    """The result facts of the finished steps of a run, from their records on disk
    (sync), each tagged with its ``_node`` id, plus the run's node -> parents map. A
    step without a record, or with an unreadable one, adds nothing. ``origins`` maps an
    alias node (a step that reused earlier products) to the node that made them; its
    facts are read there (facts v2 origin)."""
    from pathlib import Path

    from topdown_agent.runtime.run_records import run_dir

    out: list[dict] = []
    lineage = {n.node_id: list(getattr(n, "parent_node_ids", None) or ())
               for n in nodes if getattr(n, "node_id", None)}
    for n in nodes:
        if getattr(n, "status", None) != "COMPLETED":
            continue
        d = getattr(n, "output_dir", None)
        if not d:
            o = (origins or {}).get(getattr(n, "node_id", None))
            d = getattr(o, "output_dir", None)
        if not d:
            continue
        try:
            f = json.loads((run_dir(Path(d)) / "facts.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(f, dict):
            out.append({**f, "_node": getattr(n, "node_id", None)})
    return out, lineage


async def _alias_origins(nodes: list, store: Any) -> dict[str, Any]:
    """alias node id -> the node holding its products (only aliases whose origin is found)."""
    from topdown_agent.runtime.node_origin import resolve_origin_safe

    out: dict[str, Any] = {}
    if store is None:
        return out
    for n in nodes:
        if getattr(n, "output_dir", None):
            continue
        o = await resolve_origin_safe(store, n)
        if o.via == "alias" and o.node is not None:
            out[n.node_id] = o.node
    return out


_KEY_PARAMETER_GROUPS = 32
_KEY_PARAMETER_BYTES = 16384
_PARAMETER_OVERRIDE_NOTE = "已由扩展参数覆盖，见运行参数"


def _recorded_key_parameters(spec: Any, values: dict, *, facts: Any = None) -> dict:
    """Keep units with overridden windows; opaque command/config additions stay explicit."""
    from topdown_agent.service.result_checks.l4 import apply_l4_key_parameters
    opaque = [h.param for h in getattr(spec, "escape_hatches", ()) if h.style != "key_value"]
    if any(values.get(k) for k in (*opaque, "param_file")):
        return {"override_note": _PARAMETER_OVERRIDE_NOTE}
    keys = getattr(spec, "report_params", ())
    parameters = {k: values[k] for k in keys if k in values and values[k] is not None}
    return apply_l4_key_parameters(spec, parameters, facts)


def _has_reported_settings(spec: Any, execution: dict) -> bool:
    from topdown_agent.service.result_checks.l4 import has_l4_key_parameters
    return bool(getattr(spec, "report_params", ()) or has_l4_key_parameters(spec)
                or isinstance(execution.get("modifications"), dict))


def _parameter_reuse(nodes: list, output_root: str, job_group_id: str) -> dict[str, str]:
    """Only reuse references fixed in this run's manifest, never the current workflow graph."""
    from pathlib import Path

    from topdown_agent.runtime.facts_batch import _find_group_dir
    from topdown_agent.runtime.run_records import run_dir

    candidates = [Path(n.output_dir).parent for n in nodes if getattr(n, "output_dir", None)]
    if output_root:
        candidates.insert(0, Path(output_root))
        group = _find_group_dir(output_root, job_group_id)
        if group is not None:
            candidates.insert(0, group)
    for group in dict.fromkeys(candidates):
        try:
            manifest = json.loads((run_dir(group) / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict) or manifest.get("job_group_id") != job_group_id:
            continue
        return {e["step_id"]: e["node_id"] for e in manifest.get("steps", ())
                if isinstance(e, dict) and e.get("reused") and e.get("node_id")
                and e.get("step_id") and not e.get("excluded")
                and e.get("status") in {"REUSED", "COMPLETED"}}
    return {}


async def _parameter_plan_reuse(store: Any, job_group_id: str) -> dict[str, str]:
    """The saved submission includes every reused shard, including cross-tab sources."""
    try:
        run = await store.get_run(job_group_id=job_group_id)
        plan = await store.get_run_plan(run["run_id"]) if run else {}
    except Exception:  # an older store or missing snapshot still has its run manifest
        return {}
    out = {}
    excluded = set((plan.get("samples") or {}).get("excluded") or ())
    for label, item in (plan.get("reused") or {}).items():
        if not isinstance(item, dict):
            continue
        shards = item.get("shards")
        if isinstance(shards, dict) and shards:
            out.update({f"{label}[{key}]": value["node_id"] for key, value in shards.items()
                        if key not in excluded and isinstance(value, dict) and value.get("node_id")})
        elif item.get("node_id"):
            out[label] = item["node_id"]
    return out


async def _known_tools() -> dict[str, Any]:
    """The builtin and registered tools, switched-off ones included."""
    from topdown_agent.service import registry
    view = await asyncio.to_thread(registry.view, None)
    return {**view.disabled, **view.tools}


async def key_run_parameters(
    nodes: list, store: Any, output_root: str = "", job_group_id: str = "",
) -> list[dict]:
    """Recorded settings, grouped by step/parameters/source and bounded for a completion notice."""
    from topdown_agent.runtime import param_record
    from topdown_agent.runtime.node_origin import resolve_origin_safe
    known = await _known_tools()

    job_group_id = job_group_id or next((n.job_group_id for n in nodes
                                       if getattr(n, "job_group_id", None)), "")
    units = {(getattr(n, "metadata", None) or {}).get("workflow_step_id") or n.node_id: (n, False)
             for n in nodes}
    if store is not None and job_group_id:
        reused = await asyncio.to_thread(_parameter_reuse, nodes, output_root, job_group_id)
        reused.update(await _parameter_plan_reuse(store, job_group_id))
        # Saved shards replace the manifest's representative for the same step.
        for label in tuple(reused):
            if "[" in label:
                reused.pop(label.split("[", 1)[0], None)
        for label, node_id in reused.items():
            if label not in units:
                prior = await store.get_node(str(node_id))
                if prior is not None:
                    units[label] = (prior, True)
    groups: dict[str, dict] = {}
    for label, (node, reused) in units.items():
        spec = known.get(getattr(node, "tool", None))
        if getattr(node, "status", None) != "COMPLETED":
            continue
        source = (await resolve_origin_safe(store, node)).node
        if source is None:
            continue
        meta = getattr(source, "metadata", None) or {}
        record = meta.get("param_record") if isinstance(meta.get("param_record"), dict) else {}
        execution = meta.get("execution") if isinstance(meta.get("execution"), dict) else {}
        if not _has_reported_settings(spec, execution):
            continue
        values = dict(record.get("effective") or {})
        adjusted = param_record.tool_adjustments(
            values, execution.get("params_effective"),
            getattr(known.get(source.tool), "param_defs", None) or (), record.get("overrides"))
        values.update({a["k"]: a["to"] for a in adjusted})
        parameters = _recorded_key_parameters(spec, values, facts=execution.get("facts"))
        modifications = execution.get("modifications")
        if parameters or isinstance(modifications, dict):
            row = {"step_id": str(label).split("[", 1)[0], "tool": node.tool, "parameters": parameters}
            if isinstance(modifications, dict):
                row["modifications"] = modifications
            if reused or source.node_id != node.node_id:
                row["source"] = {"job_group_id": getattr(source, "job_group_id", None),
                                 "step_id": str(meta.get("workflow_step_id") or label).split("[", 1)[0],
                                 "reused": True}
            key = _json(row)
            if key not in groups:
                groups[key] = {**row, "sample_count": 0}
            groups[key]["sample_count"] += 1
    out = []
    omitted_groups = omitted_samples = 0
    for row in groups.values():
        # Reserve room for the explicit omission record, including JSON escaping.
        if len(out) >= _KEY_PARAMETER_GROUPS or len(_json([*out, row]).encode("utf-8")) > _KEY_PARAMETER_BYTES - 512:
            omitted_groups += 1
            omitted_samples += row["sample_count"]
        else:
            out.append(row)
    if omitted_groups:
        out.append({"omitted_groups": omitted_groups, "omitted_samples": omitted_samples,
                    "note": "参数摘要已省略部分分组，完整明细见本次运行参数"})
    return out


async def identification_diagnosis(nodes: list, store: Any = None) -> dict | None:
    """Identification rate across a finished run's steps (facts.identification_rate),
    with its written hint — only when the rate is abnormally low. A normal run's rate
    stays in its facts.json: put in the report it is the one number the model has, and
    it reports it as the answer (R1d tpl-td: 53 PrSMs given as 53 proteoforms) instead
    of reading the result facts. Never raises: it is an addition to the report, not a
    condition of it."""
    from topdown_agent.service.facts import identification_rate

    try:
        facts, lineage = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
        rate = identification_rate(facts, lineage)
        return rate if rate is not None and rate.get("low") else None
    except Exception:
        return None


_LIBRARY_CHECK = (
    "Before you report: compare the database's header_examples in the step's "
    ".run/facts.json with the species the user named for the sample (or the file name "
    "suggests); when they differ, say so and advise a matching database. This is in "
    "addition to the count the user asked for, not instead of it: that count still comes "
    "from the run's result files. To get a matching database, ask the user to put the file "
    "in the project folder; never ask for a server path.")


#: Result counts that say a cut was applied by their scope (the fact layer stamps it).
_CUT_SCOPES = frozenset({"fdr_filtered", "evalue_cutoff"})
#: Result keys whose count is already cut by the tool that writes it (e.g. DIA report and
#: protein-group matrices) and so carries no scope.
_CUT_BY_THE_TOOL = frozenset({"precursors", "protein_groups"})
#: The result counts that can show a cut. Everything else in a step's facts (spectra and
#: feature counts, the FASTA, rescoring pin rows, quant tables ...) says nothing about
#: whether the run was cut, so it is neither evidence of a cut nor of its absence.
_RESULT_COUNTS = frozenset({"psm", "psm_fdr", "identifications", "proteoforms", "peptides",
                            "proteins"}) | _CUT_BY_THE_TOOL


def _has_a_cut(f: dict) -> bool:
    """Whether one step's facts hold a result count that was cut at an FDR or an E-value:
    a scope naming the cut, a q-value count (``target_at_q``, rescorer psm_fdr), or a
    report the tool itself cuts. A count with scope ``all_hits`` or none is not."""
    for key in _RESULT_COUNTS:
        v = f.get(key)
        if not isinstance(v, dict):
            continue
        if key in _CUT_BY_THE_TOOL or "target_at_q" in v or v.get("scope") in _CUT_SCOPES:
            return True
    return False


def _library_check_applies(facts: list[dict]) -> bool:
    searched = any((f.get("database") or {}).get("header_examples") for f in facts)
    # A run that only builds a database has no result to doubt: some step must count one.
    counted = any(isinstance(f.get(k), dict) for f in facts for k in _RESULT_COUNTS)
    return searched and counted and not any(_has_a_cut(f) for f in facts)


async def library_check_hint(nodes: list, store: Any = None) -> str:
    """A finished search with no FDR cut anywhere in the run gives the model no rate to
    suspect the database from (R1-AGENT4, wrongfasta #1: 159 unfiltered hits reported,
    bacterial headers for a human sample never mentioned). Say where to look. Empty
    when the run holds an FDR-filtered count or no database facts; never raises."""
    try:
        facts, _ = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
        return _LIBRARY_CHECK if _library_check_applies(facts) else ""
    except Exception:
        return ""


async def input_changes_note(nodes: list, store: Any = None) -> str:
    """What a finished step quietly did to its input, from its facts: header lines of the
    library it rewrote, MS2 spectra the deconvolution wrote nothing for. The tools run
    as before and finish COMPLETED; the user is the one who has to hear of it. Empty when
    nothing changed; never raises."""
    try:
        facts, _ = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
        out: list[str] = []
        for f in facts:
            h = (f.get("fasta") or {}).get("input_headers") or {}
            n_bad = int(h.get("rewritten") or 0) + int(h.get("missing") or 0)
            if n_bad:
                ex = (h.get("examples") or [None])[0]
                out.append(
                    f"The database step changed the header line of {n_bad} of the {h.get('input_records')} "
                    "records of the library it was given (sequences are not compared"
                    + (f"; for example '{ex['before']}' became '{ex['after']}'" if ex else "")
                    + "): tell the user which library was changed and how many headers.")
            v = (f.get("spectra") or {}).get("of_input_ms2") or {}
            if int(v.get("without_output") or 0) > 0:
                out.append(
                    f"The deconvolution step wrote {v['output']} spectra, and {v['without_output']} of the "
                    f"{v['input']} MS2 spectra in its input have no output: say so when you "
                    "compare routes or report spectrum counts.")
            ef = f.get("effective_filters") or {}
            if ef:
                others = [ef[k] for k in ("peptide_fdr", "ion_fdr", "protein_fdr") if ef.get(k) is not None]
                if others and ef.get("psm_fdr") is not None:
                    tighter = min(others) < ef["psm_fdr"]
                    out.append(
                        f"The report's PSM, peptide and ion thresholds are {ef['psm_fdr']}, "
                        f"{ef.get('peptide_fdr')} and {ef.get('ion_fdr')}"
                        + (f" (protein {ef['protein_fdr']})" if ef.get("protein_fdr") is not None else "")
                        + ": psm.tsv holds what passes all of them, so its count is not the count at the "
                        "PSM threshold alone"
                        + (" (changing only psm_fdr does not loosen it)" if tighter else "")
                        + "; say which thresholds were in force.")
                if ef.get("report_decoys"):
                    out.append(
                        "report_decoys was on, but the report only prints decoys that survive its "
                        "filtering, so psm.tsv may still have no decoy rows: do not read that as an "
                        "error rate of 0.")
            # Whichever rescoring step reports that it fell back to default weights.
            pf = next((v for v in f.values() if isinstance(v, dict) and v.get("training_fallback")), {})
            if pf.get("training_fallback"):
                from topdown_agent.service.role_labels import rescorer_label
                out.append(
                    f"{rescorer_label()} found no test-set PSM passing trainFDR after training" + (
                        f" (training input {pf['positives']} positive, {pf['negatives']} negative PSMs)"
                        if "positives" in pf else "") +
                    " and reset to its default weights, so its results were not rescored by a trained "
                    "model although the step finished COMPLETED: tell the user this next to any count "
                    "taken from it. On a small sample rescoring can be unreliable; a validation route that "
                    "does not depend on training is an option.")
        return " ".join(out)
    except Exception:
        return ""


async def output_summary_note(nodes: list, store: Any = None) -> tuple[list[dict[str, Any]], str]:
    """Generic fallback record-count summary for COMPLETED steps without custom facts."""
    try:
        facts, _ = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
    except Exception:
        return [], ""
    node_tools = {getattr(n, "node_id", None): getattr(n, "tool", None) for n in nodes}
    summaries: list[dict[str, Any]] = []
    zero_labels: list[str] = []
    count_labels: list[str] = []
    uncounted_labels: list[str] = []
    for f in facts:
        summary = f.get("output_summary")
        if not isinstance(summary, dict) or not summary.get("files"):
            continue
        summaries.append({"tool": node_tools.get(f.get("_node")), **summary})
        has_zero = bool(summary.get("has_zero_records"))
        alert_paths = {str(p) for p in (summary.get("zero_record_files") or ())} if has_zero else set()
        for entry in summary.get("files") or ():
            if not isinstance(entry, dict):
                continue
            raw_path = str(entry.get("path", ""))
            name = _display_name(raw_path).rsplit("\\", 1)[-1] or raw_path
            if entry.get("counted"):
                records = entry.get("records")
                if records == 0:
                    if raw_path in alert_paths or (has_zero and entry.get("required") is True):
                        zero_labels.append(name)
                    else:
                        count_labels.append(f"{name}: 0 records")
                elif records is not None:
                    count_labels.append(f"{name}: {records} records")
            else:
                reason = entry.get("uncounted_reason") or "limit"
                uncounted_labels.append(f"{name} (not counted: {reason})")
    if not summaries:
        return [], ""
    parts: list[str] = []
    if zero_labels:
        parts.append(
            f" Artifact record check ({', '.join(zero_labels)}): artifact exists but has 0 records"
            " — check inputs or parameters before concluding the run succeeded."
        )
    if count_labels:
        parts.append(f" Output artifact record counts: {', '.join(count_labels)}.")
    if uncounted_labels:
        parts.append(f" Uncounted output artifacts: {', '.join(uncounted_labels)}.")
    return summaries, "".join(parts)


_UNFILTERED_NOTE = (
    "This run ends at the unfiltered search result: no step applied an error-rate "
    "(FDR / q-value) cut, so the hit counts in it are not counts at an error rate. If the "
    "user named an error rate, add the filtering step and run it before reporting a count.")


def _cut_sources(facts: list[dict], nodes: list) -> list[str]:
    """``"<tool> (<file>)"`` for each step whose result count is cut at an error rate."""
    from pathlib import Path

    tool_of = {getattr(n, "node_id", None): getattr(n, "tool", None) for n in nodes}
    out: list[str] = []
    for f in facts:
        for key in sorted(_RESULT_COUNTS):
            v = f.get(key)
            if not isinstance(v, dict) or v.get("scope") == "evalue_cutoff" or not (
                    key in _CUT_BY_THE_TOOL or "target_at_q" in v or v.get("scope") == "fdr_filtered"):
                continue
            tool = tool_of.get(f.get("_node")) or "a step"
            where = f" ({Path(str(v['file'])).name})" if v.get("file") else ""
            item = f"{tool}{where}"
            if item not in out:
                out.append(item)
    return out


async def error_rate_scope_hint(nodes: list, store: Any = None) -> str:
    """Which number of a finished search run is the one at an error rate (R: the count a user
    asks for an error rate is not any score column of the raw search table). Empty when the run holds
    no result count; never raises."""
    try:
        facts, _ = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
        if not any(isinstance(f.get(k), dict) for f in facts for k in _RESULT_COUNTS):
            return ""
        if not any(_has_a_cut(f) for f in facts):
            return _UNFILTERED_NOTE
        sources = _cut_sources(facts, nodes)
        if not sources:
            return ""
        more = (" Routes can give different numbers for the same data; name the route a number "
                "comes from." if len(sources) > 1 else "")
        return ("Counts at an error rate are the ones read from: " + "; ".join(sources)
                + " (their result facts state the threshold)." + more)
    except Exception:
        return ""


async def unregistered_draft_registration_hint(
    nodes: list,
    workspace_root: str | Path | None,
    *,
    output_summaries: list[dict[str, Any]] | None = None,
    store: Any = None,
) -> str:
    """Remind the agent when a COMPLETED step ran from an unregistered workspace draft.

    Suppressed when no workspace draft exists, the pack is already registered under
    the registry's ``toolpacks/``, or any step emitted a zero-record artifact warning.
    """
    from pathlib import Path

    if not workspace_root or not nodes:
        return ""
    ws = Path(str(workspace_root)).resolve()
    from topdown_agent.service import tool_settings, toolpacks
    from topdown_agent.service.specs import TOOL_SPECS

    reg_dirs = [tool_settings.user_packs_dir(r) for r in tool_settings.registry_roots_for_workspace(ws)]
    ws_reg_dir = (ws / tool_settings.REGISTRY_DIRNAME / tool_settings.USER_PACKS_SUBDIR).resolve()
    if ws_reg_dir not in reg_dirs:
        reg_dirs.append(ws_reg_dir)

    candidates: list[str] = []
    replace_candidates: list[str] = []
    for n in nodes:
        if getattr(n, "status", None) != "COMPLETED":
            continue
        tool = str(getattr(n, "tool", None) or "")
        if not tool or tool in TOOL_SPECS or tool in candidates or tool in replace_candidates:
            continue
        if toolpacks.find_user_pack_dir(ws / toolpacks.WORKSPACE_SUBDIR, tool) is None:
            continue
        if any(toolpacks.find_user_pack_dir(rdir, tool) is not None for rdir in reg_dirs):
            execution = (getattr(n, "metadata", None) or {}).get("execution")
            if isinstance(execution, dict) and execution.get("tool_origin") == "workspace":
                replace_candidates.append(tool)
            continue
        candidates.append(tool)

    all_tools = candidates + replace_candidates
    if not all_tools:
        return ""

    summaries = output_summaries
    if summaries is None:
        summaries, _ = await output_summary_note(nodes, store)
    if any(
        isinstance(s, dict) and (s.get("has_zero_records") or s.get("all_zero_records"))
        for s in (summaries or ())
    ):
        return ""

    paths = ", ".join(f"{toolpacks.WORKSPACE_SUBDIR}/{t}" for t in all_tools)
    calls = ", ".join(
        [f"register_toolpack(path='{toolpacks.WORKSPACE_SUBDIR}/{t}')" for t in candidates]
        + [f"register_toolpack(path='{toolpacks.WORKSPACE_SUBDIR}/{t}', replace=True)" for t in replace_candidates]
    )
    return (
        f" Draft registration notice: workspace draft tool(s) ({paths}) ran here only as "
        f"unregistered draft(s); a test run does not register a tool globally. Once you confirm "
        f"the output artifact meets expectations, call {calls} to register it."
    )


_TRIAL_RESULT_LOW = (
    " Trial result check: the result count is low relative to the input ({detail}). A trial that "
    "exits normally and writes output files only shows that the tool runs, not that its settings "
    "fit the data. Before registering, check that the key parameters match how the data were "
    "acquired, check them against the tool's documentation, and consider one more trial run with "
    "a different parameter set for comparison. This is advice only; registration is not blocked."
)


def _trial_result_fractions(nodes: list, facts: list[dict]) -> list[str]:
    """One ``tool: R result record(s) for N MS2 spectra (P%)`` per draft-tool step whose
    result records are abnormally few for the spectra it was given. Sync (reads inputs)."""

    from topdown_agent.service import facts as fx

    by_node = {getattr(n, "node_id", None): n for n in nodes}
    table = fx._types()
    out: list[str] = []
    for f in facts:
        node = by_node.get(f.get("_node"))
        execution = (getattr(node, "metadata", None) or {}).get("execution")
        if not isinstance(execution, dict) or execution.get("tool_origin") != "workspace":
            continue
        inputs = execution.get("inputs")
        summary = f.get("output_summary")
        if not isinstance(inputs, (list, tuple)) or not isinstance(summary, dict):
            continue
        spectra = fx._input_spectra(tuple(str(p) for p in inputs))
        if not spectra or spectra.get("dia") or spectra["count"] < fx.MIN_SEARCHED_SPECTRA:
            continue
        results, used = 0, False
        for e in summary.get("files") or ():
            if not isinstance(e, dict) or not e.get("counted"):
                continue
            cat = fx._fallback_category(str(e.get("type") or ""), table)
            if cat is None:
                continue
            if cat[0] == "table":
                results, used = results + int(e["records"]), True
            elif cat[0] == "needle" and e.get("queries") is not None:
                results, used = results + int(e["queries"]), True
        if used and results / spectra["count"] < fx.MIN_IDENTIFICATION_RATE:
            out.append(f"{getattr(node, 'tool', None)}: {results} result record(s) for "
                       f"{spectra['count']} MS2 spectra in the input, "
                       f"{results / spectra['count'] * 100:.2f}%")
    return out


async def trial_result_plausibility_hint(nodes: list, store: Any = None) -> str:
    """A note for the receipt of a successful trial of an unregistered draft tool when the
    result records it counts are abnormally few for the MS2 spectra it was given. Uses only the
    run's generic facts (record counts of the declared outputs, MS2 spectra of the inputs); the
    line is the platform's own "abnormal" identification rate, applied before any cut. Advice
    only: it never changes the outcome. Empty when no such signal; never raises."""
    try:
        facts, _ = await asyncio.to_thread(
            _read_group_facts, list(nodes), await _alias_origins(nodes, store))
        low = await asyncio.to_thread(_trial_result_fractions, list(nodes), facts)
    except Exception:
        return ""
    return _TRIAL_RESULT_LOW.format(detail="; ".join(low)) if low else ""


def _make_envelope(
    ok: bool,
    kind: str,
    job_ref: dict | None = None,
    status: str | None = None,
    message: str = "",
    allowed_actions: list[str] | None = None,
    data: dict | None = None,
) -> dict:
    return {
        "ok": ok,
        "kind": kind,
        "job_ref": job_ref,
        "status": status,
        "message": message,
        "allowed_actions": offered(allowed_actions or []),
        "data": data or {},
    }


class ErrorExtras(TypedDict, total=False):
    field: str
    example: Any
    needs_human: bool
    retryable: bool
    retry_after_s: float
    data: dict


def error_envelope(code: str, message: str, next_step: str, **extra: Unpack[ErrorExtras]) -> dict:
    """The L2 §4.1 envelope as a dict; false flags and an empty ``data`` are not written."""
    body: dict[str, Any] = {"ok": False, "error_code": code, "message": message, "next_step": next_step}
    body.update({k: v for k, v in extra.items() if v not in (None, False, {})})
    return body


def tool_error(code: str, message: str, next_step: str, **extra: Unpack[ErrorExtras]) -> str:
    """The one constructor of a tool failure receipt (L2 §4.2)."""
    return _json(error_envelope(code, message, next_step, **extra))


def describe_invalid_arguments(tool_name: str, exc: BaseException) -> str | None:
    """The model's own wrong arguments in its call's terms (no schema class, docs URL or echo); else None."""
    if not isinstance(exc, ValidationError):
        return None
    problems = [f"`{'.'.join(map(str, e.get('loc') or ())) or '(arguments)'}`: {e.get('msg', 'invalid')}"
                for e in exc.errors()[:5]]
    return f"Invalid arguments for {tool_name}: " + "; ".join(problems) + "."


def own_message(exc: Exception) -> str:
    """First line of our own model-facing exception text, absolute paths cut to their file name (E4)."""
    first = (str(exc).strip().splitlines() or [""])[0]
    return _ABS_PATH.sub(lambda m: _display_name(m.group(0)), first)


def _named_path(exc: OSError, args: dict) -> str:
    """The path as the model wrote it when it is one of its arguments, else only the file name."""
    raw, given = str(exc.filename or ""), [v for v in (args or {}).values() if isinstance(v, str) and v]
    return next((g for g in given if raw == g or raw.endswith("/" + g.lstrip("./"))), _display_name(raw))


def _quoted_arg(exc: Exception, args: dict) -> str:  # the model's own argument the exception names
    named = [v for v in (args or {}).values() if isinstance(v, str) and v and v in str(exc)]
    return f"'{max(named, key=len)}'" if named else "A path in the arguments"


_OS_ERRORS: tuple[tuple[type[OSError], str, str, str], ...] = (
    (FileNotFoundError, "FILE_NOT_FOUND", "No such file or directory: {path}.",
     "Check the path with list_directory or file_search, then send the call again with an existing path."),
    (IsADirectoryError, "NOT_A_FILE", "{path} is a directory, not a file.",
     "Name a file inside it; list_directory shows what the directory holds."),
    (PermissionError, "FS_PERMISSION", "The file system refused access to {path}.",
     "Use a path inside the workspace that you may read or write, or ask the user to fix the permission."),
    (OSError, "FS_ERROR", "The file system refused the operation on {path}: {reason}.",
     "Tell the user what the file system reported (for example a full disk); do not resend the same call."),
)


def workspace_not_selected_envelope() -> dict:
    """Return the canonical WORKSPACE_NOT_SELECTED error envelope."""
    return error_envelope(
        "WORKSPACE_NOT_SELECTED",
        "No workspace folder is selected for this conversation.",
        "Ask the user to choose a workspace folder, then continue.",
        needs_human=True,
    )


def exception_to_error(exc: BaseException, tool: str, args: dict | None = None) -> str:
    """An exception as a tool's receipt (PY-3): only the model's own arguments are quoted; the rest is logged."""
    args = args or {}
    if isinstance(exc, ValidationError):
        loc = next((e.get("loc") for e in exc.errors() if e.get("loc")), ())
        return tool_error("INVALID_ARGUMENT", describe_invalid_arguments(tool, exc) or "Invalid arguments.",
                          "Fix the listed fields and send the call again.", field=".".join(map(str, loc)) or None)
    if isinstance(exc, TimeoutError):
        return tool_error("TIMEOUT", f"{tool} did not finish in time.",
                          "Send the call again; if it keeps timing out, narrow what it has to do.", retryable=True)
    for kind, code, message, next_step in _OS_ERRORS:
        if isinstance(exc, kind) and (kind is not OSError or exc.errno and not isinstance(exc, ConnectionError)):
            path, reason = _named_path(exc, args) or "the requested file", exc.strerror or type(exc).__name__
            return tool_error(code, message.format(path=path, reason=reason), next_step)
    if isinstance(exc, WorkspaceNotSelectedError):
        return _json(workspace_not_selected_envelope())
    if isinstance(exc, WorkspacePathNotFoundError):
        return tool_error("FILE_NOT_FOUND", f"{_quoted_arg(exc, args)} does not exist in the workspace.",
                          "Check the path with list_directory or file_search, then send the call again.")
    if isinstance(exc, WorkspaceError):
        return tool_error("PATH_OUT_OF_SCOPE", f"{_quoted_arg(exc, args)} is outside the workspace.",
                          "Use a path inside the workspace; ask the user to add the files to it if needed.")
    if isinstance(exc, NodeLineageError):
        return tool_error("PARENT_NOT_COMPLETED", "An upstream step this call depends on has not completed.",
                          "Wait for the upstream step to finish, or run it first.")
    _log.error("tool %s raised %s", tool, type(exc).__name__, exc_info=exc)
    return tool_error("INTERNAL_ERROR", f"{tool} failed with an internal error.",
                      "Tell the user this step failed inside the tool; do not resend the same call unchanged.")


def _display_name(path: str) -> str:
    return path.rsplit("/", 1)[-1] or path


def _compact(**kwargs: Any) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


# ── Schema base ────────────────────────────────────────────────────────────────

class ToolArgsSchema(BaseModel):
    """Strips `default: null` from exported JSON Schema and normalizes Literal enum casing."""

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        assert_unambiguous_enum_fields(cls)

    @model_validator(mode="before")
    @classmethod
    def _normalize_enum_case(cls, values: Any) -> Any:
        return normalize_literal_case(cls, values)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: Any) -> dict[str, Any]:
        schema = handler(core_schema)
        strip_null_defaults(schema)
        return schema


class StableStructuredTool(StructuredTool):
    """StructuredTool that uses the declared args_schema for tool calls."""

    @property
    def tool_call_schema(self) -> Any:
        return self.args_schema


ToolOptionalStr = str | SkipJsonSchema[None]
ToolOptionalFloat = float | SkipJsonSchema[None]
ToolOptionalBool = bool | SkipJsonSchema[None]
ToolOptionalInt = int | SkipJsonSchema[None]


__all__ = [
    # helpers
    "_emit",
    "_json",
    "_make_envelope",
    "ErrorExtras",
    "error_envelope",
    "tool_error",
    "exception_to_error",
    "describe_invalid_arguments",
    "own_message",
    "_display_name",
    "_compact",
    # schema base
    "ToolArgsSchema",
    "StableStructuredTool",
    "ToolOptionalStr",
    "ToolOptionalFloat",
    "ToolOptionalBool",
    "ToolOptionalInt",
    # re-exported for use in domain modules
    "Field",
    "SkipJsonSchema",
]

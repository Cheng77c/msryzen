"""Check and freeze the same graph for preflight, submission and run snapshots."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from topdown_agent.runtime import extra_keys, param_record, plan_run_inputs, resource_gate
from topdown_agent.service import resource_check, submit_guard
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import PathContext, classify_user_path, is_within_root, resolve_user_path

logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    from topdown_agent.agent.adapter import AgentAdapter, OneshotGraph


@dataclass
class RunRequest:
    thread_id: str = ""
    panel: str = "bottom-up"
    tab_id: str | None = None
    #: the tab's graph-document version the caller meant to run (None: whatever is current)
    tab_version: int | None = None
    steps: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    raw_paths: list[str] = field(default_factory=list)
    fasta_path: str | None = None
    annotation_path: str | None = None
    dataset_context: dict[str, Any] | None = None
    target_step_id: str | None = None
    scope: str = "forward"
    seed_overrides: dict[str, list[str]] | None = None
    source_template_id: str | None = None
    #: ``step_id -> {param: value}`` applied over the steps' params when the run executes
    overrides: dict[str, dict[str, Any]] | None = None
    #: the run's core fingerprint as it was approved (``approval.run_core_fingerprint``); checked
    #: against the read that decides what runs, so an approval cannot cover other content (DEC-112)
    expected_fp: str | None = None
    #: the ``samples`` reference of a tab being edited, for a preflight (never a submission) of
    #: its steps before they are saved: read as the stored tab's would be (FIX-P2)
    tab_samples: Any = None
    #: the user asked for this run in the workbench (the REST routes say so). Anything else —
    #: the agent's tools, an approval it froze — is held to the pending-list rule below
    #: (DEC-176); the default holds, so a new caller that forgets to say is refused, not let through
    by_user: bool = False
    #: workspace toolpack names explicitly opted in to shadow enabled user/session packs for trial runs
    draft_tools: tuple[str, ...] = ()
    #: Preflight can enforce submission checks without registering external roots.
    read_only: bool = False


class ApprovalStale(Exception):
    """What the run would now execute is not what its approval covered."""
    code = "APPROVAL_STALE"
    codes = ["APPROVAL_STALE"]


class StaleTabVersion(Exception):
    """The run asked for a version of the tab that is not the current one."""
    code = "STALE_TAB_VERSION"
    codes = ["STALE_TAB_VERSION"]


def _issue(code: str, message: str, field_: str = "$dag") -> dict[str, str]:
    return {"severity": "error", "code": code, "field": field_, "message": message}


@dataclass
class RunPlan:
    errors: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    execution_plan: dict[str, Any] = field(
        default_factory=lambda: {"requires_confirmation": False, "implicit_dependencies": []})
    graph: "OneshotGraph | None" = None
    #: ``tab``: the graph was read from the tab; ``inline``: the caller sent it
    source: str = "inline"
    tab_version: int | None = None
    #: the exception the first failing stage raised, as the old submission raised it
    first_exc: BaseException | None = None
    #: the codes ``first_exc`` stands for: when other errors exist beside them, a refusal
    #: carries all of them (the preflight lists every one)
    first_codes: list[str] = field(default_factory=list)
    #: execution inputs besides the graph, frozen with it (snapshot and hash)
    overrides: dict[str, Any] = field(default_factory=dict)
    abs_annotation: str | None = None
    #: the dict form of the preflight report (kept as the preview has always answered)
    report_extra: dict[str, Any] = field(default_factory=dict)
    #: the parameter record (``param_record.plan_params``): three layers per step
    params: dict[str, Any] = field(default_factory=dict)
    #: R1-PROD PD-2: a refusal about input files names them (``bad_files`` with why,
    #: ``ok_files``, ``resubmit_without_bad_files``); empty when no file is to blame
    refusal: dict[str, Any] = field(default_factory=dict)
    #: the tools submission refuses here (``ToolStatus`` by name): their reasons pick the way out
    blocked: dict[str, Any] = field(default_factory=dict)
    #: P2-M2: pinned upstream results whose stored identity differs from the current one,
    #: ``[{step_id, code, message, param}]`` (DEC-074, DEC-078 G2); kept in the run's
    #: ``plan_json`` as ``reuse_drift`` and shown by ``/dag-tab-status`` as ``stale_reasons``
    reuse_drift: list[dict] = field(default_factory=list)
    #: P3-A1: the manifest version the run's spectra came from (``manifest_id``, ``version``,
    #: ``content_hash``, ``excluded``, the switched-on ``sample_key`` list); empty for a tab with
    #: no manifest. Kept in the run's snapshot; part of ``plan_hash`` only when present.
    samples: dict[str, Any] = field(default_factory=dict)
    #: P3-A3: the switched-on rows and the plex definitions of that version; the run derives the
    #: aggregating steps' parameters from them. Not part of the snapshot (``content_hash`` stands for them)
    sample_rows: list[dict] = field(default_factory=list)
    sample_plexes: dict[str, Any] = field(default_factory=dict)
    #: Scope-only preview, after the same tab, manifest and reuse resolution as a submission.
    #: Kept out of the report and frozen snapshot.
    scope_preview: dict[str, Any] = field(default_factory=dict)
    draft_tools: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.errors

    def report(self) -> dict[str, Any]:
        from topdown_agent.templates.semantic_preflight import input_roles_unchecked

        out = {"valid": self.valid, "checked": not input_roles_unchecked(self.execution_plan),
               "errors": list(self.errors),
               "warnings": list(self.warnings), "execution_plan": self.execution_plan,
               "reuse_drift": list(self.reuse_drift), **self.refusal}
        if self.params:
            out["param_diff"] = {sid: e["diff_tg"] for sid, e in self.params["steps"].items()
                                 if e["diff_tg"]}
        return out

    def codes(self) -> list[str]:
        return [e["code"] for e in self.errors]

    def raise_for_errors(self) -> None:
        if self.valid:
            return
        if self.first_exc is not None and set(self.codes()) <= set(self.first_codes):
            exc = self.first_exc
        else:
            from topdown_agent.templates.loader import TemplateValidationError
            exc = TemplateValidationError("; ".join(
                f"[{e['code']}] {e['message']}" for e in self.errors))
            exc.codes = self.codes()  # type: ignore[attr-defined]
        if not hasattr(exc, "codes"):
            exc.codes = self.codes()  # type: ignore[attr-defined]: read by run_workflow to pick the next step
        exc.unavailable_reasons = [  # type: ignore[attr-defined]: read by run_workflow to pick the next step
            st.reason_code or st.state for st in self.blocked.values()]
        if self.refusal:
            # Read by run_workflow for the tool result and by /dag/submit for the body.
            exc.refusal = self.refusal  # type: ignore[attr-defined]
        raise exc

    def snapshot(self) -> dict[str, Any]:
        """What the ``runs`` row keeps: the frozen graph and its inputs."""
        g = self.graph
        if g is None:
            return {"source": self.source, "tab_version": self.tab_version}
        return {
            "source": self.source, "tab_version": self.tab_version,
            "steps": g.steps, "edges": g.edges,
            "raw_paths": g.raw_paths, "fasta_path": g.fasta_path,
            "abs_raws": g.abs_raws, "abs_fasta": g.abs_fasta,
            "reused": g.reused, "warnings": self.warnings,
            "overrides": self.overrides, "annotation_path": self.abs_annotation,
            # P2-Q4 params section and P2-M1 reuse_drift side by side; neither enters plan_hash
            **({"params": self.params} if self.params else {}),
            "reuse_drift": self.reuse_drift,
            **({"samples": self.samples} if self.samples else {}),
            **({"draft_tools": list(self.draft_tools)} if self.draft_tools else {}),
        }

    def plan_hash(self) -> str | None:
        if self.graph is None:
            return None
        s = self.snapshot()
        body = {k: s[k] for k in (
            "steps", "edges", "abs_raws", "abs_fasta", "reused", "overrides", "annotation_path")}
        if s.get("samples"):
            # the manifest version and its exclusions decide which file each sample_key names
            # (design 3.2); a run with none keeps the hash it always had
            body["samples"] = s["samples"]
        if s.get("draft_tools"):
            body["draft_tools"] = s["draft_tools"]
        raw = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _codes_of(exc: BaseException) -> list[str]:
    codes = getattr(exc, "codes", None)
    return [str(c) for c in codes] if codes else []


_FORMAT_CHECKS = {"ptm_table": "ptm", "annotation": "annotation"}


def _spec_of(specs: dict, step: dict) -> Any:
    return specs.get(step.get("tool"))


def _input_checked(specs: dict, step: dict, check: str) -> bool:
    return any(check in slot.checks for slot in getattr(_spec_of(specs, step), "inputs", ()))


def _resource_jobs(steps: list[dict], overrides: dict, specs: dict, abs_fasta: str | None,
                   run_annotation: str | None, spectra: tuple[str, ...] = ()) -> list[dict]:
    """The reference files this run reads, each with the field to blame and what the check needs."""
    jobs: list[dict] = []
    decoys = {str(s.get("step_id")): str(resource_check.step_param(s, overrides, specs, "decoy_prefix") or "")
              for s in steps if resource_check.step_param(s, overrides, specs, "decoy_prefix")}
    adders, contams = resource_check.fasta_decoy_steps(steps, overrides, specs)
    if abs_fasta:
        jobs.append({"kind": "fasta", "field": "fasta_path", "path": abs_fasta,
                     "decoys": decoys, "adders": adders, "contams": contams})
    if any(_input_checked(specs, s, "mzml.integrity") for s in steps):
        for raw in spectra:
            if raw.lower().endswith(".mzml"):
                jobs.append({"kind": "mzml", "field": "raw_paths", "path": raw})
    for s in steps:
        sid = str(s.get("step_id"))
        spec = _spec_of(specs, s)
        for fp in getattr(spec, "file_params", ()):
            kind = _FORMAT_CHECKS.get(fp.format)
            if kind is None:
                continue
            bound = kind == "annotation" and plan_run_inputs.uses_run_annotation(
                spec, fp.param, overrides.get(sid) or {},
            )
            value = (run_annotation if bound else None) or resource_check.step_param(s, overrides, specs, fp.param)
            if fp.names_a_file(value):
                job = {"kind": kind, "field": f"{sid}.params.{fp.param}", "path": str(value)}
                job.update({arg: resource_check.step_param(s, overrides, specs, name) for arg, name in fp.check_params})
                jobs.append(job)
    return jobs


def _run_resource_checks(jobs: list[dict]) -> list[tuple[dict, resource_check.Finding]]:
    """Runs in a worker thread. One bad file never fails the plan: it is skipped with a note."""
    out: list[tuple[dict, resource_check.Finding]] = []
    for job in jobs:
        p = Path(job["path"])
        try:
            if not p.is_file():
                continue          # a missing file is another check's finding
            if job["kind"] == "fasta":
                found = resource_check.check_fasta(p, job["decoys"], job["adders"], contam_steps=job.get("contams"))
            elif job["kind"] == "ptm":
                found = resource_check.check_ptm_file(p)
            elif job["kind"] == "mzml":
                found = resource_check.check_mzml_not_merged(p)
            else:
                plex = job.get("plex")
                found = resource_check.check_annotation(
                    p, int(plex) if isinstance(plex, (int, str)) and str(plex).isdigit() else None,
                    job.get("ref_tag", "pool"),
                    int(job.get("add_ref", -1)) if str(job.get("add_ref", -1)).lstrip("-").isdigit() else -1)
        except Exception as exc:  # noqa: BLE001 - a damaged file must not stop the backend
            logger.warning("resource check of %s failed", p, exc_info=True)
            found = [resource_check.Finding(
                "RESOURCE_CHECK_SKIPPED", f"文件 {p.name} 未能完成格式检查（{type(exc).__name__}），本次运行不受影响",
                blocking=False)]
        out += [(job, f) for f in found]
    return out


async def plan_run(
    adapter: "AgentAdapter", req: RunRequest, *, submitting: bool, scope_only: bool = False,
) -> RunPlan:
    """Check and freeze a run and resolve its inputs.

    ``scope_only`` resolves the tab, manifest and reuse before validation.
    """
    from topdown_agent.agent import adapter as A
    from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
    from topdown_agent.runtime.graph_doc import legacy_panel_view
    from topdown_agent.service import registry
    from topdown_agent.templates.loader import TemplateValidationError
    from topdown_agent.templates.loader import validate as _validate_dag
    from topdown_agent.templates.semantic_preflight import preflight_template
    plan = RunPlan(overrides=dict(req.overrides or {}))
    draft_tools = tuple(dict.fromkeys(
        str(n).strip() for n in (req.draft_tools or ()) if isinstance(n, str) and str(n).strip()
    ))
    plan.draft_tools = draft_tools
    draft_set = frozenset(draft_tools)

    def fail(exc: BaseException, code: str, *, field_: str = "$dag", message: str | None = None) -> None:
        plan.errors.append(_issue(code, message or str(exc), field_))
        if plan.first_exc is None:
            plan.first_exc = exc
            plan.first_codes = [code]

    thread_id, panel, tab_id = req.thread_id, req.panel, req.tab_id
    steps, edges = list(req.steps), list(req.edges)
    raw_paths, fasta_path = list(req.raw_paths), req.fasta_path

    # 1. the tab and its version: one read of the graph document
    tab: dict | None = None
    raw_tab: dict | None = None
    if thread_id and (tab_id or not steps):
        doc, version = await adapter._jm._store.get_graph_doc_with_version(thread_id)
        raw_tab = next((t for t in (doc or {}).get("tabs") or [] if t.get("tab_id") == tab_id), None)
        snap = normalise_draft_dag(None if doc is None else legacy_panel_view(doc, panel))
        tab = next((t for t in (snap or {}).get("tabs", []) if t.get("tab_id") == tab_id), None)
        plan.tab_version = version
        if req.tab_version is not None and req.tab_version != version:
            e = StaleTabVersion(
                f"tab {tab_id!r} is at version {version}, the run asked for {req.tab_version}")
            fail(e, "STALE_TAB_VERSION", message=(
                f"流程已被修改（当前版本 {version}，提交的是 {req.tab_version}），请刷新后重新运行"))
            return plan
    if not steps and tab_id and thread_id:
        if tab is None:
            fail(ValueError(f"tab_id {tab_id!r} not found on {panel} canvas"), "INVALID_DAG")
            return plan
        steps = [dict(s) for s in tab.get("steps", [])]
        edges = [dict(e) for e in tab.get("edges", [])]
        plan.source = "tab"
    if plan.source == "inline" and tab_id:
        plan.warnings.append({
            "severity": "warning", "code": "INLINE_STEPS", "field": "$dag",
            "message": "运行使用提交时附带的步骤，而非流程的已保存版本"})
    has_selection = any("sample_keys" in b for s in steps
                        if isinstance(s, dict) and isinstance(s.get("inputs"), dict)
                        for b in s["inputs"].values() if isinstance(b, dict))

    # 2. datasets the tab carries (run the tab verbatim includes its data). A tab that points
    #    at a sample manifest takes its spectra from the manifest's switched-on rows, and its
    #    own raw_paths are not read (P3-A1, design 2.4)
    samples_of = tab if tab is not None else (
        {"samples": req.tab_samples} if req.tab_samples is not None and not submitting else None)
    if samples_of is not None and samples_of.get("samples") is not None:
        raw_paths = await _tab_samples(adapter, plan, req, samples_of, raw_paths,
                                      submitting or has_selection, fail)
        if plan.errors:
            return plan
    if tab is not None:
        if not raw_paths and tab.get("raw_paths") and tab.get("samples") is None:
            raw_paths = [str(p) for p in tab["raw_paths"]]
        if not fasta_path and tab.get("fasta_path"):
            fasta_path = str(tab["fasta_path"])
    source_template_id = req.source_template_id or (
        str(tab["source_template_id"]) if tab and tab.get("source_template_id") else None)

    # 3. registry view, scope, reuse
    ws_root = await adapter._workspace_root_for(thread_id)
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    if draft_tools:
        from topdown_agent.service import toolpacks

        if ws_root is None:
            fail(ValueError("draft_tools requires an active workspace"), "INVALID_ARGUMENT", field_="draft_tools")
            return plan
        for dname in draft_tools:
            if not toolpacks._NAME_RE.match(dname):
                fail(ValueError(f"draft_tools entry {dname!r} is not a valid tool name"),
                     "INVALID_ARGUMENT", field_="draft_tools")
                return plan
    view = await asyncio.to_thread(registry.draft_view, ws_root, **draft_kw)
    if draft_tools:
        from topdown_agent.service import toolpacks

        ws_packs_root = Path(ws_root) / toolpacks.WORKSPACE_SUBDIR
        for dname in draft_tools:
            spec = view.tools.get(dname)
            has_valid = (
                spec is not None
                and getattr(spec, "origin", None) == "workspace"
                and toolpacks.pack_suite_dir(spec) is not None
            )
            inv_root = view.invalid_roots.get(dname)
            has_invalid = bool(inv_root and await asyncio.to_thread(is_within_root, ws_packs_root, inv_root))
            if not has_valid and not has_invalid:
                fail(ValueError(f"draft_tools: no draft pack for {dname!r} under {ws_packs_root}"),
                     "INVALID_ARGUMENT", field_="draft_tools")
                return plan
    reuse_warnings: list[str] = []
    reuse_drift: list[dict] = []
    manifest_set = None          # the manifest's rows, to judge a reused run's derived parameters against
    if plan.samples:
        from topdown_agent.runtime.samples import SampleSet
        count = len(plan.samples["enabled"])
        manifest_set = SampleSet.build(plan.samples["enabled"], raw_paths[:count], rows=plan.sample_rows,
                                       plexes=plan.sample_plexes)
    try:
        steps, edges, reused, _scope_plan = await adapter._plan_scoped_run(
            steps, edges, thread_id=thread_id, panel=panel, tab_id=tab_id,
            target_step_id=req.target_step_id, scope=req.scope,
            seed_overrides=req.seed_overrides, specs=view.tools, warnings=reuse_warnings,
            drift=reuse_drift, samples=manifest_set, **draft_kw)
    except A.ReuseMismatchError as exc:
        fail(exc, exc.code)
        return plan

    if scope_only:
        plan.scope_preview = {
            "run": [s for s in steps if s.get("step_id") in _scope_plan.run],
            "reused": {step_id: r["source"] for step_id, r in reused.items()},
            "reused_nodes": {step_id: [r["source"], r.get("node_id")]
                             for step_id, r in reused.items()},
            "skipped": list(_scope_plan.skipped),
            "steps": steps,
            "dependencies": adapter._run_dependencies(steps, edges, view.tools, manifest_set),
            "inputs": len(raw_paths),   # the spectra the run reads, a bound sample list included
        }
        return plan

    # 3b. the approval this run was started under, against the tab read in step 1 and the reuse
    #     just resolved: what runs is what the card showed, or nothing runs (DEC-112)
    if req.expected_fp is not None:
        from topdown_agent.agent.approval import reuse_signature, run_core_fingerprint
        now_fp = run_core_fingerprint(
            raw_tab or {}, raw_paths=req.raw_paths, fasta_path=req.fasta_path, scope=req.scope,
            target_step_id=req.target_step_id, annotation_path=req.annotation_path,
            dataset_context=req.dataset_context,
            reused={k: list(v) for k, v in reuse_signature(reused).items()},
            **draft_kw)
        if raw_tab is None or now_fp != req.expected_fp:
            fail(ApprovalStale("the run changed after it was approved"), "APPROVAL_STALE",
                 message="流程在批准之后发生了变化，本次运行没有启动，需要重新批准")
            return plan

    # 4. tools that cannot run here; a pack whose evidence moved on
    plan.blocked = blocked = await adapter._blocked_tools(view, steps)
    if submitting:
        try:
            # hashes a user pack's folder: off the event loop (blockbuster, a real backend)
            await asyncio.to_thread(A._refuse_evidence_that_moved_on, steps, view)
        except TemplateValidationError as exc:
            fail(exc, (_codes_of(exc) or ["TOOL_EVIDENCE_STALE"])[0])

    # 5. the graph itself
    for s in steps:
        tname = s.get("tool")
        if isinstance(tname, str) and tname in draft_set and tname in blocked:
            continue
        reason = getattr(view, "invalid", {}).get(tname) if isinstance(tname, str) else None
        if reason:
            fail(
                ValueError(f"Tool {tname!r} failed declaration validation: {reason}"),
                "TOOL_INVALID",
            )
            return plan
    specs = A._all_specs(view)
    oneshot_id = f"oneshot-{uuid.uuid4().hex[:8]}"
    dag = {"id": oneshot_id, "label": f"One-shot DAG {oneshot_id}",
           "description": "Ephemeral DAG submitted from canvas; not persisted",
           "steps": steps, "edges": edges, "schema_version": 1, "metadata": {"source": "oneshot"}}
    try:
        template = _validate_dag(dag, origin="user", specs=specs)
    except TemplateValidationError as exc:
        fail(exc, (_codes_of(exc) or ["INVALID_DAG"])[0])
        return plan

    # 5b. Reject invalid caller overrides before they reach the runner.
    check_template = template
    if plan.overrides:
        eff_steps = [{**s, "params": {**(s.get("params") or {}), **(plan.overrides.get(s.get("step_id")) or {})}}
                     for s in steps]
        try:
            check_template = _validate_dag({**dag, "steps": eff_steps}, origin="user", specs=specs)
        except TemplateValidationError as exc:
            fail(exc, (_codes_of(exc) or ["INVALID_DAG"])[0], field_="overrides")
            return plan

    # 6. Resolve inputs against the selected workspace.
    ctx: PathContext | None = None

    async def read_input(raw: str) -> str:
        nonlocal ctx
        ctx = ctx or await adapter.path_context(thread_id)
        await plan_run_inputs.validate_input_path(raw, ctx)
        if submitting and not req.read_only:
            return str((await resolve_user_path(raw, ctx, purpose="read")).host)
        return str(await classify_user_path(raw, ctx, purpose="read"))
    abs_raws, abs_fasta = list(raw_paths), fasta_path
    if (submitting or has_selection) and (raw_paths or fasta_path or req.annotation_path):
        resolved_req = await plan_run_inputs.resolve_request_inputs(
            read_input, plan, raw_paths, fasta_path, req.annotation_path, fail,
        )
        if resolved_req is None:
            return plan
        abs_raws, abs_fasta = resolved_req

    # 6a. Agent runs need sample-list confirmation even when they pass the files directly.
    if submitting and not plan.samples and abs_raws and not req.by_user:
        held = await pending_sample_lists(adapter, thread_id, abs_raws)
        if held:
            from topdown_agent.agent import goal as goal_mode

            goal_active = await asyncio.to_thread(goal_mode.is_active, thread_id)
            msg = pending_samples_message(held, goal_active=goal_active)
            exc = TemplateValidationError(f"[SAMPLES_UNCONFIRMED] {msg}")
            exc.codes = ["SAMPLES_UNCONFIRMED"]  # type: ignore[attr-defined]
            fail(exc, "SAMPLES_UNCONFIRMED", field_="raw_paths", message=msg)
            return plan

    sample_set = None
    if plan.samples:
        from topdown_agent.runtime.samples import SampleSet
        sample_set = SampleSet.build(
            plan.samples["enabled"], abs_raws[:len(plan.samples["enabled"])],
            rows=plan.sample_rows, plexes=plan.sample_plexes,
            manifest_id=plan.samples["manifest_id"],
            version=plan.samples["version"], content_hash=plan.samples["content_hash"])
    # 6b. Resolve file parameters before resource validation and execution.
    if submitting:
        updated, refused = await plan_run_inputs.resolve_step_paths(
            read_input, template, check_template, plan, specs, reused,
        )
        for field, exc in refused.items():
            fail(exc, plan_run_inputs.input_code(exc), field_=field)
        for index, step in enumerate(steps):
            if (sid := str(step.get("step_id"))) in updated:
                steps[index] = {**step, "params": updated[sid]}
        active = [s for s in steps if s.get("step_id") not in reused]
        raw_jobs = _resource_jobs(active, plan.overrides, specs, abs_fasta, plan.abs_annotation, tuple(abs_raws))
        jobs = [job for job in raw_jobs if job["field"] not in refused]
    else:
        active = [s for s in steps if s.get("step_id") not in reused]
        jobs = await plan_run_inputs.draft_fasta_jobs(read_input, active, plan.overrides, specs, abs_fasta)
    seen_findings: set[tuple[str, str]] = set()
    for job, f in (await asyncio.to_thread(_run_resource_checks, jobs) if jobs else ()):
        draft_skip = not submitting and (f.code != "FASTA_HAS_DECOY" or not f.blocking)
        if draft_skip or (job["field"], f.message) in seen_findings:
            continue
        seen_findings.add((job["field"], f.message))
        if f.blocking:
            exc = TemplateValidationError(f"[{f.code}] {f.message}")
            exc.codes = [f.code]  # type: ignore[attr-defined] - dynamic code list on TemplateValidationError
            fail(exc, f.code, field_=job["field"], message=f.message)
        else:
            plan.warnings.append({"severity": "warning", "code": f.code, "field": job["field"], "message": f.message})

    # 7. semantic preflight
    if template.steps or not submitting:
        report = preflight_template(
            check_template, raw_paths=abs_raws, fasta_path=abs_fasta, has_samples=sample_set is not None, samples=sample_set,
            annotation_path=req.annotation_path, dataset_context=req.dataset_context,
            submitting=submitting, specs=specs, reused=reused,
            unavailable=blocked, requirements_id=source_template_id,
            workspace=ws_root)
        d = report.as_dict()
        plan.errors += d["errors"]
        plan.warnings += d["warnings"]
        plan.execution_plan = d["execution_plan"]
        if report.errors and plan.first_exc is None:
            try:
                report.raise_for_errors()
            except TemplateValidationError as exc:
                plan.first_exc = exc
                plan.first_codes = [e["code"] for e in d["errors"]]

    # The extra_params check comes before step 8: whether the refused files are the one thing
    # in the way (``resubmit_without_bad_files``) must see every error.
    for step in steps:
        sid = str(step.get("step_id"))
        merged = {**(step.get("params") if isinstance(step.get("params"), dict) else {}),
                  **(plan.overrides.get(sid) or {})}
        hatch_errs, hatch_warns = extra_keys.preflight_hatches(specs.get(step.get("tool")), merged, step_id=sid)
        plan.errors.extend(hatch_errs)
        plan.warnings.extend(hatch_warns)

    # 8. wine path guard, root inputs, disk
    if template.steps and any(s.step_id not in reused for s in template.steps):
        wine_steps = submit_guard.plan_wine_steps(
            check_template, A._all_specs(view),
            submit_guard.run_parent_for(Path(ws_root or adapter._workspace_root), thread_id, panel),
            abs_raws, reused=reused, sample_keys=sample_set.keys if sample_set is not None else None)
        budget = submit_guard.check_wine_paths(wine_steps, extra_paths=(abs_fasta,) if abs_fasta else ())
        if budget:
            for i in budget:
                plan.errors.append(_issue(i.code, i.message, i.field))
            if plan.first_exc is None:
                exc = TemplateValidationError("run refused before it started: " + "; ".join(
                    f"[{i.code}] {i.message}" for i in budget))
                exc.codes = [i.code for i in budget]  # type: ignore[attr-defined]
                plan.first_exc = exc
                plan.first_codes = [i.code for i in budget]
        if submitting:
            root_inputs = [*abs_raws, *([abs_fasta] if abs_fasta else [])]
            floor, probe = submit_guard.disk_settings(getattr(adapter._svc, "config", None))
            out_root = Path(ws_root or adapter._workspace_root) / layout.PRODUCT_RUNS_DIR
            issues = await asyncio.to_thread(
                submit_guard.check_root_inputs, root_inputs, "raw_paths", ws_root or adapter._workspace_root)
            issues += await asyncio.to_thread(
                submit_guard.check_disk, out_root, root_inputs,
                min_free_bytes=floor, probe_bytes=probe)
            # "Resubmit without them" is only true when the files are the one thing in the way.
            only_files = not plan.errors
            for i in issues:
                plan.errors.append(_issue(i.code, i.message, i.field))
            if issues:
                bad, ok = submit_guard.split_refused_files(issues, root_inputs)
                # "Resubmit without them" is only true when what is left still runs: some
                # spectra remain, and a FASTA that was given did not fail.
                bad_paths = {b["path"] for b in bad}
                retry_without = (only_files and bool(bad) and any(p != abs_fasta for p in ok)
                                 and abs_fasta not in bad_paths and all(i.path for i in issues))
                if bad:
                    plan.refusal = {"bad_files": bad, "ok_files": ok,
                                    "resubmit_without_bad_files": retry_without}
                if plan.first_exc is None:
                    message = "run refused before it started: " + "; ".join(
                        f"[{i.code}] {i.message}" for i in issues)
                    note = submit_guard.RESUBMIT_NOTE
                    if plan.samples:
                        note += " " + submit_guard.SAMPLES_RESUBMIT_NOTE
                    plan.first_exc = TemplateValidationError(
                        f"{message} {note}" if retry_without else message)
                    plan.first_codes = [i.code for i in issues]

    for d in reuse_drift:       # a reason belongs to the very node that was reused
        d.setdefault("node_id", (reused.get(d.get("step_id")) or {}).get("node_id"))
    plan.reuse_drift = reuse_drift
    plan.warnings += [{"severity": "warning", "code": "REUSE_MISMATCH", "field": "$dag",
                       "message": m} for m in reuse_warnings]
    # 9. the parameter record: what the template said, what the graph asks, what will be used.
    # The templates are read in a thread and outside the guard below: a read that cannot be done
    # on the loop must fail loudly, not turn into a plan with no record.
    templates = None
    if source_template_id:
        from topdown_agent.agent.adapter import source_template
        own = tab if tab and str(tab.get("source_template_id") or "") == source_template_id else {}
        official = await asyncio.to_thread(adapter._get_workflow_templates)
        tpl = await asyncio.to_thread(source_template, official, source_template_id,
                                      own.get("source_template_scope"), ws_root, specs)
        templates = {source_template_id: tpl} if tpl is not None else {}
    try:
        plan.params = param_record.plan_params(
            steps, overrides=plan.overrides, templates=templates,
            template_id=source_template_id, specs=specs,
            total=resource_gate.GATE.total)
    except Exception:  # noqa: BLE001 - damaged data in the record must never stop a run
        logger.warning("parameter record could not be built", exc_info=True)
        plan.warnings.append({
            "severity": "warning", "code": "PARAM_RECORD_DEGRADED", "field": "$dag",
            "message": "参数记录未能生成，本次运行不受影响"})
    else:
        for sid, entry in plan.params["steps"].items():
            for o in entry["planned_overrides"]:
                if o["reason"] == param_record.RESOURCE_CAP:
                    plan.warnings.append({
                        "severity": "warning", "code": "RESOURCE_CAP", "field": f"{sid}.{o['k']}",
                        "message": f"步骤 {sid} 的 {o['k']} 为 {o['from']}，将按本机核数压到 {o['to']}"})
    plan.graph = A.OneshotGraph(
        steps=steps, edges=edges, raw_paths=list(raw_paths), fasta_path=fasta_path,
        reused=reused, view=view, ws_root=ws_root, template=template,
        oneshot_id=oneshot_id, abs_raws=abs_raws, abs_fasta=abs_fasta,
        reuse_warnings=reuse_warnings, reuse_drift=reuse_drift, samples=sample_set)
    return plan


def pending_samples_message(held: list[dict], goal_active: bool = False) -> str:
    from topdown_agent.runtime import sample_manifest as sm

    names = "、".join(f"{h['name']} v{h['version']}" for h in held)
    message = (f"要运行的数据在待确认的样本清单 {names} 里（由助手推断，用户尚未确认）；"
               "请等用户在样本清单界面确认或放弃该清单后再运行，不要换一个流程绕过确认")
    if goal_active:
        refs = "、".join(f"{h['manifest_id']} v{h['version']}" for h in held)
        message += f"。{sm.GOAL_WITHDRAW_NOTE} 清单号与版本：{refs}"
    return message


async def pending_sample_lists(adapter: "AgentAdapter", thread_id: str,
                               abs_raws: list[str]) -> list[dict]:
    """The project's list versions waiting for the user that name one of ``abs_raws``. A
    relative path is the workspace's (DEC-177), not the server process's working directory."""
    from topdown_agent.path_bounds import path_key
    from topdown_agent.runtime import sample_manifest as sm

    root = await adapter._workspace_root_for(thread_id) or adapter._workspace_root
    key = await asyncio.to_thread(lambda: path_key(Path(root).expanduser().resolve()))
    pending = await sm.pending_versions(adapter._jm._store, key)
    if not pending:
        return []

    def ident(p: str) -> str:
        return path_key(os.path.realpath(os.path.join(str(root), os.path.expanduser(p))))

    def held() -> list[dict]:
        wanted = {ident(p) for p in abs_raws}
        return [m for m in pending
                if any(ident(sm.absolute_file(f, m["project_path"])) in wanted for f in m["files"])]
    return await asyncio.to_thread(held)


async def _tab_samples(adapter: "AgentAdapter", plan: "RunPlan", req: RunRequest, tab: dict,
                       raw_paths: list[str], submitting: bool, fail: Any) -> list[str]:
    """The spectra of a tab that references a sample manifest: the switched-on rows, as absolute
    paths. Refuses a reference that cannot be used, a version nobody confirmed (only a run being
    submitted; a preflight says it as a warning), nothing switched on, and a caller who also
    names other spectra."""
    from topdown_agent.path_bounds import path_key
    from topdown_agent.runtime import sample_manifest as sm
    from topdown_agent.service.binding import raw_type_of
    from topdown_agent.templates.loader import TemplateValidationError

    def refuse(code: str, message: str) -> None:
        # a refusal of the request, like every other check here: a 400 with its code, not a 500
        exc = TemplateValidationError(f"[{code}] {message}")
        exc.codes = [code]  # type: ignore[attr-defined]
        fail(exc, code, field_="raw_paths" if code == "SAMPLES_RAW_CONFLICT" else "samples", message=message)

    def warn(code: str, message: str) -> None:
        plan.warnings.append({"severity": "warning", "code": code, "field": "samples", "message": message})

    try:
        r = await sm.resolve_ref(adapter._jm._store, tab["samples"])
    except sm.ManifestError as exc:
        refuse(exc.code, exc.message)
        return raw_paths
    ws = await adapter._workspace_root_for(req.thread_id)
    # the manifest's files are the manifest's project's, never this session's workspace (2.4)
    root = r["project_path"]
    if ws and path_key(ws) != path_key(root):
        refuse("SAMPLES_PROJECT_MISMATCH", f"样本清单 {r['name']!r} 属于另一个项目目录，不能在当前项目中使用")
        return raw_paths
    label = f"{r['name']} v{r['version']}"
    if r["status"] != sm.CONFIRMED:
        msg = f"样本清单 {label} 是待确认状态（由助手推断），请在样本清单界面确认后再运行"
        if submitting:
            refuse("SAMPLES_UNCONFIRMED", msg)
            return raw_paths
        warn("SAMPLES_UNCONFIRMED", msg)
    if not r["enabled_rows"]:
        msg = f"样本清单 {label} 的样本全部被排除，没有可运行的数据"
        refuse("SAMPLES_EMPTY", msg)
        return raw_paths
    files = [sm.absolute_file(row["file"], root) for row in r["enabled_rows"]]
    supplied = [sm.absolute_file(p, root) for p in raw_paths]
    manifest_files = {path_key(f) for f in files}
    supplied_samples = {path_key(p) for p in supplied
                        if path_key(p) in manifest_files or raw_type_of(p) != "file"}
    if supplied_samples and supplied_samples != manifest_files:
        msg = (f"这个流程使用样本清单 {label}，提交时另给的原始数据与清单中启用的样本不一致；"
               "请改清单或在清单里排除样本，而不是另传文件")
        refuse("SAMPLES_RAW_CONFLICT", msg)
        return raw_paths
    if r["excluded_unknown"]:
        warn("SAMPLES_EXCLUDED_UNKNOWN", "排除列表里有清单中不存在的样本：" + "、".join(r["excluded_unknown"]))
    plan.samples = {
        "manifest_id": r["manifest_id"], "version": r["version"], "status": r["status"],
        "content_hash": r["content_hash"], "excluded": r["excluded"],
        "enabled": [row["sample_key"] for row in r["enabled_rows"]]}
    plan.sample_rows, plan.sample_plexes = list(r["enabled_rows"]), dict(r.get("plexes") or {})
    # Keep manifest files first so its keys continue to describe only those files.
    extras: list[str] = []
    seen = set(manifest_files)
    for path in supplied:
        key = path_key(path)
        if key not in seen:
            extras.append(path)
            seen.add(key)
    return [*files, *extras]

"""Sweep runner REST endpoints — thin wrappers over SweepManager.

These mirror the agent tools so the frontend Sweeps panel can drive the
full lifecycle (start / list / detail / pause / resume / abort / soft-delete)
without going through the LangGraph agent.
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from topdown_agent.api.deps import get_sweep_manager, resolve_sweep_outputs_root
from topdown_agent.api.idents import check_ident_or_400, reject_bad_path_idents
from topdown_agent.runtime.experimentalist.config import MODES as _SWEEP_MODES
from topdown_agent.runtime.experimentalist.store import SweepConflictError

router = APIRouter(prefix="/autosearch", tags=["sweeps"], dependencies=[Depends(reject_bad_path_idents)])


class StartSweepBody(BaseModel):
    # An unknown field is an error, not a no-op: a request naming a field this
    # model did not declare (`proposer` once) ran with the default instead.
    model_config = ConfigDict(extra="forbid")

    # What to tune: search tool mode (search a given .msalign), deconv tool
    # mode (tune deconvolution, search fixed), or "joint" (both). Omitted →
    # inferred: dataset_path given → search mode, mzml_path alone → joint.
    mode: Literal[_SWEEP_MODES] | None = None
    objective: str | None = None
    program: str | None = None
    harness: Literal["v1", "v2"] | None = None
    pipeline: dict[str, Any] | None = None
    template: str | None = None
    phases: list[dict[str, Any]] | None = None
    variant_table_path: str | None = None
    # .msalign for search-only mode. Not accepted by deconv/joint modes: their
    # baseline is deconvoluted in the loop with default deconvolution params.
    dataset_path: str | None = None
    fasta_path: str
    feature_path: str | None = None  # optional deconvolution .feature file; auto-detected if omitted
    # Raw mzML for deconv/joint modes.
    mzml_path: str | None = None
    # "holdout" (default): select on half A of the spectra, adopt only if the
    # choice also beats the defaults on half B. "none": all spectra, no check.
    validation: Literal["holdout", "none"] | None = None
    # Parameters pinned for every trial and never tuned, per tool — e.g. the
    # search configuration that scores a deconvolution sweep.
    fixed_params: dict[str, dict[str, Any]] | None = None
    # Minimum baseline count on the selection split before tuning (None → default).
    depth_gate: int | None = None
    # "hybrid" (default): model and classical proposer share the candidate pool.
    # "classic": no model at all — the control arm.
    proposer: Literal["hybrid", "classic"] | None = None
    # Salt of the A/B spectrum split; runs that share it split identically
    # (paired arms of one experiment). Omitted → the run id.
    split_salt: str | None = None
    goal_value: float | None = None
    goal_metric: str = "proteoform_pass_count"
    goal_op: str = ">="
    max_cpu_hours: float = 24.0
    max_wall_clock_hours: float = 24.0
    max_disk_gb: float = 50.0
    max_cycles: int | None = None
    # >1 → repeat each param point on spectrum subsamples for a noise band (pfm_std).
    confirmation_runs: int = 1
    run_id: str | None = None
    # Chat thread that owns this run; scopes the run to that thread's workspace
    # (per-thread isolation). Omit → legacy global behavior.
    thread_id: str | None = None


@router.post("")
async def create_sweep(body: StartSweepBody):
    if not ((body.dataset_path or "").strip() or (body.mzml_path or "").strip()):
        raise HTTPException(
            status_code=400, detail="dataset_path or mzml_path is required",
        )
    if body.run_id is not None:
        check_ident_or_400(body.run_id, "run_id")      # becomes <outputs_root>/<run_id>
    sm = await get_sweep_manager()
    thread_id = (body.thread_id or "").strip()
    outputs_root = await resolve_sweep_outputs_root(thread_id)
    # Fail closed when a thread is given but has no workspace — otherwise sweep
    # artifacts fall back to the shared global default. Mirrors the canvas /
    # adapter guard. No thread_id (legacy/bootstrap) keeps the fallback.
    if thread_id and outputs_root is None:
        raise HTTPException(
            status_code=400,
            detail="WORKSPACE_NOT_SELECTED: 请先为该对话选择项目，再启动 AutoSearch",
        )
    try:
        res = await _start(sm, body, thread_id, outputs_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "run_id": res.run_id,
        "pid": res.pid,
        "outputs_dir": str(res.outputs_dir),
    }


async def _start(sm, body: StartSweepBody, thread_id: str, outputs_root):
    return await sm.start_run(
        dataset_path=(body.dataset_path or "").strip(),
        fasta_path=body.fasta_path.strip(),
        feature_path=body.feature_path.strip() if body.feature_path else None,
        mzml_path=body.mzml_path.strip() if body.mzml_path else None,
        goal=None if body.goal_value is None else {"threshold": {
            "metric": body.goal_metric,
            "op": body.goal_op,
            "value": body.goal_value,
        }},
        max_cpu_hours=body.max_cpu_hours,
        max_wall_clock_hours=body.max_wall_clock_hours,
        max_disk_gb=body.max_disk_gb,
        max_cycles=body.max_cycles,
        confirmation_runs=body.confirmation_runs,
        run_id=body.run_id,
        thread_id=thread_id,
        outputs_root=outputs_root,
        mode=body.mode,
        objective=body.objective,
        validation=body.validation,
        fixed_params=body.fixed_params,
        depth_gate=body.depth_gate,
        proposer=body.proposer,
        split_salt=body.split_salt,
        program_name=body.program.strip() if body.program is not None else None,
        harness=body.harness,
        pipeline=body.pipeline,
        template=body.template.strip() if body.template is not None else None,
        phases=body.phases,
        variant_table_path=body.variant_table_path.strip() if body.variant_table_path else None,
    )


@router.get("/programs")
async def list_programs():
    """Return metadata for all registered Search Harness v2 programs."""
    from topdown_agent.runtime.search_harness.registry import default_registry

    return {"programs": [m.to_dict() for m in default_registry().list_programs()]}


@router.get("")
async def list_sweeps(
    state: str | None = Query(None),
    limit: int = Query(50, le=200),
    thread_id: str | None = Query(None),
):
    sm = await get_sweep_manager()
    return {"runs": await sm.list_runs(
        state_filter=state, limit=limit, thread_id=thread_id, include_thread_id=True,
    )}


@router.get("/{run_id}")
async def get_sweep(run_id: str):
    sm = await get_sweep_manager()
    status = await sm.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"AutoSearch run not found: {run_id}")
    return status


@router.get("/{run_id}/cycles")
async def get_cycles(run_id: str):
    sm = await get_sweep_manager()
    return {"cycles": await sm.list_cycles(run_id)}


@router.get("/{run_id}/cycles/{cycle_id}/stages")
async def get_cycle_stages(run_id: str, cycle_id: int):
    """Per-stage outputs (Gap/Hypothesize/Design/Acquire/Execute/Reflect) for
    one cycle, with full structured metadata."""
    sm = await get_sweep_manager()
    return {"stages": await sm.list_cycle_stages(run_id, cycle_id)}


@router.get("/{run_id}/hypotheses")
async def get_hypotheses(run_id: str):
    """All hypotheses emitted in this run, with verdict trail."""
    sm = await get_sweep_manager()
    return {"hypotheses": await sm.list_hypotheses(run_id)}


@router.get("/{run_id}/hypotheses/{hypothesis_id}")
async def get_hypothesis(run_id: str, hypothesis_id: str):
    sm = await get_sweep_manager()
    h = await sm.get_hypothesis_detail(run_id, hypothesis_id)
    if h is None:
        raise HTTPException(status_code=404, detail=f"hypothesis not found: {hypothesis_id}")
    return h


@router.get("/{run_id}/scratch")
async def get_scratch(run_id: str):
    sm = await get_sweep_manager()
    return {"entries": await sm.read_scratch(run_id)}


@router.get("/{run_id}/log")
async def get_log(run_id: str, lines: int = Query(200, le=5000)):
    sm = await get_sweep_manager()
    return {"text": await sm.read_log_tail(run_id, n_lines=lines)}


@router.get("/{run_id}/config")
async def get_config(run_id: str):
    sm = await get_sweep_manager()
    try:
        return await sm.read_config(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{run_id}/axes")
async def get_axes(run_id: str):
    """Parameter axes derived from sweep_proposals for heatmap rendering."""
    sm = await get_sweep_manager()
    return {"axes": await sm.get_param_axes(run_id)}


@router.get("/{run_id}/results")
async def get_results(run_id: str, thread_id: str | None = Query(None)):
    """Structured final results: best params + PFM@1% FDR + diagnostics.
    Returns null until the run finalizes (results.json not yet written).
    ``preset_eligible`` is judged for the workspace of ``thread_id`` (default: the run's thread),
    the same one ``POST /api/presets`` enforces."""
    from topdown_agent.api.presets import workspace_of

    sm = await get_sweep_manager()
    row = await sm._store.get_run(run_id)
    root = await workspace_of(thread_id or (row or {}).get("thread_id"))
    return await sm.get_results(run_id, workspace_root=root)


@router.get("/{run_id}/candidate-modifications")
async def get_candidate_modifications(run_id: str):
    """Open-search output (FR-6): recovered known PTMs + candidate-novel masses.
    Returns null until the run finalizes."""
    sm = await get_sweep_manager()
    return await sm.get_candidate_modifications(run_id)


class SteeringBody(BaseModel):
    directive: str


@router.post("/{run_id}/steering")
async def inject_steering(run_id: str, body: SteeringBody):
    """Non-blocking human steering (FR-13): the running loop picks the
    directive up at its next cycle boundary. Returns {status: "queued"}."""
    sm = await get_sweep_manager()
    return await sm.inject_steering(run_id, body.directive.strip())


@router.post("/{run_id}/pause")
async def pause_sweep(run_id: str):
    sm = await get_sweep_manager()
    try:
        return await sm.pause(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SweepConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{run_id}/resume")
async def resume_sweep(run_id: str, max_cycles: int | None = Query(None)):
    sm = await get_sweep_manager()
    try:
        res = await sm.resume(run_id, max_cycles=max_cycles)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SweepConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await sm.register_end_notice(res, request_id=None, notify=0)
    return {"run_id": res.run_id, "pid": res.pid}


@router.post("/{run_id}/retry-latest-degraded")
async def retry_latest_degraded(run_id: str):
    sm = await get_sweep_manager()
    try:
        res = await sm.retry_latest_degraded(run_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SweepConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"run_id": res.run_id, "pid": res.pid}


@router.post("/{run_id}/abort")
async def abort_sweep(run_id: str):
    sm = await get_sweep_manager()
    try:
        return await sm.abort(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SweepConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/{run_id}")
async def delete_sweep(run_id: str):
    sm = await get_sweep_manager()
    try:
        return await sm.soft_delete(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{run_id}/trials")
async def get_trials(run_id: str):
    """Trial ledger (engine 3), single-knob paired effects and measured evidence."""
    sm = await get_sweep_manager()
    return await sm.list_trials(run_id)


@router.get("/{run_id}/world-state")
async def get_world_state(run_id: str):
    """Confined Search Harness v2 WorldState snapshot (trials, archive, evidence)."""
    sm = await get_sweep_manager()
    data = await sm.get_world_state(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"WorldState not found: {run_id}")
    return data


@router.get("/{run_id}/evidence")
async def get_evidence(run_id: str, kind: str | None = Query(None)):
    """Confined faceted Search Harness v2 evidence ledger with optional kind filter."""
    sm = await get_sweep_manager()
    data = await sm.get_evidence(run_id, kind=kind)
    if data is None:
        raise HTTPException(status_code=404, detail=f"AutoSearch run not found: {run_id}")
    return data


@router.get("/{run_id}/steering")
async def get_steering(run_id: str):
    """Directives injected so far, oldest first."""
    sm = await get_sweep_manager()
    return {"directives": await sm.list_steering(run_id)}

"""Auto-Sweep Runner tools: start_autosearch, inspect_autosearch, control_autosearch,
manage_autosearch.

Eleven tools became four (design §13.1); each former tool lives on unchanged
as a view or an action:
- inspect_autosearch(view=status|report|list|scratch|trace) ← get_sweep_status,
  get_sweep_report, list_sweep_runs, read_sweep_scratch, inspect_autosearch(kind);
- control_autosearch(action=pause|resume|abort|steer|finish) ← pause_sweep_run,
  resume_sweep_run, abort_sweep_run, steer_sweep_run.
Per-action risk lives in tool_registry.OP_POLICY.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent import run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.goal_ledger import compute_launch_refusal
from topdown_agent.agent.request_scope import segments
from topdown_agent.agent.tools._schema_validation import TOOL_INPUT_EXAMPLES
from topdown_agent.agent.tools._shared import *  # noqa: F403 - re-exported shared helpers for sweep callers
from topdown_agent.agent.tools._shared import (
    Field,
    ToolOptionalStr,
    _json,
    _make_envelope,
    exception_to_error,
    model_display_path,
    own_message,
    tool_error,
)
from topdown_agent.agent.tools._sweep_format import (
    _concise_report,
    _concise_trace,
    _detailed_report_payload,
    _fetch_trace_payload,
    _relativize_value,
    _resolve_confined_variant_table,
    _validate_v2_tool_args,
    _verification_summary,
)
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import run_io, run_table
from topdown_agent.runtime.experimentalist import tool_roles as _tool_roles
from topdown_agent.runtime.experimentalist.config import MODES as _SWEEP_MODES
from topdown_agent.runtime.experimentalist.config import ConfigInputError
from topdown_agent.runtime.experimentalist.objective import OBJECTIVES as _SWEEP_OBJECTIVES

_SEARCH_TOOL = _tool_roles.SEARCH_TOOL
_DECONV_TOOL = _tool_roles.DECONV_TOOL
_CONVERTER_TOOL = _tool_roles.CONVERTER_TOOL
_ALL_OBJECTIVES: tuple[str, ...] = (*_SWEEP_OBJECTIVES, "sav_disambiguation")
from topdown_agent.service import beneath_io
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import WorkspaceError, WorkspacePathNotFoundError, layout
from topdown_agent.workspace.paths import PathContext, file_param_paths, resolve_file_params


logger = logging.getLogger(__name__)


# ── Schemas ────────────────────────────────────────────────────────────────────

#: The wall budget a start gets when none is given.
DEFAULT_WALL_CLOCK_HOURS = 6.0


class StartSweepRunSchema(ToolArgsSchema):
    mode: Literal[_SWEEP_MODES] | SkipJsonSchema[None] = Field(
        default=None,
        description=f"调参范围：{_SEARCH_TOOL}（msalign）/ {_DECONV_TOOL}（仅反卷积，mzML）/ joint（联合，mzML）；不填按输入推断",
    )
    objective: Literal[_ALL_OBJECTIVES] | SkipJsonSchema[None] = Field(
        default=None,
        description="优化目标（默认按程序或 balanced）：balanced/depth/annotation/sav_disambiguation",
    )
    dataset_path: ToolOptionalStr = Field(
        default=None,
        description=f"mode={_SEARCH_TOOL} 必填：*_ms2.msalign 绝对路径；{_DECONV_TOOL}/joint 不填",
    )
    mzml_path: ToolOptionalStr = Field(
        default=None,
        description=f"mode={_DECONV_TOOL}/joint 必填：mzML 绝对路径",
    )
    fasta_path: str = Field(description="蛋白数据库 FASTA 绝对路径")
    goal_op: str = Field(default=">=", description="目标比较符；通常 '>='")
    goal_value: ToolOptionalFloat = Field(
        default=None,
        description="可选目标阈值（如 1800）；无明确目标请省略，优化到收敛或预算尽",
    )
    max_cpu_hours: float = Field(default=24.0, description="CPU-h 硬墙")
    max_wall_clock_hours: float = Field(
        default=DEFAULT_WALL_CLOCK_HOURS,
        description="墙钟预算（小时，暂停不计）。用户给了时长就按用户的设；"
                    "没说时按基线加至少两轮搜索、当天交付设，一般不超过 6 小时，"
                    "不能少于完成基线和一轮搜索所需。"
                    "结束后说明已完成运行不能 resume 或延长，需更多探索可另起一次运行。"
                    "到达前会留出验证时间，不够时标「未验证」；提前收尾用 control_autosearch finish",
    )
    budget_from_user: bool = Field(
        default=False,
        description="用户明确限定时长时填 true：低于估算耗时也启动，回执提示须如实转述给用户",
    )
    max_disk_gb: float = Field(default=50.0, description="磁盘软警告阈值")
    max_cycles: ToolOptionalInt = Field(default=None, description="可选 cycle 上限")
    run_id: ToolOptionalStr = Field(default=None, description="可选 run-id")
    validation: ToolOptionalStr = Field(
        default=None,
        description="'holdout'（默认，留出半区验证）/ 'none'（全谱无验证）",
    )
    fixed_params: dict[str, dict[str, Any]] | SkipJsonSchema[None] = Field(
        default=None,
        description=f"每轮固定的工具参数（如 {{\"{_SEARCH_TOOL}\":{{\"num_shift\":2}}}}）；FDR/decoy 不可设",
    )
    depth_gate: ToolOptionalInt = Field(
        default=None, description="选参半区基线低于此值则保留默认",
    )
    proposer: ToolOptionalStr = Field(
        default=None, description="'hybrid'（默认，LLM+经典）/ 'classic'（对照臂）",
    )
    program: ToolOptionalStr = Field(
        default=None,
        description="v2 程序（param_tuning/ptm_discovery/truncation_profiling/sav_mutation/deep_characterization）",
    )
    pipeline: dict[str, Any] | SkipJsonSchema[None] = Field(
        default=None, description="v2 自定义管线 PipelineSpec（与 template 互斥）",
    )
    template: ToolOptionalStr = Field(
        default=None, description="v2 官方模板名（与 pipeline 互斥）",
    )
    phases: list[dict[str, Any]] | SkipJsonSchema[None] = Field(
        default=None, description="v2 自定义阶段列表（与 program 互斥）",
    )
    variant_table_path: ToolOptionalStr = Field(
        default=None,
        description="SAV 本地变异表（VCF/TSV/CSV）工作区内路径",
    )


class InspectSweepSchema(ToolArgsSchema):
    view: Literal["status", "report", "list", "scratch", "trace"] = Field(
        description="status / report / list（不需要 run_id）/ scratch / trace（配合 kind/ref）",
    )
    run_id: ToolOptionalStr = Field(
        default=None, description="AutoSearch 的 run_id，由 start_autosearch 返回；view='list' 时不填",
    )
    kind: Literal["cycles", "cycle", "hypothesis", "log", "evidence", "world_state"] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "view='trace' 时的下钻：cycles / cycle（需 ref=cycle_id）/ hypothesis（需 ref=hypothesis_id）/ "
            "log / evidence（可选 ref=证据类型 kind 过滤）/ world_state"
        ),
    )
    ref: ToolOptionalStr = Field(
        default=None,
        description="kind='cycle' 时填 cycle_id；kind='hypothesis' 时填 hypothesis_id；cycles/log 留空",
    )
    state: ToolOptionalStr = Field(
        default=None,
        description="view='list' 时可选状态过滤：CREATED / RUNNING / PAUSED / AWAITING_APPROVAL / COMPLETED / ABORTED；不填返回最近全部",
    )
    limit: int = Field(default=20, description="view='list' 时返回条数上限")
    response_format: Literal["concise", "detailed"] = Field(
        default="concise",
        description="concise（默认：仅状态、最优值与摘要）或 detailed（完整轨迹与诊断）；用于 view='report'/'trace'",
    )


class ControlSweepSchema(ToolArgsSchema):
    run_id: str = Field(description="AutoSearch 的 run_id，由 start_autosearch 返回")
    action: Literal["pause", "resume", "abort", "steer", "finish"] = Field(
        description="'pause'(暂停，可恢复) / 'resume'(从最近 checkpoint 续跑) / 'abort'(不可恢复地终止) / "
                    "'steer'(注入一句纠偏指令，需 directive) / 'finish'(仅未到终态时停止新探索并收尾)",
    )
    directive: ToolOptionalStr = Field(
        default=None,
        description="action='steer' 时必填：一句自然语言纠偏指令，下一轮 Gap/Design 阶段读取并生效（非阻塞）",
    )
    max_cycles: ToolOptionalInt = Field(default=None, description="action='resume' 时可选：恢复后的额外 cycle 上限")


class ManageSweepSchema(ToolArgsSchema):
    run_id: str = Field(description="目标 AutoSearch run_id")
    action: Literal["delete"] = Field(description="'delete'(软删该 run，产物文件保留)")


_INSPECT_VIEWS = ("status", "report", "list", "scratch", "trace")
_CONTROL_ACTIONS = ("pause", "resume", "abort", "steer", "finish")
_TRACE_KINDS = ("cycles", "cycle", "hypothesis", "log", "evidence", "world_state")

_NEXT_CONFIRM_SAMPLES = "Ask the user to confirm the sample list, then start the run again."
_NEXT_RUN_ID = "Check the run_id with inspect_autosearch(view='list'), then send the call again."
_NEXT_TERMINAL = "The run has ended; read its result with inspect_autosearch(view='report')."
_NEXT_BRIDGE = "Fix the argument or the run's state named in the message, then send the call again."


# ── Tool builder ───────────────────────────────────────────────────────────────

class _FixedInputRefused(WorkspaceError):
    """A fixed parameter names an input the conversation cannot read."""


async def _resolve_fixed_params(fixed: dict[str, dict[str, Any]] | None, ctx: PathContext) -> dict[str, dict]:
    try:
        return {
            tool: {**params, **await resolve_file_params(file_param_paths(TOOL_SPECS.get(tool), params), ctx)}
            for tool, params in (fixed or {}).items()
        }
    except WorkspacePathNotFoundError:
        raise
    except WorkspaceError as exc:
        raise _FixedInputRefused(str(exc)) from exc


_SEARCH_NEXT = f"a *_ms2.msalign in dataset_path (mode='{_SEARCH_TOOL}') or .mzML in mzml_path (mode='joint'/'{_DECONV_TOOL}')."
_CONFIG_ERROR_GUIDANCE: dict[tuple[str, str | None], tuple[str | None, str]] = {
    ("INPUT_NEEDS_CONVERSION", "dataset_path"): (
        f"mode={_SEARCH_TOOL} requires a .msalign dataset; raw input must convert.",
        f"Convert raw files to .mzML with {_CONVERTER_TOOL} first, then pass {_SEARCH_NEXT}",
    ),
    ("INPUT_NEEDS_CONVERSION", "mzml_path"): (
        None,
        f"Convert raw files to .mzML with {_CONVERTER_TOOL}, then call start_autosearch with the .mzML path.",
    ),
    ("INVALID_ARGUMENT", "mzml_path"): (
        "Invalid mzml_path: expected a .mzML or .mzXML spectrum file.",
        f"Pass a .mzML/.mzXML file in mzml_path, or mode='{_SEARCH_TOOL}' with dataset_path for *_ms2.msalign.",
    ),
    ("INVALID_ARGUMENT", "dataset_path"): (
        f"Invalid dataset_path: mode={_SEARCH_TOOL} requires a .msalign dataset.",
        f"Pass {_SEARCH_NEXT}",
    ),
}


def _start_autosearch_error(exc: Exception, paths: dict[str, Any]) -> str:
    if isinstance(exc, ConfigInputError):
        msg, nxt = _CONFIG_ERROR_GUIDANCE.get((exc.error_code, exc.field), (
            None, "Provide a valid non-empty .fasta/.fa protein database path, or download via uniprot_search."))
        return tool_error(exc.error_code, msg or own_message(exc), nxt, field=exc.field)
    if isinstance(exc, ValueError) and not isinstance(exc, WorkspaceError):
        return tool_error("INVALID_ARGUMENT", own_message(exc), _NEXT_BRIDGE)
    return exception_to_error(exc, "start_autosearch", paths)


_BUDGET_BASE_NOTE = "预算（时长、CPU、轮数）只是上限，不是预计耗时，实际常远短于预算。"
_BUDGET_NOT_ETA_NOTE = (
    f"{_BUDGET_BASE_NOTE}运行结束后系统会自动唤醒本对话，无需轮询，也不要提前收尾或登记依赖其结果的交付物。")


def _rel_as_log(raw_log: str | Path, workspace_root: Path | None) -> str:
    raw_s = str(raw_log)
    if workspace_root is not None and is_within(workspace_root, raw_s):
        return Path(raw_s).resolve().relative_to(workspace_root.resolve()).as_posix()
    return raw_s


def _as_tool_ctx(thread_id: str, config: RunnableConfig | None) -> tuple[bg.ToolCtx, str | None]:
    cfg = (config or {}).get("configurable") or {}
    seg = segments.for_thread(thread_id) if thread_id else None
    req_id = str(cfg.get("request_id") or (seg.request_id if seg is not None else "") or "")
    seg_id = str(cfg.get("segment_id") or (seg.segment_id if seg is not None else "") or "")
    raw_lang = cfg.get("ui_lang")
    ui_lang = raw_lang if isinstance(raw_lang, str) and raw_lang else None
    ctx = bg.ToolCtx(thread_id=thread_id, request_id=req_id, segment_id=seg_id,
                     tool_call_id=str(cfg.get("tool_call_id") or ""))
    return ctx, ui_lang


class _AutosearchBgJob:
    """Adapt a detached AutoSearch process start/resume to ``background.Job``."""

    def __init__(self, res: Any, *, job_id: str | None = None, workspace_root: Path | None = None) -> None:
        raw_log = getattr(res, "log_path", None) or (Path(res.outputs_dir) / "runner.log")
        self.id, self.kind = str(job_id or res.run_id), "autosearch"
        self.log_path = _rel_as_log(raw_log, workspace_root)
        self._adopted = asyncio.Event()

    async def done(self) -> dict[str, Any]:
        await self._adopted.wait()
        return {}

    async def progress(self) -> dict[str, Any] | None: return None
    async def cancel(self) -> None: self._adopted.set()
    async def adopt(self) -> bool:
        self._adopted.set()
        return True


def _with_as_note(
    rec: bg.BackgroundReceipt, res: Any, *, note: str | None = None, resumed: bool = False,
    logical_id: str | None = None, log_path: str | None = None,
) -> str:
    verb = "已恢复" if resumed else "已启动"
    rid = str(getattr(res, "run_id", None) or logical_id or rec.job_ref.get("id") or "")
    pid = getattr(res, "pid", None) if res is not None else None
    hdr = f"run_id={rid}, pid={pid}" if pid is not None else f"run_id={rid}"
    budget = _BUDGET_NOT_ETA_NOTE if rec.wake else _BUDGET_BASE_NOTE
    base = f"AutoSearch {verb}（{hdr}）；{budget} " + (rec.message or "") + (f" 注意：{note}" if note else "")
    rel_log = log_path or rec.log
    return bg.BackgroundReceipt(
        ok=rec.ok, status=rec.status, job_ref=rec.job_ref, log=rel_log, wake=rec.wake,
        backgrounded_at=rec.backgrounded_at, message=base, next={**(rec.next or {}), "log": rel_log},
    ).to_json()


async def _shield_wake(coro: Any) -> None:
    task = asyncio.ensure_future(coro)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(
            lambda t: (logger.warning("shielded wake failed", exc_info=t.exception())
                       if not t.cancelled() and t.exception() else None),
        )


def _ensure_as_wake(store: Any, thread_id: str, run_id: str, config: RunnableConfig | None) -> None:
    from topdown_agent.agent import wake_delivery

    if thread_id and run_wake.available():
        wake_delivery.ensure_started(lambda: store)
        wake_delivery.remember_config(thread_id, run_id, config)


async def _resolve_replay_note_args(
    store: Any, rec: bg.BackgroundReceipt, workspace_root: Path | None,
) -> tuple[str, str]:
    from topdown_agent.runtime.experimentalist.store import resolve_autosearch_replay_meta

    sweep_id, out_dir = await resolve_autosearch_replay_meta(store, str(rec.job_ref.get("id") or ""))
    raw = Path(out_dir) / "runner.log" if out_dir else f"{layout.PRODUCT_RUNS_DIR}/{sweep_id}/runner.log"
    return sweep_id, _rel_as_log(raw, workspace_root)


async def _resume_autosearch_bg(
    sm: Any, run_id: str, max_cycles: ToolOptionalInt, config: RunnableConfig | None, store: Any,
    *, workspace_root: Path | None = None,
) -> str:
    from topdown_agent.runtime.experimentalist.store import resolve_autosearch_run_id

    tid = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
    bg_ctx, ui_lang = _as_tool_ctx(tid, config)
    idem_key, holder = bg._idem_key(bg_ctx), {}

    async def _submit_resume() -> bg.Job:
        try:
            res = await sm.resume(run_id, max_cycles=max_cycles, request_id=bg_ctx.request_id or None,
                                  notify=1, ui_lang=ui_lang)
            await sm.register_end_notice(res, request_id=bg_ctx.request_id or None, notify=1,
                                         ui_lang=ui_lang, idempotency_key=idem_key)
        except asyncio.CancelledError:
            if tid and run_wake.available() and hasattr(sm, "finish_cancelled_wake"):
                await _shield_wake(sm.finish_cancelled_wake(
                    tid, {"resumed": True, "run_id": run_id, "request_id": bg_ctx.request_id or None,
                          "ui_lang": ui_lang, "idempotency_key": idem_key}))
            raise
        job_run_id = await resolve_autosearch_run_id(store, str(res.run_id))
        _ensure_as_wake(store, tid, job_run_id, config)
        holder["res"] = res
        return _AutosearchBgJob(res, job_id=job_run_id, workspace_root=workspace_root)

    rec = await bg.run_or_background(_submit_resume, bg.WaitPolicy(mode="background_now", threshold_s=0.0),
                                     ctx=bg_ctx, store=store, emit=None, wake_available=run_wake.available)
    if (res := holder.get("res")) is None:
        lid, lp = await _resolve_replay_note_args(store, rec, workspace_root)
        return _with_as_note(rec, None, resumed=True, logical_id=lid, log_path=lp)
    return _with_as_note(rec, res, resumed=True, logical_id=run_id)


def build_sweep_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build auto-sweep runner tools."""

    # Construct the SweepManager lazily on first call so it shares the
    # JobStore connection with the rest of the runtime. Outputs live under
    # <workspace_root>/.msryzen/runs/.
    _sweep_manager_cache: dict[str, Any] = {}

    async def _get_sweep_manager():
        if "instance" not in _sweep_manager_cache:
            from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
            from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
            store = ExperimentalistStore(adapter._jm._store)
            # db_path: tap the JobStore's path
            db_path = Path(adapter._jm._store._db_path)
            outputs_root = adapter._workspace_root / layout.PRODUCT_RUNS_DIR
            # mkdir is sync I/O; off-load so LangGraph dev's BlockBuster doesn't
            # reject it on the ASGI event loop (start_run already does the same).
            await asyncio.to_thread(
                beneath_io.call_with_anchor, adapter._workspace_root,
                run_io.ensure_run_base, adapter._workspace_root, outputs_root,
            )
            _sweep_manager_cache["instance"] = SweepManager(
                store=store, db_path=db_path, outputs_root=outputs_root,
            )
        return _sweep_manager_cache["instance"]

    async def start_autosearch(
        fasta_path: str, goal_value: ToolOptionalFloat = None,
        dataset_path: ToolOptionalStr = None, mzml_path: ToolOptionalStr = None,
        mode: ToolOptionalStr = None, objective: ToolOptionalStr = None, goal_op: str = ">=",
        max_cpu_hours: float = 24.0, max_wall_clock_hours: float = DEFAULT_WALL_CLOCK_HOURS,
        budget_from_user: bool = False, max_disk_gb: float = 50.0, max_cycles: ToolOptionalInt = None,
        run_id: ToolOptionalStr = None, validation: ToolOptionalStr = None,
        fixed_params: dict[str, dict[str, Any]] | None = None, depth_gate: ToolOptionalInt = None,
        proposer: ToolOptionalStr = None, program: ToolOptionalStr = None,
        pipeline: dict[str, Any] | None = None, template: ToolOptionalStr = None,
        phases: list[dict[str, Any]] | None = None, variant_table_path: ToolOptionalStr = None,
        config: RunnableConfig = None,
    ) -> str:
        try:
            refusal = await compute_launch_refusal(config, "autosearch")
            if refusal:
                return _json(refusal)
            thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
            ctx = await adapter.path_context(thread_id)
            paths = {"fasta_path": fasta_path, "dataset_path": dataset_path, "mzml_path": mzml_path}
            sample_inputs = await resolve_file_params(
                {k: raw for k in ("mzml_path", "dataset_path") if (raw := paths[k])}, ctx)
            from topdown_agent.runtime.plan_run import pending_sample_lists, pending_samples_message

            if held := await pending_sample_lists(adapter, thread_id, list(sample_inputs.values())):
                from topdown_agent.agent import goal as goal_mode

                goal_active = await asyncio.to_thread(goal_mode.is_active, thread_id)
                return tool_error("SAMPLES_UNCONFIRMED", pending_samples_message(held, goal_active=goal_active),
                                  _NEXT_CONFIRM_SAMPLES, needs_human=True)
            outputs_root = ctx.root / layout.PRODUCT_RUNS_DIR
            fasta_inputs = await resolve_file_params({"fasta_path": fasta_path}, ctx) if fasta_path else {}
            variant_resolved = (
                await asyncio.to_thread(_resolve_confined_variant_table, variant_table_path, ctx.root)
                if variant_table_path else None
            )
            inputs = {**paths, **sample_inputs, **fasta_inputs}
            fixed_params = await _resolve_fixed_params(fixed_params, ctx)
            v2_args = {
                "program_name": program, "pipeline": pipeline, "template": template,
                "phases": phases, "objective": objective,
            }
            await asyncio.to_thread(_validate_v2_tool_args, v2_args, fixed_params, inputs, ctx)
            goal = None if goal_value is None else {"threshold": {
                "metric": "proteoform_pass_count", "op": goal_op, "value": float(goal_value),
            }}
            from topdown_agent.runtime.experimentalist.budget_estimate import (
                estimate_first_round, suggested_min_hours,
            )
            est = await asyncio.to_thread(
                beneath_io.call_with_anchor, ctx.root, estimate_first_round, outputs_root, mode=mode or None, **inputs,
            )
            budget_warning = None
            if est is None:
                if max_wall_clock_hours < DEFAULT_WALL_CLOCK_HOURS:
                    # Without an estimate only a budget shorter than the default is worth a caution.
                    budget_warning = ("未找到同一输入的既往运行记录，无法估算基线耗时；该预算可能不足以完成基线，"
                                      "预算耗尽时结果会写明「预算不足以完成基线」。")
            elif max_wall_clock_hours < est["hours"]:
                need = suggested_min_hours(est, validation)
                basis = (f"基线约 {est['baseline_hours']:.2f} h"
                         + (f" 加一轮约 {est['round_hours']:.2f} h" if est["round_hours"] is not None
                            else "（该记录未含完整一轮，仅按基线计）")
                         + f"，共约 {est['hours']:.2f} h；依据运行记录 {', '.join(est['run_ids'])}")
                if not budget_from_user:
                    return tool_error(
                        "BUDGET_TOO_SHORT",
                        (f"预算 {max_wall_clock_hours:g} h 短于按同一输入既往运行估出的耗时：{basis}。"
                         f"建议预算至少 {need:g} h（含留出验证）。budget_from_user "
                         f"仅当用户明确给出这个时长时才可声明。"),
                        f"Start again with max_wall_clock_hours >= {need:g}, or ask the user how long it may take.",
                        field="max_wall_clock_hours",
                        data={"estimate_hours": round(est["hours"], 3),
                              "baseline_hours": round(est["baseline_hours"], 3),
                              "round_hours": None if est["round_hours"] is None else round(est["round_hours"], 3),
                              "basis_runs": est["run_ids"], "suggested_min_hours": need})
                budget_warning = (f"预算由用户指定（{max_wall_clock_hours:g} h），短于估出的耗时（{basis}），"
                                  f"可能不足以完成基线；须如实告知用户。")
            sm, inputs["dataset_path"] = await _get_sweep_manager(), inputs["dataset_path"] or ""
            bg_ctx, ui_lang = _as_tool_ctx(thread_id, config)
            idem_key, holder = bg._idem_key(bg_ctx), {}

            async def _submit_start() -> bg.Job:
                sm_st = getattr(sm, "_store", None)
                before_ids = ({r["run_id"] for r in await sm_st.list_runs(thread_id=thread_id)}
                              if sm_st is not None and hasattr(sm_st, "list_runs") and thread_id else set())
                res: Any = None
                try:
                    eff_obj = objective or (None if (program or phases) else "balanced")
                    res = await sm.start_run(
                        **inputs, mode=mode or None, objective=eff_obj, goal=goal, max_cpu_hours=max_cpu_hours,
                        max_wall_clock_hours=max_wall_clock_hours, max_disk_gb=max_disk_gb, max_cycles=max_cycles,
                        run_id=run_id, thread_id=thread_id, outputs_root=outputs_root, validation=validation or None,
                        fixed_params=fixed_params or None, depth_gate=depth_gate, proposer=proposer or None,
                        program_name=program or None, pipeline=pipeline, template=template, phases=phases,
                        variant_table_path=variant_resolved,
                        request_id=bg_ctx.request_id or None, notify=1, ui_lang=ui_lang, idempotency_key=idem_key)
                    await sm.register_end_notice(res, request_id=bg_ctx.request_id or None, notify=1,
                                                 ui_lang=ui_lang, idempotency_key=idem_key)
                except asyncio.CancelledError:
                    if thread_id and run_wake.available() and hasattr(sm, "finish_cancelled_wake"):
                        await _shield_wake(sm.finish_cancelled_wake(thread_id, {
                            "res": res, "before_ids": before_ids, "request_id": bg_ctx.request_id or None,
                            "ui_lang": ui_lang, "idempotency_key": idem_key}))
                    raise
                _ensure_as_wake(adapter._jm._store, thread_id, res.run_id, config)
                holder["res"] = res
                return _AutosearchBgJob(res, workspace_root=adapter._workspace_root)

            rec = await bg.run_or_background(
                _submit_start, bg.WaitPolicy(mode="background_now", threshold_s=0.0),
                ctx=bg_ctx, store=adapter._jm._store, emit=None, wake_available=run_wake.available)
            if (res := holder.get("res")) is None:
                lid, lp = await _resolve_replay_note_args(adapter._jm._store, rec, adapter._workspace_root)
                return _with_as_note(rec, None, note=budget_warning, logical_id=lid, log_path=lp)
            return _with_as_note(rec, res, note=budget_warning, logical_id=run_id)
        except run_table.BackendStopping:
            raise
        except _FixedInputRefused as exc:
            return tool_error("INPUT_REFUSED", own_message(exc), _NEXT_BRIDGE, field="fixed_params")
        except Exception as exc:  # isolation point: the run manager words its own refusals (ValueError) for the model
            if isinstance(exc, ValueError) and "variant_table_path" in str(exc):
                return tool_error("INPUT_REFUSED", own_message(exc), _NEXT_BRIDGE, field="variant_table_path")
            paths = {"fasta_path": fasta_path, "mzml_path": mzml_path, "dataset_path": dataset_path,
                     "variant_table_path": variant_table_path}
            return _start_autosearch_error(exc, paths)

    # ── inspect_autosearch views: each is a former tool, behaviour unchanged ──────

    async def _view_status(sm: Any, run_id: str) -> str:  # was get_sweep_status
        status = await sm.get_status(run_id)
        if status is None:
            return tool_error("NOT_FOUND", f"AutoSearch run not found: {run_id}", _NEXT_RUN_ID, field="run_id")
        if status.get("outputs_dir"):
            status = {**status, "outputs_dir": model_display_path(
                status["outputs_dir"], getattr(adapter, "_workspace_root", None))}
        message = ""
        if status.get("state") in {"CREATED", "RUNNING", "PAUSED"}:
            cp = status.get("cycle_progress") or {}
            prog = f"已完成 {status.get('cycles_completed', 0)} 轮"
            if cp.get("cycle_id") is not None:
                prog += f"，当前第 {cp['cycle_id']} 轮"
                if cp.get("trials_planned"):
                    prog += f"（试验 {cp.get('trials_done', 0)}/{cp['trials_planned']}）"
            message = (f"运行尚未结束（{prog}）。{_BUDGET_NOT_ETA_NOTE}")
        return _json(_make_envelope(ok=True, kind="autosearch_status", data=status, message=message))

    async def _results_workspace(config: RunnableConfig | None) -> str | None:
        """The thread's workspace, else the adapter's: the one preset issuance is judged against."""
        tid = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
        ws = await adapter.get_workspace_for_thread(tid) if tid else None
        root = ws.root if ws is not None else getattr(adapter, "_workspace_root", None)
        return str(root) if root else None

    async def _view_report(
        sm: Any, run_id: str, response_format: str = "concise", config: RunnableConfig | None = None,
    ) -> str:  # was get_sweep_report
        status = await sm.get_status(run_id)
        if status is None:
            return tool_error("NOT_FOUND", f"AutoSearch run not found: {run_id}", _NEXT_RUN_ID, field="run_id")
        from topdown_agent.runtime.experimentalist.agent_bridge import _runner_pid_state
        from topdown_agent.runtime.experimentalist.runner_proc import (
            call_with_anchors,
            derive_workspace_candidates,
        )

        ws_str = await _results_workspace(config)
        out_dir = Path(status["outputs_dir"])
        anchors = derive_workspace_candidates(Path(ws_str) if ws_str else None, out_dir)
        writer_done = (status.get("state") in {"COMPLETED", "ABORTED", "INTERRUPTED"}
                       and await asyncio.to_thread(call_with_anchors, anchors, _runner_pid_state, out_dir) != "alive")
        if writer_done:
            status = await sm.get_status(run_id) or status
        results = await sm.get_results(run_id, workspace_root=ws_str)
        finalized = (writer_done and results is not None
                     and status.get("state") in {"COMPLETED", "ABORTED", "INTERRUPTED"})
        verification_summary = _verification_summary(results, finalized, status.get("state"))
        ws_root = getattr(adapter, "_workspace_root", None)
        if response_format == "concise":
            clean_summary = _relativize_value(verification_summary, ws_root, strip_uuid=True)
            concise_data = _relativize_value(
                _concise_report(run_id, status, results, finalized, clean_summary), ws_root, strip_uuid=True,
            )
            return _json(_make_envelope(
                ok=True, kind="autosearch_report", data=concise_data,
                message=("终态结果已就绪；" + clean_summary["reason"]
                         if finalized else "终态结果尚未就绪；假设/候选可能也不全"),
                allowed_actions=["inspect_autosearch", "control_autosearch", "manage_autosearch"],
            ))
        return _json(await _detailed_report_payload(
            sm, run_id, (status, results, finalized), verification_summary, ws_root,
        ))

    async def _view_list(sm: Any, state: str | None, limit: int,
                         config: RunnableConfig) -> str:  # was list_sweep_runs
        thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
        runs = await sm.list_runs(
            state_filter=state, limit=limit, thread_id=thread_id or None,
        )
        return _json(_make_envelope(ok=True, kind="autosearch_run_list", data={"runs": runs, "count": len(runs)}))

    async def _view_scratch(sm: Any, run_id: str) -> str:  # was read_sweep_scratch
        entries = await sm.read_scratch(run_id)
        return _json(_make_envelope(
            ok=True, kind="autosearch_scratch",
            data={"run_id": run_id, "entries": entries, "count": len(entries)},
        ))

    async def _view_trace(
        sm: Any, run_id: str, kind: str | None, ref: str | None, response_format: str = "concise",
    ) -> str:
        if kind not in _TRACE_KINDS:
            return tool_error(
                "INVALID_ARGUMENT", f"Unknown kind {kind!r} for view='trace'.",
                "Set kind to one of cycles/cycle/hypothesis/log/evidence/world_state.", field="kind",
            )
        data, err = await _fetch_trace_payload(sm, run_id, kind, ref, response_format, _NEXT_RUN_ID)
        if err is not None or data is None:
            return err or tool_error("NOT_FOUND", f"AutoSearch run not found: {run_id}", _NEXT_RUN_ID, field="run_id")
        if response_format == "concise":
            data = _concise_trace(kind, data)
        data = _relativize_value(data, getattr(adapter, "_workspace_root", None), strip_uuid=True)
        return _json(_make_envelope(
            ok=True, kind="autosearch_inspect",
            data={"run_id": run_id, "view": kind, **data},
        ))

    async def inspect_autosearch(
        view: str,
        run_id: ToolOptionalStr = None,
        kind: ToolOptionalStr = None,
        ref: ToolOptionalStr = None,
        state: ToolOptionalStr = None,
        limit: int = 20,
        response_format: str = "concise",
        config: RunnableConfig = None,
    ) -> str:
        try:
            if view not in _INSPECT_VIEWS:
                out = tool_error("INVALID_ARGUMENT", f"Unknown view {view!r}.",
                                 "Set view to one of status/report/list/scratch/trace.", field="view")
            elif view != "list" and not run_id:
                out = tool_error("INVALID_ARGUMENT", f"view='{view}' needs a run_id.", _NEXT_RUN_ID, field="run_id")
            elif view == "status":
                out = await _view_status(await _get_sweep_manager(), run_id)
            elif view == "report":
                out = await _view_report(await _get_sweep_manager(), run_id, response_format, config)
            elif view == "list":
                out = await _view_list(await _get_sweep_manager(), state, limit, config)
            elif view == "scratch":
                out = await _view_scratch(await _get_sweep_manager(), run_id)
            else:
                out = await _view_trace(await _get_sweep_manager(), run_id, kind, ref, response_format=response_format)
        except Exception as exc:
            out = exception_to_error(exc, "inspect_autosearch", {"run_id": run_id, "ref": ref})
        return out

    # ── control_autosearch actions: each is a former tool, behaviour unchanged ────

    async def control_autosearch(
        run_id: str,
        action: str,
        directive: ToolOptionalStr = None,
        max_cycles: ToolOptionalInt = None,
        config: RunnableConfig = None,
    ) -> str:
        try:
            if action not in _CONTROL_ACTIONS:
                out = tool_error("INVALID_ARGUMENT", f"Unknown action {action!r}.",
                                 "Set action to one of pause/resume/abort/steer/finish.", field="action")
            elif action == "steer" and not directive:
                out = tool_error("INVALID_ARGUMENT", "action='steer' needs a directive.",
                                 "Send the call again with directive set to one sentence of guidance.",
                                 field="directive")
            elif action in ("pause", "abort", "finish"):  # was pause/abort_sweep_run; finish concludes with holdout
                sm = await _get_sweep_manager()
                res = await (sm.pause(run_id) if action == "pause" else sm.finish(run_id) if action == "finish"
                             else sm.abort(run_id, reason=directive))
                out = (_json(_make_envelope(ok=True, kind="autosearch_signal", data=res)) if res["ok"] else
                       tool_error("RUN_ALREADY_ENDED", f"AutoSearch {run_id} is {res.get('reason')}.",
                                  _NEXT_TERMINAL, data=res))
            elif action == "resume":                 # was resume_sweep_run
                out = await _resume_autosearch_bg(
                    await _get_sweep_manager(), run_id, max_cycles, config, adapter._jm._store,
                    workspace_root=adapter._workspace_root,
                )
            else:                                    # was steer_sweep_run
                res = await (await _get_sweep_manager()).inject_steering(run_id, directive)
                out = _json(_make_envelope(
                    ok=True, kind="autosearch_steered", data=res,
                    message="纠偏指令已入队，下个 cycle 边界生效",
                ))
        except run_table.BackendStopping:
            raise
        except ValueError as exc:  # the run manager words its refusals (unknown run, wrong state) for the model
            missing = "not found" in str(exc)
            out = tool_error("NOT_FOUND" if missing else "INVALID_ARGUMENT", own_message(exc),
                             _NEXT_RUN_ID if missing else _NEXT_BRIDGE, field="run_id" if missing else None)
        except Exception as exc:
            out = exception_to_error(exc, "control_autosearch", {"run_id": run_id})
        return out

    async def manage_autosearch(
        run_id: str, action: str, config: RunnableConfig = None,
    ) -> str:
        if action != "delete":
            return tool_error("INVALID_ARGUMENT", f"Unknown action {action!r}.", "Set action to 'delete'.",
                              field="action")
        try:
            res = await (await _get_sweep_manager()).soft_delete(run_id)
            env = _make_envelope(
                ok=True, kind="autosearch_managed",
                data={"action": "delete", **res},
                message="run 已软删除（产物文件保留）",
            )
        except ValueError as exc:  # an unknown or malformed run_id, worded for the model
            return tool_error("NOT_FOUND" if "not found" in str(exc) else "INVALID_ARGUMENT", own_message(exc),
                              _NEXT_RUN_ID, field="run_id")
        except Exception as exc:
            return exception_to_error(exc, "manage_autosearch", {"run_id": run_id})
        return _json(env)

    return [
        StableStructuredTool.from_function(
            coroutine=start_autosearch,
            name="start_autosearch",
            description=(
                "后台启动无人值守 AutoSearch 参数扫描（关对话仍跑），立即返回 run_id；"
                "不用于固定单次流程（用 run_workflow）。"
                f"\nmode='{_SEARCH_TOOL}'（需 *_ms2.msalign）/ '{_DECONV_TOOL}'|'joint'（需 mzml_path）；fasta_path 必须显式提供；默认留出半区验证。"
                "\n时长按用户可接受的总时间设墙钟预算；用户没说时按 max_wall_clock_hours 的参数说明设；"
                "已完成的运行不能 resume 或延长，需要更多探索时用更长预算另起一次运行。"
            ),
            args_schema=StartSweepRunSchema,
            metadata={"input_examples": TOOL_INPUT_EXAMPLES["start_autosearch"]},
        ),
        StableStructuredTool.from_function(
            coroutine=inspect_autosearch,
            name="inspect_autosearch",
            description=(
                "只读查看 AutoSearch（无副作用）。view："
                "\n- status：进度/状态/最优 PFM/outputs。"
                "\n- report（终态汇报首选；运行中 finalized=false）：含 summary、最优参数、"
                "verification.decision(tuned/default/unverified/none)与 final_full_pfm"
                "（选参半区非结果，unverified/none 无全量须如实说明未验证），详见 autosearch 技能。"
                "\n- list：最近运行（无需 run_id）。"
                "\n- scratch / trace(kind='cycles'|'cycle'|'hypothesis'|'log'|'evidence'|'world_state'，带 ref)：反思、分面证据与推理轨迹。"
            ),
            args_schema=InspectSweepSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=control_autosearch,
            name="control_autosearch",
            description=(
                "控制未结束的 AutoSearch 运行。action：pause（cycle 边界暂停可续）/ "
                "resume(+max_cycles，从 checkpoint 续跑)/ abort（不可恢复，先向用户确认）/ "
                "finish（仅未到终态可用，收尾做留出验证出结论）/ "
                "steer(+directive，下轮生效且须向用户说明理由)。"
            ),
            args_schema=ControlSweepSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=manage_autosearch,
            name="manage_autosearch",
            description="管理 AutoSearch：action='delete' 软删 run（保留产物，破坏性操作先确认）。",
            args_schema=ManageSweepSchema,
        ),
    ]

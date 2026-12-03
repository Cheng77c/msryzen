"""edit_workflow — the one way the agent builds and changes a workflow (§13.1).

Eleven draft/canvas builders collapse into ten flat ops applied to the thread's
v3 graph document: ``add_step``, ``set_params``, ``connect``, ``disconnect``,
``bind_input``, ``remove_step``, ``fork_step``, ``pin_run``, ``load_template``,
``save_template``.

Two properties the old builders did not have:

* **All or nothing.** Ops apply to a copy; the document is written once, at the
  end. A failing op names its index, its name and the offending field, and
  nothing is persisted — so a half-applied batch can never leave the canvas in
  a state neither the user nor the agent asked for.
* **Every call answers "what would run".** The return carries the preflight:
  which upstream step fills each typed input slot, which parameters the
  bindings override, the dependencies the runner adds on its own, and the
  required slots nothing fills. The agent no longer has to run a workflow to
  discover its wiring.

:func:`plan_ops` is that work without the write, so the approval card can show
what a gated batch would do before the user has said yes.

The preflight is computed before anything has run, so it simulates each step's
products the way ``dag_plan`` does for the approval card. Only artifact *types*
are real there — never the file names — so bindings report a count and their
source step, never a path the agent could mistake for a real one.
"""
from __future__ import annotations

from topdown_agent.service import bounded_walk

import asyncio
import copy
import difflib
import json
import os
from pathlib import PurePath
from typing import Any, Callable

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.capabilities import with_integration_route
from topdown_agent.agent.tools._schema_validation import (
    EDIT_WORKFLOW_OPS,
    TOOL_INPUT_EXAMPLES,
    EditWorkflowOp,
    dump_ops,
)
from topdown_agent.agent.tools._shared import *  # noqa: F401, F403
from topdown_agent.agent.tools._shared import WorkspaceError, exception_to_error, own_message
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.runtime.graph_doc import GraphDocConflict, open_tabs
from topdown_agent.runtime import extra_keys, param_record
from topdown_agent.runtime.dag_plan import ancestors_of, connect_warnings, shadowed_edge_warnings
from topdown_agent.service import registry

OPS = EDIT_WORKFLOW_OPS

#: Tab keys a clone starts without (DESIGN §3.6): the variant has no run history and no UI state
#: of the source, and a pin is never carried over silently (``share_upstream_of`` gives them).
_LIVE_STATUSES = ("RUNNING", "PENDING", "QUEUED", "SUBMITTED")
_CLONE_DROPPED = ("runs", "selection", "closed_at", "agent_undo", "title_by", "variant_of")

#: Tabs the agent opens live on the workbench canvas.
DEFAULT_PANEL = "bottom-up"


# A clean preflight is not the end of the task: R1d self-td-two #3 stopped here and asked
# the user to press run. Whether to run is the user's request, not the preflight's call.
READY_HINT = (". Ready to run: if the user asked for results rather than only a workflow, "
              "start it with run_workflow in this turn; do not ask the user to run it")


READY_HINT_NO_LIST = ". Ready to run if the user asked for results rather than only a workflow"


def _conversion_first(preflight):
    from topdown_agent.service.input_formats import CONVERSION_CALL, CONVERSION_FIRST
    for note in preflight.get("warnings") or []:
        if note.get("code") == "INPUT_FORMAT_HINT" and note.get("message", "").startswith(CONVERSION_FIRST):
            return {"tool": "convert_library", "call": CONVERSION_CALL,
                    "reason": note["message"], "policy": "advisory"}
    return None


async def no_sample_list_note(adapter: AgentAdapter, thread_id: str, tab: dict, ops: list[dict],
                              extra_files: list[str] | None = None) -> str | None:
    """The soft hint for several spectra files and no sample list (receipt only, never a gate)."""
    from pathlib import Path

    from topdown_agent.path_bounds import path_key
    from topdown_agent.runtime import sample_manifest as sm

    if any(isinstance(o, dict) and o.get("op") in ("propose_samples", "set_samples") for o in ops):
        return None
    files = [str(f) for f in tab.get("raw_paths") or []] + [str(f) for f in extra_files or []]
    if not sm.lacks_sample_list(files, tab.get("samples"), []):
        return None
    store = adapter._jm._store
    root = await adapter._workspace_root_for(thread_id) or adapter._workspace_root
    key = await asyncio.to_thread(lambda: path_key(Path(root).expanduser().resolve()))
    if await sm.pending_versions(store, key):
        return None
    return sm.NO_LIST_NOTE


def _unrunnable_tools(preflight: dict) -> list[str]:
    """The steps a valid draft names a tool for that cannot run on this machine. Drafting
    only warns about them (TOOL_UNAVAILABLE); starting the run refuses."""
    return [str(w.get("field")) for w in preflight.get("warnings") or []
            if isinstance(w, dict) and w.get("code") == "TOOL_UNAVAILABLE"]


class OpError(Exception):
    """One op refused. Carries where it went wrong so the agent can fix it."""

    def __init__(self, index: int, op: str, field: str, message: str) -> None:
        super().__init__(message)
        self.index = index
        self.op = op
        self.field = field
        self.message = message


class EditWorkflowSchema(ToolArgsSchema):
    model_config = {"extra": "forbid"}
    ops: list[EditWorkflowOp] = Field(
        description=(
            "按 op 顺序应用："
            "\n- {op:'add_step',tool,step_id?,params?} 加步(params 仅给改项，勿全开开关)"
            "\n- {op:'set_params',step_id,params} 改参(null=默认，{}=只读生效值)"
            "\n- {op:'connect'|'disconnect',from,to} 连/断线"
            "(加诱饵库须另加建库步连搜库并重绑 spectra->workflow.raw)"
            "\n- {op:'bind_input',step_id,role,source,sample_keys?} 绑输入"
            "(source=workflow.raw|workflow.fasta|<step_id>[.<ext>]；role 取 describe 声明，"
            "没有叫 input 的槽，槽名与目录名不要凭印象猜；"
            "sample_keys 取自清单，不是路径；仅已确认启用样本，空错拒不回退)"
            "\n- {op:'set_map_over',step_id,map_over} 扇出"
            "(上游 id/'samples'=对清单每个启用样本各跑一次/null=清除；"
            "'samples' 须本批结尾已引用清单，同一批 set_samples 前后都行或 propose_samples；"
            "清单未确认时，引用它的运行会被拒)"
            "\n- {op:'clone_tab',source_tab_id,title?,share_upstream_of?} 复制变体"
            "(须首项、勿传 tab_id/new_tab；后续 ops 同批一次提交作用在新 tab；"
            "share_upstream_of 固定其上游最近完成运行，未完成拒)"
            "\n- {op:'remove_step',step_id} 删步边"
            "\n- {op:'fork_step',step_id,params?} 复制单步(承上游无下游)"
            "\n- {op:'pin_run',step_id,node_id} 固定产物(''=取消)"
            "\n- {op:'load_template',template_id} 模板(load_template 之后 step_id 以返回 steps 为准)"
            "\n- {op:'save_template',template_id,scope?,label?,description?,overwrite?} 存已跑通模板(每次审批)"
            "\n- {op:'propose_samples',name,files?|rows?,plexes?} 提待确认清单"
            "(rows: sample_key/file/experiment/condition/bio_rep/tech_rep/fraction/plex/data_type；"
            "data_type 仅 DDA/DIA/GPF-DIA/DIA-Quant/DIA-Lib 或省略，不是文件格式如 mzML/raw；"
            "sample_key 逐字取文件主名保点；须在样本清单界面确认，not in text reply；"
            "确认前引用它的任何运行（不论是否按样本展开）与助手发起读取其所列文件均被拒)"
            "\n- {op:'set_samples',manifest_id,version,excluded?} 用已确认清单"
            "(excluded 省略沿用、[] 清除；后接 set_map_over='samples')"
            "\n- {op:'withdraw_samples',manifest_id,version} 仅 goal 撤回己方待确认清单"
        ),
    )
    tab_id: ToolOptionalStr = Field(
        default=None,
        description="目标 tab_id（省略=上次编辑；自建 tab 须明传）",
    )
    new_tab: bool = Field(
        default=False,
        description="true=新 tab",
    )
    title: ToolOptionalStr = Field(
        default=None,
        description="tab 标题（不盖用户改名）",
    )
    draft_tools: list[str] = Field(
        default_factory=list,
        description="工作区草稿预检工具",
    )


# ── graph-document helpers ───────────────────────────────────────────────────


def _edge(src: str, dst: str) -> dict:
    return {"from": src, "to": dst}


def _ends(e: dict) -> tuple[Any, Any]:
    return (e.get("from") or e.get("src"), e.get("to") or e.get("dst"))


_FORK_ONE_STEP = (
    "fork_step copies one step only: same upstream, none of the steps after it. A variant that "
    "must also carry the downstream steps (filtering, scoring) is made with clone_tab, then "
    "set_params in the copy; use fork_step for weighing one step against another.")


def _auto_step_id(tool: str, taken: set[str]) -> str:
    if tool not in taken:
        return tool
    n = 2
    while f"{tool}-{n}" in taken:
        n += 1
    return f"{tool}-{n}"


def _jsonable(value: Any) -> Any:
    """Normalise a value to what the graph document will hold.

    Tool-spec defaults sit on frozen dataclasses, so a list default is a tuple.
    The document round-trips through JSON, where it becomes a list — and the
    preflight's type check accepts only a list. Without this, the call that
    *creates* a step preflights its own defaults as INVALID_PARAM_VALUE and
    every later call on the same graph says it is fine, so the agent is sent
    off fixing something that was never broken.
    """
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def _step_or_raise(tab: dict, step_id: Any, index: int, op: str,
                   field: str = "step_id") -> dict:
    for s in tab["steps"]:
        if s.get("step_id") == step_id:
            return s
    if op == "set_map_over" and field == "step_id":
        ids = [str(s["step_id"]) for s in tab["steps"]]
        matches = [str(s["step_id"]) for s in tab["steps"] if s.get("tool") == step_id]
        matches += [sid for sid in difflib.get_close_matches(str(step_id), ids, n=3)
                    if sid not in matches]
        available = ", ".join(f"{s['step_id']!r} (tool {s.get('tool')!r})" for s in tab["steps"])
        raise OpError(index, op, field,
                      f"ops[{index}].{field}: unknown step {step_id!r}; valid sample-mapping steps "
                      f"(step_id): {available or '(none)'}"
                      + (f"; closest step_id: {', '.join(repr(sid) for sid in matches)}" if matches else ""))
    raise OpError(index, op, field,
                  f"ops[{index}].{field}: unknown step {step_id!r}; steps on this tab: "
                  f"{[s.get('step_id') for s in tab['steps']] or '(none)'}")


def _map_over_problem(tab: dict, step: dict, axis: str) -> str | None:
    """Why ``axis`` cannot be ``step``'s fan-out axis, or None. The two rules the loader and the
    semantic preflight apply to a template, called rather than copied: the axis is an ancestor
    (``loader._check_map_over``) and a spectra producer (``SPECTRA_PRODUCERS``)."""
    from topdown_agent.templates.loader import TemplateValidationError, _check_map_over
    from topdown_agent.templates.models import TemplateEdge, TemplateStep
    from topdown_agent.templates.semantic_preflight import SPECTRA_PRODUCERS

    tools = {str(s.get("step_id")): str(s.get("tool")) for s in tab["steps"]}
    if axis not in tools:
        return (f"unknown step {axis!r}; steps on this tab: "
                f"{list(tools) or '(none)'}")
    edges = [TemplateEdge(*_ends(e)) for e in tab["edges"]]
    probe = TemplateStep(step_id=step["step_id"], tool=str(step.get("tool")), map_over=axis)
    try:
        _check_map_over([probe], edges, set(tools))
    except TemplateValidationError as exc:
        return f"{own_message(exc)} (connect the steps first, then set map_over)"
    if tools[axis] not in SPECTRA_PRODUCERS:
        return (f"{axis!r} ({tools[axis]}) is not a spectra producer; map_over must name the "
                f"upstream spectra producer ({', '.join(sorted(SPECTRA_PRODUCERS))}) so that each "
                "run is one LC-MS file")
    return None


async def _check_samples_axis(
    store: Any, tab: dict, ops: list[dict], applied: list[dict],
) -> None:
    """The end-state rule for ``set_map_over 'samples'`` (R1-AGENT9, DEC-115).

    Judged once the whole batch has been applied, so the order of the ops does not matter. For each
    step this batch set to the axis (and left on it): the tab references a list that resolves
    (as the run path checks it, ``resolve_ref``), or the batch proposes one. A list proposed in the
    batch has no id yet and the tab cannot reference it, so the entry says what is still to do; the
    run is refused until the tab references a list the user confirmed (the preflight and
    submit_workflow), which this does not touch."""
    from topdown_agent.runtime import sample_manifest as sm

    proposes = any(isinstance(o, dict) and o.get("op") == "propose_samples" for o in ops)
    steps = {s.get("step_id"): s for s in tab["steps"]}
    for i, o in enumerate(ops):
        if not (isinstance(o, dict) and o.get("op") == "set_map_over" and o.get("map_over") == "samples"):
            continue
        step = steps.get(o.get("step_id"))
        if step is None or step.get("map_over") != "samples":
            continue                                    # removed, or cleared again, later in the batch
        entry = next((a for a in applied if a.get("op") == "set_map_over"
                      and a.get("step_id") == step["step_id"] and a.get("map_over") == "samples"), None)
        note = None
        if tab.get("samples"):
            try:
                resolved = await sm.resolve_ref(store, tab["samples"])
            except sm.ManifestError as exc:
                err = OpError(i, "set_map_over", "map_over", f"ops[{i}].map_over: {exc.message}")
                err.extra = {"reason": exc.code}
                raise err from exc
            if resolved["status"] != sm.CONFIRMED:
                note = "所引用的清单版本尚未由用户确认，本 tab 按样本展开，运行在确认前会被拒绝"
        elif proposes:
            note = ("这一批提出的清单还没有清单号可引用：用户在样本清单界面确认后，"
                    "用 set_samples 让本 tab 引用它（返回里有清单号与版本号），本 tab 按样本展开，运行在确认前会被拒绝")
        else:
            err = OpError(
                i, "set_map_over", "map_over",
                f"ops[{i}].map_over: 这一批结束时本 tab 仍没有引用样本清单，按样本清单分片（'samples'）"
                "无从分片；补法：在同一批里加 propose_samples 提出清单，或 set_samples 引用已有清单版本"
                "（先后不限），或把 set_map_over 的 map_over 设为 null")
            err.extra = {"reason": "SAMPLES_REQUIRED"}
            raise err
        if entry is not None and note:
            entry["note"] = note


async def _bound_files(store: Any, tab: dict, source: str, ops: list[dict] | None) -> list[str]:
    """The workflow files a ``bind_input`` from ``workflow.*`` is about, as far as the tab and this
    batch say: the tab's raw paths, the files of the sample list it references, the files of a list
    this batch proposes. Empty when the source is a step (its products do not exist yet) or
    nothing names a file."""
    from topdown_agent.runtime import sample_manifest as sm

    if source != "workflow.raw":
        return []                       # only the spectra source: a fasta or a step's products are not these files
    files = [str(f) for f in tab.get("raw_paths") or []]
    if tab.get("samples"):
        try:
            files += [r["file"] for r in (await sm.resolve_ref(store, tab["samples"]))["enabled_rows"]]
        except sm.ManifestError:
            pass
    for o in ops or ():
        if isinstance(o, dict) and o.get("op") == "propose_samples":
            files += [str(f) for f in o.get("files") or [] if isinstance(f, str)]
            files += [str(r["file"]) for r in o.get("rows") or [] if isinstance(r, dict) and r.get("file")]
    return files


def _slots_for_files(slots: Any, files: list[str]) -> list[str]:
    """The roles that, between them, take every file by extension (case-insensitive); empty when a
    file fits no slot or several, or there are no files. One role = the file kind decides the slot."""
    out: list[str] = []
    for f in files:
        ext = PurePath(f.replace("\\", "/")).suffix.lower()
        fit = [sl.role for sl in slots if ext in {e.lower() for e in (sl.extensions or ())}]
        if not fit:
            return []
        if len(fit) > 1:
            return []                   # the extension fits several slots: not the file kind that decides
        if fit[0] not in out:
            out.append(fit[0])
    return out


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _require(o: dict, key: str, index: int, op: str) -> Any:
    value = o.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise OpError(index, op, key, f"ops[{index}] ({op}) is missing the required field {key}")
    return value


#: 画布卡片 210 宽 + 120 列距（前端 lib/elk-layout.ts 的同一套尺寸）。横向
#: 间距大于卡宽，新节点就不可能压在既有节点上。
_COLUMN_WIDTH = 330
#: 卡片 100 高 + 48 行距（同上）。
_ROW_HEIGHT = 148


def _layered_positions(steps: list[dict], edges: list[dict]) -> dict[str, dict[str, int]]:
    """A position for every step of a whole graph, laid out in layers.

    ``load_template`` replaced the tab's steps and wrote ``positions = {}``, so
    every card of a loaded template was drawn at (0, 0) on top of the others
    until someone pressed 重置布局 (P8). Column = longest path from a root,
    row = order within that column — the layered placement the canvas's own
    auto-layout uses.
    """
    parents: dict[str, list[str]] = {s["step_id"]: [] for s in steps}
    for e in edges:
        src, dst = _ends(e)
        if src in parents and dst in parents:
            parents[dst].append(src)
    depth: dict[str, int] = {}

    def column(step_id: str) -> int:
        if step_id not in depth:
            depth[step_id] = 1 + max((column(p) for p in parents[step_id]), default=-1)
        return depth[step_id]

    rows: dict[int, int] = {}
    positions: dict[str, dict[str, int]] = {}
    for s in steps:
        col = column(s["step_id"])
        positions[s["step_id"]] = {"x": col * _COLUMN_WIDTH, "y": rows.get(col, 0) * _ROW_HEIGHT}
        rows[col] = rows.get(col, 0) + 1
    return positions


def _free_position(tab: dict) -> dict[str, int]:
    """A spot for a new step that no existing one occupies.

    The canvas draws a step with no entry in ``positions`` at (0, 0), and
    ``add_step`` wrote none — so three steps added in one call came out as one
    card with an edge looping back on itself, until someone pressed 重置布局.
    Placed one column right of the rightmost step, which is the direction the
    canvas lays a chain out in anyway.
    """
    positions = tab.get("positions") or {}
    steps = tab.get("steps") or []
    if not steps:
        return {"x": 0, "y": 0}
    right = max(int((positions.get(s.get("step_id")) or {}).get("x") or 0)
                for s in steps)
    return {"x": right + _COLUMN_WIDTH, "y": 0}


def _snapshot(tab: dict) -> dict:
    """What the tab holds right now — the two halves of the change the card shows."""
    return {
        "steps": [s.get("step_id") for s in tab.get("steps") or []],
        "edges": [{"from": f, "to": t}
                  for f, t in (_ends(e) for e in tab.get("edges") or [])],
    }


# ── preflight ────────────────────────────────────────────────────────────────


_EMPTY_PLAN = {"requires_confirmation": False, "implicit_dependencies": []}


def _dag_dict(tab: dict) -> dict:
    return {
        "id": "preflight", "label": "workflow preflight",
        "description": "Ephemeral preflight of the current tab",
        "steps": copy.deepcopy(tab["steps"]), "edges": copy.deepcopy(tab["edges"]),
        "schema_version": 1,
    }


#: How service/binding.py labels a binding that came from an explicit
#: Names a model tends to write for a slot the tool calls something else.
_SLOT_ALIASES = {"fasta": "database", "db": "database", "proteome": "database",
                 "raw": "spectra", "mzml": "spectra", "ms2": "spectra", "spectrum": "spectra",
                 "features": "feature", "ms1": "feature"}


def _closest_slot(role: str, declared: list[str]) -> str | None:
    """The declared slot name a wrongly written ``role`` most likely meant, or None."""
    key = role.strip().lower()
    aliased = _SLOT_ALIASES.get(key)
    if aliased in declared:
        return aliased
    for part in (p for p in key.replace("-", "_").split("_") if p):
        if _SLOT_ALIASES.get(part) in declared:
            return _SLOT_ALIASES[part]
    near = difflib.get_close_matches(key, declared, n=1, cutoff=0.6)
    return near[0] if near else None


#: ``bind_input`` — the only reason string that carries the role the agent asked
#: for rather than the slot it landed in.
_EXPLICIT_REASON = "explicit binding "


def _requested_role_note(binding: dict) -> dict:
    """Say so when an explicit binding landed in a slot of another name.

    A declared role whose type does not fit its own slot is bound to the first
    slot the files *do* fit (service/binding.py §1). That is the right
    behaviour, but reading back a `role` nobody asked for with no explanation
    is how an agent concludes its binding was ignored.
    """
    reason = str(binding.get("reason") or "")
    if not reason.startswith(_EXPLICIT_REASON):
        return {}
    asked = reason[len(_EXPLICIT_REASON):].split(" ←", 1)[0].strip()
    if not asked or asked == binding.get("role"):
        return {}
    return {
        "requested_role": asked,
        "note": f"{asked!r} does not match the type of the slot of that name; "
                f"bound by type to the {binding['role']!r} slot",
    }


def _binding_preview(tab: dict, specs: Any, sample_bindings: tuple | list[dict] = (),
                     sample_overrides: tuple | list[dict] = ()) -> dict:
    """Which slot each step fills from where, what that overrides, what is missing.

    Asks ``binding.resolve`` the same question the runner will ask it, over the
    simulated products ``dag_plan`` compiles its plan from — so the preflight
    cannot drift from the wiring execution actually uses.
    """
    from topdown_agent.runtime.dag_plan import (
        _simulated_products,
        _simulated_workflow_inputs,
    )
    from topdown_agent.service.binding import (
        EmptyInputBindingError, declared_input_slots, resolve, resolve_role_inputs,
    )
    from topdown_agent.templates.loader import validate as _validate

    empty: dict[str, list] = {"bindings": [], "overrides": [], "missing": []}
    if not tab["steps"]:
        return empty
    try:
        template = _validate(_dag_dict(tab), origin="user", specs=specs)
    except Exception:
        # An invalid graph has no wiring to report; preview_dag_execution says why.
        return empty

    products = _simulated_products(template, specs)
    workflow = _simulated_workflow_inputs(template)
    simulated = {p for paths in (*products.values(), *workflow.values()) for p in paths}
    out: dict[str, list] = {"bindings": [], "overrides": list(sample_overrides), "missing": []}
    for step in template.steps:
        spec = specs.get(step.tool)
        if not declared_input_slots(spec):
            continue
        if any(b.sample_keys is not None for b in step.inputs):
            # These records were resolved by plan_run from this tab's authorized
            # manifest, rather than from the placeholder workflow below.
            out["bindings"].extend(b for b in sample_bindings if b["step_id"] == step.step_id)
            continue
        try:
            if getattr(spec, "inputs", ()):
                resolution = resolve(template, step, products, workflow, specs)
            else:
                resolution = resolve_role_inputs(template, step, products, workflow, specs)
        except EmptyInputBindingError as exc:
            out["missing"].append({"step_id": step.step_id, "role": exc.role,
                                   "code": exc.code, "reason": own_message(exc)})
            continue
        for b in resolution.bindings:
            record = {
                "step_id": step.step_id,
                "role": b["role"],
                # Never a path: these are simulated names, and a fabricated path
                # is exactly what the agent must not copy into a run.
                "file_count": len(b["files"]),
                "source_step": b["source_step"],
                "wiring": b["wiring"],
                "reason": b["reason"],
                **({"param": b["param"]} if b.get("param") else {}),
            }
            record.update(_requested_role_note(b))
            out["bindings"].append(record)
        for o in resolution.overrides:
            # `effective` is a simulated name here ("/workflow/target.fasta"),
            # and read as a real library it made a model refuse a correct run
            # ("the database gets replaced", Z9). Say what it is: injected at
            # run time, from the dataset or the step that makes the file.
            if o.get("effective") in simulated:
                o = {**o, "effective": "<injected at run time>"}
            out["overrides"].append({"step_id": step.step_id, **o})
        for m in resolution.missing:
            out["missing"].append({"step_id": step.step_id, **m})
    return out


def _identical_steps(tab: dict) -> list[dict]:
    """Steps that would do exactly the same work: same tool, parameters, input
    bindings and upstream steps. A step already runs once per input file, so
    seven copies meant for "one per file" each ran over all seven files."""
    upstream: dict[str, list[str]] = {}
    for e in tab.get("edges") or ():
        src, dst = e.get("from") or e.get("src"), e.get("to") or e.get("dst")
        if src and dst:
            upstream.setdefault(dst, []).append(src)
    groups: dict[str, list[str]] = {}
    for st in tab.get("steps") or ():
        key = json.dumps([st.get("tool"), st.get("params") or {}, st.get("inputs") or [],
                          st.get("map_over"), sorted(upstream.get(st.get("step_id"), []))],
                         sort_keys=True, default=str)
        groups.setdefault(key, []).append(str(st.get("step_id")))
    return [{
        "severity": "warning", "code": "IDENTICAL_STEPS", "field": "steps",
        "message": (f"steps {', '.join(ids)} are identical (same tool, parameters and "
                    "inputs): each would process the same files. One step already runs "
                    "once per input file; keep one, or make them differ."),
    } for ids in groups.values() if len(ids) > 1]


async def _warning_samples(store: Any, tab: dict) -> Any:
    """The confirmed rows for connection hints; preflight owns refusals."""
    from topdown_agent.runtime import sample_manifest as sm
    from topdown_agent.runtime.samples import SampleSet

    if not tab.get("samples") or not any(
        "sample_keys" in b for s in tab["steps"] if isinstance(s.get("inputs"), dict)
        for b in s["inputs"].values() if isinstance(b, dict)
    ):
        return None
    try:
        resolved = await sm.resolve_ref(store, tab["samples"])
    except sm.ManifestError:
        return None
    if resolved["status"] != sm.CONFIRMED:
        return None
    rows = resolved["enabled_rows"]
    return SampleSet.build(
        [r["sample_key"] for r in rows],
        [sm.absolute_file(r["file"], resolved["project_path"]) for r in rows],
        manifest_id=resolved["manifest_id"], version=resolved["version"],
    )


def _failure_text(exc: Exception) -> str:
    """A broadly caught failure as told to the model: our own ValueError text, else a fixed text (logged)."""
    if isinstance(exc, ValueError) and not isinstance(exc, WorkspaceError):
        return own_message(exc)
    return json.loads(exception_to_error(exc, "edit_workflow"))["message"]

async def _preflight(adapter: AgentAdapter, tab: dict, thread_id: str,
                     specs: Any, *, draft_tools: tuple[str, ...] | list[str] = ()) -> dict:
    """The preflight every call returns: validity + wiring."""
    panel = tab.get("panel") or DEFAULT_PANEL
    if not tab["steps"]:
        return {"valid": True, "errors": [], "warnings": [],
                "execution_plan": dict(_EMPTY_PLAN),
                "bindings": [], "overrides": [], "missing": [],
                "note": "the tab is empty"}
    try:
        draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
        report = await adapter.preview_dag_execution(
            copy.deepcopy(tab["steps"]), copy.deepcopy(tab["edges"]),
            thread_id=thread_id, panel=panel, submitting=False,
            source_template_id=tab.get("source_template_id"),
            tab_samples=tab.get("samples"),
            **draft_kw,
        )
    except Exception as exc:  # noqa: BLE001 - isolation point: a check that cannot run is reported in the preview
        report = {"valid": False, "warnings": [], "execution_plan": dict(_EMPTY_PLAN), "errors": [
            {"severity": "error", "code": "INVALID_DAG", "field": "$dag", "message": _failure_text(exc)}]}
    plan = report.get("execution_plan") or {}
    report.update(_binding_preview(tab, specs, plan.get("sample_bindings", []),
                                   plan.get("sample_overrides", [])))
    report.setdefault("warnings", []).extend(_identical_steps(tab))
    report["note"] = (
        "bindings are resolved from the tools' declared input types; no files exist "
        "yet, so only file counts and source steps are given"
    )
    if plan.get("sample_bindings"):
        report["note"] = ("selected raw inputs are resolved from this tab's confirmed manifest version; "
                          "product bindings use simulated file counts until the tools run")
    if plan.get("unchecked_inputs"):
        report["unchecked_inputs"] = plan["unchecked_inputs"]
        report["note"] += "; 部分输入未检查，详见 unchecked_inputs"
    return report


async def _clone_tab(store: Any, thread_id: str, live: list[dict], o: dict,
                     title: str | None, applied: list[dict]) -> dict:
    """The new tab for ``clone_tab`` (DESIGN §3.6): the source copied minus its run history and its
    pins, with ``variant_of`` and, on request, the source's finished upstream pinned.

    Reads the source from the document snapshot ``plan_ops`` took; the only other read is the
    source's latest nodes, and what it pins is a completed node id — it cannot change afterwards,
    and a run still checks it for staleness (``_refuse_stale_reuse``)."""
    from topdown_agent.runtime.dag_normaliser import _make_tab_id
    from topdown_agent.runtime.models import _utcnow

    source_id = o.get("source_tab_id")
    source = next((t for t in live if isinstance(source_id, str) and t.get("tab_id") == source_id), None)
    if source is None:
        raise OpError(0, "clone_tab", "source_tab_id",
                      f"ops[0].source_tab_id: tab {source_id!r} does not exist; tabs in this thread: "
                      f"{[t.get('tab_id') for t in live] or '(none)'}")
    tab = {k: copy.deepcopy(v) for k, v in source.items() if k not in _CLONE_DROPPED}
    for s in tab.get("steps") or []:
        s.pop("pinned_run", None)
    now = _utcnow()
    tab.update({
        "tab_id": _make_tab_id(), "created_at": now, "updated_at": now, "origin": "agent",
        "runs": [], "selection": [], "variant_of": {"tab_id": source["tab_id"], "at": now},
        "title": str(o.get("title") or title or f"{source.get('title') or 'workflow'}（变体）"),
    })
    tab.setdefault("steps", [])
    tab.setdefault("edges", [])
    tab.setdefault("positions", {})
    entry: dict = {"op": "clone_tab", "source_tab_id": source["tab_id"], "tab_id": tab["tab_id"]}

    target = o.get("share_upstream_of")
    if target is not None:
        by_id = {str(s.get("step_id")): s for s in tab["steps"]}
        if not isinstance(target, str) or target not in by_id:
            raise OpError(0, "clone_tab", "share_upstream_of",
                          f"ops[0].share_upstream_of: unknown step {target!r}; steps on the source tab: "
                          f"{list(by_id) or '(none)'}")
        ancestors = [str(a.get("step_id")) for a in ancestors_of(
            target, [_ends(e) for e in tab["edges"]], by_id)]
        panel = source.get("panel") or DEFAULT_PANEL
        latest = {(n.metadata or {}).get("workflow_step_id"): n
                  for n in await store.list_latest_nodes_by_tab(
                      thread_id=thread_id, tab_id=source["tab_id"], panel=panel)}
        states: dict[str, str] = {}
        for a in ancestors:
            node = latest.get(a)
            if node is None:
                fanned = any(isinstance(k, str) and k.startswith(a + "[") for k in latest)
                states[a] = "FANNED_OUT" if fanned else "NOT_RUN"
            elif node.status != "COMPLETED":
                states[a] = ("RUNNING" if node.status in _LIVE_STATUSES else str(node.status))
        if states:
            say = {
                "NOT_RUN": "has not been run on the source tab",
                "RUNNING": "is still running: wait for it to finish (do not start another run), then clone",
                "FAILED": "failed on its latest run: fix and re-run it, or clone without share_upstream_of",
                "FANNED_OUT": "ran once per file/sample (step[shard] nodes); pinning a fanned-out "
                              "upstream is not supported yet: clone without share_upstream_of",
            }
            detail = "; ".join(f"{a} {say.get(st, f'ended {st} on its latest run')}"
                               for a, st in states.items())
            pairs = [_ends(e) for e in tab["edges"]]
            done = set(ancestors) - set(states)
            usable = {a: [str(x.get("step_id")) for x in ancestors_of(a, pairs, by_id)] for a in ancestors}
            usable = {a: up for a, up in usable.items() if up and set(up) <= done}
            suggest = max(usable, key=lambda a: len(usable[a]), default=None)
            tip = {"NOT_RUN": "run the source tab first, then clone",
                   "RUNNING": "wait for the source tab's run to end, then clone",
                   "FANNED_OUT": "clone without share_upstream_of"}
            # only the steps nothing unfinished sits above decide what to do next
            tips = list(dict.fromkeys(
                tip.get(st, "fix the source tab so that its run finishes, then clone")
                for a, st in states.items()
                if {str(x.get("step_id")) for x in ancestors_of(a, pairs, by_id)} <= done))
            if suggest is not None:
                advice = (f" share_upstream_of={suggest} would work now: it shares {usable[suggest]} and runs "
                          f"{suggest} and what follows again. Otherwise: {'; '.join(tips)}.")
            else:
                advice = f" Nothing upstream can be shared yet: {'; '.join(tips)}."
            exc = OpError(0, "clone_tab", "share_upstream_of",
                          f"ops[0].share_upstream_of: cannot share upstream of {target!r} on tab "
                          f"{source['tab_id']}: {detail}. Nothing was changed.{advice}")
            exc.extra = {"reason": "CLONE_UPSTREAM_NOT_RUN", "missing": list(states), "states": states,
                         **({"suggested_share_upstream_of": suggest} if suggest else {})}
            raise exc
        for a in ancestors:
            by_id[a]["pinned_run"] = {"node_id": latest[a].node_id,
                                      "output_files": list(latest[a].output_files)}
        entry["pinned"] = {a: latest[a].node_id for a in ancestors}
        pairs = [(str(x), str(y)) for x, y in (_ends(e) for e in tab["edges"])]
        below, grew = {target}, True
        while grew:
            grew = False
            for x, y in pairs:
                if x in below and y not in below:
                    below.add(y)
                    grew = True
        order: list[str] = []
        left = [str(st.get("step_id")) for st in tab["steps"] if str(st.get("step_id")) in below]
        while left:
            nxt = next((sid for sid in left
                        if not any(y == sid and x in left and x != sid for x, y in pairs)), left[0])
            order.append(nxt)
            left.remove(nxt)
        entry["reruns"] = order
        after = [y for x, y in pairs if x == target]
        finished = {k for k, n in latest.items() if n.status == "COMPLETED"}
        ready = [c for c in after if {str(x.get("step_id")) for x in ancestors_of(c, pairs, by_id)} <= finished]
        others = [sid for sid in order if sid != target]
        if not ancestors:
            if after:
                entry["hint"] = (f"nothing is shared: {target} has no step above it, so every step of this tab "
                                 f"runs again. To keep {target}'s finished result, name the step right after it "
                                 f"({after}) once {target} has finished on the source tab.")
            else:
                entry["hint"] = (f"nothing is shared: {target} is the only step and has no step above it, so it "
                                 "runs again. To change only something downstream of a finished step (a filter, "
                                 "a threshold, re-scoring) the source tab needs that downstream as its own step: "
                                 "add and connect it on the source tab, run it there, then clone and name that "
                                 "step. A setting inside this step's own parameters always re-runs this step.")
        elif after and target in latest and latest[target].status == "COMPLETED":
            entry["hint"] = (f"{target} itself is not shared: it runs again here, with {others}. "
                             f"To reuse {target}'s finished result as well, name the step after it "
                             f"({after}) in share_upstream_of; name {target} only when {target} is the first "
                             f"step this tab changes.")
        elif after and target in latest:
            entry["hint"] = (f"{target} itself is not shared and runs again here, with {others}: its latest run "
                             f"on the source tab ended {latest[target].status}, so there is no finished result "
                             "of it to reuse; fix and re-run it on the source tab first.")
        if ready and "hint" in entry:
            entry["suggested_share_upstream_of"] = ready[0]
    applied.append(entry)
    return tab


# ── planning: the ops applied to a copy, nothing written ─────────────────────


def _check_selected_sample_errors(tab: dict, ops: list[dict], preflight: dict) -> None:
    selected = any(
        "sample_keys" in b for s in tab["steps"]
        if isinstance(s.get("inputs"), dict)
        for b in s["inputs"].values() if isinstance(b, dict)
    )
    if not selected:
        return
    codes = {
        "INVALID_SAMPLE_SELECTION", "SAMPLES_UNCONFIRMED", "SAMPLES_PROJECT_MISMATCH",
        "SAMPLES_REF_INVALID", "SAMPLES_RAW_CONFLICT", "SAMPLES_EMPTY",
        "INPUT_REFUSED", "INPUT_NOT_FOUND", "WORKSPACE_NOT_SELECTED",
    }
    bad = next((e for e in preflight.get("errors", []) if e.get("code") in codes), None)
    if bad:
        index = next((i for i in reversed(range(len(ops)))
                      if ops[i].get("op") in ("bind_input", "set_samples", "clone_tab")), 0)
        raise OpError(index, ops[index]["op"], "sample_keys", bad["message"])


async def plan_ops(
    adapter: AgentAdapter,
    thread_id: str,
    tab_id: str | None,
    ops: list[dict],
    *,
    config: RunnableConfig = None,
    new_tab: bool = False,
    title: str | None = None,
    draft_tools: tuple[str, ...] | list[str] = (),
) -> dict:
    """Apply ``ops`` to a copy of the thread's graph document and preflight it.

    Writes nothing. The tool commits the returned document; the approval card
    shows the same plan while the user is still deciding. Raises :class:`OpError`
    naming the op and field that refused.
    """
    from topdown_agent.runtime.dag_normaliser import make_tab
    from topdown_agent.runtime.graph_doc import empty_doc

    if not thread_id:
        raise OpError(0, "edit_workflow", "thread_id", "no thread context: cannot read or write the workflow graph")
    if not isinstance(ops, list) or not ops:
        raise OpError(0, "edit_workflow", "ops", "ops must not be empty")
    clone_op = ops[0] if isinstance(ops[0], dict) and ops[0].get("op") == "clone_tab" else None

    store = adapter._jm._store
    ws = await _resolve_workspace(adapter, config)
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    view = await bounded_walk.to_thread(registry.draft_view, ws.root, **draft_kw)

    # The version read here is what the tool writes back against: a user's new
    # tab, a rename or a close landing in between makes the write conflict
    # instead of being silently overwritten (N2).
    doc, base_version = await store.get_graph_doc_with_version(thread_id)
    doc = copy.deepcopy(doc) if doc else empty_doc()
    doc.setdefault("tabs", [])
    # A closed tab is still in the document (closing only marks it) but it does
    # not exist for the agent: it cannot be edited, nor taken as the working tab.
    live = open_tabs(doc)

    opened = False
    applied: list[dict] = []
    if clone_op is not None:
        if tab_id == clone_op.get("source_tab_id"):
            tab_id = None
        if tab_id or new_tab:
            passed = " and ".join(n for n, v in (("tab_id", tab_id), ("new_tab", new_tab)) if v)
            raise OpError(0, "clone_tab", "tab_id",
                          "ops[0] (clone_tab) opens the new tab itself: you passed "
                          f"{passed}; remove every one of them (tab_id and new_tab both) "
                          "and name the tab to copy in source_tab_id")
        tab = await _clone_tab(store, thread_id, live, clone_op, title, applied)
        doc["tabs"].append(tab)
        opened = True
    elif tab_id:
        tab = next((t for t in live if t.get("tab_id") == tab_id), None)
        if tab is None:
            raise OpError(
                0, "edit_workflow", "tab_id",
                f"tab {tab_id!r} does not exist; tabs in this thread: "
                f"{[t.get('tab_id') for t in live] or '(none)'}"
                " (omit tab_id to edit your working tab, or pass new_tab=true)",
            )
    else:
        # One working tab per task: the document remembers the agent's last
        # one, so a call that forgets tab_id (after context compaction) keeps
        # editing it. A tab the user built is never taken over by default.
        tab = None
        if not new_tab:
            tab = next((t for t in live
                        if t.get("tab_id") == doc.get("agent_tab_id")
                        and t.get("origin") != "user"), None)
        if tab is None:
            tab = make_tab(title=title or "", origin="agent", steps=[], edges=[])
            tab["panel"] = DEFAULT_PANEL
            doc["tabs"].append(tab)
            opened = True
        # The user's active tab is theirs: the agent's own tab is recorded in
        # agent_tab_id only, never switched to under the user's hands (N6).
    doc["agent_tab_id"] = tab["tab_id"]

    panel = tab.get("panel") or DEFAULT_PANEL
    # The write's premise is this tab alone (P5-W3): what it was at the read, or "new"
    # for a tab this batch opens. Another tab changing meanwhile is not a conflict.
    premise = {"panel": panel, "tab_id": tab["tab_id"], "new": opened,
               "epoch": tab.get("epoch"), "rev": tab.get("rev")}
    tab.setdefault("steps", [])
    tab.setdefault("edges", [])
    before = _snapshot(tab)
    # Ops with side effects outside the document run only once the whole batch
    # has been accepted, so "nothing is written" holds for them too.
    deferred: list[Callable[[], Any]] = []
    preset_previews: list[dict[str, Any]] = []

    for i, raw in enumerate(ops):
        if not isinstance(raw, dict):
            raise OpError(i, "?", "op", f"ops[{i}] must be an object")
        name = str(raw.get("op") or "")
        if name == "clone_tab":
            if i:
                raise OpError(i, name, "op",
                              f"ops[{i}]: clone_tab must be the first op of the batch (the ops after "
                              "it act on the new tab); put it at ops[0]")
            continue
        if name not in OPS:
            raise OpError(
                i, name or "?", "op",
                f"ops[{i}]: unknown op={name!r}; available: {', '.join(OPS)}",
            )
        if name in ("load_template", "save_template"):
            await _apply_template_op(
                (adapter, store, thread_id, panel, tab, view, ws.root),
                (i, name, raw, applied, deferred, preset_previews),
            )
        else:
            await _apply(adapter, store, thread_id, panel, tab, view,
                         i, name, raw, applied, deferred, ops, draft_tools=draft_tools, ws_root=ws.root)
    await _check_samples_axis(store, tab, ops, applied)

    if title and tab.get("title_by") != "user":
        tab["title"] = title
    if not tab.get("title"):
        tab["title"] = next((s.get("tool") for s in tab["steps"] if s.get("tool")),
                            "Agent workflow")

    preflight = await _preflight(adapter, tab, thread_id, view.tools, draft_tools=draft_tools)
    _check_selected_sample_errors(tab, ops, preflight)
    return {
        "doc": doc, "base_version": base_version, "premise": premise,
        "tab": tab, "tab_id": tab["tab_id"], "panel": panel, "opened": opened,
        "before": before, "after": _snapshot(tab),
        "applied": applied, "deferred": deferred, "preflight": preflight,
        **({"preset_issuance": preset_previews[-1]} if preset_previews else {}),
    }


# ── writing: against the version that was read, replayed on a conflict ───────

#: How many times the same batch is re-applied to a document that keeps moving.
MAX_REPLAYS = 5
_NEXT_FIX_OP = "Fix the op at data.op_index in the field named, then send the batch again."
_NEXT_REPLAY = ("Call edit_workflow again: it reads the workflow as it is now, and a change the "
                "approval did not cover is shown to the user again.")


class _ReplayRefused(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False,
                 data: dict | None = None) -> None:
        super().__init__(message)
        self.code, self.retryable, self.data = code, retryable, data or {}


def _doc_summary(doc: dict | None) -> dict:
    """What a replay that no longer holds is told the document looks like now."""
    return {
        "agent_tab_id": (doc or {}).get("agent_tab_id"),
        "tabs": [
            {"tab_id": t.get("tab_id"), "panel": t.get("panel"), "title": t.get("title"),
             "steps": [{"step_id": s.get("step_id"), "tool": s.get("tool")}
                       for s in t.get("steps") or []]}
            for t in open_tabs(doc)
        ],
    }


def _step_tools(tab: dict) -> set[tuple[Any, Any]]:
    return {(s.get("step_id"), s.get("tool")) for s in tab.get("steps") or []}


def _gated(ops: list[dict]) -> bool:
    """Does the batch carry an op the permission policy asks the user about?"""
    from topdown_agent.agent.tool_registry import OP_POLICY

    return any(
        (p := OP_POLICY.get(f"edit_workflow.{o.get('op')}")) is not None and p.risk == "high"
        for o in ops if isinstance(o, dict)
    )


async def _commit(
    adapter: AgentAdapter, thread_id: str, tab_id: str | None, ops: list[dict], *,
    config: RunnableConfig, new_tab: bool, title: str | None,
    draft_tools: tuple[str, ...] | list[str] = (),
) -> dict:
    """Plan the batch and write it on the premise that its target tab is still as it was read
    (its epoch and rev; not the document's version).

    On a conflict (the user or another writer changed that tab) the whole
    batch is planned again from the new document — the graph ops are pure — and
    written again. Side effects outside the document (``deferred``: today only
    ``save_template``) run after a write has succeeded, once, from the plan that
    was written. A replay the document no longer admits is ``INVALID_OP`` with a
    summary of the current document; one that would add steps or change a tool
    under an approval that did not cover them is refused (DEC-027 §3).
    """
    from topdown_agent.runtime.models import _utcnow

    store = adapter._jm._store
    first: dict | None = None
    draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
    for attempt in range(MAX_REPLAYS + 1):
        try:
            plan = await plan_ops(adapter, thread_id, tab_id, ops, config=config,
                                  new_tab=new_tab, title=title, **draft_kw)
        except OpError as exc:
            if attempt:
                exc.extra = {"replayed": True,
                             "current_doc": _doc_summary(await store.get_graph_doc(thread_id))}
                exc.message = (f"{exc.message} (the workflow changed while this edit was "
                               "being applied and the batch no longer fits it)")
            raise
        if first is None:
            first = plan
        elif _gated(ops):
            added = _step_tools(plan["tab"]) - _step_tools(first["tab"])
            if added:
                raise _ReplayRefused(
                    "REAPPROVAL_REQUIRED",
                    "The workflow changed while this edit was being applied; applying it "
                    f"again would add or change steps the approval did not cover "
                    f"({sorted(map(str, added))}). Nothing was written: call edit_workflow "
                    "again so the user can review the new plan.",
                    data={"current_doc": _doc_summary(plan["doc"])},
                )
        plan["tab"]["updated_at"] = _utcnow()
        try:
            _, plan["version"] = await store.save_graph_doc(
                thread_id, plan["doc"], tab_premise=plan["premise"])
        except GraphDocConflict:
            continue
        # The document is written: nothing below may make the call look failed,
        # or the model retries and applies the batch twice (DEC-043 s5).
        plan["warnings"] = []
        for run in plan["deferred"]:
            try:
                result = run()
                if asyncio.iscoroutine(result):
                    await result
            except Exception as exc:  # noqa: BLE001 - isolation point: the edit stands, the save is reported
                reason = exc.message if isinstance(exc, OpError) else _failure_text(exc)
                plan["warnings"].append({"code": "TEMPLATE_NOT_SAVED",
                                         "message": f"the edit was applied, but the template was not saved: {reason}"})
        return plan
    raise _ReplayRefused(
        "WORKFLOW_BUSY",
        f"The workflow kept changing; the edit was not applied after {MAX_REPLAYS + 1} "
        "attempts. Try again.",
        retryable=True,
    )


# ── tool builder ─────────────────────────────────────────────────────────────


def build_edit_workflow_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the `edit_workflow` meta tool."""

    async def edit_workflow(
        ops: list[dict],
        tab_id: ToolOptionalStr = None,
        new_tab: bool = False,
        title: ToolOptionalStr = None,
        draft_tools: list[str] = [],
        config: RunnableConfig = None,
    ) -> str:
        from topdown_agent.runtime.models import _utcnow

        thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
        clean_draft_tools = [
            str(x).strip() for x in (draft_tools or [])
            if isinstance(x, str) and str(x).strip()
        ]
        raw_ops = dump_ops(ops)
        try:
            # A repeated successful batch must not mutate the document again. Its saved
            # version also guards against swallowing an edit after another writer changed it.
            recent = getattr(adapter, "_last_workflow_edits", None)
            if not isinstance(recent, dict):
                recent = adapter._last_workflow_edits = {}
            req_parts: list[Any] = [raw_ops, tab_id, new_tab, title]
            if clean_draft_tools:
                req_parts.append(clean_draft_tools)
            request = json.dumps(req_parts, sort_keys=True)
            prior = recent.pop(thread_id, None)
            if prior is not None and prior[0] == request:
                _, version = await adapter._jm._store.get_graph_doc_with_version(thread_id)
                if version == prior[1]:
                    recent[thread_id] = prior
                    return _json(_make_envelope(
                        ok=True, kind="workflow_edit",
                        message="已应用，无变化 (no change)；不要重复发送相同参数。",
                        data={"tab_id": prior[2], "no_change": True},
                    ))
            draft_kw = {"draft_tools": clean_draft_tools} if clean_draft_tools else {}
            plan = await _commit(adapter, thread_id, tab_id, raw_ops, config=config,
                                 new_tab=new_tab, title=title, **draft_kw)
            if not plan.get("warnings"):
                recent[thread_id] = (request, plan["version"], plan["tab_id"])
            tab, preflight = plan["tab"], plan["preflight"]
            blocked = _unrunnable_tools(preflight)
            conversion_first = _conversion_first(preflight)
            no_list = await no_sample_list_note(adapter, thread_id, tab, raw_ops)
            preflight_status = ("has errors" if not preflight["valid"] else
                                "not fully checked" if not preflight.get("checked", True) else "passed")
            trial = ""
            if preflight["valid"] and not blocked:
                from topdown_agent.agent.tools.run_workflow import TRIAL_RUN_ADVICE, trial_hint

                trial = await trial_hint(adapter, thread_id, [(plan["panel"], plan["tab_id"])],
                                         max(len(tab.get("raw_paths") or []),
                                             len(tab["samples"]) if isinstance(tab.get("samples"), list) else 0),
                                         TRIAL_RUN_ADVICE)
            env = _make_envelope(
                ok=True, kind="workflow_edit",
                message=(
                    f"tab {plan['tab_id']}: {_count(len(tab['steps']), 'step')} / "
                    f"{_count(len(tab['edges']), 'edge')}, "
                    f"{_count(len(plan['applied']), 'op')} applied; preflight "
                    f"{preflight_status} ("
                    f"{_count(len(preflight['execution_plan']['implicit_dependencies']), 'auto-wired input')}, "
                    f"{_count(len(preflight['overrides']), 'runtime-injected param')}, "
                    + ((f"{_count(len(preflight['missing']), 'missing input')}; "
                        if preflight['missing'] else "")
                       + f"{len(preflight['unchecked_inputs'])} 项输入未检查)"
                       if preflight.get("unchecked_inputs") else
                       f"{_count(len(preflight['missing']), 'missing input')})")
                    + ((". Recommended first step: " + conversion_first["call"]
                        + "; after converted, set this step library_path to the new TSV and validate engine input with run_workflow; engine_read_verified remains false. "
                        "Submission remains eligible; this is an advisory")
                       if conversion_first and preflight["valid"] and not blocked else
                       READY_HINT_NO_LIST if no_list and preflight["valid"] and not blocked
                       else READY_HINT if preflight["valid"] and not blocked else "")
                    + (f". {no_list}" if no_list else "")
                    + (f".{trial}" if trial else "")
                    + (f". Not ready to run: {len(blocked)} step(s) use a tool that is not available "
                       f"here ({', '.join(blocked)}); starting the run would be refused"
                       if blocked else "")
                ),
                allowed_actions=(["convert_library", "run_workflow"] if conversion_first else ["run_workflow"]),
                data={
                    "tab_id": plan["tab_id"],
                    "panel": plan["panel"],
                    "step_count": len(tab["steps"]),
                    "edge_count": len(tab["edges"]),
                    "steps": [
                        {"step_id": s.get("step_id"), "tool": s.get("tool")}
                        for s in tab["steps"]
                    ],
                    "edges": plan["after"]["edges"],
                    "applied": plan["applied"],
                    **_effective_views(tab, plan["applied"]),
                    "preflight": preflight,
                    # `ok` says the edit was applied; this says whether it can run.
                    "ready_to_run": bool(preflight["valid"]) and not blocked,
                    **({"recommended_first_action": conversion_first} if conversion_first else {}),
                    "preflight_errors": list(preflight.get("errors") or []),
                    **({"warnings": plan["warnings"]
                        + ([{"code": "NO_SAMPLE_LIST", "message": no_list}] if no_list else [])}
                       if plan.get("warnings") or no_list else {}),
                },
            )
        except OpError as exc:
            env = error_envelope(
                "INVALID_OP", exc.message, _NEXT_FIX_OP, field=exc.field,
                data={"op_index": exc.index, "op": exc.op, "field": exc.field,
                      **getattr(exc, "extra", {})},
            )
        except _ReplayRefused as exc:
            env = error_envelope(exc.code, own_message(exc), _NEXT_REPLAY, retryable=exc.retryable, data=exc.data)
        except Exception as exc:  # noqa: BLE001 - mapped to a receipt; the raw text goes to the log
            return exception_to_error(exc, "edit_workflow", {"tab_id": tab_id})
        return _json(with_integration_route(env))

    return [
        StableStructuredTool.from_function(
            coroutine=edit_workflow,
            name="edit_workflow",
            description=(
                "按 ops 改 tab（要么全成功、要么一个都不改，出错指明序号字段）；"
                "不运行/读结果（用 run_workflow/bash）。返预检与 effective_view"
                "（仅非默认，defaults_omitted 计数；set_params params={} 读全部值）。"
            ),
            args_schema=EditWorkflowSchema,
            metadata={"input_examples": TOOL_INPUT_EXAMPLES["edit_workflow"]},
        )
    ]


# ── the ops ──────────────────────────────────────────────────────────────────


def _effective_views(tab: dict, applied: list[dict]) -> dict[str, dict]:
    """Read-only, per step this call touched (all of them after a ``load_template``): the
    parameters that do not simply take the tool's default, with their effective value and where it
    comes from. A step's ~90 defaults are left out and counted in ``defaults_omitted`` (a full
    MSFragger view is 5-7K characters, returned on every edit and then carried by every later model
    call: R1-AGENT6); an empty ``set_params`` on a step reads all of it."""
    from topdown_agent.runtime import resource_gate
    from topdown_agent.service.specs import TOOL_SPECS

    every = any(a.get("op") == "load_template" for a in applied)
    touched = {a.get("step_id") for a in applied}
    asked_in_full = {a.get("step_id") for a in applied
                     if a.get("op") == "set_params" and not a.get("changed")}
    views: dict[str, dict] = {}
    omitted: dict[str, int] = {}
    for s in tab["steps"]:
        if not (every or s.get("step_id") in touched):
            continue
        view = param_record.effective_view(TOOL_SPECS.get(s.get("tool")), s, resource_gate.GATE.total)
        if s["step_id"] not in asked_in_full:
            kept = {k: v for k, v in view.items() if v.get("by") != "default"}
            if len(kept) < len(view):
                omitted[s["step_id"]] = len(view) - len(kept)
            view = kept
        views[s["step_id"]] = view
    return {"effective_view": views, **({"defaults_omitted": omitted} if omitted else {})}


async def _template_params(
    adapter: AgentAdapter, tab: dict, step_id: Any, ws_root: Any = None, specs: Any = None,
) -> dict | None:
    """Return the source template's parameters for ``step_id`` when the tab came from one."""
    tid = tab.get("source_template_id")
    if not tid:
        return None
    if (scope := tab.get("source_template_scope")) in ("workspace", "global"):
        from topdown_agent.runtime.presets import store as ps

        rec = await asyncio.to_thread(ps.read_active_template, tid, scope, ws_root, specs)
        step = next((s for s in rec.steps if s.get("step_id") == step_id), None) if rec else None
        return dict(step.get("params") or {}) if step is not None else None
    tpl = (await asyncio.to_thread(adapter._get_workflow_templates)).get(tid)
    step = next((t for t in getattr(tpl, "steps", ()) if t.step_id == step_id), None)
    return dict(step.params) if step is not None else None


def _raise_preset_op_error(index: int, op: str, exc: Any, default_field: str = "$graph") -> None:
    field = "template_id" if exc.code == "PRESET_EXISTS" else default_field
    texts = {"PRESET_EXISTS": f"{exc.message}; add overwrite=true to replace it", "PRESET_BAD_ID": exc.message}
    err = OpError(index, op, field, texts.get(exc.code, f"{exc.code}: {exc.message}"))
    err.extra = {"reason": exc.code}
    raise err from exc


def _preflight_save_preset(
    tab: dict, spec: Any, ws_root: Any, active_specs: Any,
) -> tuple[Any, tuple[dict[str, Any], ...]]:
    from topdown_agent.common.timeutil import utcnow
    from topdown_agent.runtime.presets import store as ps

    label, desc = ps._validate_text_fields(spec.label, spec.description)
    target = ps.resolve_preset_path(spec.scope, spec.preset_id, ws_root)
    if not spec.overwrite and target.exists():
        raise ps.PresetStoreError(
            "PRESET_EXISTS", f"template '{spec.preset_id}' already exists in {spec.scope} scope", "Pass overwrite=True.",
        )
    steps, edges, raw_types, slots, fps = ps._sanitize_workflow_payload(tab, spec.preset_id, label, desc, active_specs)
    now_iso = utcnow()
    probe = ps.PresetRecord(
        schema_version=ps.SCHEMA_VERSION, kind="workflow_template", id=spec.preset_id, scope=spec.scope,
        label=label, description=desc, enabled=True, created_at=now_iso, updated_at=now_iso, issued_by="user",
        evidence=spec.evidence, tool_schema_fingerprints=fps, steps=steps, edges=edges, raw_types=raw_types, slots=slots,
    )
    ps._scan_serialized_payload(ps._dump_yaml(probe.to_yaml_dict()))
    return target, slots


def _build_preset_preview(spec: Any, slots: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    metrics = [{"id": m.id, "value": m.value, "constraint": m.constraint,
                "constraint_label": m.format_constraint()} for m in spec.evidence.metrics]
    return {
        "id": spec.preset_id, "scope": spec.scope, "kind": "workflow_template", "label": spec.label,
        "description": spec.description, "overwrite": spec.overwrite, "run_id": spec.evidence.run_id,
        "validation": spec.evidence.validation, "verified_at": spec.evidence.verified_at, "metrics": metrics,
        "unconstrained": not metrics or all(m["constraint"] is None for m in metrics),
        "slots": [{k: v for k, v in slot.items() if k != "hint"} for slot in slots],
    }


def _load_steps_onto_tab(
    tab: dict, raw_steps: list[tuple[dict, Any]], raw_edges: list[dict], meta: tuple[Any, ...],
) -> None:
    tid, scope, run_id, label = meta
    tab["steps"] = []
    for st, step_params in raw_steps:
        loaded = {k: v for k, v in st.items() if k in ("step_id", "tool", "inputs", "map_over") and v}
        param_record.tag_write(loaded, dict(step_params or {}), param_record.BY_TEMPLATE)
        tab["steps"].append(loaded)
    tab["edges"], tab["selection"] = raw_edges, []
    tab["source_template_id"], tab["source_template_scope"] = tid, scope
    tab["source_evidence_run_id"] = run_id
    if not run_id:
        tab.pop("source_evidence_run_id", None)
    tab["positions"] = _layered_positions(tab["steps"], tab["edges"])
    if label and tab.get("title_by") != "user":
        tab["title"] = label


async def _apply_load_template(env: tuple[Any, ...], i: int, o: dict, applied: list[dict]) -> None:
    from topdown_agent.runtime.presets import store as ps

    adapter, _store, _thread_id, _panel, tab, view, ws_root = env
    tid, req_scope = str(_require(o, "template_id", i, "load_template")), o.get("scope")
    if req_scope not in (None, *ps.VALID_SCOPES):
        raise OpError(i, "load_template", "scope", f"ops[{i}].scope: invalid scope {req_scope!r}; use 'workspace' or 'global'")
    for scope in ((req_scope,) if req_scope else ("workspace", "global")):
        rec = await asyncio.to_thread(ps.read_active_template, tid, scope, ws_root, view.tools)
        if rec is not None:
            steps = [({**s, **({"inputs": copy.deepcopy(s["inputs"])} if s.get("inputs") else {})}, s.get("params")) for s in rec.steps]
            _load_steps_onto_tab(tab, steps, [_edge(*_ends(e)) for e in rec.edges],
                                 (rec.id, rec.scope, rec.evidence.run_id, rec.label))
            applied.append({"op": "load_template", "template_id": rec.id, "scope": rec.scope, "step_count": len(tab["steps"])})
            return
    if req_scope:
        raise OpError(i, "load_template", "template_id", f"ops[{i}].template_id: no active template {tid!r} in {req_scope} scope")
    tpl = (await asyncio.to_thread(adapter._get_workflow_templates)).get(tid)
    if tpl is None:
        adapter._workflow_templates = None
        tpl = (await asyncio.to_thread(adapter._get_workflow_templates)).get(tid)
    if tpl is None:
        raise OpError(i, "load_template", "template_id", f"ops[{i}].template_id: no template {tid!r}; use find_tools(op='templates') to list templates")
    steps = [({"step_id": s.step_id, "tool": s.tool,
               **({"inputs": {b.name: b.as_dict() for b in s.inputs}} if s.inputs else {}),
               **({"map_over": s.map_over} if s.map_over else {})}, s.params) for s in tpl.steps]
    _load_steps_onto_tab(tab, steps, [_edge(e.src, e.dst) for e in tpl.edges], (tid, "official", None, tpl.label))
    applied.append({"op": "load_template", "template_id": tid, "step_count": len(tab["steps"])})


async def _apply_save_template(env: tuple[Any, ...], op_state: tuple[Any, ...]) -> None:
    from topdown_agent.runtime.presets import evidence as pe
    from topdown_agent.runtime.presets import store as ps

    adapter, store, thread_id, panel, tab, view, ws_root = env
    i, name, o, applied, deferred, preset_previews = op_state
    if os.environ.get("STUDIO_DEMO_PRESETS"):
        raise OpError(i, name, "template_id", "Template changes are unavailable in demo mode.")
    if preset_previews:
        raise OpError(i, name, "op", f"ops[{i}]: at most one save_template per batch; submit each template separately")
    try:
        clean_id = ps.check_id(str(_require(o, "template_id", i, name)))
    except pe.PresetError as exc:
        _raise_preset_op_error(i, name, exc, "template_id")
    scope = str(o.get("scope") or "workspace").strip() or "workspace"
    if scope not in ps.VALID_SCOPES:
        raise OpError(i, name, "scope", f"Invalid preset scope {scope!r}; use 'workspace' or 'global'.")
    nodes = await store.list_latest_nodes_by_tab(thread_id=thread_id, tab_id=tab["tab_id"], panel=panel)
    try:
        ev = pe.extract_workflow_evidence(tab, nodes, thread_id=thread_id)
        label = str(o.get("label") or tab.get("title") or clean_id).strip()[:ps.LABEL_MAX_CHARS]
        desc = str(o.get("description") or f"Workflow template {label}").strip()[:ps.DESCRIPTION_MAX_CHARS]
        tab_copy = copy.deepcopy(tab)
        spec = ps.PresetIssueInput(kind="workflow_template", preset_id=clean_id, scope=scope, label=label,
                                   description=desc, evidence=ev, tab=tab_copy, overwrite=bool(o.get("overwrite") or False))
        target, slots = await asyncio.to_thread(_preflight_save_preset, tab_copy, spec, ws_root, view.tools)
    except pe.PresetError as exc:
        _raise_preset_op_error(i, name, exc)
    preview = _build_preset_preview(spec, slots)
    preset_previews.append(preview)
    record = {"op": name, "template_id": clean_id, "scope": scope, "run_id": ev.run_id,
              "parametrised": True, "slots": preview["slots"]}
    applied.append(record)

    async def _save(issue_spec: Any = spec, target_path: Any = target, index: int = i, rec_out: dict = record) -> None:
        try:
            await asyncio.to_thread(ps.issue_preset, issue_spec, workspace_root=ws_root, specs=view.tools)
        except pe.PresetError as exc:
            _raise_preset_op_error(index, "save_template", exc)
        except Exception as exc:
            raise OpError(index, "save_template", "$graph", _failure_text(exc)) from exc
        rec_out["path"] = str(target_path)
        adapter._workflow_templates = None

    deferred.append(_save)


async def _apply_template_op(env: tuple[Any, ...], op_state: tuple[Any, ...]) -> None:
    await (_apply_load_template(env, op_state[0], op_state[2], op_state[3])
           if op_state[1] == "load_template" else _apply_save_template(env, op_state))


async def _apply(
    adapter: AgentAdapter, store: Any, thread_id: str, panel: str, tab: dict,
    view: Any, i: int, name: str, o: dict, applied: list[dict],
    deferred: list[Callable[[], Any]], ops: list[dict] | None = None,
    *, draft_tools: tuple[str, ...] | list[str] = (), ws_root: Any = None,
) -> None:
    steps, edges = tab["steps"], tab["edges"]
    draft_set = {str(x).strip() for x in (draft_tools or ()) if isinstance(x, str) and str(x).strip()}

    if name == "add_step":
        tool = str(_require(o, "tool", i, name))
        # A tool that is missing here or switched off may still be drawn, to
        # sketch the workflow first: `applied` says why it cannot run now, the
        # draft preflight warns, and submitting refuses (DEC-028 §3).
        if (tool not in view.tools and tool not in view.disabled) or (
            tool in draft_set and tool not in view.disabled and tool in getattr(view, "invalid", {})
        ):
            invalid_reason = getattr(view, "invalid", {}).get(tool)
            if invalid_reason:
                raise OpError(
                    i, name, "tool",
                    f"ops[{i}].tool: draft tool {tool!r} failed declaration validation: {invalid_reason}",
                )
            raise OpError(i, name, "tool",
                          f"ops[{i}].tool: unknown tool {tool!r}; "
                          "use find_tools(op='search') to list the tools available here")
        taken = {s.get("step_id") for s in steps}
        step_id = str(o.get("step_id") or "").strip() or _auto_step_id(tool, taken)
        if step_id in taken:
            raise OpError(i, name, "step_id", f"ops[{i}].step_id: {step_id!r} already exists")
        step = {"step_id": step_id, "tool": tool}
        # Only what the agent states is stored, labelled `agent`: the tool's defaults are not
        # copied into the graph (Q4), the editor and `describe_tool` show them.
        param_record.tag_write(
            step, {k: v for k, v in _jsonable(dict(o.get("params") or {})).items() if v is not None},
            param_record.BY_AGENT)
        tab.setdefault("positions", {})[step_id] = _free_position(tab)
        steps.append(step)
        entry = {"op": name, "step_id": step_id, "tool": tool}
        stopped = (await adapter._blocked_tools(view, [step])).get(tool)
        if stopped is not None:
            entry["unavailable"] = stopped.as_issue()
        extra_keys.attach_hatch_warnings(entry, view.tools.get(tool), o.get("params"))
        applied.append(entry)

    elif name == "set_params":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        params = o.get("params")
        if not isinstance(params, dict):
            raise OpError(i, name, "params", f"ops[{i}].params must be an object")
        # `null` removes the explicit value: back to the template's, or to the tool's default.
        param_record.tag_write(step, _jsonable(params), param_record.BY_AGENT,
                               await _template_params(adapter, tab, step.get("step_id"), ws_root, view.tools))
        entry = {"op": name, "step_id": step["step_id"], "changed": sorted(params)}
        pin = (step.get("pinned_run") or {}).get("node_id")
        if pin and params:
            entry["warnings"] = [{
                "severity": "warning", "code": "PINNED_PARAMS_IGNORED",
                "field": f"steps.{step['step_id']}.params",
                "message": (f"{step['step_id']} is pinned to run {pin}: the parameter change is stored "
                            "but a run reuses that run's products, so it has no effect until the pin is "
                            "removed (pin_run with node_id='')"),
            }]
        extra_keys.attach_hatch_warnings(entry, view.tools.get(step.get("tool")), params)
        applied.append(entry)

    elif name in ("connect", "disconnect"):
        src = str(_require(o, "from", i, name))
        dst = str(_require(o, "to", i, name))
        _step_or_raise(tab, src, i, name, "from")
        _step_or_raise(tab, dst, i, name, "to")
        present = [e for e in edges if _ends(e) == (src, dst)]
        warned: list[dict] = []
        if name == "connect":
            if not present:
                edges.append(_edge(src, dst))
                # Warnings only: the edge is added either way (P3-B2).
                by_id = {str(s.get("step_id")): s for s in steps}
                pairs = [_ends(e) for e in edges]
                warned = connect_warnings(by_id[src], by_id[dst], view.tools,
                                          ancestors_of(src, pairs, by_id), steps=steps, edges=edges,
                                          samples=await _warning_samples(store, tab))
        else:
            if not present:
                raise OpError(i, name, "from", f"ops[{i}]: there is no edge {src} → {dst}")
            for e in present:
                edges.remove(e)
        forked_here = name == "connect" and any(
            a.get("op") == "fork_step" and a.get("step_id") == src for a in applied)
        applied.append({"op": name, "from": src, "to": dst,
                        **({"warnings": warned} if warned else {}),
                        **({"note": _FORK_ONE_STEP} if forked_here else {})})

    elif name == "set_map_over":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        if "map_over" not in o:
            raise OpError(i, name, "map_over",
                          f"ops[{i}] (set_map_over) is missing the required field map_over "
                          "(a step id, or null to clear it)")
        axis = o["map_over"]
        note = None
        if axis is None:
            step.pop("map_over", None)
        elif not isinstance(axis, str) or not axis.strip():
            raise OpError(i, name, "map_over",
                          f"ops[{i}].map_over must be the id of an upstream step, or null to clear it")
        elif axis == "samples":
            # the reserved axis: one run per enabled sample of the list the tab references. Whether
            # the tab does is judged on the batch's end state (`_check_samples_axis`), not here:
            # the list may be set, or proposed, by an op later in the same batch.
            step["map_over"] = axis
        else:
            problem = _map_over_problem(tab, step, axis)
            if problem:
                raise OpError(i, name, "map_over", f"ops[{i}].map_over: {problem}")
            step["map_over"] = axis
        applied.append({"op": name, "step_id": step["step_id"], "map_over": axis,
                        **({"note": note} if note else {})})

    elif name == "bind_input":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        role = str(_require(o, "role", i, name))
        source = str(_require(o, "source", i, name))
        head = source.split(".", 1)[0]
        if not source.startswith("workflow.") and head not in {
            s.get("step_id") for s in steps
        }:
            raise OpError(i, name, "source",
                          f"ops[{i}].source: {source!r} is neither workflow.raw / "
                          f"workflow.fasta nor a step on this tab")
        # The role has to be one the tool declared. Unchecked, a name nobody
        # declared was written into the document and the resolver quietly bound
        # it to nothing whenever no slot's type fitted either — the agent read
        # back a graph that looked wired and ran one that was not (m11-b §5.2).
        from topdown_agent.service.binding import declared_input_slots

        slots = declared_input_slots(view.tools.get(step.get("tool")))
        files: list[str] | None = None
        if slots and role == "input" and "input" not in {sl.role for sl in slots}:
            # the generic word for a slot (R1-AGENT9): the one slot there is, or the one slot the
            # files being bound can go in (by extension, as the slot declares them)
            if len(slots) == 1:
                role = slots[0].role
            else:
                files = await _bound_files(store, tab, source, ops)
                fit = _slots_for_files(slots, files)
                if len(fit) == 1:
                    role = fit[0]
        if slots and role not in {sl.role for sl in slots}:
            declared = [sl.role for sl in slots]
            near = _closest_slot(role, declared)
            listing = ", ".join(declared)
            hint = ""
            if role == "input":
                # which slot takes which file kind, and what the files being bound need
                listing = ", ".join(f"{sl.role} ({'/'.join(sl.extensions)})" if sl.extensions else sl.role
                                    for sl in slots)
                fit = _slots_for_files(slots, files or [])
                if fit:
                    hint = f". The files being bound need: {', '.join(fit)} (one bind_input each)"
            raise OpError(
                i, name, "role",
                f"ops[{i}].role: {step.get('tool')} has no input slot {role!r}; "
                f"it declares: {listing}"
                + hint
                + (f". Did you mean {near!r}?" if near else ""))
        from topdown_agent.templates.models import InputBinding

        try:
            if "sample_keys" in o and o["sample_keys"] is None:
                raise ValueError("sample_keys cannot be null; omit it to bind all inputs")
            binding = InputBinding(role, source, o.get("sample_keys"))
        except ValueError as exc:
            raise OpError(i, name, "sample_keys", own_message(exc)) from exc
        step.setdefault("inputs", {})[role] = binding.as_dict()
        by_id = {str(s.get("step_id")): s for s in steps}
        shadowed = [w for e in edges if _ends(e)[1] == step["step_id"] and _ends(e)[0] in by_id
                    for w in shadowed_edge_warnings(by_id[_ends(e)[0]], step, view.tools)
                    if w["field"].endswith(f".{role}")]
        applied.append({"op": name, "step_id": step["step_id"],
                        "role": role, "source": source,
                        **({"warnings": shadowed} if shadowed else {}),
                        **({"sample_keys": list(binding.sample_keys)}
                           if binding.sample_keys is not None else {})})

    elif name == "remove_step":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        step_id = step["step_id"]
        steps.remove(step)
        tab["edges"] = [e for e in edges if step_id not in _ends(e)]
        tab["selection"] = [s for s in (tab.get("selection") or []) if s != step_id]
        (tab.get("positions") or {}).pop(step_id, None)
        applied.append({"op": name, "step_id": step_id})

    elif name == "fork_step":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        source_id = step["step_id"]
        new_id = _auto_step_id(str(step.get("tool")), {s.get("step_id") for s in steps})
        fork = {k: copy.deepcopy(v) for k, v in step.items() if k != "pinned_run"}
        fork["step_id"] = new_id
        # the fork keeps the source's values and labels; what the agent changes is the agent's
        param_record.tag_write(fork, _jsonable(dict(o.get("params") or {})), param_record.BY_AGENT,
                               await _template_params(adapter, tab, source_id, ws_root, view.tools))
        tab.setdefault("positions", {})[new_id] = _free_position(tab)
        steps.append(fork)
        # The same upstream, so the two are comparable; nothing downstream, because
        # a fork is an alternative to weigh, not a second path into the rest.
        for e in list(edges):
            src, dst = _ends(e)
            if dst == source_id:
                edges.append(_edge(src, new_id))
        has_downstream = any(_ends(e)[0] == source_id for e in edges)
        applied.append({"op": name, "step_id": new_id, "forked_from": source_id,
                        **({"note": _FORK_ONE_STEP} if has_downstream else {})})

    elif name == "pin_run":
        step = _step_or_raise(tab, o.get("step_id"), i, name)
        node_id = str(o.get("node_id") or "").strip()
        if not node_id:
            step.pop("pinned_run", None)
            applied.append({"op": name, "step_id": step["step_id"], "pinned": None})
            return
        nodes = await store.list_nodes_by_tab_step(
            thread_id=thread_id, tab_id=tab["tab_id"], panel=panel,
            step_id=step["step_id"],
        )
        node = next((n for n in nodes if n.node_id == node_id), None)
        if node is None:
            raise OpError(
                i, name, "node_id",
                f"ops[{i}].node_id: {node_id!r} is not a run of step {step['step_id']!r} on this tab; "
                f"its runs here: {[n.node_id for n in nodes] or '(not run yet)'}. "
                "pin_run takes a run of this tab only; to build on another tab's finished runs, make this "
                "tab with clone_tab and share_upstream_of=<the first step that differs>",
            )
        step["pinned_run"] = {"node_id": node_id, "output_files": list(node.output_files)}
        applied.append({"op": name, "step_id": step["step_id"], "pinned": node_id})

    elif name == "propose_samples":
        from pathlib import Path

        from topdown_agent.agent import goal as goal_mode
        from topdown_agent.path_bounds import path_key
        from topdown_agent.runtime import sample_manifest as sm

        manifest_name = str(_require(o, "name", i, name))
        files, rows = o.get("files"), o.get("rows")
        if (files is None) == (rows is None):
            raise OpError(i, name, "files",
                          f"ops[{i}] (propose_samples) needs exactly one of files (a list of paths) or rows")
        if rows is None:
            if not isinstance(files, list) or not all(isinstance(f, str) and f.strip() for f in files):
                raise OpError(i, name, "files", f"ops[{i}].files must be a list of file paths")
            rows = [{"file": f} for f in files]
        root = await adapter._workspace_root_for(thread_id) or adapter._workspace_root
        key = await asyncio.to_thread(lambda: path_key(Path(root).expanduser().resolve()))
        try:
            sm._check_name(manifest_name)
            sm.prepare(rows, o.get("plexes"), key)          # refused here, before anything is written
        except sm.ManifestError as exc:
            raise OpError(i, name, "rows", f"ops[{i}]: {exc.message}" + "".join(
                f"; {e['message']}" for e in exc.errors[:5] if e["message"] not in exc.message)) from exc
        record: dict[str, Any] = {"op": name, "name": manifest_name, "rows": len(rows),
                                  "status": "proposed"}
        applied.append(record)

        async def _propose(rows: Any = rows, plexes: Any = o.get("plexes"), key: str = key,
                           note: Any = o.get("note"), record: dict = record) -> None:
            # a failure is told in the entry, not raised: the document is already written
            try:
                out = await sm.propose(store, project_key=key, name=manifest_name, rows=rows,
                                       plexes=plexes, note=str(note) if note else None)
            except sm.ManifestError as exc:
                record.update(status="not_saved", error=exc.message)
                return
            is_demo = await asyncio.to_thread(goal_mode.is_demo, thread_id)
            if is_demo:
                try:
                    for attempt in range(3):
                        try:
                            out = await sm.confirm_latest_demo(store, out["manifest_id"], out["version"])
                            break
                        except sm.ManifestError as exc:
                            if exc.code != "MANIFEST_VERSION_CONFLICT" or attempt == 2:
                                raise
                            latest = await sm.latest_version(store, out["manifest_id"])
                            if latest is None:
                                raise
                            out["version"] = latest
                except sm.ManifestError as exc:
                    record.update(status="not_confirmed", error=exc.message)
                    return
                auto_confirmed = out["auto_confirmed_demo"]
                record.update(manifest_id=out["manifest_id"], version=out["version"],
                              status=out["status"], auto_confirmed_demo=auto_confirmed,
                              note=("演示模式已自动确认样本清单，可使用该版本继续运行。" if auto_confirmed
                                    else "样本清单当前版本已确认，可继续运行。"))
                return
            record.update(manifest_id=out["manifest_id"], version=out["version"],
                          status=out["status"],
                          note="待用户在样本清单界面确认或放弃；确认或放弃前，引用该清单的任何运行（不论是否按样本展开）都会被拒绝，助手发起的运行读取清单所列文件时也会被拒绝，要按文件直接运行须用户在界面放弃该清单。"
                               "用户说「已确认」或「请开始」时，先用 edit_workflow 的 set_samples"
                               "（此 manifest_id、version）查询并引用清单的当前状态；"
                               "返回 status=confirmed 就继续 set_map_over、run_workflow，无需再次确认；"
                               "仍未确认才请用户确认，不要凭旧回执或记忆拒绝开跑。")
            if out["status"] == sm.PROPOSED and await asyncio.to_thread(goal_mode.is_active, thread_id):
                record["note"] += sm.GOAL_WITHDRAW_NOTE

        deferred.append(_propose)

    elif name == "withdraw_samples":
        from pathlib import Path

        from topdown_agent.agent import goal as goal_mode
        from topdown_agent.path_bounds import path_key
        from topdown_agent.runtime import sample_manifest as sm

        if not await asyncio.to_thread(goal_mode.is_active, thread_id):
            raise OpError(i, name, "op", "只有目标进行中才能撤回助手误提交的待确认清单")
        try:
            mid, version, _ = sm.parse_ref(o)
            current = await sm.get_version(store, mid, version)
        except sm.ManifestError as exc:
            raise OpError(i, name, "manifest_id", exc.message) from exc
        root = await adapter._workspace_root_for(thread_id) or adapter._workspace_root
        key = await asyncio.to_thread(lambda: path_key(Path(root).expanduser().resolve()))
        if (current["project_path"] != key or current["origin"] != "agent"
                or current["status"] != sm.PROPOSED):
            raise OpError(i, name, "manifest_id", "只能撤回当前项目中助手自己提出且尚待确认的版本")
        record = {"op": name, "manifest_id": mid, "version": version}
        applied.append(record)

        async def _withdraw(mid: str = mid, version: int = version, record: dict = record) -> None:
            try:
                out = await sm.decide(store, mid, version, to=sm.DISCARDED, actor="agent")
            except sm.ManifestError as exc:
                record.update(status="not_withdrawn", error=exc.message)
                return
            record.update(status=out["status"], note="已撤回待确认清单，可按文件处理并说明分组假设")

        deferred.append(_withdraw)

    elif name == "set_samples":
        from topdown_agent.runtime import sample_manifest as sm

        # omitted `excluded`: the tab keeps what it excluded of this manifest (an appended version
        # carries the exclusions over, DEC-093 P2); an explicit list, `[]` included, replaces them
        had = tab.get("samples") if isinstance(tab.get("samples"), dict) else {}
        keep = had.get("excluded") if had.get("manifest_id") == o.get("manifest_id") else None
        ref = {"manifest_id": _require(o, "manifest_id", i, name), "version": o.get("version"),
               "excluded": (o["excluded"] if "excluded" in o else keep) or []}
        try:
            resolved = await sm.resolve_ref(store, ref)
        except sm.ManifestError as exc:
            raise OpError(i, name, "manifest_id", f"ops[{i}]: {exc.message}") from exc
        tab["samples"] = {"manifest_id": ref["manifest_id"], "version": ref["version"],
                          "excluded": list(ref["excluded"])}
        entry = {"op": name, "manifest_id": ref["manifest_id"], "version": ref["version"],
                 "status": resolved["status"],
                 "excluded": list(ref["excluded"]), "enabled": len(resolved["enabled_rows"])}
        if resolved["status"] != sm.CONFIRMED:
            entry["note"] = "该版本尚未由用户确认，本 tab 已引用它，运行在确认前会被拒绝"
            manifests = await sm.list_manifests(store, resolved["project_path"])
            confirmed = next((m["latest_confirmed_version"] for m in manifests
                              if m["manifest_id"] == ref["manifest_id"]), None)
            entry["latest_confirmed_version"] = confirmed
            if confirmed is not None:
                entry["note"] += (f"；用户已确认版本 {confirmed}，可用相同 manifest_id、"
                                  f"version={confirmed} 再次 set_samples 引用")
        else:
            entry["note"] = "该版本已由用户确认，无需再次确认；按需 set_map_over 后直接 run_workflow"
        if resolved["excluded_unknown"]:
            entry["excluded_unknown"] = resolved["excluded_unknown"]
        applied.append(entry)

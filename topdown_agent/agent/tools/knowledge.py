"""Knowledge-layer tools: load_skill, ptm_lookup. Skill cards are read-only at runtime."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.prompt_budget import MAX_SKILL_LOADS_PER_SEGMENT
from topdown_agent.agent.tools._shared import *  # noqa: F403  reason: re-export shared tool helpers
from topdown_agent.workspace import WorkspaceError

logger = logging.getLogger(__name__)


# ── Schemas ────────────────────────────────────────────────────────────────────

class LookupToolKnowledgeSchema(ToolArgsSchema):
    name: str = Field(
        description=(
            "skill 名称，返回工具知识卡或通用工作流。可用名称以本轮 "
            "`Available Skills` 系统消息为准；`result-analysis` 是所有实验工具"
            "共享的默认结果分析与报告流程。清单外的名称返回 "
            "error_code=SKILL_NOT_FOUND 的失败回执。"
        ),
    )
    reload: bool = Field(
        default=False,
        description=(
            "同一线程里已整份返回过的 skill 再次加载只会得到一句说明；"
            "仅在所需具体步骤不在前文或摘要中时，才设为 true 取回整份。"
        ),
    )


# ── PTM lookup tool schema ─────────────────────────────────────────────────────

from topdown_agent.runtime.experimentalist import tool_roles as _tool_roles

_SEARCH_ENGINE_LABEL = _tool_roles.SEARCH_LABEL
_SEARCH_ENGINE_ID = _tool_roles.SEARCH_TOOL
_SEARCH_ENGINE_VERSION = str(getattr(_tool_roles.spec_for(_SEARCH_ENGINE_ID), "version", "") or "1.8.1")


class PTMLookupSchema(ToolArgsSchema):
    op: Literal["by_mass", "protocol"] = Field(
        description=f"操作：'by_mass'（按 Δmass 反查）或 'protocol'（按场景推荐 {_SEARCH_ENGINE_LABEL} 协议）",
    )
    delta_mass: ToolOptionalFloat = Field(
        default=None,
        description="by_mass 必填：观察到的质量偏移 Da，带符号（如 +79.9663 / -2.0157）",
    )
    tolerance_ppm: float = Field(
        default=5.0,
        description="by_mass：ppm 容差，默认 5；放宽到 10 可纳入 +42 近邻歧义对",
    )
    residue: ToolOptionalStr = Field(
        default=None,
        description="by_mass 可选：单字母残基过滤（如 'K'/'S'/'M'/'C'）",
    )
    n_term: bool = Field(
        default=False,
        description="by_mass：若 True 仅返回 N 端候选",
    )
    scenario: ToolOptionalStr = Field(
        default=None,
        description=(
            "protocol 必填，六选一：'bacteria_archaea_standard'/'eukaryote_standard'/"
            "'histone'/'phospho'/'antibody_biopharma'/'disease_state'"
        ),
    )
    output_path: ToolOptionalStr = Field(
        default=None,
        description="protocol 可选：工作区内修饰表写入路径；校验后返回相对路径和 workflow_params。已有不同内容的文件不覆盖。",
    )
    tier: Literal["narrow", "full"] | SkipJsonSchema[None] = Field(
        default=None,
        description="protocol 可选：'narrow'（默认，首次运行）或 'full'（全量，计算量见 cost_tiers）",
    )


#: Record path (state DB + thread + sub-agent scope) -> skill name -> (content hash,
#: ordinal of the load_skill call that returned it whole).
#: What a thread has read stays in its context, and every later model call pays for it again: a
#: second whole copy of a 15K-character skill costs ~4.7K tokens on each call after it.
_LOADED_SKILLS: "OrderedDict[str, dict[str, tuple[str, int]]]" = OrderedDict()
_LOADED_SKILLS_THREADS = 256
_SEGMENT_SKILL_LOADS: OrderedDict[tuple[str, str], list[str]] = OrderedDict()
_SEGMENT_SKILL_LOADS_CAP = 512
_SKILL_RECORD_LOCK = threading.Lock()


def _skill_key(config: RunnableConfig | None) -> str | None:
    """Who the record belongs to: the thread, and inside it the task sub-agent that is calling.

    A task sub-agent runs with its parent's thread_id but its history never enters the parent's,
    so what one has read says nothing about what the other has in context: each gets its own record
    (``skill_scope``, set by the task tool). Dropping the record for sub-agents instead would make
    a sub-agent that loads one skill twice pay for it twice."""
    cfg = (config or {}).get("configurable") or {}
    tid = str(cfg.get("thread_id") or "")
    if not tid:
        return None
    scope = str(cfg.get("skill_scope") or "")
    return f"{tid}\x00{scope}" if scope else tid


_SKILL_ONE_LINER = "已在本会话第 "


def _skill_record_path(key: str) -> Path:
    from topdown_agent.runtime.state_db import studio_db_path

    thread = key.split("\x00", 1)[0]
    prefix = hashlib.sha256(thread.encode("utf-8")).hexdigest()
    suffix = "--" + hashlib.sha256(key.encode("utf-8")).hexdigest() if key != thread else ""
    return Path(studio_db_path()).resolve().parent / "loaded-skills" / f"{prefix}{suffix}.json"


def _skill_record(path: Path) -> dict[str, tuple[str, int]]:
    record_key = str(path)
    source = path
    # Old scoped hashes had no thread prefix. Migrate before either pruning or loading.
    if "--" in path.stem and not path.exists():
        legacy = path.with_name(path.stem.split("--", 1)[1] + ".json")
        if legacy.is_file():
            try:
                legacy.replace(path)
            except OSError:
                logger.warning("Could not migrate skill record %s", legacy, exc_info=True)
                source = legacy
            else:
                _LOADED_SKILLS.pop(str(legacy), None)
                _LOADED_SKILLS.pop(record_key, None)
    if record_key not in _LOADED_SKILLS:
        try:
            saved = json.loads(source.read_text(encoding="utf-8"))
            seen = {n: (v[0], v[1]) for n, v in saved.items()
                    if isinstance(v, list) and len(v) == 2
                    and isinstance(v[0], str) and isinstance(v[1], int)}
        except (OSError, ValueError, AttributeError):
            seen = {}
        _LOADED_SKILLS[record_key] = seen
    _LOADED_SKILLS.move_to_end(record_key)
    while len(_LOADED_SKILLS) > _LOADED_SKILLS_THREADS:
        _LOADED_SKILLS.popitem(last=False)
    return _LOADED_SKILLS[record_key]


def _write_skill_record(path: Path, seen: dict[str, tuple[str, int]]) -> None:
    from topdown_agent.runtime.run_records import write_json_atomic

    try:
        write_json_atomic(path, seen)
    except OSError:
        logger.warning("Could not write skill record %s", path, exc_info=True)


def forget_skills_not_in_view(key: str | None, view: list, summary: str | None = None) -> None:
    """A fork must not reuse records for content absent from its current context."""
    if not key:
        return
    names = {tc.get("id"): (tc.get("args") or {}).get("name", "")
             for m in view for tc in getattr(m, "tool_calls", None) or []
             if tc.get("name") == "load_skill"}
    visible = set()
    for m in view:
        if getattr(m, "type", "") == "tool" and getattr(m, "name", "") == "load_skill":
            body = str(m.content)
            if getattr(m, "status", "success") != "error" and _SKILL_ONE_LINER not in body[:80]:
                visible.add(names.get(getattr(m, "tool_call_id", None), ""))
        elif getattr(m, "type", "") == "human":
            invoked = (getattr(m, "additional_kwargs", None) or {}).get("skill_invocation")
            if isinstance(invoked, str) and invoked:
                visible.add(invoked)
    path = _skill_record_path(key)
    with _SKILL_RECORD_LOCK:
        seen = _skill_record(path)
        absent = [name for name in seen if name not in visible
                  and not re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", summary or "")]
        if absent:
            for name in absent:
                del seen[name]
            _write_skill_record(path, seen)


def forget_loaded_skills(thread_id: str) -> None:
    """Remove the parent's and all sub-agent records, also after a restart."""
    path = _skill_record_path(thread_id)
    with _SKILL_RECORD_LOCK:
        for record in [path, *path.parent.glob(path.stem + "--*.json")]:
            try:
                record.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not delete skill record %s", record, exc_info=True)
            _LOADED_SKILLS.pop(str(record), None)
        stale_segs = [
            seg_key for seg_key in _SEGMENT_SKILL_LOADS
            if seg_key[0] == thread_id or seg_key[0].startswith(f"{thread_id}\x00")
        ]
        for seg_key in stale_segs:
            _SEGMENT_SKILL_LOADS.pop(seg_key, None)


def _segment_key(config: RunnableConfig | None) -> tuple[str, str] | None:
    cfg = (config or {}).get("configurable") or {}
    raw_seg = cfg.get("segment_id")
    seg_id = str(raw_seg) if raw_seg is not None else ""
    if not seg_id:
        return None
    return (_skill_key(config) or "", seg_id)


def _record_segment_skill(seg_key: tuple[str, str], name: str) -> None:
    loaded = _SEGMENT_SKILL_LOADS.setdefault(seg_key, [])
    if name not in loaded:
        loaded.append(name)
    _SEGMENT_SKILL_LOADS.move_to_end(seg_key)
    while len(_SEGMENT_SKILL_LOADS) > _SEGMENT_SKILL_LOADS_CAP:
        _SEGMENT_SKILL_LOADS.popitem(last=False)


def record_explicit_skill_load(config: RunnableConfig | None, segment_id: str, name: str) -> None:
    """Record an explicitly invoked skill in both thread visibility and per-segment count."""
    from topdown_agent.runtime.knowledge_loader import load_card

    text = load_card(name)
    if text is None:
        return
    key = _skill_key(config)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _SKILL_RECORD_LOCK:
        if key:
            path = _skill_record_path(key)
            seen = _skill_record(path)
            prior = seen.get(name)
            if prior is None or prior[0] != digest:
                seen[name] = (digest, (prior[1] if prior is not None else 0) + 1)
                _write_skill_record(path, seen)
        if segment_id:
            _record_segment_skill((key or "", segment_id), name)


def _claim_skill_load(
    config: RunnableConfig | None, name: str, text: str, reload: bool,
) -> tuple[str, int | None, list[str]]:
    """Atomically check repeat-load deduplication and per-segment cap before recording a load."""
    key = _skill_key(config)
    seg_key = _segment_key(config)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _SKILL_RECORD_LOCK:
        _MISSING_SKILLS.get(key or "", set()).discard(name)
        seen = _skill_record(_skill_record_path(key)) if key else None
        prior = seen.get(name) if seen is not None else None
        if prior is not None and prior[0] == digest and not reload:
            return "stub", prior[1], []
        if seg_key is not None:
            loaded = _SEGMENT_SKILL_LOADS.get(seg_key, [])
            if name not in loaded and len(loaded) >= MAX_SKILL_LOADS_PER_SEGMENT:
                _SEGMENT_SKILL_LOADS.move_to_end(seg_key)
                return "limit", None, list(loaded)
            _record_segment_skill(seg_key, name)
        if seen is not None:
            seen[name] = (digest, (prior[1] if prior is not None else 0) + 1)
            _write_skill_record(_skill_record_path(key), seen)
    return "full", None, []


#: Thread/sub-agent key -> names load_skill already reported as absent (bounded).
_MISSING_SKILLS: "OrderedDict[str, set[str]]" = OrderedDict()
_MISSING_SKILLS_THREADS = 256


_NEXT_SKILL_INDEX = "Use a name from the Available Skills list, or carry on without a skill."
_NEXT_SKILL_REPEAT = "Do not call load_skill with this name again; carry on without a skill."


def _missing_skill_reply(key: str | None, name: str) -> str:
    """SKILL_NOT_FOUND receipt for a name that is not a skill; a repeat says to stop trying."""
    if key:
        with _SKILL_RECORD_LOCK:
            reported = _MISSING_SKILLS.setdefault(key, set())
            _MISSING_SKILLS.move_to_end(key)
            while len(_MISSING_SKILLS) > _MISSING_SKILLS_THREADS:
                _MISSING_SKILLS.popitem(last=False)
            repeated = name in reported
            reported.add(name)
        if repeated:
            return tool_error("SKILL_NOT_FOUND", f"No skill named '{name}' (already reported earlier in "
                              "this session).", _NEXT_SKILL_REPEAT, field="name")
    from difflib import get_close_matches
    from topdown_agent.runtime.knowledge_loader import list_card_index

    try:
        known = [n for n, _ in list_card_index()]
    except Exception:  # noqa: BLE001 — the hint is optional
        known = []
    lowered = {n.lower(): n for n in known}
    close = get_close_matches(name.lower(), list(lowered), n=3, cutoff=0.5)
    similar = [lowered[c] for c in close]
    hint = (f" Closest existing skills: {', '.join(similar)}." if similar else "")
    return tool_error("SKILL_NOT_FOUND", f"No skill named '{name}'.{hint}", _NEXT_SKILL_INDEX, field="name")


_NEXT_TOLERANCE = "Send the call again with a positive tolerance_ppm (5 by default, 10 to widen)."
_NEXT_SCENARIO = "Send the call again with one of the allowed scenario names listed in the message."
_NEXT_TIER = "Send the call again with tier 'narrow' (first run) or 'full', or omit tier."
_NEXT_PTM_OUTPUT = "Choose a new workspace path for output_path and send the call again."


def _dictionary_broken(exc: Exception) -> str:
    """The server's PTM dictionary is unusable; its location and parse error go to the log only."""
    logger.error("PTM dictionary unusable: %s", exc)
    return tool_error("DICTIONARY_BROKEN", "The PTM dictionary on the server is missing or unreadable.",
                      "Tell the user the PTM dictionary needs repair; continue without PTM lookups meanwhile.")


def _materialization_error(exc: Exception, output_path: str) -> str:
    """Workspace and file system errors carry server paths, so they are mapped; the write checks'
    own ValueError (and the format reader's) is model-facing text."""
    if isinstance(exc, WorkspaceError):
        from topdown_agent.agent.tools.file_ops import _path_refused

        return _path_refused(exc, field="output_path")
    if isinstance(exc, OSError):
        return exception_to_error(exc, "ptm_lookup", {"output_path": output_path})
    return tool_error("PTM_MATERIALIZATION_FAILED", own_message(exc), _NEXT_PTM_OUTPUT, field="output_path")


# ── Tool builder ───────────────────────────────────────────────────────────────

# ── PTM protocol cost tiers (G6 batch O) ──────────────────────────────────────
#: Assumptions behind the relative compute estimate; the estimate is never a measurement.
_SITES_PER_RESIDUE = 6        # a residue letter occurs about this often on one chain
_OFFSET_FACTOR = 5            # each allowed unknown offset multiplies the search by about this


def _placement_count(rows: list[dict], ptm_num: int, num_shift: int) -> float:
    """Sites x choices the engine enumerates per candidate chain, summed over 0..ptm_num
    modifications per proteoform (elementary symmetric polynomials of each site's choices),
    times the unknown-offset factor."""
    choices: dict[tuple[str, str], int] = {}
    for row in rows:
        residues, position = str(row["residues"]), str(row["position"])
        keys = ([(c, "any") for c in residues] if position == "any" and residues != "*"
                else [("*", position)])
        for key in keys:
            choices[key] = choices.get(key, 0) + 1
    multiplicities: list[int] = []
    for (letter, position), m in choices.items():
        multiplicities += [m] * (1 if position != "any" or letter == "*" else _SITES_PER_RESIDUE)
    poly = [1.0]
    for m in multiplicities:
        poly = [(poly[k] if k < len(poly) else 0.0) + (m * poly[k - 1] if k else 0.0)
                for k in range(len(poly) + 1)]
    return sum(poly[: ptm_num + 1]) * float(_OFFSET_FACTOR) ** num_shift


def _tier(pl: Any, name: str, label: str, rec: Any, ids: list[str], ptm_num: int, shift: int,
          ptms_by_id: dict) -> dict:
    from topdown_agent.runtime.ptm_format import parse_modifications

    text = pl._compose_mod_file(ids, ptms_by_id)
    rows = parse_modifications(text) if text else []
    return {"tier": name, "label": label, "num_shift": shift, "fixed_mod": rec.fixed_mod,
            "variable_ptm_num": ptm_num, "variable_ptm_ids": ids,
            "variable_ptm_file_content": text, "variable_modifications": rows,
            "estimated": True, "_cost": _placement_count(rows, ptm_num, shift)}


def _band(ratio: float) -> str:
    """A qualitative band for the full tier's size relative to the narrow one."""
    if ratio < 1.5:
        return "与窄档相当"
    if ratio < 10:
        return "约 1–10 倍"
    if ratio < 100:
        return "约 10–100 倍"
    return "≥100 倍"


def _cost_tiers(pl: Any, rec: Any) -> list[dict]:
    """Narrow (first run) and full (the scenario's whole configuration), with a relative size band.

    The narrow set, its per-chain limit and its unknown-offset count are the scenario table's own
    (``narrow_*`` fields, each justified there from the skill card); a scenario without them has a
    narrow tier equal to the full one."""
    data = pl.load_dictionary()
    ptms_by_id = {p["id"]: p for p in data.get("ptms", [])}
    spec = (data.get("scenarios") or {}).get(rec.scenario) or {}
    full_ids = list(rec.variable_ptm_ids)
    narrow_ids = [i for i in (spec.get("narrow_ptm_ids") or full_ids) if i in full_ids]
    narrow = _tier(pl, "narrow", "首次运行", rec, narrow_ids,
                   min(int(spec.get("narrow_variable_ptm_num") or rec.variable_ptm_num), rec.variable_ptm_num),
                   min(int(spec.get("narrow_num_shift", rec.num_shift)), rec.num_shift), ptms_by_id)
    full = _tier(pl, "full", "全量配置", rec, full_ids, rec.variable_ptm_num, rec.num_shift, ptms_by_id)
    narrow["omitted_modifications"] = [i for i in full_ids if i not in narrow_ids]
    if spec.get("narrow_rationale_cn"):
        narrow["rationale_cn"] = spec["narrow_rationale_cn"]
    base = max(narrow["_cost"], 1.0)
    for t in (narrow, full):
        ratio = t.pop("_cost") / base
        t["relative_cost_band"] = "基准" if t is narrow else _band(ratio)
        t["cost_note"] = (
            "相对计算量（定性分级，估计，非实测）："
            + ("本档为基准。" if t is narrow else f"相对窄档{t['relative_cost_band']}"
               "（按组合规模取上界；引擎会按质量范围剪枝，实际通常小得多）。")
            + f"依据：{len(t['variable_modifications'])} 条修饰行、每蛋白最多 {t['variable_ptm_num']} 处"
              f"可变修饰、{t['num_shift']} 个未知偏移。"
            + (f"窄档省略的修饰：{', '.join(narrow['omitted_modifications']) or '无'}。" if t is narrow else ""))
    return [narrow, full]


_PTM_LOOKUP_DESCRIPTION = (
    "PTM 查询工具：op='by_mass' 按 Δmass 反查候选与同质量歧义（ambiguity_with），"
    "仅作质量假设、不是 ID 证据，未定残基须并列展示；"
    f"op='protocol' 按已知场景返回 {_SEARCH_ENGINE_LABEL} PTM 协议与窄/全档计算量估计，"
    "传 output_path 物化修饰表并返回 workflow_params。"
    "返回的是推荐，不是默认值改写——已授权执行时选方案继续并说明 caveats；"
    "用户明确要求确认时先确认。未声明场景不调 protocol。详见 ptm 技能。"
)

_PTM_MATERIALIZATION_HINT = (
    "传 output_path 在当前工作区写入修饰表；将返回的 workflow_params 通过 "
    f"edit_workflow 的 set_params（step_id=目标 {_SEARCH_ENGINE_LABEL} 步骤）写入。仅设置上限不会启用可变修饰搜索。"
)

_PTM_COST_BASIS = (
    "Relative compute is an estimate, not measured: the number of modification placements "
    "per chain (about 6 occurrences per listed residue letter, choices per site, up to the "
    "per-chain limit) times about 5 per allowed unknown offset. No time for this input has "
    "been measured. Run the narrow tier on one representative input first, take its wall "
    "time, and widen to the full tier only if the time left allows; the first-run tier does "
    "not change the search range by itself. The top-level variable_ptm_* / num_shift fields "
    "describe the full tier (top_level_fields_tier); materialized_tier and workflow_params "
    "are the written tier."
)


def _lookup_ptm_by_mass(
    delta_mass: float | None,
    tolerance_ppm: float = 5.0,
    residue: str | None = None,
    n_term: bool = False,
) -> str:
    """Resolve candidate PTMs within tolerance_ppm of delta_mass."""
    if delta_mass is None:
        return tool_error(
            "INVALID_ARGUMENT",
            "'delta_mass' is required for ptm_lookup op='by_mass'.",
            "Provide delta_mass (signed Da, e.g. +79.9663) when calling ptm_lookup(op='by_mass').",
            field="delta_mass",
            example={"op": "by_mass", "delta_mass": 79.9663},
        )
    from topdown_agent.runtime import ptm_loader as pl

    try:
        candidates = pl.lookup_by_mass(
            delta_mass,
            tolerance_ppm=tolerance_ppm,
            residue=residue,
            n_term=n_term,
        )
    except pl.InvalidToleranceError as exc:
        return tool_error(
            "INVALID_TOLERANCE",
            own_message(exc),
            _NEXT_TOLERANCE,
            field="tolerance_ppm",
            example={"op": "by_mass", "delta_mass": delta_mass, "tolerance_ppm": 5.0},
        )
    except pl.DictionaryBroken as exc:
        return _dictionary_broken(exc)
    env = _make_envelope(
        ok=True,
        kind="ptm_candidates",
        message=(
            f"{len(candidates)} candidate PTM(s) within "
            f"±{tolerance_ppm} ppm of Δ={delta_mass:+.4f} Da"
        ),
        data={
            "query": {
                "delta_mass": delta_mass,
                "tolerance_ppm": tolerance_ppm,
                "residue": residue,
                "n_term": n_term,
            },
            "candidates": [c.to_dict() for c in candidates],
        },
    )
    return _json(env)


def _write_ptm_table(target: Path, text: str) -> dict[str, Any]:
    """Write and validate a five-field top-down PTM table without overwriting differing content."""
    from topdown_agent.runtime.ptm_format import parse_modifications

    rows = parse_modifications(text)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except FileExistsError:
        if target.read_text(encoding="utf-8") != text:
            raise ValueError("目标文件已有不同内容；请选新的工作区路径") from None
    written = target.read_text(encoding="utf-8")
    if written != text or parse_modifications(written) != rows:
        raise ValueError("修饰表写入后校验不一致；请选新路径重新生成")
    return {
        "valid": True,
        "engine_version": "1.8.1",
        "method": "official_reader_rules",
        "rows": len(rows),
        "sha256": hashlib.sha256(written.encode("utf-8")).hexdigest(),
    }


async def _materialize_ptm_table(
    adapter: AgentAdapter,
    config: RunnableConfig | None,
    output_path: str,
    chosen: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Resolve output_path within the workspace and write the chosen tier's PTM table."""
    from topdown_agent.agent.tools.file_ops import _resolve_context
    from topdown_agent.workspace.paths import resolve_user_path, to_model_path

    workspace = await _resolve_context(adapter, config)
    resolved = await resolve_user_path(output_path, workspace, purpose="create")
    assert resolved.where is not None
    rel_path = to_model_path(resolved.where, workspace)
    validation = await asyncio.to_thread(_write_ptm_table, resolved.host, chosen["variable_ptm_file_content"])
    return rel_path, validation


def _build_protocol_envelope(
    scenario: str,
    recommendation: Any,
    tiers: list[dict[str, Any]],
    chosen: dict[str, Any],
    materialized: tuple[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Assemble the ptm_protocol success envelope from the recommendation and chosen tier."""
    data = recommendation.to_dict()
    data.update({
        "cost_tiers": tiers,
        "recommended_tier": "narrow",
        "top_level_fields_tier": "full",
        "engine": {"name": _SEARCH_ENGINE_ID, "version": _SEARCH_ENGINE_VERSION},
        "materialization_hint": _PTM_MATERIALIZATION_HINT,
        "cost_basis": _PTM_COST_BASIS,
        "cost_note": _PTM_COST_BASIS,
    })
    if materialized is not None:
        rel_path, validation = materialized
        data["validation"] = validation
        data["variable_ptm_file_name"] = rel_path
        data["materialized_tier"] = chosen["tier"]
        data["workflow_params"] = {
            "num_shift": chosen["num_shift"],
            "fixed_mod": chosen["fixed_mod"],
            "variable_ptm_num": chosen["variable_ptm_num"],
            "variable_ptm_file_name": rel_path,
        }
    return _make_envelope(
        ok=True,
        kind="ptm_protocol",
        message=(
            f"PTM protocol recommended for scenario {scenario!r}: "
            f"num_shift={recommendation.num_shift}, "
            f"fixed_mod={recommendation.fixed_mod}, "
            f"variable_ptm_num={recommendation.variable_ptm_num} (these top-level fields are the full "
            f"tier); first run: narrow tier, omitting {tiers[0]['omitted_modifications'] or 'nothing'}; "
            f"full is {tiers[1]['relative_cost_band']} the narrow tier's compute (estimate, not "
            f"measured); tier={chosen['tier']}"
        ),
        data=data,
    )


def _missing_scenario_error(pl: Any) -> str:
    """Build an INVALID_ARGUMENT receipt listing every allowed scenario from the dictionary."""
    try:
        allowed = sorted((pl.load_dictionary().get("scenarios") or {}).keys())
    except pl.DictionaryBroken as exc:
        return _dictionary_broken(exc)
    return tool_error(
        "INVALID_ARGUMENT",
        f"'scenario' is required for ptm_lookup op='protocol'; allowed: {allowed}",
        _NEXT_SCENARIO,
        field="scenario",
        example={"op": "protocol", "scenario": "histone"},
    )


async def _suggest_ptm_protocol(
    adapter: AgentAdapter,
    scenario: str | None,
    output_path: str | None,
    tier: str | None,
    config: RunnableConfig | None,
) -> str:
    """Return a top-down PTM protocol with cost tiers and optional table materialization."""
    from topdown_agent.runtime import ptm_loader as pl
    from topdown_agent.runtime.ptm_format import PTMFormatError

    if scenario is None or not str(scenario).strip():
        return _missing_scenario_error(pl)

    try:
        recommendation = pl.suggest_protocol(scenario)
    except pl.UnknownScenarioError as exc:
        return tool_error("UNKNOWN_SCENARIO", own_message(exc), _NEXT_SCENARIO, field="scenario")
    except pl.DictionaryBroken as exc:
        return _dictionary_broken(exc)
    tiers = _cost_tiers(pl, recommendation)
    chosen = next((t for t in tiers if t["tier"] == (tier or "narrow")), None)
    if chosen is None:
        return tool_error(
            "INVALID_TIER",
            f"unknown tier {tier!r}; allowed: narrow, full",
            _NEXT_TIER,
            field="tier",
            example={"op": "protocol", "scenario": scenario, "tier": "narrow"},
        )
    materialized: tuple[str, dict[str, Any]] | None = None
    if output_path:
        try:
            materialized = await _materialize_ptm_table(adapter, config, output_path, chosen)
        except (ValueError, OSError, PTMFormatError) as exc:
            return _materialization_error(exc, output_path)
    return _json(_build_protocol_envelope(scenario, recommendation, tiers, chosen, materialized))


def build_knowledge_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build knowledge-layer tools (all read-only)."""

    # ── Knowledge-layer (read-only): expose project priors to the agent ────
    async def load_skill(name: str, reload: bool = False, config: RunnableConfig = None) -> str:
        from topdown_agent.runtime.knowledge_loader import load_card
        # Off-loaded like the six other calls in this module. Reading a card
        # walks the skill's directory when it ships level-3 resources, and
        # rglob drives ScandirIterator — which LangGraph dev's blockbuster
        # refuses on the event loop. The tool then returns RUNTIME_ERROR and
        # the agent never receives the card. Measured on a branch where one
        # skill does ship scripts: 0/5 on an integration request, the agent
        # retrying the call and then reasoning from scratch to the wrong
        # conclusion ("this needs someone with repository access"). Skills
        # without resources never take that path, which is why a synchronous
        # call survived here until one of them did.
        text = await asyncio.to_thread(load_card, name)
        if text is None:
            return await asyncio.to_thread(
                _missing_skill_reply, _skill_key(config), name)
        status, earlier, loaded_in_seg = await asyncio.to_thread(
            _claim_skill_load, config, name, text, reload,
        )
        if status == "limit":
            loaded_list = "、".join(loaded_in_seg)
            return tool_error(
                "SKILL_LOAD_LIMIT",
                f"未装载 skill「{name}」：本段（从用户消息或作业唤醒开始，到给出最终回复为止）已达上限"
                f"（最多装 {MAX_SKILL_LOADS_PER_SEGMENT} 张 skill，本段已装：{loaded_list}），"
                "本段内再申请都会被拒。",
                "请用本段已装的 skill 继续；确实还需要这张 skill 时，"
                "在下一次用户消息或作业唤醒时再调用 load_skill 装载。",
                field="name",
                data={"limit": MAX_SKILL_LOADS_PER_SEGMENT, "loaded": loaded_in_seg},
            )
        if status == "stub":
            return (
                f"skill '{name}' {_SKILL_ONE_LINER}{earlier} 次整份加载时返回，内容没有变化；"
                "若全文仍在前文或摘要要点已足够，无需重载；如技能全文可能已不在当前上下文中，"
                "需要全文时请用 reload=true 重新加载。"
            )
        return text

    # ── PTM lookup tool (op='by_mass' | 'protocol') ───────────────────────
    async def ptm_lookup(
        op: str,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        if op == "by_mass":
            raw_tol = kwargs.get("tolerance_ppm")
            tol = 5.0 if raw_tol is None else raw_tol
            return _lookup_ptm_by_mass(
                kwargs.get("delta_mass"),
                tolerance_ppm=tol,
                residue=kwargs.get("residue"),
                n_term=bool(kwargs.get("n_term", False)),
            )
        if op == "protocol":
            return await _suggest_ptm_protocol(
                adapter,
                kwargs.get("scenario"),
                kwargs.get("output_path"),
                kwargs.get("tier"),
                config,
            )
        return tool_error(
            "INVALID_ARGUMENT",
            f"Unsupported ptm_lookup op {op!r}; allowed: by_mass, protocol.",
            "Send the call again with op='by_mass' or op='protocol'.",
            field="op",
            example={"op": "by_mass", "delta_mass": 79.9663},
        )

    return [
        StableStructuredTool.from_function(
            coroutine=load_skill,
            name="load_skill",
            description=(
                "返回项目 skill：既包括工具的 metric 解读、跨工具关联、诊断建议、"
                "协议约束，也包括 `result-analysis` 等通用工作流。**调用时机**："
                "① 用户询问某工具参数怎么填/为什么这样填；② 用户让你解读某工具的 "
                "analysis metrics；③ 你正要 submit 某工具但对关键参数没把握；"
                "④ 用户要求分析、QC 或比较已完成实验时加载 `result-analysis`。"
                "**同 thread 内同一 skill 调用一次即可**——内容在会话内不变，结果可在"
                "后续轮直接引用，不要每轮重新调用浪费 token。"
                "**按当前步骤需要逐个加载**，不要一次并行加载与当前步骤无关的多个 skill。"
            ),
            args_schema=LookupToolKnowledgeSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=ptm_lookup,
            name="ptm_lookup",
            description=_PTM_LOOKUP_DESCRIPTION,
            args_schema=PTMLookupSchema,
        ),
    ]

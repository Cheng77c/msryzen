"""find_tools — the agent's catalogue lookup (design §13.1–§13.2).

One flat tool with four catalogue operations.
- ``search``: which tools fit (keyword / family / input extension), including
  unavailable tools with their state and reason;
- ``describe``: one tool's full parameter schema, core params, inputs/outputs;
- ``templates``: the workflow templates, from the same source list_workflows reads;
- ``mcp``: the external MCP servers and the tools they expose (M6 §2.4).

MCP tools are deliberately **not** merged into the registry view: those entries
are ``ToolSpec``s with binaries, parameters and outputs, and an MCP tool has
none of them — putting one there would tell the DAG editor it can be a pipeline
step. They come from a parallel view on ``agent/mcp/hub.py`` instead, and
``describe`` tells the two apart by the dot in the name (no local tool has one).

Sees the thread's own workspace packs, like /api/tools does.
"""
from __future__ import annotations

from pathlib import Path
from topdown_agent.service import bounded_walk

import asyncio
import re
from collections import OrderedDict
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, model_validator

from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    _json,
    _make_envelope,
    exception_to_error,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.path_bounds import is_within
from topdown_agent.runtime import knowledge_loader
from topdown_agent.runtime.presets.evidence import NO_CONSTRAINT_LABEL
from topdown_agent.service import (
    pack_verification, registry, tool_catalog, tool_settings, tool_status, toolpacks,
)

SEARCH_LIMIT = 8
_CONCISE_SEARCH_FIELDS = ("name", "summary", "state", "unavailable_reason")
_CONCISE_DESCRIBE_FIELDS = (
    "name", "summary", "state", "unavailable_reason",
    "core_params", "params_schema", "inputs", "outputs", "runtime",
    "unmapped_native_options_count",
)
_SEARCH_FIELDS = ("name", "label", "summary", "family", "available", "verified",
                  "unavailable_reason", "state", "source", "input_compatibility")
_DRAFT_NOTE = (
    "Unregistered workspace draft; edits to .msryzen/toolpacks/<suite>/<version>/{suite.yml, tools/<tool>/meta.yml} "
    "apply immediately on the next run_workflow without any cache or reactivation step. "
    "Re-run run_workflow and verify valid records in primary/required output artifacts "
    "before judging success or calling register_toolpack."
)
_DRAFT_MESSAGE = (
    "包含未注册的工作区草稿：修改 .msryzen/toolpacks/<suite>/<version>/{suite.yml, tools/<tool>/meta.yml} 后无需等待缓存或重新激活，"
    "下次 run_workflow 即刻按磁盘最新草稿生效；修改后必须重新试跑并核对主要结果产物中的记录数，"
    "未经试跑的草稿不算集成完成"
)


_TEMPLATE_FULL_ROWS = 8
_REACH_ROWS = 5               # hidden tools given a route line (message stays short)
_TEMPLATE_COMPACT_ROWS = 12   # ~200 B a row: keeps the payload under 5 KB
_VERIFIED_PRESET_CAP = 3
_VERIFIED_PRESET_CHAR_BUDGET = 500


def _compact_preset_evidence_text(rec: Any) -> str:
    parts = [f"{m.id}={m.value} ({m.format_constraint()})" for m in rec.evidence.metrics[:2]]
    return "; ".join(parts) if parts else NO_CONSTRAINT_LABEL


def _format_evidence_summary(rec: Any) -> dict[str, Any]:
    summary_text = _compact_preset_evidence_text(rec)
    metrics = [{"id": m.id, "value": m.value, "constraint": m.constraint,
                "constraint_label": m.format_constraint()} for m in rec.evidence.metrics]
    return {
        "scope": rec.scope, "source": rec.evidence.source, "run_id": rec.evidence.run_id,
        "validation": rec.evidence.validation, "metrics": metrics,
        "summary": f"{rec.scope} | run={rec.evidence.run_id} | {summary_text}",
    }


def _trim_preset_item(item: dict[str, Any], budget: int) -> dict[str, Any] | None:
    if len(_json([item])) <= budget:
        return item
    text = str(item["evidence"])
    tail = f" {NO_CONSTRAINT_LABEL}" if NO_CONSTRAINT_LABEL in text[80:] else ""  # the caveat survives the cut
    trimmed = {**item, "evidence": text[:80 - len(tail)] + tail}
    if len(_json([trimmed])) <= budget:
        return trimmed
    params = dict(trimmed.get("params") or {})
    while params and len(_json([{**trimmed, "params": params}])) > budget:
        params.pop(next(reversed(params)))
    final = {**trimmed, "params": params}
    return final if len(_json([final])) <= budget else None


def _describe_verified_presets(tool: str, ws_root: Path | None, specs: Any) -> list[dict[str, Any]]:
    from topdown_agent.runtime.presets import store as presets_store

    records = presets_store.list_presets(
        kind="param_preset", tool=tool, workspace_root=ws_root, specs=specs, active_only=True,
    )[:_VERIFIED_PRESET_CAP]
    packed: list[dict[str, Any]] = []
    for rec in records:
        item = {"id": rec.id, "scope": rec.scope, "run_id": rec.evidence.run_id,
                "params": dict(rec.tool_configs.get(tool, {})), "evidence": _compact_preset_evidence_text(rec)}
        if len(_json([*packed, item])) <= _VERIFIED_PRESET_CHAR_BUDGET:
            packed.append(item)
            continue
        if not packed and (shrunk := _trim_preset_item(item, _VERIFIED_PRESET_CHAR_BUDGET)) is not None:
            packed.append(shrunk)
        break
    return packed


def _user_workflow_templates(
    ws_root: Path | None, specs: Any, *, query: str, input_extension: str,
) -> list[dict[str, Any]]:
    from topdown_agent.runtime.presets import store as presets_store

    ext = input_extension.strip().lower()
    ext = f".{ext}" if ext and not ext.startswith(".") else ext
    tokens = [tok for tok in re.split(r"[\s,_-]+", query.strip().lower()) if tok]
    records = presets_store.list_presets(
        kind="workflow_template", workspace_root=ws_root, specs=specs, active_only=True,
    )
    rows: list[dict[str, Any]] = []
    for rec in records:
        if ext and ext not in {rt.lower() for rt in rec.raw_types}:
            continue
        hay = " ".join([rec.id, rec.label, rec.description, *rec.tools_used()]).lower()
        if tokens and not any(tok in hay for tok in tokens):
            continue
        rows.append({
            "id": rec.id, "label": rec.label, "description": rec.description,
            "origin": "user", "scope": rec.scope, "raw_types": list(rec.raw_types),
            "steps": list(rec.steps), "tools": list(rec.tools_used()),
            "evidence_summary": _format_evidence_summary(rec),
        })
    return rows


def _compact_template(t: dict) -> dict:
    """One short row per template: enough to pick by, none of the wiring.

    The boilerplate "Migrated from FragPipe '...'." sentence is dropped. Of the
    rest the first sentence stays, plus the one that says what the template
    needs (a "Requires ..." sentence: decoy library, labels, ...) wherever it is."""
    text = re.sub(r"Migrated from FragPipe '[^']*'\.?\s*", "", (t.get("description") or "").strip())
    sentences = [x.strip() for x in re.split(r"(?<=[.。])\s+", text) if x.strip()]
    picked = sentences[:1] + [x for x in sentences[1:] if "equire" in x or "需要" in x][:1]
    tools = list(dict.fromkeys(st["tool"] for st in t.get("steps", ())))
    row = {"id": t["id"], "label": t.get("label"), "description": " ".join(picked)[:240],
           "raw_types": t.get("raw_types", []), "tools": tools}
    if t.get("data_requirements"):
        row["data_requirements"] = t["data_requirements"]
    if t.get("scope"):
        row["scope"] = t["scope"]
    if t.get("evidence_summary"):
        row["evidence_summary"] = t["evidence_summary"]
    return row


def _template_matches_family(
    tpl: dict[str, Any],
    view: registry.RegistryView | None,
    family: str,
) -> bool:
    """Check whether *tpl*'s domain steps belong to *family* (ignoring shared converters unless family=='convert')."""
    fam = family.strip().lower()
    if not fam or view is None or "steps" not in tpl:
        return True
    step_tools = [s.get("tool") for s in (tpl.get("steps") or ()) if isinstance(s, dict)]
    step_fams = [
        {f.lower() for f in view.tools[name].family}
        for name in step_tools
        if name in view.tools
    ]
    if not step_fams:
        return False
    if fam == "convert":
        return any("convert" in fs for fs in step_fams)
    non_conv = [fs for fs in step_fams if "convert" not in fs]
    effective = non_conv or step_fams
    return any(fam in fs for fs in effective)


async def _matching_workflow_templates(
    adapter: Any,
    *,
    query: str,
    input_extension: str,
    family: str = "",
    view: registry.RegistryView | None = None,
    ext_hidden: list[str] | tuple[str, ...] = (),
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return up to *limit* compact official multi-step templates matching hidden tools and active filters."""
    list_tpl = getattr(adapter, "list_workflow_templates", None)
    ext = input_extension.strip()
    q = query.strip()
    if not (callable(list_tpl) and ext and q):
        return []
    if not ext.startswith("."):
        ext = "." + ext
    search_query = " ".join(dict.fromkeys([*ext_hidden, *q.split()]))
    items = await asyncio.to_thread(
        list_tpl,
        raw_type=ext,
        origin="official",
        name_contains=search_query,
        match_any_word=True,
    )
    ext_set = set(ext_hidden)
    multi = [
        t for t in items
        if (
            "steps" not in t
            or (
                len(t.get("steps") or ()) > 1
                and _template_matches_family(t, view, family)
                and (
                    not ext_set
                    or bool({s.get("tool") for s in (t.get("steps") or ()) if isinstance(s, dict)} & ext_set)
                )
            )
        )
    ]
    return [_compact_template(t) for t in multi[:limit]]


def _step_tools(tpl: dict[str, Any]) -> list[str]:
    if "steps" not in tpl:                          # a compact row keeps only its tool list
        return list(tpl.get("tools") or ())
    return [s["tool"] for s in (tpl.get("steps") or ()) if isinstance(s, dict) and s.get("tool")]


async def _route_templates(
    adapter: Any,
    *,
    shown: list[str],
    ext_hidden: list[str],
    input_extension: str,
    family: str,
    view: registry.RegistryView,
    base: list[dict[str, Any]],
    limit: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Official routes that reach a listed or extension-hidden tool.

    Returns ``(templates, reachable_via)``. A template is relevant when its final
    step is a listed tool (the search result then shows how that tool is normally
    reached), provided at most ``limit`` templates end in that tool, or when it contains an extension-hidden tool and starts from the
    given input type. ``reachable_via`` names, per hidden tool, the template and
    the steps before it. Relevant templates are chosen one per final tool first,
    so no single route fills the (unchanged) cap. Derived only from the template
    step lists and their declared start types: no tool-specific rule.
    """
    list_tpl = getattr(adapter, "list_workflow_templates", None)
    if not callable(list_tpl) or not (shown or ext_hidden):
        return base, []
    ext = input_extension.strip()
    if ext and not ext.startswith("."):
        ext = "." + ext
    official = await asyncio.to_thread(list_tpl, origin="official")
    multi = [t for t in official
             if len(t.get("steps") or ()) > 1 and _template_matches_family(t, view, family)]
    shown_set = set(shown)
    ends_at: dict[str, list[dict[str, Any]]] = {}
    for t in multi:
        ends_at.setdefault(_step_tools(t)[-1], []).append(t)
    # A final tool with more variants than the cap would only get an arbitrary
    # slice; those stay reachable through op="templates".
    extras = [t for end, ts in ends_at.items() if end in shown_set and len(ts) <= limit for t in ts]
    reach: list[dict[str, Any]] = []
    if ext and ext_hidden:
        starts = await asyncio.to_thread(list_tpl, raw_type=ext, origin="official")
        start_ids = {t["id"] for t in starts}
        for name in ext_hidden:
            if len(reach) >= _REACH_ROWS:
                break
            for t in multi:
                tools = _step_tools(t)
                if t["id"] in start_ids and name in tools:
                    pre = list(dict.fromkeys(tools[:tools.index(name)]))
                    reach.append({"tool": name, "template": t["id"], "prerequisite_steps": pre})
                    extras.append(t)
                    break
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in [*base, *extras]:
        if t["id"] not in seen:
            seen.add(t["id"])
            pool.append(t)
    if not pool:
        return base, reach
    chosen: list[dict[str, Any]] = []
    ends: set[str] = set()
    for t in pool:                                   # one route per final tool first
        end = (_step_tools(t) or [""])[-1]
        if end not in ends and len(chosen) < limit:
            ends.add(end)
            chosen.append(t)
    for t in pool:
        if t not in chosen and len(chosen) < limit:
            chosen.append(t)
    rows = [t if t in base else _compact_template(t) for t in chosen]
    return rows, reach


class FindToolsSchema(ToolArgsSchema):
    model_config = ConfigDict(extra="forbid")

    op: Literal["search", "describe", "templates", "mcp"] = Field(
        default="search",
        description="默认 search；仅给 tool 未给 query 时按 describe",
    )
    query: str = Field(
        default="",
        description="关键词，空格分隔；search 匹配工具名/简介/工具族/参数名，templates 匹配模板名与描述",
    )
    family: str = Field(default="", description="search 时只看这一族，如 bottom-up、top-down")
    input_extension: str = Field(
        default="",
        description="只看能读这种输入的，如 .mzML、.fasta；templates 时按原始数据类型过滤",
    )
    tool: str = Field(
        default="",
        description="describe 的工具名（MCP 工具写 '<服务器>.<工具>'）",
    )
    server: str = Field(default="", description="op='mcp' 时只看这一台服务器")
    response_format: Literal["concise", "detailed"] = Field(
        default="concise",
        description="concise（默认：search 只返摘要/状态，describe 不含知识指针）或 detailed（含全部字段与知识指针）",
    )

    @model_validator(mode="before")
    @classmethod
    def infer_missing_op(cls, values):
        if isinstance(values, dict) and "op" not in values and values.get("tool") and not values.get("query"):
            return {**values, "op": "describe"}
        return values


def _locator(adapter: Any) -> registry.Locator:
    return tool_status.locator(getattr(adapter, "_svc", None))


def _knowledge(tool: str) -> dict[str, Any]:
    """``{"knowledge": ...}`` when the tool has a non-empty card, else ``{}``.

    One card → an object, several → a list. Pointers only; the agent loads the card.
    """
    cards = knowledge_loader.cards_for_tool(tool)
    if not cards:
        return {}
    return {"knowledge": cards[0] if len(cards) == 1 else cards}


def _extensions(spec: Any) -> set[str]:
    exts = set(spec.supported_input_extensions)
    for role in spec.input_roles:
        exts.update(role.extensions)
    for slot in getattr(spec, "inputs", ()):
        exts.update(getattr(slot, "extensions", ()))
    return {e.lower() for e in exts}


def _related_skill_scripts(query: str) -> list[dict[str, Any]]:
    """Find script-bearing skills in the same implicit catalog shown to the agent."""
    terms = {term for term in re.findall(r'[a-z0-9]+', query.casefold()) if len(term) >= 3}
    if not terms:
        return []
    matches = []
    for skill in knowledge_loader.catalog():
        scripts = [path.split('/')[-1] for path in skill.resources if path.startswith('scripts/')]
        if not scripts:
            continue
        words = set(re.findall(r'[a-z0-9]+', ' '.join(
            [skill.name, skill.description, skill.index_line, *scripts]).casefold()))
        score = len(terms & words)
        if score:
            matches.append((score, skill, scripts))
    matches.sort(key=lambda item: (-item[0], item[1].name))
    return [{'name': skill.name, 'summary': skill.description[:300], 'scripts': scripts[:8],
             'load_with': f"load_skill('{skill.name}')", 'workflow_step': False}
            for _, skill, scripts in matches[:3]]


def _score(query: str, terms: list[str], spec: Any) -> int:
    name = spec.name.lower()
    label = (spec.label or "").lower()
    summary = (spec.summary or "").lower()
    family = [f.lower() for f in spec.family]
    params = [p.lower() for p in spec.param_defs]
    score = 1000 if query == name else 0
    for t in terms:
        if t == name:
            score += 100
        elif t in name:
            score += 40
        if t in label:
            score += 20
        if any(t in f for f in family):
            score += 15
        if t in summary:
            score += 10
        if any(t in p for p in params):
            score += 5
    return score


def _registry_view_for_find(ws_root: Path | str) -> registry.RegistryView:
    return registry.draft_view(ws_root)


def _search(view: registry.RegistryView, locate: registry.Locator, *, query: str,
            family: str, input_extension: str,
            response_format: str = "concise") -> tuple[list[dict[str, Any]], int]:
    """(top hits, how many matched). Sync — availability probes the filesystem."""
    fam = family.strip().lower()
    ext = input_extension.strip().lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    q = query.strip().lower()
    terms = q.split()
    candidates: list[tuple[int, Any]] = []
    for name in sorted(view.tools):
        spec = view.tools[name]
        if fam and fam not in (f.lower() for f in spec.family):
            continue
        if ext and ext not in _extensions(spec):
            continue
        score = _score(q, terms, spec) if terms else 0
        if terms and not score:
            continue
        candidates.append((score, spec))
    # All three availability states (available, unverified, and unavailable) are
    # listed as candidates; `available`, `state`, and `unavailable_reason` tell
    # whether a tool can run here.
    hits: list[tuple[int, dict[str, Any]]] = [
        (score, tool_catalog.describe(spec, locate)) for score, spec in candidates
    ]
    hits.sort(key=lambda h: (-h[0], not h[1]["available"], h[1]["name"]))
    return ([_search_hit(d, view.tools[d["name"]], response_format) for _, d in hits[:SEARCH_LIMIT]], len(hits))


def _search_hit(d: dict[str, Any], spec: Any, response_format: str = "concise") -> dict[str, Any]:
    """Project one search hit according to response_format."""
    if response_format == "concise":
        hit: dict[str, Any] = {k: d[k] for k in _CONCISE_SEARCH_FIELDS}
    else:
        hit = {
            **{k: d[k] for k in _SEARCH_FIELDS},
            "verification": pack_verification.unassessed(
                d["name"], tool_catalog._verification_root(spec)),
            **_knowledge(d["name"]),
        }
    if d.get("origin") == "workspace":
        hit["origin"] = "workspace"
        hit["draft_note"] = _DRAFT_NOTE
    return hit


def _format_tool_detail(
    detail: dict[str, Any], tool: str, response_format: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project one described tool payload for concise or detailed response_format."""
    is_draft = detail.get("origin") == "workspace"
    extra: dict[str, Any] = {"message": _DRAFT_MESSAGE} if is_draft else {}
    if response_format == "concise":
        payload: dict[str, Any] = {k: detail.get(k) for k in _CONCISE_DESCRIBE_FIELDS}
        if is_draft:
            payload["origin"] = "workspace"
            payload["draft_note"] = _DRAFT_NOTE
        if unmapped_count := int(detail.get("unmapped_native_options_count") or 0):
            hint = (
                f"{unmapped_count} native options are not mapped; "
                f"call find_tools(op='describe', tool={tool!r}, response_format='detailed') to list them."
            )
            extra["message"] = f"{extra['message']}；{hint}" if "message" in extra else hint
        return payload, extra
    full = {**detail, **_knowledge(tool)}
    if is_draft:
        full["draft_note"] = _DRAFT_NOTE
    return full, extra


def _filtered_out(view: registry.RegistryView, *, query: str, family: str,
                  input_extension: str) -> list[str]:
    """Names that match the query words but were dropped by family / input_extension.

    "Filtered out" must not read as "does not exist": a tool's input extension is
    what it reads, not what the user's raw data is, so an extension filter can
    hide exactly the tool the query named.
    """
    fam = family.strip().lower()
    ext = input_extension.strip().lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    if not (fam or ext):
        return []
    q = query.strip().lower()
    terms = q.split()
    if not terms:
        return []
    out = []
    for name in sorted(view.tools):
        spec = view.tools[name]
        hidden = ((fam and fam not in (f.lower() for f in spec.family))
                  or (ext and ext not in _extensions(spec)))
        if hidden and _score(q, terms, spec):
            out.append(name)
    return out


async def _mcp_catalogue(*, query: str, server: str) -> str:
    """Servers and their exposed tools. Same ``SEARCH_LIMIT`` as the rest.

    A server that failed to load is listed with its reason. "Malformed" must
    never read as "not there" — the same rule the toolpack registry follows
    (``service/registry.py:60-61``).
    """
    from topdown_agent.agent.mcp import hub as mcp_hub

    hub = mcp_hub.get_hub()
    await hub.ensure_loaded()
    view = hub.view()

    servers = [s for s in view["servers"] if not server or s["name"] == server]
    tools = [t for t in view["tools"] if not server or t["server"] == server]
    terms = query.strip().lower().split()
    if terms:
        tools = [
            t for t in tools
            if all(term in f"{t['server']} {t['name']} {t['summary']}".lower()
                   for term in terms)
        ]
    total = len(tools)
    data = {"servers": servers, "tools": tools[:SEARCH_LIMIT], "total": total}
    if not servers:
        message = "没有配置任何 MCP 服务器；需要用户在设置的扩展分区里添加"
    elif total:
        message = f"匹配 {total} 个 MCP 工具，列出前 {min(total, SEARCH_LIMIT)} 个"
    else:
        message = "这些服务器上没有匹配的工具；换个关键词，或去掉 server 过滤"
    return _json(_make_envelope(ok=True, kind="mcp_catalogue", data=data, message=message))


async def _mcp_describe(tool: str) -> str:
    """One MCP tool's input schema, exactly as its server declares it."""
    from topdown_agent.agent.mcp import hub as mcp_hub

    server_name, _, tool_name = tool.partition(".")
    hub = mcp_hub.get_hub()
    await hub.ensure_loaded()
    schema = hub.schema_of(server_name, tool_name)
    if schema is None:
        return tool_error("UNKNOWN_TOOL", f"MCP 服务器 '{server_name}' 上没有暴露名为 '{tool_name}' 的工具。",
                          "先用 op='mcp' 看有哪些。", field="tool")
    risk = next((t["risk"] for t in hub.view()["tools"]
                 if t["server"] == server_name and t["name"] == tool_name), None)
    return _json(_make_envelope(
        ok=True, kind="mcp_tool_detail",
        data={"server": server_name, "name": tool_name,
              "input_schema": schema, "risk": risk}))


#: Thread key -> normalized queries that came back empty (until one finds something).
_EMPTY_SEARCHES: "OrderedDict[str, set[str]]" = OrderedDict()
_EMPTY_SEARCHES_THREADS = 256
_EMPTY_SEARCHES_QUERIES = 32


def _search_key(config: Any) -> str:
    cfg = (config or {}).get("configurable") or {}
    return f"{cfg.get('thread_id') or ''}\x00{cfg.get('skill_scope') or ''}"


def _empty_search_message(config: Any, *, filtered: bool, query: str = "") -> str:
    """Final-style wording for a search with no hit: rewording the query cannot change it.

    ``filtered``: the result can still change without a new registration (tools left out only by
    the family / input_extension filter, or a pack that failed to load and may be repaired), so
    the older wording stands."""
    if filtered:
        return "没有匹配的工具；换个关键词，或去掉 family / input_extension 过滤"
    key = _search_key(config)
    seen = _EMPTY_SEARCHES.setdefault(key, set())
    # The same need worded with other case or spacing is a repeat; a different need is not.
    normalized = " ".join(sorted(query.casefold().split()))
    repeated = normalized in seen
    if len(seen) < _EMPTY_SEARCHES_QUERIES:
        seen.add(normalized)
    _EMPTY_SEARCHES.move_to_end(key)
    while len(_EMPTY_SEARCHES) > _EMPTY_SEARCHES_THREADS:
        _EMPTY_SEARCHES.popitem(last=False)
    if repeated:
        return "仍无匹配的已注册工具，此前已搜过且为空；不要再搜。"
    return ("当前没有已注册的工具匹配该查询，换说法重搜不会改变结果。"
            "先核对已有工具和相关技能脚本，仍有缺口时只为缺口编写代码。")


async def _templates_envelope(adapter: Any, *, query: str, input_extension: str, config: RunnableConfig) -> str:
    # User templates need a workspace to be read and checked against; an adapter with none lists official ones only.
    ws = await _resolve_workspace(adapter, config) if getattr(adapter, "_workspace_root", None) is not None else None
    view = await bounded_walk.to_thread(_registry_view_for_find, ws.root) if ws else None
    official_items = await asyncio.to_thread(
        adapter.list_workflow_templates,
        raw_type=input_extension or None, origin=None,
        name_contains=query or None, match_any_word=True,
    )
    user_items = [] if ws is None or view is None else await asyncio.to_thread(
        _user_workflow_templates, ws.root, view.tools, query=query, input_extension=input_extension,
    )
    items = [*user_items, *official_items]
    message = f"found {len(items)} workflow template(s)"
    if (not items and query) or (not query and not input_extension):
        official = await asyncio.to_thread(adapter.list_workflow_templates, origin="official")
        ids = [t["id"] for t in official]
        message = (("没有匹配的模板" if query else "未给查询词")
                   + f"；以下是全部 {len(ids)} 个官方模板的 id（未做匹配）。"
                   "用 query=<其中一个 id> 再查一次，得到该模板的完整说明；"
                   "也可换几个更具体的英文词再查")
        data: dict[str, Any] = {"count": len(ids), "template_ids": ids}
        if user_items:
            data["user_templates"] = [_compact_template(t) for t in user_items[:_TEMPLATE_COMPACT_ROWS]]
        return _json(_make_envelope(ok=True, kind="list", message=message, data=data))
    total = len(items)
    if total > _TEMPLATE_FULL_ROWS:
        items = [_compact_template(t) for t in items[:_TEMPLATE_COMPACT_ROWS]]
        message += "；条目较多，只给摘要；用 query=<模板 id> 再查一次得到完整说明"
        if total > len(items):
            message += f"；{'按匹配度' if query else ''}只列前 {len(items)} 个，换更具体的词可缩小范围"
    return _json(_make_envelope(ok=True, kind="list", message=message, data={"count": total, "templates": items}))


def build_find_tools(adapter: Any) -> list[BaseTool]:
    """Build the `find_tools` meta tool."""

    async def find_tools(
        op: str = "search",
        query: str = "",
        family: str = "",
        input_extension: str = "",
        tool: str = "",
        server: str = "",
        response_format: str = "concise",
        config: RunnableConfig = None,
    ) -> str:
        try:
            if op == "mcp":
                env = await _mcp_catalogue(query=query, server=server)
            elif op == "describe" and tool == "convert_library":
                from topdown_agent.agent.tools.library import ConvertLibrarySchema
                from topdown_agent.service.input_formats import CONVERSION_CALL
                env = _json(_make_envelope(ok=True, kind="agent_tool_detail", data={
                    "name": "convert_library", "call": CONVERSION_CALL,
                    "workflow_step": False, "input_schema": ConvertLibrarySchema.model_json_schema(),
                    "description": "Flat Parquet transitions to TSV; background progress, disk-backed counts, explicit units and resume. engine_read_verified=false; set the workflow library_path to the TSV and validate engine input through run_workflow"}))
            elif op == "describe" and "." in tool:
                env = await _mcp_describe(tool)
            elif op == "templates":
                env = await _templates_envelope(
                    adapter, query=query, input_extension=input_extension, config=config,
                )
            elif op in ("search", "describe"):
                ws = await _resolve_workspace(adapter, config)
                view = await bounded_walk.to_thread(_registry_view_for_find, ws.root)
                locate = _locator(adapter)
                if op == "describe":
                    spec = view.tools.get(tool) if tool else None
                    if spec is None and tool in view.disabled:
                        # Switched off in settings, not unknown: say so, so the
                        # agent asks the user to switch it back on instead of guessing.
                        env = tool_error("TOOL_DISABLED", tool_settings.disabled_message(view.disabled[tool]) + "。",
                                         "需要用户在设置的工具管理里重新启用；在那之前换别的工具。", field="tool")
                    elif spec is None and tool in view.invalid:
                        env = tool_error("TOOL_INVALID", f"工具 '{tool}' 未通过声明校验：{view.invalid[tool]}",
                                         "Fix the declaration problem named in the message, or pick another tool.",
                                         field="tool", data={"name": tool, "reason": view.invalid[tool]})
                    elif spec is None:
                        env = tool_error("UNKNOWN_TOOL",
                                         f"未知工具 '{tool}'。" if tool else "describe 需要 tool（工具名）。",
                                         "先用 op='search' 找到工具名再 describe。", field="tool")
                    else:
                        detail = await bounded_walk.to_thread(tool_catalog.detail, spec, locate)
                        payload, extra_kw = await asyncio.to_thread(
                            _format_tool_detail, detail, tool, response_format,
                        )
                        vp = await asyncio.to_thread(_describe_verified_presets, tool, ws.root, view.tools)
                        if vp:
                            payload["verified_presets"] = vp
                        env = _json(_make_envelope(ok=True, kind="tool_detail", data=payload, **extra_kw))
                else:
                    tools, total = await bounded_walk.to_thread(
                        _search, view, locate, query=query, family=family,
                        input_extension=input_extension, response_format=response_format,
                    )
                    data: dict[str, Any] = {"tools": tools, "total": total}
                    related_skills = await asyncio.to_thread(_related_skill_scripts, query)
                    if related_skills:
                        data["related_skills"] = related_skills
                    if any(term in query.casefold() for term in ("convert", "parquet", "library", "谱库", "转换")):
                        from topdown_agent.service.input_formats import CONVERSION_CALL
                        data["agent_utilities"] = [{"name": "convert_library", "call": CONVERSION_CALL,
                                                    "workflow_step": False}]
                    if view.invalid:
                        # A pack that failed to load must not read as absent.
                        data["invalid"] = [{"name": n, "reason": r}
                                           for n, r in sorted(view.invalid.items())]
                    hidden = _filtered_out(view, query=query, family=family,
                                           input_extension=input_extension)
                    message = (f"匹配 {total} 个，列出前 {len(tools)} 个" if total
                               else _empty_search_message(
                                   config, filtered=bool(hidden or view.invalid), query=query))
                    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
                    named_invalid = next((name for name in view.invalid
                                          if name.casefold() == query.strip().casefold()), None)
                    invalid_root = view.invalid_roots.get(named_invalid) if named_invalid else None
                    if (not total and invalid_root and thread_id
                            and await asyncio.to_thread(is_within, ws.root / toolpacks.WORKSPACE_SUBDIR, invalid_root)):
                        from topdown_agent.agent import goal
                        if await asyncio.to_thread(goal.is_demo, thread_id):
                            message = "匹配的工具包未通过装载；查看 data.invalid 的原因，修复声明后再搜索。"
                    if total:
                        _EMPTY_SEARCHES.pop(_search_key(config), None)
                    matching_templates: list[dict[str, Any]] = []
                    ext_hidden: list[str] = []
                    if hidden:
                        data["filtered_out"] = hidden
                        message += (f"；另有 {len(hidden)} 个名称/关键词匹配的工具因 family / "
                                    f"input_extension 过滤条件未列出：{'、'.join(hidden)}。"
                                    "「被过滤」不等于「不存在」，去掉过滤条件再查一次")
                        without_ext = (
                            set(_filtered_out(view, query=query, family=family, input_extension=""))
                            if input_extension.strip() else set()
                        )
                        ext_hidden = [name for name in hidden if name not in without_ext]
                        if input_extension.strip() and ext_hidden:
                            matching_templates = await _matching_workflow_templates(
                                adapter,
                                query=query,
                                input_extension=input_extension,
                                family=family,
                                view=view,
                                ext_hidden=ext_hidden,
                            )
                    reachable: list[dict[str, Any]] = []
                    if query.strip() and (tools or ext_hidden):
                        matching_templates, reachable = await _route_templates(
                            adapter, shown=[t["name"] for t in tools],
                            ext_hidden=ext_hidden if input_extension.strip() else [],
                            input_extension=input_extension, family=family, view=view,
                            base=matching_templates)
                    if reachable:
                        data["reachable_via"] = reachable
                        message += "；因输入类型被过滤的工具可经官方模板的前置步骤到达：" + "；".join(
                            f"{r['tool']} ← {r['template']}（前置步骤 {' → '.join(r['prerequisite_steps']) or '无'}）"
                            for r in reachable)
                    if matching_templates:
                        data["matching_templates"] = matching_templates
                        tpl_ids = ", ".join(t["id"] for t in matching_templates)
                        message += (
                            f"；匹配的官方多步工作流模板 (matching official workflow templates): "
                            f"{tpl_ids}，可用 `edit_workflow(ops=[{{\"op\": \"load_template\", "
                            "\"template_id\": ...}}])` 加载完整管线 "
                            "(load_template via edit_workflow)"
                        )
                    if related_skills:
                        message += "；另有相关技能脚本候选，先加载技能核对适用性和依赖"
                    if any(t.get("origin") == "workspace" for t in tools):
                        message += f"；{_DRAFT_MESSAGE}"
                    env = _json(_make_envelope(
                        ok=True, kind="tool_search", data=data, message=message,
                    ))
            else:
                env = tool_error("INVALID_ARGUMENT", f"未知 op：{op}（应为 search/describe/templates/mcp）",
                                 "Set op to one of search/describe/templates/mcp.", field="op")
        except Exception as exc:
            env = exception_to_error(exc, "find_tools", {"tool": tool, "query": query})
        return env

    return [
        StableStructuredTool.from_function(
            coroutine=find_tools,
            name="find_tools",
            description=(
                "只读查工具目录、模板与 MCP（不改流程/不运行）。"
                "\n- search：返前 8 候选；available/verified 全 true 可用，missing/broken 不可用（须写出该程序的名称、不要只写「该程序」），verified=false 未见可执行体；"
                "这个结论就是环境检查的结果，不要到文件系统里查找，也勿写安装路径或请用户提供机器上的路径；没有查过的工具勿说缺失；缺失或采集方式只向用户确认一次，不再重复确认。"
                "\n- describe（+tool）：参数 schema 与输入输出。"
                "\n- templates：现成模板（优先 edit_workflow load_template）。"
                "\n- mcp：外部 MCP 工具（经 mcp_call 调用）。"
            ),
            args_schema=FindToolsSchema,
        )
    ]

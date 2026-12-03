"""L1/L2 compaction pure helpers (Spec A §4-§5).

Stateless functions composed by the ``compact`` graph node in graph.py. Kept
free of LangGraph/adapter coupling so they unit-test in isolation. Archive
lookups only read the filesystem; the node owns the LLM call and writes.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from topdown_agent.agent import continuation, goal, run_wake
from topdown_agent.agent.compaction_config import (
    ARTIFACT_LEDGER_MAX,
    BYPASS_WINDOW_SAFE_RATIO,
    L2_COOLDOWN_BYPASS_MAX,
    L2_FAILURE_COOLDOWN_S,
    L2_OVERFLOW_MAX_RETRIES,
    MASK_ARGS_KEEP_CHARS,
    MASK_ARGS_MIN_CHARS,
    MASK_RESULT_MIN_CHARS,
    READ_LEDGER_DIRS_MAX,
    READ_LEDGER_FILES_MAX,
    READ_LEDGER_RANGES_PER_FILE,
    READ_LEDGER_SKILLS_MAX,
    SUMMARY_TARGET_MAX_RATIO,
    TAIL_TARGET_MAX_RATIO,
    USER_VERBATIM_TARGET_MAX_RATIO,
)
from topdown_agent.agent.tool_result import Outcome, outcome
from topdown_agent.agent.tool_result_storage import _safe_id, is_handle, reads_tool_results, results_dir
from topdown_agent.agent.turn_block import (
    is_platform_context,
    mask_platform_context,
    strip_thinking_from_messages,
    thinking_strip_end,
)
from topdown_agent.config.settings import CompactionSettings, studio_compaction_settings
from topdown_agent.obs.usage import read_usage

_log = logging.getLogger(__name__)


def split_tail(
    messages: list[BaseMessage], *,
    tail_tokens: int,
    min_messages: int,
    token_counter: Callable[[list[BaseMessage]], int],
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """Split into (head, tail). The tail is the MORE protective of:
    the last ``min_messages``, or a suffix whose tokens reach ``tail_tokens``.
    Taking the union (smaller cut index) keeps whichever protects more.
    """
    n = len(messages)
    if n == 0:
        return [], []
    cut_by_count = max(0, n - min_messages)
    acc = 0
    cut_by_tokens = 0  # sentinel: 0 means "total fits; protect all"
    for i in range(n - 1, -1, -1):
        acc += token_counter([messages[i]])
        if acc >= tail_tokens:
            cut_by_tokens = i
            break
    cut = min(cut_by_count, cut_by_tokens)
    return messages[:cut], messages[cut:]


def align_to_turn_boundary(messages: list[BaseMessage], cut: int) -> int:
    """Move ``cut`` earlier so ``messages[cut:]`` doesn't start with a
    ToolMessage (which would orphan it from its parent AIMessage in the head).
    Guarantees the tail begins at a clean turn boundary (Spec A §8.1).
    """
    while cut > 0 and isinstance(messages[cut], ToolMessage):
        cut -= 1
    return cut


def is_notice(m: BaseMessage) -> bool:
    """A HumanMessage the system wrote — a goal continuation, a run-end
    notice (D152), or a task continuation — not something the user said."""
    return isinstance(m, HumanMessage) and (
        run_wake.is_notice(m) or goal.is_notice(m) or continuation.is_notice(m)
    )


def is_user_message(m: BaseMessage) -> bool:
    return (
        isinstance(m, HumanMessage)
        and not is_notice(m)
        and not is_platform_context(m)
        and "skill_invocation" not in (m.additional_kwargs or {})
    )


def user_messages_within_budget(
    messages: list[BaseMessage], *, budget_tokens: int,
    token_counter: Callable[[list[BaseMessage]], int],
) -> set[int]:
    """Indices of the user-written messages kept verbatim through an L2
    summary: newest first until ``budget_tokens`` is spent (Codex keeps the
    user's messages the same way). The newest one is always kept."""
    out: set[int] = set()
    spent = 0
    for i in range(len(messages) - 1, -1, -1):
        if not is_user_message(messages[i]):
            continue
        cost = token_counter([messages[i]])
        if out and spent + cost > budget_tokens:
            break
        out.add(i)
        spent += cost
    return out


# describe_tool returns a tool's *static* param schema — session-stable, so
# deduping repeated inspects of the same tool (keep latest) is safe. NOT
# get_node_params: that reads *live* canvas node params which mutate between
# calls, so a "[内容同前次读取]" collapse would be wrong (stale) and a re-fetch
# is the correct behaviour anyway.
_READ_TOOLS = frozenset({"read_file", "find_tools"})
_DEDUP_PLACEHOLDER = "[内容同前次读取]"


def _read_target(args: dict) -> str | None:
    """The thing a read tool read: file_path (read_file) or tool
    (find_tools describing one)."""
    return args.get("file_path") or args.get("id") or args.get("tool")


def _tool_call_args_by_id(messages: list[BaseMessage]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                out[tc["id"]] = tc.get("args") or {}
    return out


_PLAN_TOOLS = frozenset({"update_plan"})
_SKILL_TOOLS = frozenset({"load_skill"})
_PATH_ARGS = ("file_path", "path", "output_path", "target_path")


def _first_line(text: str, limit: int = 200) -> str:
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[:limit] + "…"


def _mask_arg(value, path: str | None):
    """A tool-call argument too long to keep: its opening, and where the
    content lives when the call wrote a file."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= MASK_ARGS_MIN_CHARS:
        return value
    where = f"；内容在 {path}" if path else ""
    return f"{text[:MASK_ARGS_KEEP_CHARS]}…[参数已压缩，原 {len(text)} 字符{where}]"


def _mask_ai(m: AIMessage) -> AIMessage:
    if not m.tool_calls:
        return m
    calls = []
    changed = False
    for tc in m.tool_calls:
        args = tc.get("args") or {}
        path = next((args[k] for k in _PATH_ARGS if isinstance(args.get(k), str)), None)
        new_args = {k: (v if k in _PATH_ARGS else _mask_arg(v, path)) for k, v in args.items()}
        changed = changed or new_args != args
        calls.append({**tc, "args": new_args})
    if not changed:
        return m
    return AIMessage(content=m.content, tool_calls=calls, id=m.id)


def _mask_tool(m: ToolMessage, *, args: dict, superseded: bool,
               archive: Path | None, thread_id: str | None) -> ToolMessage:
    content = m.content if isinstance(m.content, str) else str(m.content)
    name = m.name or "tool"

    def stub(text: str) -> ToolMessage:
        return ToolMessage(content=text, tool_call_id=m.tool_call_id, name=m.name,
                           id=m.id, status=getattr(m, "status", "success"))

    if is_handle(content):
        return m                                        # already a small pointer
    if superseded and name in _READ_TOOLS:
        return stub(_DEDUP_PLACEHOLDER)
    if superseded and name in _PLAN_TOOLS:
        return stub("[已压缩] 旧版计划，已被之后的计划取代。")
    if name in _SKILL_TOOLS:
        skill = args.get("name") or args.get("skill") or ""
        return stub(f"[已压缩] 曾在此加载技能{('「' + skill + '」') if skill else ''}；"
                    "摘要已保留要点则无需重载；仅在需要的具体步骤缺失时用 reload=true。")
    if len(content) <= MASK_RESULT_MIN_CHARS:
        return m
    if getattr(m, "status", None) == "error":
        return stub(f"[已压缩 {name} 失败，原 {len(content)} 字符] {content[:MASK_RESULT_MIN_CHARS]}…")
    if archive is not None and reads_tool_results(name, args, thread_id=thread_id):
        recover = f"对原 {archive.as_posix()}/ 纯文本按条件查询或缩小读取范围；未生成新句柄"
    elif name == "find_tools":
        tgt = args.get("tool") or ""
        recover = (f"重新调用 find_tools(op='describe', tool='{tgt}') 获取该工具参数 schema"
                   if tgt else "重新调用 find_tools 获取工具信息")
    elif archive is not None:
        path = archive / f"{_safe_id(m.tool_call_id)}.txt"
        recover = (f"原文在 {path.as_posix()}（纯文本，需要具体数值时按条件查询，不逐页通读）；"
                   "文件不在则重新运行")
    else:
        recover = "需要原文时重新运行"
    return stub(f"[已压缩 {name}，原 {len(content)} 字符] {_first_line(content)} —— {recover}")


def _mask_entry(
    m: BaseMessage, *, args: dict, superseded: bool, archive: Path | None, thread_id: str | None,
) -> BaseMessage:
    if is_platform_context(m):
        return mask_platform_context(m)
    if isinstance(m, AIMessage):
        return _mask_ai(m)
    if isinstance(m, ToolMessage):
        return _mask_tool(m, args=args, superseded=superseded, archive=archive, thread_id=thread_id)
    return m


def mask_span(span: list[BaseMessage], *, all_messages: list[BaseMessage],
              workspace_root: str | Path | None = None, thread_id: str | None = None) -> list[BaseMessage]:
    """Checkpoint masking over a closed span of history (design §3.2)."""
    workspace = workspace_root or "."
    archive = results_dir(workspace, thread_id).relative_to(workspace) if thread_id else None
    args_by_id = _tool_call_args_by_id(span)
    current_notice = next((m.id for m in reversed(all_messages) if is_notice(m)), None)
    latest_read: dict[str, int] = {}
    latest_plan = -1
    for i, m in enumerate(span):
        if isinstance(m, ToolMessage) and m.name in _READ_TOOLS:
            if (tgt := _read_target(args_by_id.get(m.tool_call_id, {}))) is not None:
                latest_read[tgt] = i
        elif isinstance(m, ToolMessage) and m.name in _PLAN_TOOLS:
            latest_plan = i
    out: list[BaseMessage] = []
    for i, m in enumerate(span):
        if is_notice(m) and m.id != current_notice:
            continue
        args = args_by_id.get(m.tool_call_id, {}) if isinstance(m, ToolMessage) else {}
        superseded = isinstance(m, ToolMessage) and (
            (m.name in _READ_TOOLS and (tgt := _read_target(args)) is not None and latest_read.get(tgt) != i)
            or (m.name in _PLAN_TOOLS and i != latest_plan)
        )
        out.append(_mask_entry(m, args=args, superseded=superseded, archive=archive, thread_id=thread_id))
    return out


_LEDGER_TOOLS = {
    "write_file": ("file_path",), "edit_file": ("file_path",),
    "create_artifact": ("title", "path"), "edit_artifact": ("artifact_id",),
    "run_workflow": ("workflow_id", "name"), "edit_workflow": ("workflow_id", "name"),
}


def extract_artifacts(span: list[BaseMessage]) -> list[str]:
    """What a span of history made: files written, reports created or edited,
    workflows run — read from the tool calls, not from a model (design §3.4)."""
    out: list[str] = []
    for m in span:
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls or []:
            keys = _LEDGER_TOOLS.get(tc.get("name") or "")
            if not keys:
                continue
            args = tc.get("args") or {}
            what = next((str(args[k]) for k in keys if args.get(k)), "")
            if what:
                out.append(f"{tc['name']}: {what[:200]}")
    return out


def merge_ledger(ledger: list[str], new: list[str]) -> list[str]:
    """Newest last, each entry once, at most ARTIFACT_LEDGER_MAX."""
    merged = [e for e in ledger if e not in set(new)] + list(dict.fromkeys(new))
    return merged[-ARTIFACT_LEDGER_MAX:]


_READ_NOTHING = re.compile(
    r"This is .{1,40} data, not a UTF-8 text file|This file contains binary"
    r"|\[empty file, or no content at this offset\]")


def _call_failed(m: ToolMessage | None) -> bool:
    if m is None or outcome(m) is Outcome.FAILED:
        return True
    # read_file answers without reading anything: binary/non-text data, or
    # nothing at the offset asked for.
    return m.name == "read_file" and bool(_READ_NOTHING.match(str(m.content)))


def _read_range(args: dict) -> str:
    offset = args.get("offset")
    limit = args.get("limit")
    start = offset if isinstance(offset, int) and offset > 1 else 1
    if isinstance(limit, int) and limit > 0 and (start > 1 or "limit" in args):
        return f"第 {start}–{start + limit - 1} 行"
    return f"第 {start} 行起"


def _invoked_skill_name(m: BaseMessage) -> str | None:
    if not isinstance(m, HumanMessage):
        return None
    invoked = (m.additional_kwargs or {}).get("skill_invocation")
    return invoked[:80] if isinstance(invoked, str) and invoked else None


def _record_ai_reads(
    m: AIMessage,
    results: dict[str, ToolMessage],
    dirs: list[str],
    files: list[list],
    skills: list[str],
) -> None:
    for tc in m.tool_calls or []:
        name, args = tc.get("name") or "", tc.get("args") or {}
        if name not in ("list_directory", "read_file", "load_skill") or _call_failed(results.get(tc.get("id"))):
            continue
        if name == "list_directory":
            dirs.append(str(args.get("dir_path") or ".")[:200])
        elif name == "read_file" and args.get("file_path"):
            files.append([str(args["file_path"])[:200], [_read_range(args)]])
        elif name == "load_skill" and args.get("name"):
            skills.append(str(args["name"])[:80])


def extract_reads(span: list[BaseMessage]) -> dict[str, list]:
    """What a span of history read, from its successful calls: directories
    listed, files read with the line range asked for, skills loaded."""
    results = {m.tool_call_id: m for m in span if isinstance(m, ToolMessage)}
    dirs: list[str] = []
    files: list[list] = []
    skills: list[str] = []
    for m in span:
        if (skill := _invoked_skill_name(m)) is not None:
            skills.append(skill)
        elif isinstance(m, AIMessage):
            _record_ai_reads(m, results, dirs, files, skills)
    return {"dirs": dirs, "files": files, "skills": skills}


def _newest_once(old: list[str], new: list[str], cap: int) -> list[str]:
    merged = [e for e in old if e not in set(new)] + list(dict.fromkeys(new))
    return merged[-cap:]


def merge_read_ledger(ledger: dict | None, new: dict) -> dict:
    """Newest last, each directory, file and skill once; a file keeps its
    latest few line ranges. Each kind is capped (READ_LEDGER_*_MAX)."""
    ledger = ledger if isinstance(ledger, dict) else {}
    files: dict[str, list[str]] = {}
    for path, ranges in list(ledger.get("files") or []) + list(new.get("files") or []):
        prior = [r for r in files.pop(path, []) if r not in ranges]
        files[path] = (prior + list(ranges))[-READ_LEDGER_RANGES_PER_FILE:]
    return {
        "dirs": _newest_once(list(ledger.get("dirs") or []), list(new.get("dirs") or []),
                             READ_LEDGER_DIRS_MAX),
        "files": [[p, r] for p, r in files.items()][-READ_LEDGER_FILES_MAX:],
        "skills": _newest_once(list(ledger.get("skills") or []), list(new.get("skills") or []),
                               READ_LEDGER_SKILLS_MAX),
    }


def _first_mask_edit_index(raw_head: list[BaseMessage], masked_head: list[BaseMessage]) -> int | None:
    """Return the first index in ``masked_head`` at or after any removal or replacement."""
    j = 0
    for i, masked in enumerate(masked_head):
        if j >= len(raw_head) or masked is not raw_head[j]:
            return i
        j += 1
    return len(masked_head) if j < len(raw_head) else None


def build_view(messages: list[BaseMessage], context: dict | None, *,
               workspace_root: str | Path | None = None, thread_id: str | None = None) -> list[BaseMessage]:
    """The history the model sees: summarized messages removed, masked span collapsed, rest verbatim."""
    ctx = context or {}
    rs = ctx.get("running_summary")
    covered = set(rs.get("summarized_ids") or []) if isinstance(rs, dict) else set()
    live = [m for m in messages if getattr(m, "id", None) not in covered]
    summarized_any = len(live) < len(messages)
    cp = ctx.get("compaction") or {}
    boundary = cp.get("masked_until")
    idx = next((i for i, m in enumerate(live) if getattr(m, "id", None) == boundary), -1) if boundary else -1
    if idx < 0:
        end = thinking_strip_end(live, None, cp, covered)
        return strip_thinking_from_messages(live, end_index=end) if summarized_any else live
    live_head = live[:idx + 1]
    head = mask_span(live_head, all_messages=messages, workspace_root=workspace_root, thread_id=thread_id)
    combined = head + live[idx + 1:]
    first_edit = 0 if summarized_any else _first_mask_edit_index(live_head, head)
    if first_edit is None:
        return combined
    end = thinking_strip_end(combined, len(head), cp, covered)
    return strip_thinking_from_messages(combined, start_index=first_edit, end_index=end)


def read_summary_state(state: dict) -> tuple[str | None, set[str]]:
    """Read (summary_text, already-summarized message ids) from state.context,
    tolerating the new dict shape, the legacy langmem RunningSummary object,
    and absence (Spec A §11 migration).
    """
    ctx = state.get("context") or {}
    rs = ctx.get("running_summary") if isinstance(ctx, dict) else None
    if rs is None:
        return None, set()
    if isinstance(rs, dict):
        text = rs.get("summary")
        return (text if isinstance(text, str) and text.strip() else None,
                set(rs.get("summarized_ids") or []))
    text = getattr(rs, "summary", None)  # legacy langmem RunningSummary
    return (text if isinstance(text, str) and text.strip() else None), set()


def measure_prompt_tokens(
    state: dict,
    llm_view: list[BaseMessage], *,
    tree_yaml: str | None,
    token_counter: Callable[[list[BaseMessage]], int],
) -> int:
    """Count tokens for the dominant prompt blocks (Spec A §7.1):
    SYSTEM_PROMPT + tool-knowledge cards + messages (llm_view) + tree_yaml +
    running summary. A few volatile blocks added by the reason node
    (canvas_summary, recent_user_ops, workspace listing, session-jobs,
    L3 injected_blocks) are NOT included — this is a deliberate conservative
    under-count. The unmeasured blocks are small relative to the 1M window, so
    L2 triggers slightly later than the exact threshold, which is fine.
    Imported lazily to avoid a prompts↔compaction import cycle.
    """
    from topdown_agent.agent.prompts import build_prompt_messages
    prompt_msgs = build_prompt_messages(state, llm_view, tree_yaml=tree_yaml)
    return token_counter(prompt_msgs)


def usage_prompt_tokens(message: BaseMessage) -> int:
    """What the model actually read for the call that produced *message*:
    ``usage_metadata.input_tokens`` including cache reads/writes (DEC-189).
    LangChain's ``input_tokens`` is already the total for every provider we
    use; if one reports it net of cache (input smaller than the cache parts),
    the cache parts are added back. 0 when the message carries no usage."""
    if not isinstance(message, AIMessage):
        return 0
    usage = read_usage(message)
    inp = int(usage.input_tokens)
    cache = int(usage.cache_read_tokens) + int(usage.cache_write_tokens)
    return inp if inp >= cache else inp + cache


def tool_schema_tokens(tools: list) -> int:
    """Approximate tokens of the tool definitions sent with every call — the
    part of the prompt ``measure_prompt_tokens`` cannot see (~4 chars/token)."""
    if not tools:
        return 0
    from langchain_core.utils.function_calling import convert_to_openai_tool
    try:
        text = json.dumps([convert_to_openai_tool(t) for t in tools], ensure_ascii=False)
    except Exception:  # noqa: BLE001 — a schema that will not serialize is not counted
        return 0
    return len(text) // 4


async def record_compacted_span(
    newly: list[BaseMessage],
    new_context: dict,
    *,
    rescue_hook: Callable | None,
    thread_id: str,
) -> None:
    """Run ``rescue_hook`` and update artifact/read ledgers before a span leaves the live view."""
    if not newly:
        return
    if rescue_hook is not None:
        try:
            await rescue_hook(newly, thread_id)
        except Exception as exc:  # noqa: BLE001  reason: rescue hook failure must not block compaction
            _log.warning("rescue_before_compact failed (non-fatal): %s", exc)
    new_context["artifact_ledger"] = merge_ledger(
        list(new_context.get("artifact_ledger") or []),
        extract_artifacts(newly),
    )
    new_context["read_ledger"] = merge_read_ledger(
        new_context.get("read_ledger"),
        extract_reads(newly),
    )


def compute_compaction_budgets(
    context_window: int | None,
    *,
    settings: CompactionSettings | None = None,
) -> dict[str, int]:
    """Derive compaction budgets from the declared model window and ``settings``.

    When ``context_window`` is unset or non-positive, falls back to
    ``settings.default_window_tokens`` using the same single formula. Sub-budgets
    are capped relative to ``target`` (tail <= 40%, user verbatim <= 60% so
    tail + user <= target, summary <= 25% of target), and ``bypass_tokens`` is
    clamped inside ``BYPASS_WINDOW_SAFE_RATIO`` (95%) of ``window`` so Stage 3
    cooldown bypass remains reachable before provider context overflow.
    """
    cfg = settings if settings is not None else studio_compaction_settings()
    window = context_window if context_window is not None and context_window > 0 else cfg.default_window_tokens
    trigger = int(window * cfg.trigger_ratio)
    if cfg.trigger_cap_tokens is not None:
        trigger = min(trigger, cfg.trigger_cap_tokens)
    trigger = max(1, trigger)
    target = max(1, min(trigger - 1, int(trigger * cfg.target_ratio))) if trigger > 1 else 1
    tail_cap = max(1, int(target * TAIL_TARGET_MAX_RATIO))
    user_cap = max(1, int(target * USER_VERBATIM_TARGET_MAX_RATIO))
    summary_cap = max(1, int(target * SUMMARY_TARGET_MAX_RATIO))
    safe_ceiling = (
        max(trigger + 1, min(window - 1, int(window * BYPASS_WINDOW_SAFE_RATIO)))
        if window > trigger + 1
        else trigger + 1
    )
    bypass = max(trigger + 1, min(int(trigger * cfg.bypass_ratio), safe_ceiling))
    return {
        "trigger_tokens": trigger,
        "target_tokens": target,
        "tail_tokens": min(cfg.tail_tokens, tail_cap),
        "user_budget_tokens": min(cfg.user_verbatim_tokens, user_cap),
        "max_summary_tokens": min(cfg.max_summary_tokens, summary_cap),
        "bypass_tokens": bypass,
    }


SUMMARY_TEMPLATE = """\
## 分析目标与意图        — 用户要解决什么、研究问题、成功判据（如锁 1% FDR）
## 约束与偏好            — 在用的数据集、工具/参数偏好、用户明确限制
## 进展与发现            — 试过什么、哪些 work/失败、关键参数洞察（叙事，非原始树）
## 关键决策              — 做了哪些选择及理由（选工具、调参策略、分支）
## 待办与下一步          — 未决任务、要回查的 active job、接下来做什么
## 关键上下文/坑         — 数据集怪癖、工具失败模式、环境问题
## 工件与关键数值        — 产出文件/报告的路径、关键参数值与结果数值（原样照抄，不改写）"""


def _render_dropped(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for m in messages:
        role = m.__class__.__name__.replace("Message", "")
        content = m.content if isinstance(m.content, str) else str(m.content)
        if isinstance(m, AIMessage) and m.tool_calls and not content:
            content = "(调用工具: " + ", ".join(
                tc["name"] for tc in m.tool_calls) + ")"
        lines.append(f"[{role}] {content}")
    return "\n".join(lines)


def build_l2_summary_messages(
    *, prev_summary: str | None,
    dropped_messages: list[BaseMessage],
    max_summary_tokens: int,
    verbatim_user_messages: list[BaseMessage] | None = None,
    omitted_older_count: int = 0,
) -> list[BaseMessage]:
    """Build the LLM prompt for one iterative summary update (Spec A §5.3).

    Feeds the previous structured summary + the messages about to be dropped;
    instructs the model to merge (not rewrite) under the same six-section
    template within ``max_summary_tokens``.

    ``verbatim_user_messages`` 是规则 1 保下来的用户原话：它们不会被丢弃，
    所以原样附在摘要之后给模型看懂当前意图，并明说不要摘进摘要（否则同一段
    话会在视图和摘要里各占一份）。为空时提示词与改动前逐字相同。
    """
    keep_note = (
        "\n- 【用户最近原话】那一段仍原样留在上下文里，只用来理解当前意图，不要摘进摘要。"
        if verbatim_user_messages else ""
    )
    system = SystemMessage(content=(
        "你在更新一份结构化的会话摘要。严格按下面七段模板输出（保留每个 ## 段标题）。\n\n"
        f"{SUMMARY_TEMPLATE}\n\n"
        "规则：\n"
        "- 保留已有信息，除非被新信息明确推翻；\n"
        "- 合并而非重写；\n"
        "- 保留已读技能名称及任务所需的要点、约束和步骤；\n"
        "- 只装对话推理叙事，不要重复实时的 pipeline 树或 job 状态（系统会另行注入）；\n"
        f"- 总量控制在约 {max_summary_tokens} tokens 内，超额时优先丢最旧的「进展」细节。"
        f"{keep_note}"
    ))
    prev_block = prev_summary or "（暂无已有摘要，请基于下面内容新建。）"
    keep_block = (
        "【用户最近原话（原样保留，勿摘进摘要）】\n"
        f"{_render_dropped(verbatim_user_messages)}\n\n"
        if verbatim_user_messages else ""
    )
    omitted_note = (
        f"（更早的 {omitted_older_count} 条因摘要请求超窗已被丢弃，"
        "本次摘要不覆盖它们。）\n"
        if omitted_older_count else ""
    )
    human = HumanMessage(content=(
        "【上一版摘要】\n"
        f"{prev_block}\n\n"
        f"{keep_block}"
        "【本次新增、即将被压缩掉的消息】\n"
        f"{omitted_note}"
        f"{_render_dropped(dropped_messages)}\n\n"
        "请输出更新后的七段摘要。"
    ))
    return [system, human]


# Per-thread L2 failure cooldown (monotonic deadline). Process-local: a fresh
# process starts with no cooldowns, which is fine — it's a rate limiter, not
# durable state.
_cooldown_until: dict[str, float] = {}
# 本轮冷却里已经强制压过几次（规则 3）。刻意不在 set_cooldown 里清零：那样
# 每失败一次就重新发一次额度，等于冷却形同虚设。只有冷却自然到期才回满。
_cooldown_bypassed: dict[str, int] = {}


def clear_cooldowns() -> None:
    """Reset all per-thread deadlines. Tests only — process-local, not persisted."""
    _cooldown_until.clear()
    _cooldown_bypassed.clear()


def set_cooldown(thread_id: str | None) -> None:
    _cooldown_until[str(thread_id or "")] = time.monotonic() + L2_FAILURE_COOLDOWN_S


def in_cooldown(thread_id: str | None) -> bool:
    key = str(thread_id or "")
    until = _cooldown_until.get(key)
    if until is None:
        return False
    if time.monotonic() >= until:
        _cooldown_until.pop(key, None)
        _cooldown_bypassed.pop(key, None)
        return False
    return True


def try_bypass_cooldown(thread_id: str | None) -> bool:
    """规则 3：冷却期内的一次强制压缩额度，领到了返回 True。

    冷却是为了不把挂掉的摘要模型打死，但 prompt 还在涨的时候死等 600 s 就会
    直接撞上下文窗口。每个冷却周期放行 ``L2_COOLDOWN_BYPASS_MAX`` 次。
    """
    key = str(thread_id or "")
    used = _cooldown_bypassed.get(key, 0)
    if used >= L2_COOLDOWN_BYPASS_MAX:
        return False
    _cooldown_bypassed[key] = used + 1
    return True


def is_context_overflow_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates the request exceeded the model context window."""
    from topdown_agent.models.errors import ModelCallError, classify

    failure = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=False)
    if failure.kind == "context_overflow":
        return True
    if failure.retry_owner == "sdk" or failure.kind in (
        "connection", "upstream", "rate_limit", "quota", "authentication", "permission",
        "stream_interrupted", "read_timeout", "total_timeout",
    ):
        return False
    msg = str(exc).lower()
    return "maximum context" in msg or "context length" in msg


async def l2_update(
    model, *,
    prev_summary: str | None,
    dropped_messages: list[BaseMessage],
    max_summary_tokens: int,
    config: dict | None = None,
    verbatim_user_messages: list[BaseMessage] | None = None,
    max_overflow_retries: int = L2_OVERFLOW_MAX_RETRIES,
) -> str:
    """Call the (cheap) summary model and return the updated summary text.

    压缩请求自身也可能超窗（规则 2）：一口气要摘的片段太多时，摘要模型会回一个
    上下文超限的 400。这种情况从最旧的片段删起重试，最多
    ``max_overflow_retries`` 次，每次丢掉剩下的前一半——最新的片段最接近当前
    意图，要留到最后。其余异常、以及重试用尽后的那一次，原样抛给调用方：
    compact 节点据此进冷却并保留本轮的原始尾部（Spec A §5.4）。
    """
    remaining = list(dropped_messages)
    omitted = 0
    attempt = 0
    while True:
        prompt = build_l2_summary_messages(
            prev_summary=prev_summary, dropped_messages=remaining,
            max_summary_tokens=max_summary_tokens,
            verbatim_user_messages=verbatim_user_messages,
            omitted_older_count=omitted,
        )
        try:
            resp = await model.ainvoke(prompt, config or {})
        except Exception as exc:
            if (attempt >= max_overflow_retries
                    or len(remaining) <= 1
                    or not is_context_overflow_error(exc)):
                raise
            attempt += 1
            cut = max(1, len(remaining) // 2)
            omitted += cut
            remaining = remaining[cut:]
            _log.warning(
                "L2 摘要请求超窗（第 %d/%d 次重试）：丢掉最旧的 %d 条，"
                "还剩 %d 条 —— %s",
                attempt, max_overflow_retries, cut, len(remaining), exc,
            )
            continue
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip()

"""Helpers for formatting, diffing, and thinking-stripping per-turn platform context."""
from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from topdown_agent.common.timeutil import isoformat_z

PLATFORM_CONTEXT_HEADER = "[平台上下文，非用户输入]"
TURN_CTX_ID_PREFIX = "do-not-render-turn-ctx-"
MASKED_PLATFORM_CONTEXT_TEXT = "[已压缩 平台上下文]"
_INJECTED_KIND = "injected_block"
_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})
_BgSnapshot = tuple[tuple[str, ...], Mapping[str, str], str | None, bool]
_BG_SNAPSHOT: ContextVar[_BgSnapshot | None] = ContextVar("_BG_SNAPSHOT", default=None)

_SECTION_LABELS: dict[str, str] = {
    "loaded_capabilities": "Loaded capabilities",
    "preferences": "Preferences",
    "project_memory": "Project memory",
    "unresolved_failures": "待处理的失败",
    "background_jobs": "后台作业",
    "unavailable_tools": "Unavailable tools",
    "tool_config_warnings": "工具配置告警",
    "workspace": "Workspace",
    "data_roots": "Data directories",
    "conversation_summary": "Conversation summary",
    "artifact_ledger": "已压缩部分的工件",
    "read_ledger": "Read ledger",
    "session_state": "Session state",
    "tree_yaml": "Current Pipeline Trees",
    "canvas_summary": "Bottom-up canvas (live draft)",
    "recent_user_ops": "Recent User Operations",
    "reply_language": "Reply language",
}

_CLEARED_DEFAULT = "本段当前为空"
_CLEARED_TEXT: dict[str, str] = {
    "background_jobs": "当前没有在跑的后台作业（之前的作业已结束）",
}


def _extra_mapping(message: Any, key: str) -> Mapping[str, Any]:
    extra = (
        message.get("additional_kwargs")
        if isinstance(message, Mapping)
        else getattr(message, "additional_kwargs", None)
    )
    if not isinstance(extra, Mapping):
        return {}
    val = extra.get(key)
    return val if isinstance(val, Mapping) else {}


def platform_context_meta(message: Any) -> Mapping[str, Any]:
    """Return structured ``platform_context`` metadata dict on ``message`` if present."""
    return _extra_mapping(message, "platform_context")


def background_jobs_meta(message: Any) -> Mapping[str, Any]:
    """Return structured ``background_jobs`` metadata dict on ``message`` if present."""
    return _extra_mapping(message, "background_jobs")


def set_background_jobs_snapshot(
    active_run_ids: Sequence[str] | None,
    terminal_states: Mapping[str, str] | None,
    segment_id: str | None = None,
    *,
    bound_segment: bool = False,
) -> None:
    """Store the current thread's active and terminal background run IDs for the next turn block."""
    if active_run_ids is None or terminal_states is None:
        _BG_SNAPSHOT.set(None)
        return
    _BG_SNAPSHOT.set(
        (tuple(str(r) for r in active_run_ids if r), dict(terminal_states), segment_id, bound_segment)
    )


def is_platform_context(message: Any) -> bool:
    """Return whether ``message`` carries structured ``platform_context`` metadata."""
    return bool(platform_context_meta(message))


def new_turn_messages(view: Sequence[BaseMessage], prior_messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Return the newly appended turn block if ``view`` added one absent from ``prior_messages``."""
    if not view or not is_platform_context(view[-1]):
        return []
    prior_ids = {getattr(m, "id", None) for m in prior_messages}
    return [view[-1]] if getattr(view[-1], "id", None) not in prior_ids else []


def platform_context_text(message: Any) -> str:
    """Extract the rendered plain text body from a message's content field."""
    content = message.get("content") if isinstance(message, Mapping) else getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str) or (isinstance(block, Mapping) and block.get("type") == "text")
        )
    return str(content or "")


def mask_platform_context(message: BaseMessage) -> HumanMessage:
    """Collapse a historical turn block inside a masked compaction span."""
    return HumanMessage(
        content=MASKED_PLATFORM_CONTEXT_TEXT,
        id=getattr(message, "id", None),
        additional_kwargs={"platform_context": {"v": 1, "masked": True}},
    )


def strip_thinking_blocks(message: Any) -> Any:
    """Strip Anthropic thinking blocks from an AIMessage after a history edit."""
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    if not any(isinstance(b, Mapping) and b.get("type") in _THINKING_BLOCK_TYPES for b in message.content):
        return message
    kept = [
        b for b in message.content
        if not (isinstance(b, Mapping) and b.get("type") in _THINKING_BLOCK_TYPES)
    ]
    new_content: Any = kept if (kept or message.tool_calls) else ""
    return message.model_copy(update={"content": new_content})


def strip_thinking_from_messages(
    messages: list[BaseMessage], *, start_index: int = 0, end_index: int | None = None,
) -> list[BaseMessage]:
    """Return messages with thinking blocks stripped in ``[start_index, end_index)``."""
    stop = len(messages) if end_index is None else min(end_index, len(messages))
    return [
        strip_thinking_blocks(m) if start_index <= i < stop else m
        for i, m in enumerate(messages)
    ]


def thinking_strip_end(
    messages: Sequence[BaseMessage],
    head_len: int | None,
    compaction_ctx: Mapping[str, Any],
    covered: set[str],
) -> int | None:
    """Upper bound (exclusive) for stripping thinking blocks after compaction edits."""
    watermark = compaction_ctx.get("scale_after")
    if isinstance(watermark, str) and watermark:
        wm_idx = next((i for i, m in enumerate(messages) if getattr(m, "id", None) == watermark), -1)
        if wm_idx >= 0:
            return wm_idx + 1
        if watermark in covered:
            return 0
    return head_len


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _annotate_updated(body: str) -> str:
    if body.startswith("## "):
        return f"## [更新] {body[3:]}"
    if body.startswith("# "):
        return f"# [更新] {body[2:]}"
    return f"[更新]\n{body}"


def _consume_bg_snapshot() -> _BgSnapshot | None:
    snap = _BG_SNAPSHOT.get()
    if snap is None:
        return None
    _BG_SNAPSHOT.set(None)
    _, _, seg_id, bound = snap
    if bound:
        from topdown_agent.agent.request_scope import segments

        seg = segments.find(seg_id) if seg_id else None
        if seg is None or seg.exit_hint is not None:
            return None
    return snap


def _render_message(
    rendered_sections: Sequence[tuple[str, dict[str, Any]]],
    *,
    delta: bool = False,
    bg_meta: Mapping[str, Any] | None = None,
) -> HumanMessage:
    bodies = [body for body, _ in rendered_sections]
    items = [item for _, item in rendered_sections]
    text = f"{PLATFORM_CONTEXT_HEADER}\n\n" + "\n\n---\n\n".join(bodies) if bodies else PLATFORM_CONTEXT_HEADER
    pc: dict[str, Any] = {"v": 1, "items": items, "ts": isoformat_z()}
    if delta:
        pc["delta"] = True
    extra: dict[str, Any] = {"platform_context": pc}
    if bg_meta:
        extra["background_jobs"] = dict(bg_meta)
    return HumanMessage(
        content=[{"type": "text", "text": text}],
        id=f"{TURN_CTX_ID_PREFIX}{uuid.uuid4().hex[:12]}",
        additional_kwargs=extra,
    )


def _initial_bg_meta(
    sections: Sequence[tuple[str, str]], snapshot: _BgSnapshot | None,
) -> dict[str, Any] | None:
    if snapshot is None or not any(kind == "background_jobs" and body for kind, body in sections):
        return None
    active_ids, _, seg_id, _ = snapshot
    meta: dict[str, Any] = {"active": list(active_ids), "ended": {}}
    if seg_id:
        meta["segment_id"] = seg_id
    return meta


def _build_initial_message(sections: Sequence[tuple[str, str]], snapshot: _BgSnapshot | None) -> HumanMessage:
    entries = [(body, {"kind": kind, "sha256": _sha256(body)}) for kind, body in sections if body]
    return _render_message(entries, bg_meta=_initial_bg_meta(sections, snapshot))


def build_platform_context_message(sections: Sequence[tuple[str, str]]) -> HumanMessage:
    """Render per-turn volatile blocks as a ``HumanMessage`` with structured metadata."""
    return _build_initial_message(sections, _consume_bg_snapshot())


def _apply_msg_hashes(
    meta: Mapping[str, Any], prev: dict[str, tuple[str, ...]], turn_injected: list[str],
) -> bool:
    per_msg: dict[str, list[str]] = {}
    msg_has_hashes = False
    for item in meta.get("items") or ():
        if not isinstance(item, Mapping):
            continue
        kind, sha = item.get("kind"), item.get("sha256")
        if not isinstance(kind, str) or not isinstance(sha, str):
            continue
        msg_has_hashes = True
        if kind == _INJECTED_KIND:
            turn_injected.append(sha)
        elif item.get("cleared") or sha == "":
            prev.pop(kind, None)
            per_msg.pop(kind, None)
        else:
            per_msg.setdefault(kind, []).append(sha)
    for kind, hashes in per_msg.items():
        prev[kind] = tuple(hashes)
    return msg_has_hashes


def _prior_bg_active(
    message: Any, meta: Mapping[str, Any], prev_active: tuple[str, ...],
) -> tuple[str, ...]:
    items = meta.get("items") or ()
    bg_items = [it for it in items if isinstance(it, Mapping) and it.get("kind") == "background_jobs"]
    if not bg_items:
        return prev_active
    if any(it.get("cleared") or it.get("sha256") == "" for it in bg_items):
        return ()
    raw = background_jobs_meta(message).get("active")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(r) for r in raw if r)
    return ()


def _prior_state(
    messages: Sequence[BaseMessage],
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...], bool, tuple[str, ...]]:
    """Accumulate visible section hashes, current-turn injected hashes, and active background jobs."""
    prev: dict[str, tuple[str, ...]] = {}
    turn_injected: list[str] = []
    has_prior = False
    prev_bg_active: tuple[str, ...] = ()
    for m in messages:
        if not is_platform_context(m):
            if isinstance(m, HumanMessage) and "skill_invocation" not in (getattr(m, "additional_kwargs", None) or {}):
                turn_injected.clear()
            continue
        meta = platform_context_meta(m)
        if not meta.get("masked") and _apply_msg_hashes(meta, prev, turn_injected):
            has_prior = True
            prev_bg_active = _prior_bg_active(m, meta, prev_bg_active)
    return prev, tuple(turn_injected), has_prior, prev_bg_active


def _collect_delta_entries(
    grouped: dict[str, list[str]], prev: dict[str, tuple[str, ...]], turn_injected: tuple[str, ...],
) -> list[tuple[str, dict[str, Any]]]:
    cur_hashes = {kind: tuple(_sha256(b) for b in bodies) for kind, bodies in grouped.items()}
    turn_injected_set = set(turn_injected)
    delta_entries: list[tuple[str, dict[str, Any]]] = []
    for kind, bodies in grouped.items():
        if kind == _INJECTED_KIND:
            new_bodies = [(b, _sha256(b)) for b in bodies if _sha256(b) not in turn_injected_set]
            delta_entries.extend(
                (_annotate_updated(b), {"kind": kind, "sha256": h, "updated": True}) for b, h in new_bodies
            )
        elif cur_hashes[kind] != prev.get(kind):
            delta_entries.extend(
                (_annotate_updated(b), {"kind": kind, "sha256": _sha256(b), "updated": True}) for b in bodies
            )
    for kind in prev:
        if kind not in grouped:
            label = _SECTION_LABELS.get(kind, kind)
            text = _CLEARED_TEXT.get(kind, _CLEARED_DEFAULT)
            meta = {"kind": kind, "sha256": "", "cleared": True}
            delta_entries.append((f"## [更新] {label}\n\n{text}", meta))
    return delta_entries


def _delta_bg_meta(
    delta_entries: Sequence[tuple[str, dict[str, Any]]],
    grouped: Mapping[str, list[str]],
    prev_bg_active: tuple[str, ...],
    snapshot: _BgSnapshot | None,
) -> dict[str, Any] | None:
    if snapshot is None or not any(item.get("kind") == "background_jobs" for _, item in delta_entries):
        return None
    active_ids, terminal_states, seg_id, _ = snapshot
    curr_active = active_ids if "background_jobs" in grouped else ()
    curr_set = set(curr_active)
    ended = {
        rid: terminal_states[rid]
        for rid in prev_bg_active
        if rid not in curr_set and rid in terminal_states
    }
    meta: dict[str, Any] = {"active": list(curr_active), "ended": ended}
    if seg_id:
        meta["segment_id"] = seg_id
    return meta


def diff_platform_context_message(
    prior_messages: Sequence[BaseMessage], sections: Sequence[tuple[str, str]],
) -> HumanMessage | None:
    """Build either the initial full turn block or a delta block of changed sections."""
    snapshot = _consume_bg_snapshot()
    non_empty = [(kind, body) for kind, body in sections if body]
    prev, turn_injected, has_prior, prev_bg_active = _prior_state(prior_messages)
    if not has_prior:
        return _build_initial_message(non_empty, snapshot) if non_empty else None
    grouped: dict[str, list[str]] = {}
    for kind, body in non_empty:
        grouped.setdefault(kind, []).append(body)
    delta_entries = _collect_delta_entries(grouped, prev, turn_injected)
    if not delta_entries:
        return None
    bg_meta = _delta_bg_meta(delta_entries, grouped, prev_bg_active, snapshot)
    return _render_message(delta_entries, delta=True, bg_meta=bg_meta)

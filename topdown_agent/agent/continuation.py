"""Ordinary-conversation bookkeeping, in the graph checkpoint.

An ordinary reply is delivered as the model wrote it. A check that calls no model may
send it back once per request (:func:`reply_check`). Goal mode, run_wake's
background delivery and the permission gate own everything else.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import goal, run_wake, tool_registry, tool_result_storage
from topdown_agent.agent.tool_result import Outcome, outcome
from topdown_agent.agent.turn_block import is_platform_context
from topdown_agent.service import tool_settings
from topdown_agent.service.registry import draft_view, is_pack_dir
from topdown_agent.service.toolpacks import WORKSPACE_SUBDIR


_HIDDEN_UPLOAD_PREFIXES = (
    "I've uploaded a file to the server.\nFilename:",
    "Uploaded mass spectrometry file available on the server:\nFilename:",
    "Uploaded mass spectrometry file available on the server.\nFilename:",
)
_SELECTED_NODE_PREFIX_RE = re.compile(r"^\[context: user selected node ([a-f0-9-]+) \(([^,]*),\s*([^)]*)\)\]\n?")


def request_text(content: Any) -> str:
    if isinstance(content, str):
        return _SELECTED_NODE_PREFIX_RE.sub("", content, count=1)
    if not isinstance(content, list):
        return ""
    texts = []
    attachment = False
    for block in content:
        if isinstance(block, str):
            text = block
        elif isinstance(block, dict) and block.get("type") == "text":
            text = str(block.get("text", ""))
        else:
            attachment = True
            continue
        if text.startswith(_HIDDEN_UPLOAD_PREFIXES):
            attachment = True
        else:
            texts.append(text)
    result = _SELECTED_NODE_PREFIX_RE.sub("", " ".join(texts), count=1)
    return result if result.strip() or not attachment else "[Attachment]"


def origin(messages: list) -> tuple[str, str]:
    for m in reversed(messages):
        if (isinstance(m, HumanMessage) and not goal.is_notice(m)
                and not run_wake.is_notice(m) and not is_notice(m)
                and not is_platform_context(m)
                and "skill_invocation" not in (m.additional_kwargs or {})):
            text = request_text(m.content)
            return str(m.id or hashlib.sha256(text.encode()).hexdigest()), text
    return "", ""


def turn_messages(messages: list) -> list:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if (isinstance(m, HumanMessage) and not goal.is_notice(m)
                and not run_wake.is_notice(m) and not is_notice(m)
                and not is_platform_context(m)
                and "skill_invocation" not in (m.additional_kwargs or {})):
            if not m.id:
                return messages[i:]
            break
    ident, _ = origin(messages)
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage) and str(messages[i].id or "") == ident:
            return messages[i:]
    return messages


def language(config: dict, messages: list) -> str:
    _, text = origin(messages)
    if re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    lang = (config.get("configurable") or {}).get("ui_lang")
    if lang in ("zh", "en"):
        return lang
    return "en" if len(re.findall(r"[A-Za-z]+", text)) >= 3 else "zh"


# ── reply checks: no model call, each at most once per user request ──────────

_FENCED_CODE = re.compile(r"```.*?(?:```|$)", re.S)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=[.;；])\s+|\n")
_PROMISE = re.compile(
    r"^(?:(?:now|next|then|ok(?:ay)?|alright|first)\s*,?\s*)*"
    r"(?:i\s*(?:'|’)ll|i\s+will|i\s+am\s+going\s+to|i'm\s+going\s+to|let\s+me|i\s+am\s+now|i'm\s+now|i\s+now)\b"
    r"|^(?:接下来|下面|现在|然后|随后|下一步|那么|好的?)?[，,、]?\s*(?:我|我们)(?:将|会|就|马上|立即|现在|这就|先|来|去|接着)"
    r"|^(?:接下来|下一步|随后)(?:将|会|要|继续)"
    r"|^让我",
    re.I)
_ASKS_USER = re.compile(
    r"[?？]|\blet me know\b|\b(?:you|your)\b|\bwould you\b|\bshall i\b|\bif you\b"
    r"|您|你|是否|吗[。！!]?$|请确认|如需",
    re.I)


def unkept_promise(text: str) -> bool:
    """The reply ends on a next step of its own (\"I'll now run…\", \"接下来我将…\") and asks
    the user nothing."""
    text = _FENCED_CODE.sub(" ", text).strip()
    sentences = [x.strip(" \t*_>-#`") for x in _SENTENCE_SPLIT.split(text) if x and x.strip(" \t*_>-#`")]
    if not sentences:
        return False
    last = sentences[-1]
    return bool(_PROMISE.search(last)) and not _ASKS_USER.search(last)


def _check_note(text: str) -> AIMessage:
    # Stored as a hidden AI message so the turn keeps the user's own message as its last
    # human one; the model sees it as a user-side note (with_continuation_view).
    return AIMessage(content=text, id=f"{_CONTINUATION_NOTICE_PREFIX}{uuid.uuid4().hex}",
                     additional_kwargs={"reply_check": True})


def reply_check(reply: str, lang: str) -> AIMessage | None:
    """Return a hidden reminder when a reply makes an unkept promise."""
    if unkept_promise(reply):
        return _check_note(
            "[Automatic check, not written by the user] Your reply ended by saying what you would do next, "
            "but you did not do it. Do it now; if it needs the user's decision first, ask for that instead."
            if lang == "en" else
            "[自动检查，非用户输入] 你的回复以接下来要做的事结尾，但并没有去做。请现在执行；"
            "如果需要用户先做决定，请直接向用户提问。")
    return None


_TOOLPACK_REVIEW_PACKS = 16
_TOOLPACK_STATE_BLOCK_MAX_PACKS = 6
_TOOLPACK_STATE_ENTRY_MAX_CHARS = 180
_TOOLPACK_STATE_BLOCK_MAX_CHARS = 600


def _session_toolpack_names(workspace_root: str | None) -> list[str]:
    """Return sorted workspace-scoped session-registry pack names (never global user packs)."""
    if not workspace_root:
        return []
    try:
        session_root = tool_settings.session_registry_root(workspace_root)
        if session_root is None:
            return []
        packs_dir = session_root / tool_settings.USER_PACKS_SUBDIR
        if packs_dir.is_symlink() or not packs_dir.is_dir():
            return []
        found = []
        for entry in itertools.islice(sorted(packs_dir.iterdir(), key=lambda p: p.name), _TOOLPACK_REVIEW_PACKS):
            if is_pack_dir(entry) and not entry.is_symlink() and (entry / "tool.yaml").is_file():
                found.append(entry.name)
        return found
    except (OSError, ValueError, RuntimeError):
        return []


def _one_line(text: str, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    return collapsed[: max(0, limit - 3)] + "..." if len(collapsed) > limit > 3 else collapsed[:limit]


def _compact_draft_error(
    text: str,
    limit: int,
    workspace_root: str | None = None,
    pack_name: str | None = None,
    *,
    max_lines: int = 3,
) -> str:
    """Summarize multi-line draft validation errors within ``limit`` characters across lines."""
    raw = str(text or "")
    if workspace_root:
        for base in dict.fromkeys((str(workspace_root).rstrip("/\\"), str(Path(workspace_root).resolve()))):
            if base:
                raw = raw.replace(base + "/", "").replace(base + "\\", "")
    if pack_name:
        for sub in (f"{WORKSPACE_SUBDIR}/{pack_name}/", f"{WORKSPACE_SUBDIR}\\{pack_name}\\".replace("/", "\\")):
            raw = raw.replace(sub, "")
    lines = [" ".join(line.split()) for line in raw.splitlines() if line.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return _one_line(lines[0], limit)
    # Deduplicate repeated "<file>: " prefix on subsequent lines from the same file.
    if ": " in lines[0][:48]:
        prefix = lines[0].split(": ", 1)[0] + ": "
        if " " not in prefix[:-2]:
            lines = [lines[0]] + [ln[len(prefix):] if ln.startswith(prefix) else ln for ln in lines[1:]]
    kept = lines[:max_lines]
    sep = " | "
    avail = max(1, limit - len(sep) * (len(kept) - 1))
    if len(kept) == 2:
        budgets = [min(len(kept[0]), max(avail // 2, avail - min(len(kept[1]), avail // 3))), avail]
        budgets[1] = max(1, avail - budgets[0])
    else:
        first_share = min(len(kept[0]), max(avail // 2, avail - 90 * (len(kept) - 1)))
        rest_share = max(1, (avail - first_share) // (len(kept) - 1))
        budgets = [first_share] + [rest_share] * (len(kept) - 1)
    parts = [_one_line(line, budget) for line, budget in zip(kept, budgets)]
    if len(lines) > max_lines and len(sep.join(parts)) + 6 <= limit:
        parts.append("...")
    return _one_line(sep.join(parts), limit)


def toolpack_status_block(messages: list, workspace_root: str | None, lang: str = "zh", *,
                          thread_id: str | None = None) -> str:
    """Summarize toolpack drafts, session packs and registration after compaction.

    Return an empty string when the thread has no toolpack state.
    """
    registered: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    calls: dict[str, dict] = {}
    has_toolpack_msg = False

    for message in messages or ():
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    calls[call["id"]] = call
                    if len(calls) > 256:
                        calls.pop(next(iter(calls)))
            continue
        if not isinstance(message, ToolMessage):
            continue
        call = calls.pop(message.tool_call_id, None)
        if message.name != "register_toolpack":
            continue
        has_toolpack_msg = True
        env = _toolpack_result(message, workspace_root, thread_id=thread_id)
        data = env.get("data") if isinstance(env.get("data"), dict) else {}
        if message.status != "error" and env.get("ok") is True:
            kind = env.get("kind")
            if kind == "toolpack_registered" and isinstance(data.get("tool"), dict):
                name = str(data["tool"].get("name") or "").strip()
                if name:
                    registered[name] = {"draft_removed": bool(data.get("draft_removed"))}
                    draft_path = data.get("draft_path") or (
                        (call.get("args") or {}).get("path") if isinstance(call, dict) else None
                    )
                    if isinstance(draft_path, str) and draft_path:
                        failures.pop(_toolpack_draft_key(draft_path, workspace_root), None)
                    failures.pop(_toolpack_draft_key(f"{WORKSPACE_SUBDIR}/{name}", workspace_root), None)
            elif kind == "toolpack_reopened":
                name = str(data.get("name") or "").strip()
                if name:
                    registered.pop(name, None)
                    failures.pop(_toolpack_draft_key(f"{WORKSPACE_SUBDIR}/{name}", workspace_root), None)
        elif outcome(message) is Outcome.FAILED:
            args = call.get("args") if isinstance(call, dict) else None
            path = data.get("draft_path") or (args.get("path") if isinstance(args, dict) else "") or ""
            key = _toolpack_draft_key(str(path), workspace_root)
            raw_errs = data.get("errors") if isinstance(data.get("errors"), list) else []
            first_err = next((e for e in raw_errs if isinstance(e, str) and e.strip()), "")
            if not first_err and isinstance(env.get("message"), str):
                first_err = env["message"]
            name_guess = Path(str(path).replace("\\", "/")).name if str(path).strip() else ""
            failures[key] = {
                "name": name_guess or str(path),
                "path": str(path),
                "error_code": str(env.get("error_code") or "TOOLPACK_FAILED"),
                "error": first_err,
            }

    session_packs = _session_toolpack_names(workspace_root)
    for name in session_packs:
        registered.setdefault(name, {"draft_removed": True})

    draft_dirs: list[str] = []
    if workspace_root:
        try:
            base = Path(workspace_root).resolve() / WORKSPACE_SUBDIR
            if base.is_dir() and not base.is_symlink():
                for entry in itertools.islice(sorted(base.iterdir(), key=lambda p: p.name), _TOOLPACK_REVIEW_PACKS):
                    if is_pack_dir(entry) and not entry.is_symlink():
                        draft_dirs.append(entry.name)
        except (OSError, ValueError, RuntimeError):
            draft_dirs = []

    if not has_toolpack_msg and not session_packs and not draft_dirs:
        return ""

    valid_drafts: set[str] = set()
    invalid_drafts: dict[str, str] = {}
    if draft_dirs and workspace_root:
        try:
            view = draft_view(workspace_root)
            valid_drafts = {n for n, spec in view.tools.items() if getattr(spec, "origin", None) == "workspace"}
            invalid_drafts = dict(view.invalid)
        except Exception:
            pass

    lines: list[str] = []
    seen_names: set[str] = set()
    en = lang == "en"

    # Prioritize broken drafts and failed registrations so the resumed model can repair them immediately.
    for name in sorted(invalid_drafts):
        if len(lines) >= _TOOLPACK_STATE_BLOCK_MAX_PACKS:
            break
        seen_names.add(name)
        detail = _compact_draft_error(invalid_drafts[name], 145, workspace_root, name, max_lines=2)
        label = "draft validation failed" if en else "草稿校验失败"
        lines.append(_one_line(f"- {name} [{label}]: {detail}", _TOOLPACK_STATE_ENTRY_MAX_CHARS))

    for fail in failures.values():
        if len(lines) >= _TOOLPACK_STATE_BLOCK_MAX_PACKS:
            break
        name = str(fail.get("name") or fail.get("path") or "").strip()
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        msg = _one_line(fail.get("error") or "", 95)
        tail = f": {msg}" if msg else ""
        label = "registration failed" if en else "注册失败"
        lines.append(_one_line(f"- {name} [{label} {fail.get('error_code')}]{tail}", _TOOLPACK_STATE_ENTRY_MAX_CHARS))

    for name in sorted(registered):
        if len(lines) >= _TOOLPACK_STATE_BLOCK_MAX_PACKS:
            break
        if name in seen_names:
            continue
        seen_names.add(name)
        draft_gone = registered[name].get("draft_removed") and name not in draft_dirs
        if draft_gone:
            entry = (
                f"- {name} [registered, draft removed; to rework call "
                f"register_toolpack(action='reopen', path='{WORKSPACE_SUBDIR}/{name}')]"
                if en else
                f"- {name} [已注册, 草稿已删除; 返工请调 "
                f"register_toolpack(action='reopen', path='{WORKSPACE_SUBDIR}/{name}')]"
            )
        else:
            entry = (
                f"- {name} [registered; use replace=True to overwrite]"
                if en else
                f"- {name} [已注册; 可用 replace=True 覆盖更新]"
            )
        lines.append(_one_line(entry, _TOOLPACK_STATE_ENTRY_MAX_CHARS))

    for name in sorted(draft_dirs):
        if len(lines) >= _TOOLPACK_STATE_BLOCK_MAX_PACKS:
            break
        if name in seen_names:
            continue
        seen_names.add(name)
        if name in valid_drafts:
            entry = (
                f"- {name} [workspace draft ready; verify via run_workflow then register_toolpack]"
                if en else
                f"- {name} [工作区草稿就绪; 先 run_workflow 验证后 register_toolpack 注册]"
            )
            lines.append(_one_line(entry, _TOOLPACK_STATE_ENTRY_MAX_CHARS))
        else:
            label = "workspace draft present" if en else "工作区草稿存在"
            lines.append(_one_line(f"- {name} [{label}]", _TOOLPACK_STATE_ENTRY_MAX_CHARS))

    if not lines:
        return ""
    header = "## Toolpack draft and registration state\n" if en else "## 工具包草稿与注册状态\n"
    kept: list[str] = []
    for line in lines:
        candidate = header + "\n".join([*kept, line])
        if len(candidate) <= _TOOLPACK_STATE_BLOCK_MAX_CHARS:
            kept.append(line)
        else:
            break
    if not kept:
        return (header + lines[0])[:_TOOLPACK_STATE_BLOCK_MAX_CHARS]
    return header + "\n".join(kept)


def _toolpack_result(message: ToolMessage, workspace_root: str | None, *, thread_id: str | None = None) -> dict:
    content = tool_result_storage.verified_receipt_content(message, workspace_root, thread_id=thread_id)
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def _toolpack_draft_key(path: str, workspace_root: str | None) -> str:
    if workspace_root and not os.path.isabs(path):
        path = os.path.join(os.path.abspath(workspace_root), path)
    return os.path.normcase(os.path.normpath(path))


_REVIEW_NOTICE_PREFIX = "do-not-render-task-review-"
_CONTINUATION_NOTICE_PREFIX = "do-not-render-task-continuation-"
MEMORY_RECEIPT_ID_PREFIX = "memory-receipt-"


def is_notice(message: Any) -> bool:
    """An automatic task-continuation notice rather than something the user wrote."""
    mid = getattr(message, "id", None)
    if mid is None and isinstance(message, dict):
        mid = message.get("id")
    return isinstance(mid, str) and mid.startswith(_CONTINUATION_NOTICE_PREFIX)


def with_continuation_view(view: list) -> list:
    """The model's view without hidden bookkeeping: review receipts, memory receipts, and
    resume notices of earlier versions are dropped; a reply check's note is shown as a
    user-side message."""
    out: list = []
    for m in view:
        mid = str(getattr(m, "id", "") or "")
        if mid.startswith(_REVIEW_NOTICE_PREFIX):
            continue
        if isinstance(m, AIMessage) and mid.startswith(MEMORY_RECEIPT_ID_PREFIX):
            continue
        if isinstance(m, AIMessage) and mid.startswith(_CONTINUATION_NOTICE_PREFIX):
            if (m.additional_kwargs or {}).get("reply_check"):
                out.append(HumanMessage(content=m.content, id=mid))
            continue
        out.append(m)
    return out


def reply_text(content: Any) -> str:
    """Extract text from a reply whether ``content`` is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text") or "")
            for block in content
            if isinstance(block, str) or (
                isinstance(block, dict) and block.get("type") in (None, "text", "output_text")
            )
        )
    return ""


def _visible_action_text(messages: list, lang: str, *, redact_calls: bool = True,
                         registered_only: bool = False):
    """Describe named actions without replacing an ordinary word used as a tool name."""
    names = {name for name in tool_registry.ALL_TOOL_NAMES
             if registered_only or any(c in name for c in "_.-") or name == "bash"}
    if not registered_only:
        for message in messages:
            if isinstance(message, AIMessage):
                names.update(call.get("name") for call in message.tool_calls if isinstance(call.get("name"), str))
            elif isinstance(message, ToolMessage) and isinstance(message.name, str):
                names.add(message.name)
    names = {name for name in names if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name)}
    compound = sorted((name for name in names if any(c in name for c in "_.-")), key=len, reverse=True)
    single = sorted((name for name in names if not any(c in name for c in "_.-")), key=len, reverse=True)
    tool_names = re.compile(r"(?<![\w/\\.-])(?:" + "|".join(map(re.escape, compound)) + r")(?![\w/\\-]|\.\w)", re.I)
    functions = re.compile(r"(?<![\w.])(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?=\()")
    choices = "|".join(map(re.escape, single)) or r"(?!)"
    short_names = re.compile(r"(?<!\w)(?:" + choices + r")(?=\s*[:(])|`(?:" + choices + r")`", re.I)
    action_names = re.compile(r"(\b(?:using|via|with|run|ran|running|call(?:ed|ing)?|invoke(?:d|s|ing)?"
                              r"|tool|from|through|by|use(?:d|s)?)\s+|(?:调用|使用|通过)\s*)"
                              r"(?:" + choices + r")(?!\w)", re.I)
    action_subject = re.compile(r"(?<!\w)(?:" + choices + r")(?=\s+(?:(?:returned|reported|raised)\s+"
                                r"(?:(?:an?|the)\s+)?(?:error|failure|exception)\b|"
                                r"(?:failed|succeeded)(?:\s+to\b|(?=\s*[,.;!?。]|$))))", re.I)
    standalone_action = re.compile(r"(\bTried:\s*|已尝试：\s*)(?:" + choices + r")(?=\s*[,;。.!?]|$)", re.I)

    def visible_text(value):
        replacement = "the recorded action" if lang == "en" else "已记录的操作"

        def subject_text(match):
            prefix = match.string[:match.start()]
            if re.search(r"\b(?:a|an|the|this|that|my|your|our|their|each)\s+$", prefix, re.I):
                return match.group(0)
            return replacement

        value = str(value)
        if redact_calls:
            value = functions.sub(replacement + " ", value)
            value = value.replace(replacement + " ()", replacement)
        value = action_names.sub(lambda match: match.group(1) + replacement, value)
        value = action_subject.sub(subject_text, value)
        value = standalone_action.sub(lambda match: match.group(1) + replacement, value)
        return short_names.sub(replacement, tool_names.sub(replacement, value))

    return visible_text


def _waiting_action(name: str, lang: str) -> str:
    labels = {
        "run_workflow": ("Workflow", "工作流"),
        "edit_workflow": ("Workflow update", "工作流更新"),
        "start_autosearch": ("Start AutoSearch", "启动 AutoSearch"),
        "inspect_autosearch": ("AutoSearch status", "AutoSearch 状态"),
        "control_autosearch": ("AutoSearch control", "AutoSearch 控制"),
        "manage_autosearch": ("AutoSearch management", "AutoSearch 管理"),
        "convert_library": ("Library conversion", "谱库转换"),
        "update_plan": ("Plan update", "计划更新"),
        "create_artifact": ("Artifact", "产物"),
        "edit_artifact": ("Artifact", "产物"),
        "file_delete": ("File deletion", "删除文件"),
        "write_file": ("File writing", "写入文件"),
        "edit_file": ("File editing", "编辑文件"),
        "move_file": ("File move", "移动文件"),
        "copy_file": ("File copy", "复制文件"),
        "read_file": ("File read", "读取文件"),
        "list_dir": ("Directory listing", "目录列表"),
        "list_directory": ("Directory listing", "目录列表"),
        "file_search": ("File search", "文件搜索"),
        "glob": ("File search", "文件匹配"),
        "grep": ("Content search", "内容搜索"),
        "bash": ("Processing step", "处理步骤"),
        "terminal": ("Terminal", "终端"),
        "python_kernel": ("Python execution", "Python 执行"),
        "mcp_call": ("External tool", "外部工具"),
        "web_fetch": ("Web fetch", "网页读取"),
        "web_search": ("Web search", "网页搜索"),
        "register_toolpack": ("Register toolpack", "注册工具包"),
        "query_knowledge": ("Knowledge query", "知识查询"),
        "load_skill": ("Skill loading", "加载技能"),
        "ptm_lookup": ("PTM lookup", "PTM 查询"),
        "view_image": ("View image", "查看图像"),
    }
    if name in labels:
        return labels[name][0 if lang == "en" else 1]
    return "Other step" if lang == "en" else "其他步骤"


_WAITING_ACTION_LABELS = {
    "cancel": ("cancel", "取消"),
    "start": ("start", "启动"),
    "exclude_and_continue": ("exclude and continue", "排除后继续"),
    "remove_step": ("remove step", "删除步骤"),
    "load_template": ("load template", "加载模板"),
    "save_template": ("save template", "保存模板"),
    "add_step": ("add step", "添加步骤"),
    "set_params": ("set params", "设置参数"),
    "connect": ("connect", "连接步骤"),
    "disconnect": ("disconnect", "断开连接"),
    "bind_input": ("bind input", "绑定输入"),
    "fork_step": ("fork step", "复制步骤"),
    "pin_run": ("pin run", "固定运行"),
    "propose_samples": ("propose samples", "生成样本映射"),
    "set_samples": ("set samples", "设置样本"),
    "withdraw_samples": ("withdraw samples", "撤销样本"),
    "set_map_over": ("set map over", "设置批处理"),
    "clone_tab": ("clone workspace", "复制工作区"),
    "retry_failed": ("retry failed", "重试失败项"),
    "open": ("open", "打开"),
    "write": ("write", "输入"),
    "read": ("read", "读取"),
    "close": ("close", "关闭"),
    "exec": ("execute", "执行"),
    "reset": ("reset", "重置"),
    "pause": ("pause", "暂停"),
    "resume": ("resume", "恢复"),
    "abort": ("abort", "中止"),
    "steer": ("steer", "调整方向"),
    "finish": ("finish", "结束"),
    "promote": ("promote", "设为首选"),
    "delete": ("delete", "删除"),
    "status": ("status", "状态"),
    "verify": ("verify", "验证"),
    "prepare": ("prepare", "准备"),
    "adapt": ("adapt", "适配"),
    "list": ("list", "列表"),
    "update": ("update", "更新"),
    "create": ("create", "创建"),
    "revert": ("revert", "回滚"),
}


def _inline_code(value: str) -> str:
    """Wrap text in a CommonMark inline code span without mutating its characters."""
    runs = re.findall(r"`+", value)
    fence = "`" * (max((len(r) for r in runs), default=0) + 1)
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{pad}{value}{pad}{fence}"


def _waiting_command_text(raw: str, lang: str, limit: int = 160) -> str:
    """Render command/code/URL literals faithfully, annotating multiline or truncation."""
    multiline = any(ch in raw for ch in ("\n", "\r"))
    single = re.sub(r"\s+", " ", raw).strip()
    if not single:
        return ""
    truncated = len(single) > limit
    shown = (single[:limit].rstrip() + "...") if truncated else single
    notes = []
    if multiline:
        notes.append("multiline" if lang == "en" else "多行")
    if truncated:
        notes.append("truncated" if lang == "en" else "已截断")
    suffix = ((" (" + ", ".join(notes) + ")") if lang == "en" else ("（" + "、".join(notes) + "）")) if notes else ""
    return _inline_code(shown) + suffix


def _autosearch_sample_for_run(run_id: str, messages: list) -> str:
    """Look up the user-facing sample name associated with an AutoSearch run_id in this turn."""
    if not run_id:
        return ""
    calls = {}
    for m in turn_messages(messages):
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc.get("id"):
                    calls[tc["id"]] = tc
        elif isinstance(m, ToolMessage) and m.name in {"start_autosearch", "inspect_autosearch"}:
            _, _, res = _receipt_details(m)
            if not isinstance(res, dict) or res.get("ok") is False:
                continue
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            call = calls.get(m.tool_call_id, {}) if m.tool_call_id else {}
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            if (data.get("run_id") or args.get("run_id")) != run_id:
                continue
            names = _waiting_names(args, data)
            if names:
                return names[0]
    return ""


def _waiting_call_detail(name: str, args: dict, messages: list, lang: str) -> str:
    """Describe a named call with its structured targets, without quoting a receipt."""
    label = _waiting_action(name, lang)

    def action_name(value: object) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", value):
            return ""
        if value in _WAITING_ACTION_LABELS:
            return _WAITING_ACTION_LABELS[value][0 if lang == "en" else 1]
        return value.replace("_", " ") if lang == "en" else "其他操作"

    if action := action_name(args.get("action")):
        label += f" ({action})" if lang == "en" else f"（{action}）"
    targets: list[tuple[str, str]] = []
    literal_keys = ("commands", "command", "code", "directive")
    if name == "terminal":
        literal_keys = (*literal_keys, "text", "input")
    if name == "web_fetch":
        literal_keys = (*literal_keys, "url")
    if name == "web_search":
        literal_keys = (*literal_keys, "query")
    for key in literal_keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            formatted = _waiting_command_text(value, lang, limit=200 if key in {"url", "query"} else 160)
            if formatted and ("_literal", formatted) not in targets:
                targets.append(("_literal", formatted))
    if name == "mcp_call":
        srv = str(args.get("server") or "").strip()
        mtool = str(args.get("tool") or "").strip()
        combined = "/".join(part for part in (srv, mtool) if part and len(part) <= 80
                            and not any(ord(c) < 32 for c in part))
        if combined:
            targets.append(("mcp", combined))
    for key in ("file_path", "source_path", "destination_path", "output_path", "dir_path",
                "path", "target", "dataset_path", "mzml_path", "id"):
        value = args.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 240:
            continue
        if "`" in value or any(ord(char) < 32 for char in value):
            continue
        visible = _waiting_summary_text(value, messages, lang, receipt=False)
        if visible and (key, visible) not in targets:
            targets.append((key, visible))
    datasets = args.get("datasets")
    if isinstance(datasets, list):
        for value in datasets:
            if (isinstance(value, str) and value.strip() and len(value) <= 240 and "`" not in value
                    and not any(ord(char) < 32 for char in value)):
                visible = _waiting_summary_text(value, messages, lang, receipt=False)
                if visible and ("datasets", visible) not in targets:
                    targets.append(("datasets", visible))
    # A step identifier in an approval is the object of the decision.
    if step := _waiting_name(args.get("step_id")):
        targets.append(("step_id", step))
    has_target = bool(targets)

    ops = args.get("ops")
    op_details = []
    if isinstance(ops, list):
        for op in ops[:8]:
            if not isinstance(op, dict) or not (op_name := action_name(op.get("op"))):
                continue
            op_targets = []
            for k in ("step_id", "template_id", "source_tab_id", "manifest_id", "name", "tool"):
                if k == "tool" and op_targets:
                    continue
                if val := _waiting_name(op.get(k)):
                    op_targets.append(f"`{val}`")
                    if k != "tool":
                        break
            if not op_targets and (src := _waiting_name(op.get("from"))) and (dst := _waiting_name(op.get("to"))):
                op_targets.append(f"`{src}` -> `{dst}`")
            if not op_targets:
                for list_key in ("datasets", "files", "rows"):
                    seq = op.get(list_key)
                    if isinstance(seq, list) and seq:
                        in_op = [f"`{n}`" for item in seq[:3] if isinstance(item, str) and (n := _waiting_name(item))]
                        if in_op:
                            op_targets.extend(in_op)
                        else:
                            op_targets.append(f"{len(seq)} items" if lang == "en" else f"{len(seq)} 项")
                        break
            if op_targets:
                op_name += ": " + ", ".join(op_targets)
                has_target = True
            op_details.append(op_name)

    if not has_target:
        plans = args.get("_runner_plans")
        if isinstance(plans, list):
            for plan in plans:
                if not isinstance(plan, dict):
                    continue
                ptitle = str(plan.get("title") or "").strip()
                ptab = plan.get("tab_id")
                chosen = (ptitle if ptitle and "`" not in ptitle and not any(ord(c) < 32 for c in ptitle)
                          and len(ptitle) <= 120 else (ptab if isinstance(ptab, str) and re.fullmatch(r"[\w.-]{1,120}", ptab) else ""))
                if chosen and ("plan", chosen) not in targets:
                    targets.append(("plan", chosen))
        steps = args.get("_runner_steps")
        if not targets and isinstance(steps, list):
            for st in steps[:6]:
                if not isinstance(st, dict):
                    continue
                sid = _waiting_name(st.get("id"))
                stool = _waiting_name(st.get("tool"))
                desc = f"{sid} ({stool})" if sid and stool else (sid or stool)
                if desc and ("step", desc) not in targets:
                    targets.append(("step", desc))
        if not targets:
            tab_ids = args.get("tab_ids")
            if isinstance(tab_ids, list):
                for tid in tab_ids:
                    if isinstance(tid, str) and re.fullmatch(r"[\w.-]{1,120}", tid) and ("tab_ids", tid) not in targets:
                        targets.append(("tab_ids", tid))
            tid = args.get("tab_id")
            if not targets and isinstance(tid, str) and re.fullmatch(r"[\w.-]{1,120}", tid):
                targets.append(("tab_id", tid))
        if not targets and name in {"control_autosearch", "manage_autosearch"}:
            rid = args.get("run_id")
            if isinstance(rid, str) and rid.strip():
                sample = _autosearch_sample_for_run(rid, messages) or _waiting_name(rid)
                if sample:
                    targets.append(("run_id", sample))
        if not targets:
            for key in ("session_id", "entry_id", "audit_id", "artifact_id", "name", "tool", "section", "scenario"):
                val = args.get(key)
                if isinstance(val, str) and val.strip() and len(val) <= 120 and "`" not in val and not any(ord(c) < 32 for c in val):
                    targets.append((key, val.strip()))
                    break
        has_target = bool(targets)

    if targets:
        shown = targets[:8]
        suffix = (f", and {len(targets) - len(shown)} more" if lang == "en" else f"等 {len(targets)} 项") \
            if len(targets) > len(shown) else ""
        prefixes = {"source_path": ("from ", "来源："), "destination_path": ("to ", "目标：")}
        formatted_targets = []
        for key, target in shown:
            rendered = target if key == "_literal" else _inline_code(target)
            formatted_targets.append(prefixes.get(key, ("", ""))[0 if lang == "en" else 1] + rendered)
        label += ": " + ", ".join(formatted_targets) + suffix
    scope = args.get("scope")
    if isinstance(scope, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", scope):
        label += (f"; scope: {scope}" if lang == "en" else f"；范围：{scope}")
    if op_details:
        label += ("; " if lang == "en" else "；") + ", ".join(op_details)
    if not has_target:
        label += "; target not provided" if lang == "en" else "；未提供对象"
    return label


def waiting_approval_detail(pending: dict | None, messages: list, lang: str) -> str:
    """Use the approval's call id and structured parameters, never a different call."""
    missing = ("Pending operation: operation details not provided." if lang == "en" else
               "待批准的操作：未提供操作详情。")
    if not isinstance(pending, dict):
        return missing
    tc_id = pending.get("tc_id")
    call = next((tc for message in reversed(turn_messages(messages)) if isinstance(message, AIMessage)
                 for tc in message.tool_calls if tc_id and tc.get("id") == tc_id), {})
    permission = pending.get("permission") if isinstance(pending.get("permission"), dict) else {}
    names = pending.get("tool_names") if isinstance(pending.get("tool_names"), list) else []
    name = call.get("name") or permission.get("tool") or (names[0] if len(names) == 1 else "")
    if not isinstance(name, str) or not name:
        return missing
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    params = pending.get("params") if isinstance(pending.get("params"), dict) else {}
    args = {**args, **params}
    cancel = pending.get("cancel_target") if isinstance(pending.get("cancel_target"), dict) else {}
    if pending.get("action") == "cancel_workflow":
        args.setdefault("action", "cancel")
        for key in ("target", "id"):
            if key in cancel:
                args.setdefault(key, cancel[key])
    edit = pending.get("workflow_edit") if isinstance(pending.get("workflow_edit"), dict) else {}
    if "ops" not in args and isinstance(edit.get("ops"), list):
        args["ops"] = edit["ops"]
    if "tab_id" not in args and isinstance(edit.get("tab_id"), str):
        args["tab_id"] = edit["tab_id"]
    runner = pending.get("runner") if isinstance(pending.get("runner"), dict) else {}
    if "scope" not in args and isinstance(runner.get("scope"), str):
        args["scope"] = runner["scope"]
    if "step_id" not in args and isinstance(runner.get("target_step_id"), str):
        args["step_id"] = runner["target_step_id"]
    if "tab_id" not in args and isinstance(runner.get("tab_id"), str):
        args["tab_id"] = runner["tab_id"]
    if "tab_ids" not in args and isinstance(runner.get("tab_ids"), list):
        args["tab_ids"] = runner["tab_ids"]
    if isinstance(runner.get("plans"), list) and runner["plans"]:
        args["_runner_plans"] = runner["plans"]
    if isinstance(runner.get("steps"), list) and runner["steps"]:
        args["_runner_steps"] = runner["steps"]
    toolpack = pending.get("toolpack") if isinstance(pending.get("toolpack"), dict) else {}
    for key in ("path", "name"):
        if key not in args and isinstance(toolpack.get(key), str):
            args[key] = toolpack[key]
    detail = _waiting_call_detail(name, args, messages, lang)
    return ("Pending operation: " if lang == "en" else "待批准的操作：") + detail


def _waiting_name(value: object) -> str:
    """Accept a whole object name, never a fragment of a receipt or an internal path."""
    if not isinstance(value, str) or any(c in value for c in "\r\n\t"):
        return ""
    name = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if name in {".", ".."} or not re.fullmatch(r"[\w .()+@%+-]{1,120}", name):
        return ""
    return name


_SAMPLE_NOISE_RE = re.compile(
    r"\b(?:preflight|completed|finished|failed|passed|proteoforms?|workflow)\b",
    re.I,
)


def _clean_sample_label(value: object) -> str:
    name = _waiting_name(value)
    if not name:
        return ""
    if _SAMPLE_NOISE_RE.search(name):
        return ""
    words = {tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", name)}
    if any(tool in words for tool in tool_registry.ALL_TOOL_NAMES):
        return ""
    return name


def _waiting_names(args: dict, data: dict, *, workflow: bool = False) -> list[str]:
    if workflow:
        datasets = args.get("datasets")
        if not isinstance(datasets, list):
            return []
        return [name for value in datasets if (name := _waiting_name(value))
                and not name.lower().endswith((".fasta", ".fa", ".fas"))]
    for source in (data, args):
        for key in ("sample_name", "task_name"):
            if name := _clean_sample_label(source.get(key)):
                return [name]
        for key in ("dataset_path", "mzml_path", "file_path", "output_path", "path"):
            if name := _waiting_name(source.get(key)):
                return [name]
    return []


def stop_metadata(messages: list, reason_code: str, phase: str = "execution") -> dict:
    _, request = origin(messages)
    return {
        "task_continuation_stopped": "unverified" if reason_code == "waiting_approval" else reason_code,
        "reason_code": reason_code, "phase": phase, "remaining": [request[:600]],
    }


def stop_reason(reason_code: str, lang: str) -> str:
    reasons = {
        "waiting_approval": ("The operation is awaiting your approval.", "操作正在等待你的批准。"),
        "user_stopped": ("Stopped at the user's request.", "已按用户请求停止。"),
    }
    return reasons[reason_code][0 if lang == "en" else 1]


def _receipt_content(message: ToolMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part if isinstance(part, str) else part.get("text", "")
                         for part in content if isinstance(part, str)
                         or isinstance(part, dict) and isinstance(part.get("text"), str))
    return ""


def _receipt_details(message: ToolMessage) -> tuple[str, str, dict]:
    text = _receipt_content(message)
    try:
        result = json.loads(text)
    except (TypeError, ValueError):
        result = None
    if isinstance(result, dict):
        code = result.get("error_code")
        code = code if isinstance(code, str) and re.fullmatch(r"[A-Z0-9_]{1,80}", code) else ""
        line = next((result[k] for k in ("message", "error_message", "error")
                     if isinstance(result.get(k), str)), "")
        return code, next(iter(line.splitlines()), ""), result
    if tool_result_storage.is_handle(text):
        text = tool_result_storage.handle_receipt(text) or ""
    return "", next(iter(text.splitlines()), ""), {}


def _stop_visible_text(text: str, messages: list, lang: str, *, receipt: bool = False,
                       registered_only: bool = False) -> str:
    replacement = "recorded details" if lang == "en" else "已记录的详情"
    if receipt:
        decoder = json.JSONDecoder()
        parts, offset = [], 0
        while offset < len(text):
            found = [(text.find(char, offset), char) for char in "{[" if text.find(char, offset) >= 0]
            if not found:
                parts.append(text[offset:])
                break
            start, _ = min(found)
            try:
                value, length = decoder.raw_decode(text[start:])
            except ValueError:
                parts.append(text[offset:start + 1])
                offset = start + 1
                continue
            if isinstance(value, (dict, list)):
                parts.extend((text[offset:start], replacement))
                offset = start + length
            else:
                parts.append(text[offset:start + 1])
                offset = start + 1
        text = "".join(parts)
    text = re.sub(r"\bnode_id\b(?:\s*[:=]\s*['\"]?[\w.-]+['\"]?)?", replacement, text, flags=re.I)

    def redact_ids(value, depth=0):
        nonlocal text
        if depth > 4:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "node_id" and isinstance(item, str) and len(item) >= 8:
                    text = text.replace(item, replacement)
                elif isinstance(item, (dict, list)):
                    redact_ids(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                redact_ids(item, depth + 1)

    for message in messages:
        if isinstance(message, AIMessage):
            redact_ids(message.tool_calls)
        elif isinstance(message, ToolMessage):
            redact_ids(_receipt_details(message)[2])
    return _visible_action_text(messages, lang, redact_calls=receipt, registered_only=registered_only)(text)


def _call_end(text: str, opening: int) -> int | None:
    depth, quote, escaped = 0, '', False
    for index in range(opening, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                quote = ''
        elif char in "'\"`":
            quote = char
        elif char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _review_visible_text(text: str, messages: list, lang: str, *, registered_only: bool = False) -> str:
    """Describe calls with JSON arguments while keeping unrelated review text intact."""
    names = set(tool_registry.ALL_TOOL_NAMES)
    for message in messages:
        if isinstance(message, AIMessage):
            names.update(call.get("name") for call in message.tool_calls if isinstance(call.get("name"), str))
        elif isinstance(message, ToolMessage) and isinstance(message.name, str):
            names.add(message.name)
    names = {name for name in names if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name)}
    choices = "|".join(map(re.escape, sorted(names, key=len, reverse=True))) or r"(?!)"
    calls = re.compile(r"(?<![\w/\\.-])(?:" + choices + r")(?![\w/\\-]|\.\w)\s*\(", re.I)
    decoder = json.JSONDecoder()
    replacement = "the recorded action" if lang == "en" else "已记录的操作"
    parts, offset = [], 0
    for match in calls.finditer(text):
        if match.start() < offset:
            continue
        if registered_only:
            end = _call_end(text, match.end() - 1)
            if end is not None:
                parts.extend((text[offset:match.start()], replacement))
                offset = end
            continue
        start = match.end()
        while start < len(text) and text[start].isspace():
            start += 1
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        while end < len(text) and text[end].isspace():
            end += 1
        if isinstance(value, (dict, list)) and end < len(text) and text[end] == ")":
            parts.extend((text[offset:match.start()], replacement))
            offset = end + 1
    parts.append(text[offset:])
    result = "".join(parts)
    return result if registered_only else _stop_visible_text(result, messages, lang)


def _waiting_visible_text(text: str, messages: list, lang: str, *, receipt: bool = False,
                          registered_only: bool = False) -> str:
    """Keep request-derived text intact when describing a generated action or receipt."""
    request = origin(messages)[1]
    if text and text in request:
        return text
    protected = []
    fragments = re.findall(r"`([^`\n]+)`", request)
    if registered_only and not receipt:
        for call in re.finditer(r"(?<![\w/\\.-])[A-Za-z_][A-Za-z0-9_.-]*\s*\(", request):
            end = _call_end(request, call.end() - 1)
            if end is not None:
                fragments.append(request[call.start():end])
        decoder = json.JSONDecoder()
        end_of_value = 0
        for match in re.finditer(r"[\[{]", request):
            start = match.start()
            if start < end_of_value:
                continue
            try:
                value, end = decoder.raw_decode(request, start)
            except ValueError:
                continue
            if not isinstance(value, (dict, list)):
                continue
            end_of_value = end
            fragments.append(request[start:end])
            call = re.search(r"(?<![\w.])[A-Za-z_][\w.-]*\s*\(\s*$", request[:start])
            closing = end
            while closing < len(request) and request[closing].isspace():
                closing += 1
            if call and closing < len(request) and request[closing] == ")":
                fragments.append(request[call.start():closing + 1])
    for fragment in sorted(set(fragments), key=len, reverse=True):
        if fragment in text:
            marker = f"\ue000{len(protected)}\ue001"
            text = text.replace(fragment, marker)
            protected.append((marker, fragment))
    if not receipt:
        text = _review_visible_text(text, messages, lang, registered_only=registered_only)
    decoder, parts, offset = json.JSONDecoder(), [], 0
    replacement = "recorded details" if lang == "en" else "已记录的详情"

    def action_structure(value):
        if isinstance(value, dict):
            keys = {str(key).lower() for key in value}
            if keys & {"node_id", "tool_call_id", "tool_name", "tool_calls", "function_call"}:
                return True
            if keys & {"name", "tool"} and keys & {"args", "arguments", "parameters"}:
                return True
            return any(action_structure(item) for item in value.values())
        return isinstance(value, list) and any(action_structure(item) for item in value)

    for match in re.finditer(r"[\[{]", text):
        start = match.start()
        if start < offset:
            continue
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            if registered_only:
                continue
            if re.match(r'(?:\{\s*"|\[\s*(?:\{|"|-?\d|true|false|null))', text[start:]):
                parts.extend((text[offset:start], replacement))
                offset = len(text)
                break
            continue
        if registered_only and not action_structure(value):
            parts.extend((text[offset:start], text[start:end]))
            offset = end
            continue
        if isinstance(value, (dict, list)):
            parts.extend((text[offset:start], replacement))
            offset = end
    text = "".join(parts) + text[offset:]
    if receipt:
        text = _stop_visible_text(text, messages, lang, receipt=True)
    for marker, fragment in protected:
        text = text.replace(marker, fragment)
    return text


def _waiting_summary_text(text: str, messages: list, lang: str, *, receipt: bool = False) -> str:
    """Present generated waiting details while preserving expressions supplied by the user."""
    request = origin(messages)[1]
    if text and text in request:
        return text

    patterns = (
        r"`([^`\n]+)`",
        r"(?<![\w/\\])(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\((?:[^()\n]|\([^()\n]*\))*\)",
        r"(?<![\w/\\])--?[\w-]+(?:=(?:'[^']*'|\"[^\"]*\"|[^\s,;!?。]+))?",
        r"(?<![\w/\\])[A-Za-z_]\w*\s*=\s*(?:'[^']*'|\"[^\"]*\"|[^\s,;!?。]+)",
        r"(?<![\w/\\])(?:[A-Za-z]:)?(?:[/\\]|[\w.@%+-]+[/\\])"
        r"(?:[\w.@%+=-]+[/\\])*[\w.@%+=-]+",
        r"(?<![\w/\\])[\w@%+-]+(?:\.[\w@%+-]+)+(?![\w/\\])",
        r"(?<!\w)(?:run|job|node|tab|step)[-_][\w-]+",
    )
    spans = []
    for index, pattern in enumerate(patterns):
        for match in re.finditer(pattern, request):
            start, end = match.span(1) if index == 0 else match.span()
            if index in (2, 3):
                while end > start and request[end - 1] in ".,:":
                    end -= 1
            spans.append((start, end))
    decoder = json.JSONDecoder()
    end_of_value = 0
    for match in re.finditer(r"[\[{]", request):
        if match.start() < end_of_value:
            continue
        try:
            value, end = decoder.raw_decode(request, match.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(value, (dict, list)):
            spans.append((match.start(), end))
            end_of_value = end
    fragments = set()
    furthest = -1
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        if end > furthest:
            fragments.add(request[start:end])
            furthest = end
    protected = []
    for fragment in sorted(fragments, key=len, reverse=True):
        if fragment and fragment in text:
            marker = f"\ue100{len(protected)}\ue101"
            text = text.replace(fragment, marker)
            protected.append((marker, fragment))

    labels = {
        "run_id": ("the task", "任务"), "job_id": ("the task", "任务"),
        "pid": ("the background job", "后台作业"), "tab_id": ("the workspace", "工作区"),
        "step_id": ("the step", "步骤"), "node_id": ("the step", "步骤"),
        "tool_call_id": ("the operation", "操作"),
    }
    identifiers = []

    def collect(value, depth=0):
        if depth > 5:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if key in labels and isinstance(item, (str, int)) and not isinstance(item, bool) and len(str(item)) >= 4:
                    identifiers.append((key, str(item)))
                elif isinstance(item, (dict, list)):
                    collect(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                collect(item, depth + 1)

    for message in messages:
        if isinstance(message, AIMessage):
            collect(message.tool_calls)
        elif isinstance(message, ToolMessage):
            collect(_receipt_details(message)[2])
    for _, identifier in sorted(set(identifiers), key=lambda item: len(item[1]), reverse=True):
        token = r"(?<![A-Za-z0-9_])" + re.escape(identifier) + r"(?![A-Za-z0-9_])"
        if not re.search(token, request, re.I):
            continue

        def protect(match):
            marker = f"\ue100{len(protected)}\ue101"
            protected.append((marker, match.group(0)))
            return marker

        text = re.sub(token, protect, text, flags=re.I)
    text = _waiting_visible_text(text, messages, lang, receipt=receipt)
    action = "the operation" if lang == "en" else "该操作"
    text = re.sub(r"(?:the recorded action|已记录的操作)(?:\s*\((?:[^()\n]|\([^()\n]*\))*\))?",
                  action, text, flags=re.I)
    keys = "|".join(labels)
    text = re.sub(r"\s*;\s*(?:" + keys + r")\s*(?:=|:|：)\s*"
                  r"(?:'[^']*'|\"[^\"]*\"|[\w.-]+)(?=\s*(?:;|$))", "", text, flags=re.I)
    for key, label in labels.items():
        value = r"(?:\s*(?:=|:|：)\s*(?:'[^']*'|\"[^\"]*\"|[\w.-]+)"
        value += r"|\s+\d+)" if key == "pid" else ")"
        pattern = r"(?<![\w/\\.-])" + key + r"\b" + value + "?"
        text = re.sub(pattern, label[0 if lang == "en" else 1], text, flags=re.I)
    for key, identifier in sorted(set(identifiers), key=lambda item: len(item[1]), reverse=True):
        if key == "pid":
            continue
        label = labels[key][0 if lang == "en" else 1]
        prefix = {"tab_id": r"(?:tab(?:\s+id)?|标签页)\s+",
                  "step_id": r"(?:step(?:\s+id)?|步骤)\s+"}.get(key, "")
        boundary = r"(?<![\w/\\.-])"
        ending = r"(?![\w/\\-]|\.\w)"
        if prefix:
            text = re.sub(boundary + prefix + re.escape(identifier) + ending, lambda _: label, text, flags=re.I)
        if re.search(r"[\d-]", identifier):
            text = re.sub(boundary + re.escape(identifier) + ending, lambda _: label, text, flags=re.I)
    for key, label in (("tab", labels["tab_id"]), ("step", labels["step_id"])):
        pattern = r"(?<![\w/\\.-])" + key + r"[-_](?=[\w-]*\d)[\w-]+(?![\w/\\-]|\.\w)"
        text = re.sub(pattern, label[0 if lang == "en" else 1], text, flags=re.I)
    for marker, fragment in protected:
        text = text.replace(marker, fragment)
    return text



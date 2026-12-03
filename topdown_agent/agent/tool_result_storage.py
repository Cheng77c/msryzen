"""L0 — tool-result reference layer (Spec A §3).

Tool-agnostic safety net: any ToolMessage content larger than
``TOOL_RESULT_SPILL_CHARS`` is written verbatim to
the thread's tool-results directory and the inline content is
replaced by a small ``<persisted-tool-result …>`` handle carrying a bounded
preview plus the path of the spilled file, which ``read_file`` can page through.

Per-turn aggregate budget (``TOOL_RESULT_TURN_BUDGET_CHARS``) counts everything
this user turn has left inline — earlier batches of the same turn included, via
``already_inlined`` — but only the CURRENT batch's results are candidates for
spilling, so decisions made earlier are never revisited and the prefix cache
stays stable (cf. CC enforceToolResultBudget).
"""
from __future__ import annotations

import ast
import logging
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.messages import ToolMessage

from topdown_agent.agent.compaction_config import (
    TOOL_RESULT_ARCHIVE_CHARS,
    TOOL_RESULT_PREVIEW_CHARS,
    TOOL_RESULT_SPILL_CHARS,
    TOOL_RESULT_TURN_BUDGET_CHARS,
)
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.workspace.layout import TOOL_RESULTS_SUBDIR, thread_state_dir

_log = logging.getLogger(__name__)
_HANDLE_PREFIX = "<persisted-tool-result"

#: Results never replaced by a handle: a skill is instructions the agent loaded
#: in order to read. The tool-integration skill (41 KB) came back as a 2,000-char
#: preview every time, so the part an agent integrating Comet needed (the
#: `-N<base>` / tool_appends_suffix rule) never reached it, and it reloaded the
#: skill turn after turn (pruk2026 PXD060431). Compaction already stubs an old
#: load and says to reload it.
_NEVER_SPILL = frozenset({"load_skill"})

_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.:-]")


def _safe_id(tool_call_id: str) -> str:
    return _ID_SANITIZE_RE.sub("_", tool_call_id)


def counts_toward_turn_budget(tool_name: str | None) -> bool:
    """A skill stays whole, so it does not use up the budget the other results
    share: a 41 KB skill loaded a few times in one turn spent it all, and every
    later result, even a few hundred bytes, came back as a handle."""
    return tool_name not in _NEVER_SPILL


def is_handle(content: str) -> bool:
    """True if ``content`` is already an L0 handle (idempotent re-spill guard)."""
    return content.startswith(_HANDLE_PREFIX)


def results_dir(workspace_root: str | Path, thread_id: str) -> Path:
    """Locate the archive for one thread without touching the filesystem."""
    return thread_state_dir(workspace_root, thread_id) / TOOL_RESULTS_SUBDIR


def _archive_file(workspace_root: str | Path, relative: Path) -> Path:
    path = Path(workspace_root).expanduser().resolve() / relative
    if path.resolve() != path:
        raise PathBoundsError("tool result path must stay in its thread directory")
    return path


def _archive_relative_path(tool_call_id: str, thread_id: str) -> Path:
    return results_dir(".", thread_id) / f"{_safe_id(tool_call_id)}.txt"


def _write_archive(content: str, workspace_root: str | Path, relative: Path) -> None:
    path = _archive_file(workspace_root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_archive(content: str, *, tool_call_id: str, workspace_root: str | Path, thread_id: str) -> str:
    """Write a plain-text archive and return its workspace-relative path."""
    relative = _archive_relative_path(tool_call_id, thread_id)
    _write_archive(content, workspace_root, relative)
    return relative.as_posix()


def _try_write_archive(content: str, *, tool_call_id: str,
                       workspace_root: str | Path, thread_id: str) -> str | None:
    # Invalid thread identifiers remain errors even when the archive write is optional.
    relative = _archive_relative_path(tool_call_id, thread_id)
    try:
        _write_archive(content, workspace_root, relative)
    except (OSError, PathBoundsError) as exc:
        _log.warning("archiving tool result failed (non-fatal): %s", exc)
        return None
    return relative.as_posix()


def _unarchived_preview(content: str) -> str:
    notice = "\n[已截断：工具结果未能落盘。]\n"
    available = TOOL_RESULT_ARCHIVE_CHARS - len(notice)
    tail = available // 2
    return content[:available - tail] + notice + content[-tail:]


HANDLE_CLOSE = "</persisted-tool-result>"


def final_receipt(text: str) -> str:
    """The execution receipt line a command result ends with (``[Command …]``), or the last
    line when there is none. A trailing permission-rules note does not replace it."""
    receipt = text.rstrip()
    output, separator, note = receipt.rpartition("\n[Permission rules: ")
    # An appended explanation must not replace the final execution receipt.
    if separator and note.endswith("]") and not re.search(r"(?m)^\[Command ", note):
        receipt = output.rstrip()
    return receipt.rsplit("\n", 1)[-1]


def handle_receipt(content: str) -> str:
    """The original result's receipt line carried by a handle, or ``""``."""
    lines = content.rstrip().split("\n")
    if is_handle(content) and len(lines) >= 2 and lines[-1] == HANDLE_CLOSE and lines[-2].startswith("[Command "):
        return lines[-2]
    return ""


def _build_handle(tool_name: str, tool_call_id: str, byte_len: int, preview: str,
                  receipt: str = "", *, path: str) -> str:
    # A command's final receipt line stays visible, so its outcome is judged by the
    # original result rather than by the handle.
    receipt_line = (f"{receipt}\n" if receipt.startswith("[Command ") and receipt.endswith("]")
                    and len(receipt) <= 300 else "")
    return (
        f'<persisted-tool-result tool="{tool_name}" id="{tool_call_id}" '
        f'bytes="{byte_len}">\n'
        f"预览（前 {TOOL_RESULT_PREVIEW_CHARS} 字符）:\n"
        f"{preview}\n"
        f'完整结果已落盘在 {path}（纯文本），'
        f"先读摘要或 facts；需要具体数值时对该文件按条件查询（grep 或筛选列），"
        f"不要逐页通读。\n"
        f"{receipt_line}"
        f"{HANDLE_CLOSE}"
    )


def _persist(content: str, *, tool_name: str, tool_call_id: str,
             workspace_root: str | Path, thread_id: str) -> str:
    path = _try_write_archive(content, tool_call_id=tool_call_id,
                              workspace_root=workspace_root, thread_id=thread_id)
    if path is None:
        return _unarchived_preview(content)
    return _build_handle(tool_name, tool_call_id, len(content.encode("utf-8")),
                         content[:TOOL_RESULT_PREVIEW_CHARS], final_receipt(content), path=path)


def archive_tool_result(content: str, *, tool_call_id: str,
                        workspace_root: str | Path, thread_id: str) -> str:
    """Archive an inline result for future checkpoints, returning the text to keep inline."""
    if is_handle(content) or len(content) <= TOOL_RESULT_ARCHIVE_CHARS:
        return content
    path = _try_write_archive(content, tool_call_id=tool_call_id,
                              workspace_root=workspace_root, thread_id=thread_id)
    return _unarchived_preview(content) if path is None else content


def verified_receipt_content(message: ToolMessage, workspace_root: str | None, *,
                             thread_id: str | None = None) -> str | None:
    """Return inline content or the archive that reproduces this thread's handle."""
    handle = str(message.content)
    if not is_handle(handle):
        return handle
    header = f'<persisted-tool-result tool="{message.name}" id="{message.tool_call_id}" '
    if (not workspace_root or not thread_id or not handle.startswith(header)
            or not handle.rstrip().endswith(HANDLE_CLOSE)):
        return None
    try:
        relative = _archive_relative_path(message.tool_call_id, thread_id)
        with _archive_file(workspace_root, relative).open("rb") as stream:
            raw = stream.read(2_000_001)
        if len(raw) > 2_000_000:
            return None
        content = raw.decode("utf-8")
        rebuilt = _build_handle(message.name or "tool", message.tool_call_id, len(raw),
                                content[:TOOL_RESULT_PREVIEW_CHARS], final_receipt(content), path=relative.as_posix())
        return content if rebuilt == handle else None
    except (OSError, ValueError, RuntimeError):
        return None


def _archive_path(value: str, thread_id: str | None) -> bool:
    parts = PurePosixPath(value.replace("\\", "/")).parts
    if len(parts) < 3 or parts[-2] != TOOL_RESULTS_SUBDIR or ".." in parts:
        return False
    owner = parts[-3]
    if thread_id is not None and owner != thread_id:
        return False
    try:
        archive = results_dir(".", owner).parts
    except PathBoundsError:
        return False
    return parts[-len(archive) - 1:-1] == archive


def _python_reads_archive(code: str, thread_id: str | None) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    has_archive = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            has_archive |= _archive_path(node.value, thread_id)
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name in {"write", "writelines", "write_text", "write_bytes", "dump",
                    "to_csv", "to_json", "to_excel", "to_parquet", "to_pickle"}:
            return False
        if name == "open":
            # Builtin/io.open take a path first; Path.open takes the mode first.
            mode_index = 0 if (isinstance(func, ast.Attribute)
                               and getattr(func.value, "id", "") not in {"io", "builtins"}) else 1
            mode = next((k.value for k in node.keywords if k.arg == "mode"),
                        node.args[mode_index] if len(node.args) > mode_index else ast.Constant("r"))
            if not isinstance(mode, ast.Constant) or mode.value not in {"r", "rt", "rb"}:
                return False
    return has_archive


def reads_tool_results(tool_name: str, tool_args: dict | None, *, thread_id: str | None = None) -> bool:
    """Only file readers qualify; mentioning the directory must not discard output."""
    args = tool_args or {}
    if tool_name == "read_file":
        return _archive_path(str(args.get("file_path") or ""), thread_id)
    if tool_name == "python_kernel":
        return _python_reads_archive(str(args.get("code") or ""), thread_id)
    if tool_name != "bash":
        return False
    commands = args.get("commands", args.get("command", ""))
    if isinstance(commands, list):
        return bool(commands) and all(
            reads_tool_results("bash", {"commands": command}, thread_id=thread_id) for command in commands)
    if not isinstance(commands, str):
        return False
    # A workspace prefix is common on both shell readers and Python heredocs.
    commands = re.sub(r"^\s*cd\s+(?:'[^']*'|\"[^\"]*\"|[^\s;&|<>]+)\s*&&\s*", "", commands, count=1)
    if "\n" in commands:
        heredoc = re.fullmatch(r"python(?:3(?:\.\d+)?)?\s+-\s+<<\s*(['\"]?)(\w+)\1\n(.*?)\n\2\s*",
                               commands, re.DOTALL)
        return bool(heredoc and _python_reads_archive(heredoc[3], thread_id))
    try:
        lexer = shlex.shlex(commands, posix=True, punctuation_chars=";&|()<>")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return False
    if not tokens or any(t in {"||", "&", "(", ")", ">", ">>", "<<"} for t in tokens):
        return False
    pipelines: list[list[list[str]]] = [[[]]]
    for token in tokens:
        if token in {";", "&&"}:
            pipelines.append([[]])
        elif token == "|":
            pipelines[-1].append([])
        else:
            pipelines[-1][-1].append(token)
    if tokens[-1] == ";":
        pipelines.pop()
    readers = {"cat", "head", "tail", "sed", "grep", "rg", "awk", "cut", "wc", "sort", "uniq",
               "jq", "less", "more", "nl", "od", "xxd", "strings", "column"}
    for stages in pipelines:
        if any(not stage or Path(stage[0]).name not in readers for stage in stages[1:]):
            return False
        first = stages[0]
        if (len(first) == 3 and re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(first[0]).name)
                and first[1] == "-c"):
            if not _python_reads_archive(first[2], thread_id):
                return False
        elif not (first and Path(first[0]).name in readers
                  and any(_archive_path(t, thread_id) for t in first[1:] if not t.startswith("-"))):
            return False
    return True


def _truncate_read(content: str, thread_id: str, limit: int = TOOL_RESULT_SPILL_CHARS) -> str:
    if len(content) <= limit:
        return content
    archive = results_dir(".", thread_id).as_posix()
    hint = f"\n[已截断：请对原 {archive}/ 纯文本按条件查询或缩小读取范围；未生成新句柄。]\n"
    if limit <= len(hint):
        # The budget is soft by this small notice: silence causes repeated reads.
        return (f"[Turn output limit reached; content remains in the original {archive}/ archive. "
                "Narrow the query.]")
    available = limit - len(hint)
    tail = min(2000, available // 2)
    return content[:available - tail] + hint + (content[-tail:] if tail else "")


def spill_tool_result(content: str, *, tool_name: str, tool_call_id: str,
                      workspace_root: str | Path, thread_id: str, tool_args: dict | None = None) -> str:
    """Single-result rule: persist + handle when over the spill threshold."""
    if (is_handle(content) or len(content) <= TOOL_RESULT_SPILL_CHARS
            or tool_name in _NEVER_SPILL):
        return content
    if reads_tool_results(tool_name, tool_args, thread_id=thread_id):
        return _truncate_read(content, thread_id)
    return _persist(content, tool_name=tool_name, tool_call_id=tool_call_id,
                    workspace_root=workspace_root, thread_id=thread_id)


def enforce_turn_budget(items: list[dict[str, Any]], *,
                        workspace_root: str | Path, thread_id: str,
                        already_inlined: int = 0) -> list[dict[str, Any]]:
    """Aggregate per-turn budget (Spec A §3.3).

    ``items`` is a list of mutable dicts ``{content, tool_name, tool_call_id}``
    for results produced in THIS batch (after the single-result rule already
    ran). ``already_inlined`` is how many characters of tool results the same
    user turn has left inline in earlier batches — without it, an agent that
    calls tools 20 times in one turn gets 20 independent budgets. If the total
    exceeds the budget, spill the largest still-inline results of this batch
    first — forcibly, regardless of the single-result threshold — until the
    total is back under budget. Mutates and returns ``items``.
    """
    total = already_inlined + sum(len(it["content"]) for it in items
                                  if counts_toward_turn_budget(it["tool_name"]))
    if total <= TOOL_RESULT_TURN_BUDGET_CHARS:
        return items
    inline_largest_first = sorted(
        (it for it in items if not is_handle(it["content"])
         and counts_toward_turn_budget(it["tool_name"])
         and not reads_tool_results(it["tool_name"], it.get("tool_args"), thread_id=thread_id)),
        key=lambda it: len(it["content"]), reverse=True,
    )
    for it in inline_largest_first:
        if total <= TOOL_RESULT_TURN_BUDGET_CHARS:
            break
        before = len(it["content"])
        it["content"] = _persist(
            it["content"], tool_name=it["tool_name"],
            tool_call_id=it["tool_call_id"], workspace_root=workspace_root, thread_id=thread_id,
        )
        total -= before - len(it["content"])
    reads = [it for it in items if not is_handle(it["content"])
             and reads_tool_results(it["tool_name"], it.get("tool_args"), thread_id=thread_id)]
    remaining = max(0, TOOL_RESULT_TURN_BUDGET_CHARS - total
                    + sum(len(it["content"]) for it in reads))
    for i, it in enumerate(sorted(reads, key=lambda it: len(it["content"]))):
        it["content"] = _truncate_read(it["content"], thread_id, remaining // (len(reads) - i))
        remaining = max(0, remaining - len(it["content"]))
    return items


def read_tool_result(*, tool_call_id: str, offset: int, limit: int,
                     workspace_root: str | Path, thread_id: str) -> str:
    """Paged plain-text read of a spilled result (Spec A §3.4).

    Deliberately NOT routed through ``read_file`` (which has a 64KB cap and
    source-code line semantics that would re-bloat the result). Raises
    ``FileNotFoundError`` if the archive is missing (spilled files live under
    ``state/threads/<thread>/`` and are removed only when the conversation is
    deleted) and ``ValueError`` when offset is at or past the end of the result
    (you have read everything), so the tool wrapper can tell the agent to
    re-run rather than silently return nothing.
    """
    path = _archive_file(workspace_root, _archive_relative_path(tool_call_id, thread_id))
    if not path.exists():
        raise FileNotFoundError(
            f"No persisted tool result for id={tool_call_id!r} "
            f"(archive not found; re-run the tool)."
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    if offset < 0 or offset >= len(text):
        raise ValueError(
            f"offset {offset} out of range for result id={tool_call_id!r} "
            f"(length {len(text)})."
        )
    end = offset + max(int(limit), 1)
    chunk = text[offset:end]
    if end < len(text):
        chunk += f"\n… [truncated; continue with offset={end}]"
    return chunk

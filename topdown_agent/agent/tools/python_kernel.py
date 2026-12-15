"""`python_kernel` — a Python session that survives between tool calls.

The sibling of `bash` for the half of exploration that is not a shell command.
`bash` starts a fresh sandbox per call, so a loaded DataFrame, a fitted model
and an opened file all die with the command that made them; the usual
workaround — write a script, run it, write the next script that re-reads
everything — costs a file and a re-parse per question asked.

Where it sits between the two neighbours (architecture §10.3):

* results that must be consumed downstream, or need lineage → `run_workflow`;
* a one-off shell command → `bash`;
* poking at data across several steps → here.

Output is head/tail capped for the same reason `bash`'s is: a DataFrame dump
costs more context than the answer it contains. What is cut is not lost — the
full text goes to the tool-results directory the L0 result layer already
owns, and `read_file` pages through it.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent import inplace_guard
from topdown_agent.agent import tool_result_storage as _trs
from topdown_agent.agent.tools._availability import NEXT_UNAVAILABLE
from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalInt,
    ToolOptionalStr,
    exception_to_error,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _resolve_workspace
from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.service import kernel_host
from topdown_agent.service.limits import (
    files_cut_at_size_limit,
    files_written_since,
    resolve_limits,
    size_limit_note,
    stopped_writing_note,
)
from topdown_agent.workspace import WorkspaceNotSelectedError

#: Inline budget, per call. Four thousand characters is about sixty lines of
#: printed output at each end — enough to see what a snippet did and how it
#: ended, and small enough that an accidental dump does not evict the rest of
#: the conversation.
HEAD_CHARS = 4096
TAIL_CHARS = 4096

_ACTIONS = ("exec", "reset")
_NEXT_ACTION = f"Use one of: {', '.join(_ACTIONS)}."
_NEXT_CODE = "Send the Python code to run in code."


def _truncate(text: str) -> tuple[str, bool]:
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text, False
    cut = len(text) - HEAD_CHARS - TAIL_CHARS
    return (f"{text[:HEAD_CHARS]}\n... [{cut} characters omitted from the middle] ...\n"
            f"{text[-TAIL_CHARS:]}"), True


def _render(result, *, spill_path: str | None) -> str:
    parts: list[str] = []
    if result.restarted:
        parts.append("[kernel: started a new session; variables defined earlier are not available]")
    body, _ = _truncate(result.output)
    if body:
        parts.append(body.rstrip("\n"))
    if spill_path is not None:
        note = f"[full output saved to {spill_path}; page through it with read_file]"
        if result.truncated:
            note = (f"[this run produced {result.output_bytes} bytes of output; the "
                    f"head and tail halves were saved to {spill_path}]")
        parts.append(note)
    if result.value is not None:
        value, _ = _truncate(result.value)
        parts.append(f"=> {value}")
    if result.error:
        parts.append(f"[Error]\n{result.error.rstrip()}")
    footer = f"[python_kernel {result.duration_ms} ms · cwd={result.cwd}]"
    parts.append(footer)
    return "\n".join(p for p in parts if p)


async def _render_execution(result: kernel_host.ExecResult, *, workspace: str, thread_id: str, started: float) -> str:
    spill_path = None
    if len(result.output) > HEAD_CHARS + TAIL_CHARS:
        try:
            spill_path = await asyncio.to_thread(
                _trs.write_archive, result.output, tool_call_id=f"python_kernel-{uuid.uuid4().hex[:12]}",
                workspace_root=workspace, thread_id=thread_id)
        except (OSError, PathBoundsError) as exc:
            # Keep the head and tail available if the archive could not be written.
            result.error = (result.error or "") + f"\n[output could not be saved: {exc}]"
    rendered = _render(result, spill_path=spill_path)
    if result.timed_out:
        written = await asyncio.to_thread(files_written_since, workspace, started)
        if written:
            rendered += ("\n" + stopped_writing_note(written, workspace)
                         + " Run it again with a longer timeout_s and let it finish.")
    fsize = resolve_limits("python_kernel", kernel_host.KERNEL_LIMITS_DEFAULT, None).fsize_bytes
    if fsize is not None:
        cut = await asyncio.to_thread(files_cut_at_size_limit, workspace, fsize, started)
        if cut:
            rendered += "\n" + size_limit_note(cut, fsize, workspace)
    return rendered


_NEXT_TIMEOUT = (
    f"Use timeout_s between 1 and {kernel_host.MAX_EXEC_TIMEOUT_S} seconds, "
    "or use bash or run_workflow for longer computations."
)


class PythonKernelSchema(ToolArgsSchema):
    action: Literal["exec", "reset"] = Field(description="exec = 在常驻会话里执行代码；reset = 丢弃会话重来。")
    code: ToolOptionalStr = Field(
        default=None,
        description="action=exec 时要执行的 Python 代码；末行是表达式时会回显它的值。")
    timeout_s: ToolOptionalInt = Field(
        default=None,
        ge=1,
        le=kernel_host.MAX_EXEC_TIMEOUT_S,
        description=(
            f"本次执行的超时秒数，默认 {kernel_host.DEFAULT_EXEC_TIMEOUT_S}，上限 "
            f"{kernel_host.MAX_EXEC_TIMEOUT_S}；超时会终止整棵进程树并丢弃会话，"
            "长时间计算请改用 bash 或 run_workflow。"
        ),
    )


async def _run_kernel_action(
    adapter: object, action: str, code: str | None, timeout_s: int | None, config: RunnableConfig | None,
) -> str:
    if action not in _ACTIONS:
        return tool_error("INVALID_ARGUMENT", f"Unknown action {action!r}.", _NEXT_ACTION, field="action")
    if timeout_s is not None and (timeout_s <= 0 or timeout_s > kernel_host.MAX_EXEC_TIMEOUT_S):
        return tool_error(
            "INVALID_ARGUMENT",
            f"timeout_s ({timeout_s}s) must be between 1 and {kernel_host.MAX_EXEC_TIMEOUT_S}s.",
            _NEXT_TIMEOUT,
            field="timeout_s",
        )
    if (why := kernel_host.kernel_problem()) is not None:
        return tool_error("PYTHON_UNAVAILABLE", f"python_kernel cannot start: {why}.", NEXT_UNAVAILABLE)
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if not thread_id:
        return exception_to_error(WorkspaceNotSelectedError("Missing thread id"), "python_kernel")
    try:
        thread_id = check_ident(thread_id, "thread id")
    except PathBoundsError as exc:
        return tool_error("INVALID_ARGUMENT", str(exc), "Use a valid conversation ID.")
    ws = await _resolve_workspace(adapter, config)
    kernel = await kernel_host.get_kernel(thread_id, str(ws.root))
    if action == "reset":
        await kernel.reset()
        return "[python_kernel: session reset; variables and the working directory are back to their initial state]"
    if not code or not code.strip():
        return tool_error("INVALID_ARGUMENT", "action=exec needs the code argument.", _NEXT_CODE, field="code")
    snap = await asyncio.to_thread(inplace_guard.snapshot_customer_files, ws.root, thread_id)
    started = time.time()
    result = await kernel.execute(code, timeout_s=timeout_s)
    rendered = await _render_execution(result, workspace=str(ws.root), thread_id=thread_id, started=started)
    report = await asyncio.to_thread(inplace_guard.detect_customer_changes, snap, thread_id)
    return inplace_guard.append_receipt_note(rendered, report)


def build_python_kernel_tools(adapter) -> list[BaseTool]:
    """Build the persistent-Python-session tool."""

    async def python_kernel(
        action: str,
        code: str | None = None,
        timeout_s: int | None = None,
        config: RunnableConfig = None,
    ) -> str:
        return await _run_kernel_action(adapter, action, code, timeout_s, config)

    return [
        StableStructuredTool.from_function(
            coroutine=python_kernel,
            name="python_kernel",
            description=(
                "A Python interpreter that stays alive between calls, in the same "
                "filesystem sandbox as bash: variables, imports and the working "
                "directory carry over, so you can load a table once and keep "
                "questioning it. Use it for interactive exploration; use "
                "run_workflow when the result has to feed a downstream step or "
                "needs lineage, and bash for one-off shell commands. The last "
                "line is echoed when it is an expression; printed output is "
                "capped head/tail and the rest is written to a file you can read."
            ),
            args_schema=PythonKernelSchema,
        )
    ]

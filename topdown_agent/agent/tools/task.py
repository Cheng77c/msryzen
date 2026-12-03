"""``task`` — hand a self-contained investigation to a sub-agent (M2 §4).

The sub-agent is a plain ReAct loop over a READ-ONLY slice of the parent's own
tools. Three properties are the whole point of it:

* **its messages never enter the parent thread.** The parent gets one
  structured result; the full exchange is written under the session's
  ``subagents/<task_id>.jsonl`` directory and the result carries only its
  path. This is what keeps delegation from re-inflating the history M9 exists
  to shrink.
* **it can only read.** A sub-agent cannot raise an approval: ``interrupt()``
  inside a tool call makes the whole ``tools`` node re-run on resume, which
  doubles every side effect already applied (M2 §4.2). So a call that would
  change something, or that the permission engine wants to ask about, is
  answered as a failure and handed back to the parent to do itself.
* **it is bounded twice** — tool rounds and wall clock — and a budget that runs
  out returns the partial result instead of raising.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.permissions import decide, is_read_only
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.agent.tool_result import with_status
from topdown_agent.agent.tools import task_integrate, task_subagent_job
from topdown_agent.agent.tools._shared import (
    Field,
    SkipJsonSchema,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalStr,
    _emit,
    _json,
    _make_envelope,
    exception_to_error,
    model_display_path,
    tool_error,
)
from topdown_agent.path_bounds import PathBoundsError, is_within
from topdown_agent.workspace.layout import subagents_dir

#: Hard stop on tool rounds. Same spirit as dream's `_MAX_ITERATIONS_DEFAULT`:
#: a delegated job that has not converged in a dozen rounds is a job the parent
#: needs to re-scope, not one more round away.
TASK_MAX_ITERATIONS = 12
#: Hard stop on wall clock. Checked between rounds, so a single tool that hangs
#: past it is bounded by that tool's own timeout (bash has one), not by this.
TASK_WALL_CLOCK_S = 300.0
#: The result the parent reads inline. Anything longer lives in the transcript.
TASK_SUMMARY_MAX_CHARS = 4000

#: v1 is read-only, end of story (M2 §4.2, P4). `bash` is in because it is the
#: highest-value exploration tool there is; it is judged command by command by
#: the prefix engine like everywhere else, so `ls` gets through and `rm` does
#: not. Nothing that writes files, edits or runs a workflow, touches the
#: knowledge base or starts a sweep is here — and `task` itself is not here
#: either, by construction: it does not exist yet when the table is built.
TASK_TOOL_ALLOWLIST: frozenset[str] = frozenset({
    "read_file", "list_directory", "file_search",
    "find_tools", "load_skill",
    "ptm_lookup",
    "inspect_autosearch",
    "uniprot_search", "uniprot_fetch",
    "bash",
})

#: Which argument names a path, for the mechanically-collected `files_read`.
#: Only these three: a fact the sub-agent *claims* belongs in `findings`, a
#: fact we *observed* belongs here.
_PATH_ARG_BY_TOOL: dict[str, str] = {
    "read_file": "file_path",
    "list_directory": "dir_path",
    "file_search": "dir_path",
}

_SUBAGENT_SYSTEM = """You are a sub-agent. The main agent delegated one self-contained investigation to you and is your only reader — the user never sees your messages.

Rules:
- Your tools are READ-ONLY. You cannot write files, build or run a workflow, or ask the user anything. A call that would change something comes back refused; when that happens, write down what the main agent has to do itself and carry on with what you *can* find out.
- Work from evidence you actually read. Never guess a path, a number, or a file's contents.
- You have at most {max_iterations} tool rounds. Stop as soon as you can answer — unused rounds are not wasted.
- Finish with a plain-text report and NO tool call:
  first line: one sentence answering the task;
  then one `- ` bullet per finding, each naming the file or command it came from.
"""

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")


class TaskSchema(ToolArgsSchema):
    instruction: str = Field(description=(
        "交给子 agent 的任务：要查清什么、在哪里查、判断依据是什么。写成一段自成一体的"
        "说明——子 agent 看不到本轮对话，你没写进来的背景它就没有。"
    ))
    expect: str = Field(default="", description=(
        "你要什么形状的答案（如「每个失败节点一行：节点、工具、失败原因」）。"
    ))
    profile: Literal["investigate", "integrate_tool"] = Field(
        default="investigate",
        description="子 agent 档位：investigate（只读调研）或 integrate_tool（工具集成草稿撰写与核验）。",
    )
    tool_name: ToolOptionalStr = Field(
        default=None,
        description="仅 profile='integrate_tool' 时必填：目标工具名（小写字母数字与连字符）。",
    )
    # Injected by the tools node from the parent's state; deliberately absent
    # from the JSON schema the model sees, because it is not the model's to set.
    parent_permissions: SkipJsonSchema[dict] = Field(default_factory=dict)


def _bullets(text: str) -> list[str]:
    return [m.group(1) for line in text.splitlines() if (m := _BULLET_RE.match(line))]


def _transcript_row(message: BaseMessage) -> dict[str, Any]:
    content = message.content
    row: dict[str, Any] = {
        "role": message.__class__.__name__,
        "content": content if isinstance(content, str) else str(content),
    }
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        row["tool_calls"] = [
            {"name": c.get("name"), "args": c.get("args")} for c in calls
        ]
    if isinstance(message, ToolMessage):
        row["tool"] = message.name
    return row


async def _persist_transcript(
    history: list[BaseMessage], *, task_id: str, workspace_root: str | None,
    thread_id: str | None = None, config: RunnableConfig | None = None,
) -> str:
    """Write the whole exchange out; return its workspace-relative path.

    Returns "" when there is nowhere to write it — a missing transcript must
    never be the reason a finished investigation is thrown away.
    """
    tid = thread_id or (config or {}).get("configurable", {}).get("thread_id")
    if not workspace_root or not tid:
        return ""
    try:
        path = subagents_dir(workspace_root, str(tid)) / f"{task_id}.jsonl"
    except PathBoundsError:
        return ""
    if not is_within(workspace_root, path):
        return ""
    rel = Path(os.path.relpath(path, workspace_root)).as_posix()

    def _write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for message in history:
                handle.write(
                    json.dumps(_transcript_row(message), ensure_ascii=False) + "\n")

    try:
        await asyncio.to_thread(_write)
    except Exception:  # noqa: BLE001 — best effort; the result still stands
        return ""
    return rel


async def _workspace_root(adapter: Any, config: RunnableConfig | None) -> str | None:
    if adapter is None:
        return None
    from topdown_agent.agent.tools.file_ops import _resolve_workspace
    try:
        ws = await _resolve_workspace(adapter, config)
    except Exception:  # noqa: BLE001 — no workspace is a normal state here
        return None
    root = getattr(ws, "root", None)
    return str(root) if root else None


_NEXT_SUBTOOL = "Call only the read-only tools you were given."
_NEXT_SUBAGENT_FAILED = ("Use what data.summary and data.transcript already hold; do the rest yourself "
                         "with read-only tools instead of delegating the same task again.")
_NEXT_HAND_BACK = "Record what is needed in your answer and let the main agent do it."


def _gate_investigate_call(
    name: str, args: dict, parent_state: dict, ws_root: str | None, *, thread_id: str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Check allowlist, read-only predicate, and parent permissions; return (refusal, demo_plan)."""
    if name not in TASK_TOOL_ALLOWLIST:
        return tool_error(
            "TOOL_NOT_ALLOWED_IN_SUBAGENT",
            f"{name} is not available to a sub-agent; only read-only tools are.", _NEXT_HAND_BACK,
        ), None
    if not is_read_only(name, args):
        return tool_error(
            "APPROVAL_REQUIRED_IN_SUBAGENT",
            f"This {name} call would change something, and a sub-agent is read-only.", _NEXT_HAND_BACK,
        ), None
    decision = task_subagent_job.decide_with_thread(
        decide, (name, args, parent_state), workspace_root=ws_root, thread_id=thread_id,
    )
    if decision.behavior != "allow":
        return tool_error(
            "APPROVAL_REQUIRED_IN_SUBAGENT",
            f"This {name} call needs the user's approval ({decision.reason}) and a sub-agent cannot ask.",
            _NEXT_HAND_BACK,
        ), None
    return None, getattr(decision, "demo_sandbox_plan", None)


async def _run_investigate_call(
    call: tuple[str, dict] | tuple[str, dict, str],
    parent_state: dict,
    ws_root: str | None,
    subtools: dict[str, BaseTool],
    config: RunnableConfig,
    files_read: list[str],
) -> str:
    name, args = call[0], call[1]
    call_id = call[2] if len(call) > 2 else ""
    tid_raw = (config.get("configurable") or {}).get("thread_id")
    thread_id = str(tid_raw) if tid_raw else None
    refusal, demo_plan = _gate_investigate_call(name, args, parent_state, ws_root, thread_id=thread_id)
    if refusal is not None:
        return refusal
    if name not in subtools:
        return tool_error("TOOL_NOT_FOUND", f"Unknown tool: {name}", _NEXT_SUBTOOL)
    call_args = dict(args)
    policy = TOOL_POLICY.get(name)
    if policy is not None and policy.boundary_check:
        call_args["elevated_paths"] = parent_state.get("elevated_paths") or []
    try:
        result = await task_subagent_job.ainvoke_with_demo_plan(
            subtools[name], call_args, config, demo_plan, tool_call_id=call_id,
        )
    except Exception as exc:  # noqa: BLE001 — isolation point: one bad call, not a dead loop
        return exception_to_error(exc, name, args)
    path_arg = _PATH_ARG_BY_TOOL.get(name)
    if path_arg and isinstance(args.get(path_arg), str):
        files_read.append(model_display_path(args[path_arg], ws_root) or args[path_arg])
    return result


from topdown_agent.models.factory import get_model


def _bound_model(subtools: list[BaseTool]) -> Any:
    """Resolve the active ``main`` model with sorted ``subtools`` bound natively."""
    return get_model("main", tools=sorted(subtools, key=lambda t: t.name))


_log = logging.getLogger(__name__)


def _summary_model() -> Any:
    """Resolve the active ``main`` model with no tools bound for closing summaries."""
    return get_model("main")


#: What the closing summary call is shown of the tool results: per result and in total.
_SUMMARY_RESULT_CHARS = 1500
_SUMMARY_INPUT_CHARS = 24000


def _closing_summary_messages(brief: str, history: list[BaseMessage]) -> list[BaseMessage]:
    """The brief plus what the sub-agent found, as plain text: no tool calls to replay."""
    found: list[str] = []
    budget = _SUMMARY_INPUT_CHARS
    for m in reversed(history):
        if not isinstance(m, ToolMessage):
            continue
        text = str(m.content)[:_SUMMARY_RESULT_CHARS]
        if len(text) > budget:
            break
        budget -= len(text)
        found.append(f"[{m.name}] {text}")
    found.reverse()
    return [
        SystemMessage(content="You are closing out an investigation. Answer from the material below only."),
        HumanMessage(content=(
            f"Task:\n{brief}\n\nWhat the investigation retrieved:\n" + "\n\n".join(found)
            + "\n\nThe round budget is used up. Without calling any tool, give the conclusion the "
              "task asked for, what the retrieved material supports, and what is still unknown.")),
    ]


def _integrate_hooks() -> task_integrate.TaskRunHooks:
    return task_integrate.TaskRunHooks(
        bound_model=lambda t: _bound_model(t),
        decide=lambda *a, **kw: decide(*a, **kw),
        emit=_emit,
        persist_transcript=_persist_transcript,
        workspace_root=lambda ad, cfg: _workspace_root(ad, cfg),
    )


_TASK_DESCRIPTION = (
    "把一件自成一体的调查或工具集成交给子 agent，只拿回结构化结果。子 agent 独立运行，"
    "过程不进本轮对话，回来只有结果与过程文件。"
    "\n**档位 `profile`**："
    "\n- `investigate`（默认）：跑最多 12 轮**只读**工具，返回结论、逐条依据和读过的文件。"
    "适合要翻很多文件/日志才答得上来的问题或整理事实清单；一两次 read_file / bash 能查到的事"
    "自己查更快，需要改工作区或跑流程的事不要交给此档。"
    "\n- `integrate_tool`：要集成新工具时用 `profile='integrate_tool'`，详见 tool-integration 技能。"
    "需同时提供 `tool_name`（仅小写字母、数字与非首尾连字符），并在 `instruction` 写明程序位置或来源、"
    "用途与已知参数含义；子 agent 只写该工具草稿与集成记录目录，完成探查、清单生成、`check` 与示例冒烟后"
    "交回可注册状态或问题。此档必须单独成批调用，勿与同批其他工具混发。"
    "\n`instruction` 须自成一体（子 agent 看不到本轮对话）；`expect` 写你要什么形状的答案。"
)


def build_task_tools(adapter: Any, sibling_tools: list[BaseTool]) -> list[BaseTool]:
    """Build the ``task`` tool.

    *sibling_tools* is every tool built before this one; the sub-agent gets the
    allowlisted subset of exactly those objects. One tool table in the process,
    and `task` provably cannot reach itself.
    """
    sibling_by_name: dict[str, BaseTool] = {t.name: t for t in sibling_tools}
    subtools: dict[str, BaseTool] = {k: v for k, v in sibling_by_name.items() if k in TASK_TOOL_ALLOWLIST}

    async def task(
        instruction: str,
        expect: str = "",
        profile: Literal["investigate", "integrate_tool"] = "investigate",
        tool_name: str | None = None,
        parent_permissions: dict | None = None,
        config: RunnableConfig = None,
    ) -> str:
        task_id = f"task-{uuid.uuid4().hex[:12]}"
        if profile == "integrate_tool" or tool_name is not None:
            req = task_integrate.IntegrateRequest(instruction, expect, profile, tool_name, parent_permissions, task_id)
            return await task_integrate.run_integrate_tool(adapter, config, sibling_by_name, req, _integrate_hooks())
        started = time.monotonic()
        ws_root = await _workspace_root(adapter, config)
        parent_state = dict(parent_permissions or {})
        parent_state["approval_mode"] = "auto"

        brief = instruction if not expect.strip() else f"{instruction}\n\n期望的答案形状：{expect}"
        history: list[BaseMessage] = [
            SystemMessage(content=_SUBAGENT_SYSTEM.format(max_iterations=TASK_MAX_ITERATIONS)),
            HumanMessage(content=brief),
        ]
        files_read: list[str] = []
        cfg_extra = {**((config or {}).get("configurable") or {}), "skill_scope": task_id}
        config = {**(config or {}), "configurable": cfg_extra}
        iterations, stopped_by, summary = 0, "budget", ""

        try:
            chain = _bound_model(list(subtools.values()))
        except Exception as exc:  # noqa: BLE001 — provider misconfiguration
            return exception_to_error(exc, "task", {"instruction": instruction})

        for iteration in range(1, TASK_MAX_ITERATIONS + 1):
            if time.monotonic() - started > TASK_WALL_CLOCK_S:
                stopped_by = "timeout"
                break
            iterations = iteration
            try:
                ai = await chain.ainvoke(history, config)
            except Exception as exc:  # noqa: BLE001 — return what we have
                stopped_by = "blocked"
                _log.warning("task %s model call failed: %s", task_id, type(exc).__name__, exc_info=exc)
                summary = "The sub-agent could not continue: its model call failed."
                break
            history.append(ai)
            tool_calls = list(getattr(ai, "tool_calls", None) or [])
            if not tool_calls:
                content = ai.content
                summary = content if isinstance(content, str) else str(content)
                stopped_by = "done"
                break

            for index, call in enumerate(tool_calls):
                name, args = str(call.get("name") or ""), dict(call.get("args") or {})
                call_id = str(call.get("id") or f"{task_id}-{iteration}-{index}")
                result = await _run_investigate_call(
                    (name, args, call_id), parent_state, ws_root, subtools, config, files_read)
                history.append(with_status(ToolMessage(content=result, tool_call_id=call_id, name=name)))

        if stopped_by == "budget" and not summary.strip():
            # Out of rounds with no answer written: one closing call without tools hands what
            # was found back to the parent. Same model, same config, so it is counted with
            # the sub-agent's other calls.
            try:
                closing = await _summary_model().ainvoke(
                    _closing_summary_messages(brief, history), config)
                content = closing.content
                summary = content if isinstance(content, str) else str(content)
                history.append(closing)
            except Exception as exc:  # noqa: BLE001 — the partial result still goes back
                _log.warning("task closing summary failed: %s", exc)

        transcript = await _persist_transcript(
            history, task_id=task_id, workspace_root=ws_root, config=config)
        summary = summary.strip()
        data = {
            "summary": summary[:TASK_SUMMARY_MAX_CHARS],
            "findings": _bullets(summary),
            "files_read": files_read,
            "iterations": iterations,
            "stopped_by": stopped_by,
            "transcript": transcript,
        }
        if stopped_by == "blocked":
            return tool_error("SUBAGENT_FAILED", summary or "the sub-agent stopped early", _NEXT_SUBAGENT_FAILED,
                              data=data)
        return _json(_make_envelope(
            ok=True, kind="subagent_result", data=data,
            message=f"子 agent 跑了 {iterations} 轮，{stopped_by}。",
        ))

    return [
        StableStructuredTool.from_function(
            coroutine=task,
            name="task",
            description=_TASK_DESCRIPTION,
            args_schema=TaskSchema,
        )
    ]

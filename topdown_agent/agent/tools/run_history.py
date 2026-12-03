"""Read-only `run_history` tool querying completed runs in ``jobs.db`` (L11 §4)."""
from __future__ import annotations

from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import Field

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._shared import (
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalStr,
    _json,
    exception_to_error,
    tool_error,
)
from topdown_agent.repos.run_history import (
    RunHistoryQuery,
    parse_since_iso,
    query_run_history,
    resolve_workspace_root,
)
from topdown_agent.workspace import WorkspaceNotSelectedError

RUN_HISTORY_DESCRIPTION = (
    "Inspect completed historical runs for a workflow tool, newest first (max 10).\n"
    "Returns run_ref, timestamps, inputs, non-default params, metrics with explicit constraints, "
    "and data_features. Does not rank runs.\n"
    "scope='workspace' (default) or 'all'; params_full=True returns all parameters. To compare, load "
    "result-analysis: scripts/metrics_table.py --run-dir <dir> for runs of one tool, compare_results.py "
    "for search tables."
)

RUN_HISTORY_NEXT = (
    "To compare runs of this tool, load the result-analysis skill and run its scripts/metrics_table.py "
    "with --run-dir set to the parent directory of run_ref.output_dir (the workflow group directory that "
    "holds .run/run.json); for two search result tables use compare_results.py. Do not hand-write "
    "comparison code, and do not rank runs by metrics whose constraint is null."
)


class RunHistorySchema(ToolArgsSchema):
    """Input schema for ``run_history``."""

    tool: str = Field(description="Registered workflow tool name.")
    input_name: ToolOptionalStr = Field(
        default=None,
        description="Optional case-insensitive substring filter on input path or filename.",
    )
    instrument_class: ToolOptionalStr = Field(
        default=None,
        description="Optional instrument class filter (e.g. orbitrap, fticr, qtof).",
    )
    ptm_mode: ToolOptionalStr = Field(
        default=None,
        description="Optional PTM mode filter (e.g. no_ptm, ptm_light, ptm_heavy).",
    )
    since: ToolOptionalStr = Field(
        default=None,
        description="Optional ISO-8601 lower bound (inclusive) on finished_at.",
    )
    scope: Literal["workspace", "all"] = Field(
        default="workspace",
        description="'workspace' (default, active workspace only) or 'all' (cross-workspace).",
    )
    params_full: bool = Field(
        default=False,
        description="When True, return all recorded parameters rather than only non-default overrides.",
    )


def _thread_id_of(config: RunnableConfig | None) -> str:
    return str((config or {}).get("configurable", {}).get("thread_id") or "").strip()


def _job_store_of(adapter: AgentAdapter | Any) -> Any:
    jm = getattr(adapter, "_jm", None)
    if jm is None:
        return None
    store = getattr(jm, "_store", None)
    return store if store is not None else getattr(jm, "job_store", None)


async def _resolve_scope(
    adapter: AgentAdapter | Any,
    store: Any,
    config: RunnableConfig | None,
    scope: Literal["workspace", "all"],
) -> tuple[str | None, str | None] | str:
    if scope == "all":
        return None, None
    thread_id = _thread_id_of(config)
    ws_abs: str | None = None
    get_ws = getattr(adapter, "get_workspace_for_thread", None)
    if callable(get_ws) and thread_id:
        try:
            ws = await get_ws(thread_id)
        except WorkspaceNotSelectedError as exc:
            return tool_error(
                "WORKSPACE_NOT_SELECTED",
                str(exc) or "No workspace is selected for this conversation.",
                "Select a workspace or pass scope='all'.",
                needs_human=True,
            )
        if ws is not None and getattr(ws, "root", None) is not None:
            ws_abs = str(ws.root)
    if ws_abs is None and getattr(adapter, "_resolver", None) is not None:
        return tool_error(
            "WORKSPACE_NOT_SELECTED",
            "No workspace is selected for this conversation.",
            "Select a workspace or pass scope='all'.",
            needs_human=True,
        )
    root_id, resolved_abs = await resolve_workspace_root(
        store, thread_id=thread_id or None, ws_abs=ws_abs,
    )
    if resolved_abs is None:
        return tool_error(
            "WORKSPACE_NOT_SELECTED",
            "No workspace is selected for this conversation.",
            "Select a workspace or pass scope='all'.",
            needs_human=True,
        )
    return root_id, resolved_abs


def _validate_args(tool: str, kwargs: dict[str, Any]) -> tuple[str, Literal["workspace", "all"]] | str:
    tool_name = str(tool or "").strip()
    if not tool_name:
        return tool_error(
            "INVALID_ARGUMENT",
            "'tool' must be a non-empty workflow tool name.",
            "Provide a registered workflow tool name.",
        )
    scope_raw = kwargs.get("scope")
    if scope_raw is None:
        scope: Literal["workspace", "all"] = "workspace"
    elif scope_raw in ("workspace", "all"):
        scope = scope_raw
    else:
        return tool_error(
            "INVALID_ARGUMENT",
            f"Unsupported scope {scope_raw!r}.",
            "Use 'workspace' or 'all'.",
        )
    try:
        parse_since_iso(kwargs.get("since"))
    except ValueError:
        return tool_error(
            "INVALID_ARGUMENT",
            f"Invalid 'since' timestamp {kwargs.get('since')!r}.",
            "Pass an ISO-8601 datetime such as '2026-11-01T00:00:00Z'.",
        )
    return tool_name, scope


def _build_query(
    tool_name: str,
    scope: Literal["workspace", "all"],
    ws_root_id: str | None,
    ws_abs: str | None,
    kwargs: dict[str, Any],
) -> RunHistoryQuery:
    return RunHistoryQuery(
        tool=tool_name,
        scope=scope,
        workspace_root_id=ws_root_id,
        workspace_abs_path=ws_abs,
        input_name=kwargs.get("input_name"),
        instrument_class=kwargs.get("instrument_class"),
        ptm_mode=kwargs.get("ptm_mode"),
        since=kwargs.get("since"),
        params_full=bool(kwargs.get("params_full", False)),
    )


async def _execute_run_history(
    adapter: AgentAdapter,
    tool: str,
    config: RunnableConfig | None,
    kwargs: dict[str, Any],
) -> str:
    validated = _validate_args(tool, kwargs)
    if isinstance(validated, str):
        return validated
    tool_name, scope = validated
    store = _job_store_of(adapter)
    if store is None:
        return tool_error(
            "STATE_UNAVAILABLE",
            "Run history store is unavailable.",
            "Retry after the backend finishes initializing.",
        )
    err_args = {"tool": tool_name, "scope": scope}
    try:
        await store.initialize()
        resolved = await _resolve_scope(adapter, store, config, scope)
        if isinstance(resolved, str):
            return resolved
        ws_root_id, ws_abs = resolved
        query = _build_query(tool_name, scope, ws_root_id, ws_abs, kwargs)
        runs = await query_run_history(store, query)
    except Exception as exc:  # noqa: BLE001 — tool boundary maps store/workspace/query errors to structured receipt
        return exception_to_error(exc, "run_history", err_args)
    return _json({
        "ok": True,
        "tool": tool_name,
        "scope": scope,
        "params_full": query.params_full,
        "count": len(runs),
        "runs": runs,
        "next": RUN_HISTORY_NEXT,
    })


def build_run_history_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the delayed read-only ``run_history`` tool."""

    async def run_history(
        tool: str,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        return await _execute_run_history(adapter, tool, config, kwargs)

    return [
        StableStructuredTool.from_function(
            coroutine=run_history,
            name="run_history",
            description=RUN_HISTORY_DESCRIPTION,
            args_schema=RunHistorySchema,
        )
    ]


__all__ = ["RUN_HISTORY_DESCRIPTION", "RunHistorySchema", "build_run_history_tools"]

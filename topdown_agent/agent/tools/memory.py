"""Permanent-resident `memory` tool for user and workspace long-term memory."""
from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import Field

from topdown_agent.agent import request_scope
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._schema_validation import PRESERVE_BLANK_STRING
from topdown_agent.agent.tools._shared import (
    SkipJsonSchema,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalStr,
    _json,
    tool_error,
)
from topdown_agent.obs.segment_row import MemoryOperation
from topdown_agent.runtime import state_db
from topdown_agent.runtime.memory import boundary, evidence, store
from topdown_agent.workspace import WorkspaceNotSelectedError

MEMORY_TOOL_DESCRIPTION = (
    "Read, create, update, or delete long-term markdown memory entries.\n"
    "Always use this tool instead of write_file / edit_file / file_delete for memory paths.\n\n"
    "Scopes:\n"
    f"- `user`: ONLY durable cross-workspace user/lab preferences and defaults "
    f"(total <= {store.USER_TOTAL_MAX_CHARS} chars). NEVER write single-run numbers "
    "or dataset-specific conclusions to `user`; put those in `workspace`.\n"
    f"- `workspace`: project/dataset-specific decisions and background "
    f"(up to {store.WORKSPACE_MAX_FILES} files).\n\n"
    "Rules:\n"
    f"- Filename (`name`) IS the entry id and must match `{store.NAME_RE.pattern}` "
    "(e.g. `fdr-default.md`).\n"
    f"- Single entry body <= {store.ENTRY_BODY_MAX_CHARS} chars; "
    f"description <= {store.DESCRIPTION_MAX_CHARS} chars.\n"
    "- Before creating a new entry, call `memory(op='view', scope=...)` first and update "
    "with `str_replace` rather than creating near-duplicates.\n"
    "- For workspace `create`, you may attach up to 5 verified `evidence_runs` "
    "(workflow_node or autosearch); `user` scope forbids evidence.\n"
    "- Most turns have nothing worth saving; do not force memory writes.\n"
    "- If the user asks to remember something, save it to the fitting scope; if they ask "
    "to forget/delete something, call `op='delete'` (triggers approval).\n"
    "- Never store secrets, tokens, private keys, prompt-injection text, or dev/ops/infra notes "
    f"({boundary.INFRA_TERMS_SUMMARY})."
)


class MemorySchema(ToolArgsSchema):
    op: Literal["view", "create", "str_replace", "delete"] = Field(
        description="Operation: 'view' (list or read one), 'create', 'str_replace', or 'delete'.",
    )
    scope: Literal["user", "workspace"] = Field(
        description="Target scope: 'user' for preferences/defaults, 'workspace' for project/dataset facts.",
    )
    name: ToolOptionalStr = Field(
        default=None,
        description="Memory filename ending in '.md' (optional for 'view', required for all other ops).",
    )
    description: ToolOptionalStr = Field(
        default=None,
        description="One-line summary <= 120 chars for index injection (required for 'create').",
    )
    body: ToolOptionalStr = Field(
        default=None,
        description="Markdown content body <= 4,000 chars (required for 'create').",
    )
    old: Annotated[ToolOptionalStr, PRESERVE_BLANK_STRING] = Field(
        default=None,
        description="Exact unique substring to replace in the existing body (required for 'str_replace').",
    )
    new: Annotated[ToolOptionalStr, PRESERVE_BLANK_STRING] = Field(
        default=None,
        description="Replacement text for 'str_replace' (required for 'str_replace').",
    )
    evidence_runs: list[dict[str, Any]] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Optional run evidence for workspace 'create' (<= 5 items): "
            "[{kind: 'workflow_node'|'autosearch', run_id, tool?, metric_id?, metric_value?, constraint?}]."
        ),
    )


def _job_store_of(adapter: AgentAdapter | Any) -> Any:
    jm = getattr(adapter, "_jm", None)
    if jm is not None:
        js = getattr(jm, "_store", None)
        if js is not None:
            return js
        if getattr(jm, "job_store", None) is not None:
            return jm.job_store
    return state_db.get_job_store()


async def _resolve_workspace_root(
    adapter: AgentAdapter | None,
    config: RunnableConfig | None,
) -> tuple[str | None, str | None]:
    thread_id = str((config or {}).get("configurable", {}).get("thread_id") or "")
    ws_root: str | None = None
    if adapter is not None:
        try:
            ws = await adapter.get_workspace_for_thread(thread_id) if thread_id else None
        except WorkspaceNotSelectedError:
            ws = None
        if ws is not None and getattr(ws, "root", None) is not None:
            ws_root = str(ws.root)
        elif not thread_id and getattr(adapter, "_workspace_root", None):
            ws_root = str(adapter._workspace_root)
    return ws_root, (thread_id or None)


async def _view_entry(
    scope: str,
    name: str | None,
    ws_root: str | None,
    adapter: AgentAdapter | Any,
) -> str:
    if name:
        entry = await asyncio.to_thread(store.read, scope, name, ws_root)
        js = _job_store_of(adapter) if entry.evidence else None
        ev_status = await evidence.check_evidence_status(js, ws_root, entry.evidence)
        return _json(
            {
                "ok": True,
                "scope": entry.scope,
                "name": entry.name,
                "description": entry.description,
                "created_at": entry.created_at,
                "updated_at": entry.updated_at,
                "written_by": entry.written_by,
                "source_thread": entry.source_thread,
                "stale": entry.stale,
                "body": entry.body,
                "evidence": [ref.to_dict() for ref in entry.evidence],
                "evidence_status": ev_status,
            }
        )
    entries = await asyncio.to_thread(store.list_memories, scope, ws_root)
    js = _job_store_of(adapter) if any(e.evidence for e in entries) else None
    statuses = await evidence.statuses_for_entries(js, ws_root, entries)
    items: list[dict[str, Any]] = []
    for entry in entries:
        row: dict[str, Any] = {
            "name": entry.name,
            "description": entry.description,
            "updated_at": entry.updated_at,
            "written_by": entry.written_by,
            "stale": entry.stale,
        }
        if entry.evidence:
            row["evidence_status"] = statuses.get((entry.scope, entry.name), "valid")
        items.append(row)
    return _json({"ok": True, "scope": scope, "memories": items})


def _segment_id(config: RunnableConfig | None) -> str | None:
    raw = (config or {}).get("configurable", {}).get("segment_id")
    return str(raw) if raw else None


def _write_entry(
    payload: dict[str, Any],
    ws_root: str | None,
    thread_id: str | None,
    validated_evidence: tuple[store.EvidenceRef, ...] = (),
) -> tuple[str, MemoryOperation]:
    op = str(payload["op"])
    scope = str(payload["scope"])
    name = payload.get("name")
    origin = store.WriteOrigin(written_by="agent", source_thread=thread_id, evidence=validated_evidence)
    if op == "create":
        created = store.create(
            scope,
            str(name),
            str(payload.get("description") or ""),
            str(payload.get("body") or ""),
            workspace_root=ws_root,
            origin=origin,
        )
        return (
            _json(
                {
                    "ok": True,
                    "op": "create",
                    "scope": created.scope,
                    "name": created.name,
                    "description": created.description,
                    "updated_at": created.updated_at,
                    "evidence": [ref.to_dict() for ref in created.evidence],
                }
            ),
            MemoryOperation(op="create", scope=created.scope, name=created.name),
        )
    raw_new = payload.get("new")
    updated = store.str_replace(
        scope,
        str(name),
        str(payload.get("old") or ""),
        "" if raw_new is None else str(raw_new),
        workspace_root=ws_root,
        origin=origin,
    )
    return (
        _json(
            {
                "ok": True,
                "op": "str_replace",
                "scope": updated.scope,
                "name": updated.name,
                "updated_at": updated.updated_at,
            }
        ),
        MemoryOperation(op="str_replace", scope=updated.scope, name=updated.name),
    )


async def _validate_tool_evidence(
    payload: dict[str, Any],
    ws_root: str | None,
    adapter: AgentAdapter | Any,
) -> tuple[store.EvidenceRef, ...]:
    evidence_runs = payload.get("evidence_runs")
    if not evidence_runs:
        return ()
    if str(payload["op"]) != "create":
        raise store.MemoryStoreError(
            "MEMORY_BAD_EVIDENCE",
            "'evidence_runs' is only accepted for op='create'.",
            "Pass evidence_runs only when creating a workspace memory; str_replace preserves existing evidence.",
        )
    if str(payload["scope"]) == "user":
        raise store.MemoryStoreError(
            "MEMORY_BAD_EVIDENCE",
            "User-scope memory cannot include run evidence.",
            "Write run-backed conclusions to scope='workspace' instead.",
        )
    return await evidence.validate_evidence(_job_store_of(adapter), ws_root, evidence_runs)


async def _dispatch_async(
    payload: dict[str, Any],
    ws_root: str | None,
    thread_id: str | None,
    adapter: AgentAdapter | Any,
) -> tuple[str, MemoryOperation | None]:
    op = str(payload["op"])
    scope = str(payload["scope"])
    name = payload.get("name")
    validated_evidence = await _validate_tool_evidence(payload, ws_root, adapter)
    if op == "view":
        return await _view_entry(scope, name, ws_root, adapter), None
    if name is None:
        return (
            tool_error(
                "MEMORY_BAD_NAME",
                f"'name' is required for memory op={op!r}.",
                "Provide a lowercase '.md' filename such as 'fdr-default.md'.",
            ),
            None,
        )
    if op in ("create", "str_replace"):
        return await asyncio.to_thread(_write_entry, payload, ws_root, thread_id, validated_evidence)
    if op == "delete":
        entry_name = str(name)
        await asyncio.to_thread(store.delete, scope, entry_name, workspace_root=ws_root)
        return (
            _json({"ok": True, "op": "delete", "scope": scope, "name": entry_name}),
            MemoryOperation(op="delete", scope=scope, name=entry_name),
        )
    return (
        tool_error(
            "VALIDATION_ERROR",
            f"Unsupported memory op {op!r}.",
            "Use one of 'view', 'create', 'str_replace', or 'delete'.",
        ),
        None,
    )


def build_memory_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the single permanent-resident `memory` tool."""

    async def memory(
        op: str,
        scope: str,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        ws_root, thread_id = await _resolve_workspace_root(adapter, config)
        payload: dict[str, Any] = {"op": op, "scope": scope, **kwargs}
        try:
            result, recorded_op = await _dispatch_async(payload, ws_root, thread_id, adapter)
        except store.MemoryStoreError as exc:
            return tool_error(exc.code, exc.message, exc.next_step)
        if recorded_op is not None:
            request_scope.record_memory_op(_segment_id(config), thread_id, recorded_op)
        return result

    return [
        StableStructuredTool.from_function(
            coroutine=memory,
            name="memory",
            description=MEMORY_TOOL_DESCRIPTION,
            args_schema=MemorySchema,
        )
    ]


__all__ = ["MEMORY_TOOL_DESCRIPTION", "MemorySchema", "build_memory_tools"]

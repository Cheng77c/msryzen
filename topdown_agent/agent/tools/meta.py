"""UniProt lookup tools: uniprot_search, uniprot_fetch.

What used to live here — describe_tool, get_node_params, query_job_status,
cancel_job, list_active_jobs, export_job_context — is gone (design §13.1):
the catalogue is ``find_tools``, the canvas is ``edit_workflow``, stopping a
run is ``run_workflow(action="cancel")``, and looking at a run is reading its
records with ``bash``.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._shared import *  # noqa: F403  reason: re-export shared tool helpers
from topdown_agent.agent.tools._shared import exception_to_error, own_message, tool_error
from topdown_agent.path_bounds import is_link_or_junction, str_within
from topdown_agent.uniprot.exceptions import UniProtUpstreamError
from topdown_agent.workspace import WorkspaceError

#: Positional / sequence annotations live under `ft_*`, comments under `cc_*`.
#: An agent that guessed `feature_transit_peptide`, `feature` and
#: `comment_function` collected six 400s and then wrote its report as if the
#: annotations had come back, so the names it needs are spelled out here.
_FIELD_NAME_HELP = (
    "Positional/sequence annotations are ft_* fields — ft_transit (transit "
    "peptide), ft_signal, ft_chain (mature chain), ft_init_met, ft_peptide, "
    "ft_mod_res, ft_domain, ft_binding; comments are cc_* — cc_function, "
    "cc_subunit, cc_ptm. An unknown name is rejected with 400 naming it; the "
    "full list is UniProt's return-fields documentation."
)


_NEXT_UPSTREAM = ("When the receipt is retryable, call again after retry_after_s (or a little later); otherwise "
                  "fix the query or field names from UniProt's message, or tell the user UniProt failed.")
_NEXT_ARGUMENT = "Fix the argument the message names and call again."


def _uniprot_error(exc: Exception, code: str, tool: str, args: dict) -> str:
    """The failure receipt of a UniProt tool. Only a rate limit (429) or a timeout may pass on its own;
    a 4xx is the query's fault and a 5xx or a refused connection is not known to clear by waiting.
    The service's own errors carry UniProt's explanation; anything else is mapped without its raw text."""
    if isinstance(exc, UniProtUpstreamError):
        cause = exc.__cause__
        headers = getattr(getattr(cause, "response", None), "headers", None) or {}
        wait = str(headers.get("Retry-After") or "").strip()
        busy = exc.status_code == 429 or isinstance(cause, TimeoutError) or "Timeout" in type(cause).__name__
        return tool_error(code, own_message(exc), _NEXT_UPSTREAM, retryable=busy,
                          retry_after_s=int(wait) if busy and wait.isdigit() else None)
    if isinstance(exc, WorkspaceError):
        from topdown_agent.agent.tools.file_ops import _path_refused

        return _path_refused(exc, field="output_path")
    if isinstance(exc, ValueError):
        return tool_error(code, own_message(exc), _NEXT_ARGUMENT)
    return exception_to_error(exc, tool, args)


# ── Schemas ────────────────────────────────────────────────────────────────────

class UniprotSearchSchema(ToolArgsSchema):
    query: str = Field(
        description=(
            "UniProt query string. Examples: "
            "gene:BRCA1, gene:BRCA1 AND organism_id:9606, "
            "protein_name:insulin, ec:3.4.21.4, cc_disease:cancer"
        ),
    )
    database: str = Field(
        default="uniprotkb",
        description="Target database: uniprotkb (default), uniparc, uniref",
    )
    limit: ToolOptionalInt = Field(
        default=None,
        description="Results per page (1–100); default 10",
    )
    fields: list[str] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Return field names; omit for compact default set "
            "(accession, id, protein_name, gene_names, organism_name, "
            "length, mass, cc_function, cc_subcellular_location, "
            "cc_disease, keyword, reviewed, sequence). "
            "Override only when you need specific extra fields. "
            + _FIELD_NAME_HELP
        ),
    )
    cursor: ToolOptionalStr = Field(
        default=None,
        description="Pagination cursor from previous call's next_cursor",
    )
    output_path: ToolOptionalStr = Field(
        default=None,
        description="Optional workspace-relative path (e.g. 'databases/human_uniprot_sprot.fasta') to stream and save matching entries directly as a FASTA file for database search instead of returning paginated JSON.",
    )


class UniprotFetchSchema(ToolArgsSchema):
    ids: list[str] = Field(
        description=(
            "Accession IDs to fetch. "
            "UniProtKB: P62988; UniParc: UPI0000000001; UniRef: UniRef90_P62988"
        ),
    )
    database: str = Field(
        default="uniprotkb",
        description="Target database: uniprotkb (default), uniparc, uniref",
    )
    fields: list[str] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "Return field names; omit for compact default set "
            "(accession, id, protein_name, gene_names, organism_name, "
            "length, mass, cc_function, cc_subcellular_location, "
            "cc_disease, keyword, reviewed, sequence). "
            "Override only when you need specific extra fields. "
            + _FIELD_NAME_HELP
        ),
    )


# ── Tool builder ───────────────────────────────────────────────────────────────

def build_meta_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the UniProt lookup tools."""

    # Default field set keeps responses compact (~500-2K tokens per record
    # instead of ~24K).  Agent can override with explicit fields parameter.
    _UNIPROT_DEFAULT_FIELDS = [
        "accession", "id", "protein_name", "gene_names",
        "organism_name", "length", "mass",
        "cc_function", "cc_subcellular_location", "cc_disease",
        "keyword", "reviewed", "sequence",
    ]

    async def uniprot_search(
        query: str,
        database: str = "uniprotkb",
        limit: ToolOptionalInt = None,
        fields: list[str] | None = None,
        cursor: ToolOptionalStr = None,
        output_path: ToolOptionalStr = None,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        try:
            if output_path:
                from topdown_agent.agent.tools.file_ops import _resolve_context
                from topdown_agent.uniprot.service import approved_output, download_fasta
                from topdown_agent.workspace.paths import display_host, resolve_user_path

                ws = await _resolve_context(adapter, config)
                raw = Path(output_path)

                def checked_target():
                    lexical = ws.root / raw
                    if not str_within(str(ws.root), str(lexical)):
                        raise ValueError("Output path must be inside the workspace")
                    cursor_path = ws.root
                    for part in lexical.relative_to(ws.root).parts:
                        cursor_path = cursor_path.parent if part == ".." else cursor_path / part
                        if not str_within(str(ws.root), str(cursor_path)):
                            raise ValueError("Output path must be inside the workspace")
                        if is_link_or_junction(cursor_path):
                            raise ValueError("Output path and its parent directories cannot be symbolic links")
                    try:
                        return lexical.parent.stat()
                    except FileNotFoundError:
                        return None

                parent_identity = await asyncio.to_thread(checked_target)
                target = (await resolve_user_path(output_path, ws, purpose="create")).host
                output_path = display_host(target, ws)

                def download_checked():
                    with approved_output(ws.root, target, expected_parent=parent_identity) as guard:
                        return download_fasta(query=query, output_path=target, database=database, output_guard=guard)

                result = await asyncio.to_thread(download_checked)
                # The target is established by the workspace, even for a mocked downloader.
                result["fasta_path"] = output_path
                message = f"Saved {result['entry_count']} UniProt entries as FASTA"
            else:
                from topdown_agent.uniprot.service import search_proteins
                result = await asyncio.to_thread(
                    search_proteins, query=query, database=database,
                    limit=limit if limit is not None else 10,
                    fields=fields if fields is not None else _UNIPROT_DEFAULT_FIELDS, cursor=cursor,
                )
                message = f"UniProt search returned {len(result.get('results', []))} results"
            env = _make_envelope(
                ok=True,
                kind="query",
                message=message,
                data=result,
            )
        except Exception as exc:
            return _uniprot_error(exc, "UNIPROT_SEARCH_ERROR", "uniprot_search", {"output_path": output_path})
        return _json(env)

    async def uniprot_fetch(
        ids: list[str],
        database: str = "uniprotkb",
        fields: list[str] | None = None,
        **kwargs: Any,
    ) -> str:
        try:
            from topdown_agent.uniprot.service import fetch_proteins

            result = await asyncio.to_thread(
                fetch_proteins,
                ids=ids,
                database=database,
                fields=fields if fields is not None else _UNIPROT_DEFAULT_FIELDS,
            )
            env = _make_envelope(
                ok=True,
                kind="query",
                message=f"Fetched {result.get('found', 0)}/{result.get('requested', 0)} entries",
                data=result,
            )
        except Exception as exc:
            return _uniprot_error(exc, "UNIPROT_FETCH_ERROR", "uniprot_fetch", {})
        return _json(env)

    return [
        StableStructuredTool.from_function(
            coroutine=uniprot_search,
            name="uniprot_search",
            description=(
                "Search UniProt protein databases by gene, organism, protein name, "
                "EC number, disease, or any combination. Use when you need to find "
                "proteins but do not already have accession IDs. "
                "Returns paginated results; pass next_cursor for subsequent pages."
            ),
            args_schema=UniprotSearchSchema,
        ),
        StableStructuredTool.from_function(
            coroutine=uniprot_fetch,
            name="uniprot_fetch",
            description=(
                "Fetch full UniProt entries by accession ID. Use when you already "
                "have specific accession IDs (e.g. P62988, UPI0000000001). "
                "Returns detailed records with failed_ids for any IDs not found."
            ),
            args_schema=UniprotFetchSchema,
        ),
    ]

"""Read-only domain MCP server (design `docs/design/m6-extensions.md` §5).

A separate top-level package rather than a module under ``topdown_agent``:
what an external client connects to is a long-lived process, and it must not
drag the FastAPI application, the LangGraph runtime or the job store up with
it. Everything here reaches into ``topdown_agent.service`` /
``topdown_agent.templates`` for *data*, and into pyOpenMS / matchms for
*arithmetic*. Nothing here runs a job.

**Why the tools are hand-written rather than reused from the agent.**
``langchain_mcp_adapters.tools.to_fastmcp`` refuses any LangChain tool that
carries an injected argument — measured on this worktree with
langchain-mcp-adapters 0.3.2::

    injected_tool: NotImplementedError: LangChain tools with injected arguments
                   are not supported

and the agent's file tools all carry ``elevated_paths: InjectedState``. So the
surface exposed here is the *service layer* (the registry that ``/api/tools``
reads, the template index, the artifact-type table) plus pure computation —
never an agent tool.

**Nothing here writes.** No ``run``, no ``submit``, no ``edit``: the moment an
external client can start a run, this project's approval chain, its quotas and
its lineage are all bypassed (§5.2).
"""
from __future__ import annotations

#: The server name an MCP client sees in ``initialize``.
SERVER_NAME = "topdown"

__all__ = ["SERVER_NAME"]

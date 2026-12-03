"""MCP client for the agent (design docs/design/m6-extensions.md §2).

Deliberately empty of imports: ``permissions.py`` reaches into
``agent.mcp.policy`` on every single ``decide()`` call, and ``policy`` /
``config`` are pure stdlib on purpose. ``hub`` and ``interceptor`` are the only
modules that need ``mcp`` / ``langchain-mcp-adapters``; importing them from
here would make the whole permission engine fail to import on a deployment
where those two wheels are missing.
"""

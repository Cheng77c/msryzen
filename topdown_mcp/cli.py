"""``python -m topdown_mcp`` — the process an external MCP client connects to.

    python -m topdown_mcp --workspace /workspace
    TOPDOWN_MCP_TOKEN=... python -m topdown_mcp --workspace /workspace \
        --transport streamable-http --host 127.0.0.1 --port 8848

stdio is the default because the process boundary *is* the boundary there: the
client started this process and nothing else can talk to it. Over HTTP that is
no longer true, so `http_auth` applies the token and the bind guard.

There is no console script. This repository ships no ``pyproject.toml`` and is
not pip-installed anywhere — the deployed image copies the tree and runs it
(`deploy/jubao/Dockerfile.agent:47`) — so ``python -m`` is the entry point that
actually exists. Reported as a deviation from the design sketch.
"""
from __future__ import annotations

import argparse
import sys

from .http_auth import AuthError, BearerAuth, check_bind, read_token
from .server import build_server
from .workspace import Workspace, WorkspaceError

DEFAULT_TOKEN_ENV = "TOPDOWN_MCP_TOKEN"
DEFAULT_PORT = 8848


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m topdown_mcp",
        description="Read-only MCP server over a Topdown Agent deployment.")
    parser.add_argument("--workspace", required=True,
                        help="workspace root; every file argument is resolved inside it")
    parser.add_argument("--transport", default="stdio",
                        choices=("stdio", "streamable-http"))
    parser.add_argument("--host", default="127.0.0.1", help="streamable-http only")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="streamable-http only")
    parser.add_argument("--token-env", default=DEFAULT_TOKEN_ENV,
                        help=("environment variable holding the Bearer token "
                              f"(default {DEFAULT_TOKEN_ENV}); a token is mandatory "
                              "for any host that is not loopback"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        workspace = Workspace.open(args.workspace)
    except WorkspaceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.transport == "stdio":
        build_server(workspace).run(transport="stdio")
        return 0

    token = read_token(args.token_env)
    try:
        check_bind(args.host, token, args.token_env)
    except AuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    import uvicorn

    server = build_server(workspace, host=args.host, port=args.port)
    app = server.streamable_http_app()
    if token is not None:
        app = BearerAuth(app, token)
    else:
        print(f"warning: {args.token_env} is not set — serving {args.host} unauthenticated",
              file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0

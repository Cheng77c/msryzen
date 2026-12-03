"""One request-level gate for identifiers that become a path component (P0-1b, I11).

``reject_bad_path_idents`` is a router dependency: every ``{name}`` in the route path is
run through ``path_bounds.check_ident`` before the handler (and anything it awaits) sees
it, so a router that carries this dependency cannot gain a route that forgets the check.
The rule is the same on every platform (``\\``, drive letters, UNC prefixes, ``..``, NUL and
over-long values are all refused whatever the host's path syntax is). A refusal is a 400.
"""
from __future__ import annotations

from fastapi import HTTPException, Request

from topdown_agent.path_bounds import PathBoundsError, check_ident


def check_ident_or_400(value: object, what: str) -> str:
    try:
        return check_ident(value, what)
    except PathBoundsError as exc:
        raise HTTPException(status_code=400, detail={"code": "BAD_IDENTIFIER", "message": str(exc)}) from exc


async def reject_bad_path_idents(request: Request) -> None:
    for name, value in request.path_params.items():
        if isinstance(value, str):
            check_ident_or_400(value, name)

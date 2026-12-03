"""Fields on every log line of a code path that runs outside the LangGraph worker.

The worker binds ``run_id``, ``thread_id`` and the like before each run, and langgraph_api's
formatter merges that context into every record, standard-library ones included. Custom HTTP
routes, the job monitor and wake deliveries run outside the worker; they add their thread or
job to the same context. The context is a contextvar, so a binding stays within the current
asyncio task and the tasks it starts.

Only the module the server has already loaded is used: importing ``langgraph_api.logging``
reconfigures the root logger, which a script or a test must not get as a side effect. Without
it (not installed, or not running under the server) these do nothing.
"""
from __future__ import annotations

import contextvars
import sys
from typing import Any


def bind(**fields: Any) -> contextvars.Token | None:
    """Add ``fields`` to the log context of the current task; :func:`reset` with the token undoes it."""
    module = sys.modules.get("langgraph_api.logging")
    return module.set_logging_context(fields) if module is not None else None


def start(**fields: Any) -> None:
    """Make ``fields`` the whole log context of the current task.

    For a task that outlives the run that created it: what it inherited (that run's id,
    attempt, request) no longer describes its lines.
    """
    module = sys.modules.get("langgraph_api.logging")
    if module is not None:
        module.set_logging_context(None)
        module.set_logging_context(fields)


def reset(token: contextvars.Token | None) -> None:
    """Restore the log context :func:`bind` changed; must run in the context that bound it."""
    module = sys.modules.get("langgraph_api.logging")
    if token is not None and module is not None:
        module.worker_config.reset(token)

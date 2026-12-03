from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Importing this at module scope closed a cycle: `topdown_agent.service`
    # runs service.py -> runner.py -> topdown_agent.runtime -> job_manager ->
    # here, and the reverse import then found `service` half-initialised, so
    # `import topdown_agent.service.sandbox` only worked when the caller had
    # already imported `topdown_agent.runtime` by luck. Both names are used in
    # annotations only, and `from __future__ import annotations` keeps those
    # strings, so nothing needs them at run time.
    from topdown_agent.service import RunHandle, ToolResult

logger = logging.getLogger(__name__)


async def watch_run(
    node_id: str,
    handle: RunHandle,
    on_complete: Callable[[str, ToolResult], Awaitable[None]],
    on_error: Callable[[str, Exception], Awaitable[None]],
) -> None:
    try:
        result = await handle.wait()
        await on_complete(node_id, result)
    except Exception as exc:
        logger.exception("watcher error for node %s", node_id)
        await on_error(node_id, exc)

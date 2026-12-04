"""Runtime layer: job lifecycle, lineage store, drafts and approvals, knowledge
reads, observability.

Layering
--------
service ↓ runtime ↓ agent

runtime consumes service (runs external tools) and is consumed by agent
(orchestration).

Curated surface
---------------
New code should import from this module directly, for example:

    from topdown_agent.runtime import JobManager, JobStore, NodeFact

Submodules (resource_monitor, knowledge_loader, param_suggester, ...) are
imported by their full path when needed:

    from topdown_agent.runtime import resource_monitor
    from topdown_agent.runtime.param_suggester import subagent

Existing call sites keep their deep paths; this file only offers new code a
shorter, more stable entry point.

Known flaw
----------
service/ depends back on runtime.models (InputSpec / InputType). This is a
known layering deviation, not fixed for now; the note stays so a reviewer
sees the context.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from topdown_agent.runtime.draft_manager import DraftManager, ParamValidationError
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore
    from topdown_agent.runtime.models import (
        TERMINAL_STATES,
        InputSpec,
        InputType,
        JobRef,
        LineageNodeSummary,
        LineageTree,
        NodeFact,
        NodeLineageError,
        NodeRun,
        compute_params_fingerprint,
    )
    from topdown_agent.runtime.store import JobStore
    from topdown_agent.runtime.thread_store import ThreadNotFoundError, ThreadStore
    from topdown_agent.runtime.tree_builder import TreeBuilder
    from topdown_agent.runtime.user_ops_log import UserOpsLog

# Lazy PEP 562 export map keeps worker cold starts free of heavy model SDKs.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DraftManager": ("topdown_agent.runtime.draft_manager", "DraftManager"),
    "ParamValidationError": ("topdown_agent.runtime.draft_manager", "ParamValidationError"),
    "JobManager": ("topdown_agent.runtime.job_manager", "JobManager"),
    "LineageStore": ("topdown_agent.runtime.lineage", "LineageStore"),
    "InputSpec": ("topdown_agent.runtime.models", "InputSpec"),
    "InputType": ("topdown_agent.runtime.models", "InputType"),
    "JobRef": ("topdown_agent.runtime.models", "JobRef"),
    "LineageNodeSummary": ("topdown_agent.runtime.models", "LineageNodeSummary"),
    "LineageTree": ("topdown_agent.runtime.models", "LineageTree"),
    "NodeFact": ("topdown_agent.runtime.models", "NodeFact"),
    "NodeLineageError": ("topdown_agent.runtime.models", "NodeLineageError"),
    "NodeRun": ("topdown_agent.runtime.models", "NodeRun"),
    "TERMINAL_STATES": ("topdown_agent.runtime.models", "TERMINAL_STATES"),
    "compute_params_fingerprint": ("topdown_agent.runtime.models", "compute_params_fingerprint"),
    "JobStore": ("topdown_agent.runtime.store", "JobStore"),
    "ThreadNotFoundError": ("topdown_agent.runtime.thread_store", "ThreadNotFoundError"),
    "ThreadStore": ("topdown_agent.runtime.thread_store", "ThreadStore"),
    "TreeBuilder": ("topdown_agent.runtime.tree_builder", "TreeBuilder"),
    "UserOpsLog": ("topdown_agent.runtime.user_ops_log", "UserOpsLog"),
}

__all__ = [
    "JobManager",
    "JobStore",
    "LineageStore",
    "TreeBuilder",
    "DraftManager",
    "ParamValidationError",
    "ThreadStore",
    "ThreadNotFoundError",
    "UserOpsLog",
    "NodeFact",
    "NodeRun",
    "JobRef",
    "InputSpec",
    "InputType",
    "LineageTree",
    "LineageNodeSummary",
    "TERMINAL_STATES",
    "compute_params_fingerprint",
    "NodeLineageError",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

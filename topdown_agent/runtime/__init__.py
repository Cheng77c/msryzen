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

from topdown_agent.runtime.draft_manager import DraftManager, ParamValidationError
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import (
    InputSpec,
    InputType,
    JobRef,
    LineageNodeSummary,
    LineageTree,
    NodeFact,
    NodeLineageError,
    NodeRun,
    TERMINAL_STATES,
    compute_params_fingerprint,
)
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadNotFoundError, ThreadStore
from topdown_agent.runtime.tree_builder import TreeBuilder
from topdown_agent.runtime.user_ops_log import UserOpsLog

__all__ = [
    # 作业生命周期
    "JobManager",
    "JobStore",
    "LineageStore",
    "TreeBuilder",
    # 草稿 / 审批
    "DraftManager",
    "ParamValidationError",
    # 线程
    "ThreadStore",
    "ThreadNotFoundError",
    # 用户操作日志
    "UserOpsLog",
    # 共享类型
    "NodeFact",
    "NodeRun",
    "JobRef",
    "InputSpec",
    "InputType",
    "LineageTree",
    "LineageNodeSummary",
    "TERMINAL_STATES",
    "compute_params_fingerprint",
    # 异常
    "NodeLineageError",
]

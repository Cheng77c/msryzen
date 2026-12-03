"""NodeFact → JSON-serializable dict.

Kept separate from routers so multiple endpoints (/nodes, /job-group, ...)
share one definition of the wire shape.
"""
from __future__ import annotations

from topdown_agent.runtime.models import NodeFact


def serialize_node(node: NodeFact) -> dict[str, object]:
    return {
        "node_id": node.node_id,
        "root_id": node.root_id,
        "job_group_id": node.job_group_id,
        "parent_node_id": node.parent_node_id,
        "tool": node.tool,
        "status": node.status,
        "output_dir": node.output_dir,
        "log_file": node.log_file,
        "submitted_at": node.submitted_at,
        "started_at": node.started_at,
        "finished_at": node.finished_at,
        "output_files": list(node.output_files),
        "error_code": node.error_code,
        "error_message": node.error_message,
        "warnings": list(node.warnings),
        "metadata": dict(node.metadata),
        "cancelled_reason": node.cancel_reason,
        "exit_code": node.exit_code,
        # Versioned-children fields. `parent_version` says which version of
        # `parent_node_id`'s NodeRun this child belongs to; the frontend
        # filters the canvas using it. `latest_run_id` is the back-pointer
        # the frontend uses to identify "latest" without an extra query.
        "parent_version": int(getattr(node, "parent_version", 1)),
        "latest_run_id": getattr(node, "latest_run_id", None),
        "params": dict(node.params or {}),
    }

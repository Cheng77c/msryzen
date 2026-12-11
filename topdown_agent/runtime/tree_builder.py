"""
Tree builder layer — reads JobStore, produces projections for Agent and Frontend.
Single data source: all reads go through JobStore. No caching, no side-effects.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import failure_words


@dataclass(frozen=True)
class TreeNodeDTO:
    """Single node for D3 rendering."""
    node_id: str
    parent_node_id: str | None
    # DAG upgrade (docs/design/dag-upgrade.md §3.3): canonical multi-parent
    # representation. `parent_node_id` above is the first entry (or None) for
    # backward-compat. Merge nodes (len > 1) need the full list for the
    # frontend layout / edge generation in tree-canvas.tsx.
    parent_node_ids: list[str]
    parent_versions: list[int]
    tool: str | None
    status: str
    params: dict
    param_defaults: dict
    result_summary: dict
    agent_note: str | None
    user_tags: list[str]
    submitted_at: str | None
    started_at: str | None
    finished_at: str | None
    output_dir: str | None
    log_file: str | None
    warnings: list[str]
    error_message: str | None
    input_files: list[dict] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    # DATASET-only metadata. ``dataset_kind`` names the upload taxonomy
    # bucket (raw / converted / deconv_result / pbfgen_result /
    # promex_result); ``producing_tool`` is the tool whose outputs this
    # DATASET represents (None for raw user inputs). The frontend uses
    # ``producing_tool`` to decide ``allowedChildTools`` directly,
    # skipping extension sniffing.
    dataset_kind: str | None = None
    producing_tool: str | None = None
    # DAG-editor (Track 3): user-defined canvas position. Either both set or
    # both None — None means the canvas applies auto-layout.
    position_x: float | None = None
    position_y: float | None = None


@dataclass(frozen=True)
class TreeDTO:
    """One tree = one root data file."""
    root_id: str
    root_input_path: str
    display_name: str
    nodes: list[TreeNodeDTO]
    updated_at: str


_RESULT_KEYS = (
    "proteoform_count",
    "prsm_count",
    "prsm_proteins",
    "proteoform_proteins",
    "ms2_spectrum_blocks",
)

# Where each result key lives in the result facts (C11). Runs from now on carry
# the numbers in metadata["execution"]["facts"]; older runs carry only the
# validate_output metadata keys, so those stay the fallback.
_RESULT_FACTS = {
    "prsm_count": ("identifications", "count"),
    "prsm_proteins": ("identifications", "proteins"),
    "proteoform_count": ("proteoforms", "count"),
    "proteoform_proteins": ("proteoforms", "proteins"),
    "ms2_spectrum_blocks": ("spectra", "count"),
}


def _fact_value(metadata: dict, key: str) -> int | None:
    facts = (metadata.get("execution") or {}).get("facts") or {}
    item, field_name = _RESULT_FACTS[key]
    return (facts.get(item) or {}).get(field_name)


def _extract_analysis_summary(tool: str | None, metadata: dict) -> dict:
    """Project ``metadata["analysis"]`` (post-refactor flat shape) into the
    flat ``result_summary`` dict consumed by the frontend.

    The new analysis envelope is a serialized :class:`AnalysisResult`:

    .. code-block:: python

        {
            "tool": "<search_tool>",
            "file_type": "toppic_prsm+toppic_proteoform",
            "profile": {"ptm_mode": "no_ptm"},
            "metrics": [
                {"id": "prsm_pass_count", "value": 1816, "unit": "count",
                 "axis": "identification", "context": {...}},
                ...
            ],
            "raw_params": {...},
            "error": null,
        }

    We group metrics by axis so downstream UI can render one card per axis.
    Profile keys (e.g. ``ptm_mode``, ``instrument_class``) and a ``tool`` key
    bubble up to the root for the ``MetadataTable`` 2-column header. Any
    error message is surfaced under ``analysis_error``.
    """
    analysis = metadata.get("analysis")
    if not analysis or not isinstance(analysis, dict):
        return {}

    out: dict = {}
    err = analysis.get("error")
    if err:
        out["analysis_error"] = err

    profile = analysis.get("profile") or {}
    for key in ("ptm_mode", "instrument_class", "feature_source", "fdr_status"):
        value = profile.get(key)
        if value is not None and value != "":
            out[key] = value

    metrics = analysis.get("metrics") or []
    if not isinstance(metrics, list):
        return out

    by_axis: dict[str, dict] = {}
    for m in metrics:
        if not isinstance(m, dict):
            continue
        axis = m.get("axis") or "uncategorized"
        m_id = m.get("id")
        m_value = m.get("value")
        if not m_id or m_value is None:
            continue
        by_axis.setdefault(axis, {})[m_id] = m_value

    out.update(by_axis)
    return out


def _tool_param_defaults(tool: str | None) -> dict:
    """Return the non-null default values for a tool's parameters.

    Pulled from `service.specs.TOOL_SPECS` so the frontend can show users
    what effective parameters were used even when `params` is empty.
    Tuples are converted to lists so the dict survives JSON serialization.
    """
    if not tool:
        return {}
    try:
        from topdown_agent.service.specs import TOOL_SPECS
    except Exception:
        return {}
    spec = TOOL_SPECS.get(tool)  # type: ignore[arg-type]
    if spec is None:
        return {}
    out: dict = {}
    for name, pdef in spec.param_defs.items():
        default = getattr(pdef, "default", None)
        if default is None:
            continue
        if isinstance(default, tuple):
            out[name] = list(default)
        else:
            out[name] = default
    return out


_ACTIVE_STATES: frozenset[str] = frozenset(
    {"RUNNING", "PENDING", "CANCEL_REQUESTED"}
)
_UNRESOLVED_FAILURE_STATES: frozenset[str] = frozenset({"FAILED"})


def _ancestor_node_ids(node: NodeFact, by_id: dict[str, NodeFact]) -> set[str]:
    seen: set[str] = set()
    queue = list(node.parent_node_ids)
    while queue:
        parent_id = queue.pop(0)
        if parent_id in seen:
            continue
        parent = by_id.get(parent_id)
        if parent is None:
            continue
        seen.add(parent_id)
        queue.extend(parent.parent_node_ids)
    return seen


def _forks_from(node: NodeFact, target_id: str, by_id: dict[str, NodeFact]) -> bool:
    seen: set[str] = {node.node_id}
    current = node
    while True:
        source_id = (current.metadata or {}).get("forked_from")
        if not source_id or source_id in seen:
            return False
        if source_id == target_id:
            return True
        seen.add(str(source_id))
        nxt = by_id.get(str(source_id))
        if nxt is None:
            return False
        current = nxt


def _is_failure_resolved(nodes: list[NodeFact]) -> bool:
    """Failures are resolved only by their own retry branch.

    Returns True if there are no failures at all (nothing to resolve).
    """
    failures = [n for n in nodes if n.status in _UNRESOLVED_FAILURE_STATES]
    if not failures:
        return True
    completed = [n for n in nodes if n.status == "COMPLETED"]
    by_id = {n.node_id: n for n in nodes}
    for failure in failures:
        failure_time = failure.submitted_at or ""
        resolved = any(
            (candidate.submitted_at or "") > failure_time
            and (
                failure.node_id in _ancestor_node_ids(candidate, by_id)
                or _forks_from(candidate, failure.node_id, by_id)
            )
            for candidate in completed
        )
        if not resolved:
            return False
    return True


def _is_tree_active(nodes: list[NodeFact]) -> bool:
    """A tree is active when it has non-terminal work in flight or an
    unresolved failure that the user should still see."""
    if any(n.status in _ACTIVE_STATES for n in nodes):
        return True
    if any(n.status in _UNRESOLVED_FAILURE_STATES for n in nodes) and not _is_failure_resolved(nodes):
        return True
    return False


# Hard ceiling for the hybrid agent-context YAML. Collapsing keeps dormant trees
# cheap, but a session with many *active* trees (or one huge active tree) can
# still blow the context budget. Above this many chars, full trees are demoted
# to collapsed entries (least-recently-active first; the focus tree is never
# demoted) until under budget. ~48K chars ≈ 13K tokens of mostly-ASCII YAML.
_HYBRID_MAX_CHARS = 48_000


def _tree_recency(nodes: list[NodeFact]) -> str:
    """Latest submit timestamp in a tree (ISO strings sort lexically). Used to
    demote the *oldest* active trees first when over the context budget."""
    return max((n.submitted_at for n in nodes if n.submitted_at), default="")


def _overall_status_label(nodes: list[NodeFact]) -> str:
    """Aggregate node statuses into a short label like
    ``"3 COMPLETED, 1 FAILED(dismissed)"``."""
    counts: dict[str, int] = {}
    for n in nodes:
        counts[n.status] = counts.get(n.status, 0) + 1
    failed_resolved = _is_failure_resolved(nodes)
    parts: list[str] = []
    for status, count in sorted(counts.items()):
        if status in _UNRESOLVED_FAILURE_STATES and failed_resolved:
            parts.append(f"{count} {status}(dismissed)")
        else:
            parts.append(f"{count} {status}")
    return ", ".join(parts)


def _last_tool_in_tree(nodes: list[NodeFact]) -> str | None:
    """Return the ``tool`` field of the most-recently-submitted node, or None."""
    if not nodes:
        return None
    latest = max(nodes, key=lambda n: n.submitted_at or "")
    return latest.tool


def _workflow_template_id(nodes: list[NodeFact]) -> str | None:
    """提取工作流模板 id（如果这棵子树是由 dag_runner 提交的工作流）。

    约定：dag_runner 在头节点 metadata 里写入 ``template_id``。任一节点
    带该字段即视为工作流；返回模板 id。"""
    for n in nodes:
        tid = (n.metadata or {}).get("template_id") if n.metadata else None
        if tid:
            return str(tid)
    return None


def _workflow_head_node(nodes: list[NodeFact]) -> NodeFact | None:
    """工作流头节点 = 带 template_id 的那一个（dag_runner 只在头节点写）。"""
    for n in nodes:
        if (n.metadata or {}).get("template_id"):
            return n
    return None


def _workflow_step_nodes(nodes: list[NodeFact]) -> list[NodeFact]:
    """Return workflow step nodes while excluding root DATASET anchors.

    dag_runner attaches root steps beneath the DATASET anchor for their input
    (forming lineages such as "dataset -> convert -> ..." for UI dataset grouping).
    The anchor is not a workflow step and must be excluded from step counts and status.
    """
    return [n for n in nodes if n.status != "DATASET"]


def _workflow_topo_order(nodes: list[NodeFact]) -> list[NodeFact]:
    """按 parent_node_ids 链顺序排列工作流步骤（与 dag_runner 的 topo 顺序对齐）。

    工作流是线性链或浅 DAG；从无父的头节点 BFS 即可。"""
    by_id = {n.node_id: n for n in nodes}
    children: dict[str | None, list[str]] = {}
    for n in nodes:
        # 父节点不在这批里（根步骤挂着的 DATASET 锚点）就当作这批的根。
        inside = [pid for pid in (n.parent_node_ids or ()) if pid in by_id]
        if not inside:
            children.setdefault(None, []).append(n.node_id)
        else:
            for pid in inside:
                children.setdefault(pid, []).append(n.node_id)
    out: list[NodeFact] = []
    seen: set[str] = set()
    queue: list[str] = list(children.get(None, []))
    while queue:
        nid = queue.pop(0)
        if nid in seen:
            continue
        seen.add(nid)
        out.append(by_id[nid])
        queue.extend(children.get(nid, []))
    # 兜底：把任何漏掉的节点追加在末尾（理论上不应发生）。
    for n in nodes:
        if n.node_id not in seen:
            out.append(n)
    return out


_ERROR_STATES = ("FAILED",)
_ERR_REASON_MAX = 240


def concise_error(n: NodeFact) -> dict:
    """A bounded error reason for a FAILED node — code + first line
    (truncated) + the tool's own words when the message carries them. Used by the cross-subsystem 'unresolved failures' digest (NOT
    the tree, which stays purely structural); the full record stays in the node's
    `.run/` files, read with bash."""
    if n.status not in _ERROR_STATES:
        return {}
    out: dict = {}
    if n.error_code:
        out["error_code"] = n.error_code
    msg = (n.error_message or "").strip()
    if msg:
        # The verdict's own sentence, then — kept apart so a long first sentence
        # cannot push it out — what the tool itself said (failure_words).
        said = failure_words.words_in(msg)
        head = msg.split(failure_words.MARKER, 1)[0].rstrip(" |\n") if said else msg
        out["error"] = (head.splitlines() or [msg])[0][:_ERR_REASON_MAX]
        if said:
            out["tool_says"] = said
    return out


def _format_workflow_step(n: NodeFact) -> dict:
    """单步工作流节点的 YAML 形态：step_id / tool / status / id。
    完整 error / params / result 读节点目录下 .run/ 里的记录（bash）。"""
    step_id = (n.metadata or {}).get("workflow_step_id") if n.metadata else None
    return {
        "step_id": step_id or n.node_id[:8],
        "tool": n.tool,
        "status": n.status,
        "id": n.node_id,
    }


class TreeBuilder:
    """Stateless builder. Reads from JobStore, returns projections."""

    def __init__(self, store: JobStore) -> None:
        self._store = store

    async def build_agent_context_for_roots(self, root_ids: list[str]) -> str:
        """Build nested YAML tree context for LLM system prompt injection."""
        if not root_ids:
            return ""
        trees: list[dict] = []
        for root_id in root_ids:
            root_path = await self._store.get_root_input_path(root_id)
            if root_path is None:
                continue
            nodes = await self._store.list_nodes_by_root(root_id)
            trees.append(self._build_yaml_tree(root_path, root_id, nodes))
        if not trees:
            return ""
        return yaml.dump(
            {"trees": trees},
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )

    async def build_agent_context_by_thread(self, thread_id: str) -> str:
        roots = await self._store.list_roots_by_thread(thread_id)
        return await self.build_agent_context_for_roots([r[0] for r in roots])

    async def build_agent_context_hybrid(
        self,
        root_ids: list[str],
        focus_root_id: str | None,
        *,
        max_chars: int = _HYBRID_MAX_CHARS,
    ) -> str:
        """Hybrid rendering: active trees + focus tree FULL, others collapsed.

        "Active" = contains RUNNING/PENDING/CANCEL_REQUESTED, or contains an
        unresolved FAILED. Collapsed entries omit ``output_files`` so
        the LLM must call ``expand_tree(root_id)`` to retrieve details.

        If the rendered YAML exceeds ``max_chars``, full trees are demoted to
        collapsed entries (least-recently-active first; the focus tree is never
        demoted) until under budget — graceful degradation so a session with
        many active trees can't blow the context window.
        """
        if not root_ids:
            return ""
        entries: list[dict] = []
        for root_id in root_ids:
            root_path = await self._store.get_root_input_path(root_id)
            if root_path is None:
                continue
            nodes = await self._store.list_nodes_by_root(root_id)
            entries.append({
                "root_id": root_id,
                "root_path": root_path,
                "nodes": nodes,
                "full": _is_tree_active(nodes) or root_id == focus_root_id,
            })
        if not entries:
            return ""

        def _render() -> str:
            trees = [
                self._build_yaml_tree(e["root_path"], e["root_id"], e["nodes"])
                if e["full"]
                else self._build_collapsed_entry(e["root_id"], e["root_path"], e["nodes"])
                for e in entries
            ]
            return yaml.dump(
                {"trees": trees},
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

        out = _render()
        if len(out) <= max_chars:
            return out

        # Over budget — demote non-focus FULL trees, oldest active first.
        demotable = sorted(
            (e for e in entries if e["full"] and e["root_id"] != focus_root_id),
            key=lambda e: _tree_recency(e["nodes"]),
        )
        demoted = 0
        for e in demotable:
            if len(out) <= max_chars:
                break
            e["full"] = False
            demoted += 1
            out = _render()
        if demoted:
            out += (
                f"# note: {demoted} 棵不活跃树已折叠以控制上下文长度；"
                "用 expand_tree(root_id) 可展开任意一棵。\n"
            )
        return out

    def _build_collapsed_entry(
        self,
        root_id: str,
        root_input_path: str,
        nodes: list[NodeFact],
    ) -> dict:
        display_name = (
            os.path.basename(root_input_path) if root_input_path else root_id
        )
        # 工作流子树：collapsed 形态只暴露 template_id + 总体状态 + 步数。
        template_id = _workflow_template_id(nodes)
        if template_id is not None:
            steps = _workflow_step_nodes(nodes)
            return {
                "root_id": root_id,
                "display_name": display_name,
                "template": template_id,
                "status": _overall_status_label(steps),
                "step_count": len(steps),
                "collapsed": True,
            }
        return {
            "root_id": root_id,
            "display_name": display_name,
            "overall_status": _overall_status_label(nodes),
            "node_count": len(nodes),
            "last_tool": _last_tool_in_tree(nodes),
            "collapsed": True,
        }

    async def build_frontend_trees_for_roots(self, root_ids: list[str]) -> list[TreeDTO]:
        if not root_ids:
            return []
        trees: list[TreeDTO] = []
        for root_id in root_ids:
            root_path = await self._store.get_root_input_path(root_id)
            if root_path is None:
                continue
            nodes = await self._store.list_nodes_by_root(root_id)
            trees.append(self._build_tree_dto(root_id, root_path, nodes))
        trees.sort(key=lambda t: t.updated_at, reverse=True)
        return trees

    async def build_frontend_trees_by_thread(self, thread_id: str) -> list[TreeDTO]:
        roots = await self._store.list_roots_by_thread(thread_id)
        return await self.build_frontend_trees_for_roots([r[0] for r in roots])

    def _build_yaml_tree(self, root_input_path: str, root_id: str, nodes: list[NodeFact]) -> dict:
        # 工作流子树：在 root 同级补充 template / job_group_id / status / steps，
        # 让 LLM 一眼看出"这是模板 X 的实例"而不是裸的工具链。
        template_id = _workflow_template_id(nodes)
        if template_id is not None:
            display_name = (
                os.path.basename(root_input_path) if root_input_path else root_id
            )
            head = _workflow_head_node(nodes)
            steps = _workflow_step_nodes(nodes)
            return {
                "root": display_name,
                "root_id": root_id,
                "template": template_id,
                "job_group_id": head.job_group_id if head else None,
                "status": _overall_status_label(steps),
                "steps": [_format_workflow_step(n) for n in _workflow_topo_order(steps)],
            }

        node_map = {n.node_id: n for n in nodes}
        # DAG-aware children_map: a merge child appears under EACH of its
        # parents. Nodes with no parents anchor under the None key (roots).
        children_map: dict[str | None, list[str]] = {}
        for n in nodes:
            if not n.parent_node_ids:
                children_map.setdefault(None, []).append(n.node_id)
            else:
                for pid in n.parent_node_ids:
                    children_map.setdefault(pid, []).append(n.node_id)

        # Visited set ensures each node is rendered fully once even when it
        # has multiple parents. Subsequent encounters emit a merge-ref stub
        # so consumers (LLM agent context) see "this branch also reaches
        # node X" without paying the token cost of repeated full render.
        visited: set[str] = set()

        def _render(node_id: str) -> dict:
            if node_id in visited:
                return {"id": node_id, "merge_ref": True}
            visited.add(node_id)
            n = node_map[node_id]
            # Lean skeleton: structure + status + output_files only. params,
            # analysis `result`, agent_note and the verbose error_message are
            # read on demand from the node's .run/ records — the tree is re-encoded
            # every turn and never caches, so keep it minimal. status already
            # signals FAILED; output_files stays because nearly every submit
            # needs the parent's output path.
            entry: dict = {
                "id": n.node_id,
                "tool": n.tool,
                "status": n.status,
            }
            if len(n.parent_node_ids) > 1:
                entry["parents"] = list(n.parent_node_ids)
            if n.output_files:
                entry["output_files"] = list(n.output_files)
            child_ids = children_map.get(n.node_id, [])
            if child_ids:
                entry["children"] = [_render(cid) for cid in child_ids]
            return entry

        root_children = children_map.get(None, [])
        display_name = os.path.basename(root_input_path) if root_input_path else root_id
        return {
            "root": display_name,
            "root_id": root_id,
            "branches": [_render(cid) for cid in root_children],
        }

    def _build_tree_dto(self, root_id: str, root_input_path: str, nodes: list[NodeFact]) -> TreeDTO:
        display_name = os.path.basename(root_input_path) if root_input_path else root_id
        tree_nodes: list[TreeNodeDTO] = []
        latest_ts = ""
        for n in nodes:
            result_summary: dict = {}
            if n.metadata:
                for key in _RESULT_KEYS:
                    value = _fact_value(n.metadata, key)
                    if value is not None:
                        result_summary[key] = value
                    elif key in n.metadata:
                        result_summary[key] = n.metadata[key]
                result_summary.update(_extract_analysis_summary(n.tool, n.metadata))
            if n.output_files:
                result_summary["output_file_count"] = len(n.output_files)
            # Build input_files list from InputSpec objects
            input_files_list = [
                {
                    "name": inp.name,
                    "path": inp.path,
                    "input_type": inp.input_type.value if hasattr(inp.input_type, "value") else str(inp.input_type),
                    "source_node_id": inp.source_node_id,
                }
                for inp in (n.inputs or [])
            ]
            dataset_kind = None
            producing_tool = None
            if n.status == "DATASET" and n.metadata:
                dataset_kind = n.metadata.get("dataset_kind")
                producing_tool = n.metadata.get("producing_tool")
            tree_nodes.append(TreeNodeDTO(
                node_id=n.node_id,
                parent_node_id=n.parent_node_id,
                parent_node_ids=list(n.parent_node_ids),
                parent_versions=list(n.parent_versions),
                tool=n.tool,
                status=n.status or "PENDING",
                params=n.params or {},
                param_defaults=_tool_param_defaults(n.tool),
                result_summary=result_summary,
                agent_note=n.agent_note,
                user_tags=list(n.user_tags) if n.user_tags else [],
                submitted_at=n.submitted_at,
                started_at=n.started_at,
                finished_at=n.finished_at,
                output_dir=n.output_dir,
                log_file=n.log_file,
                warnings=list(n.warnings) if n.warnings else [],
                error_message=n.error_message,
                input_files=input_files_list,
                output_files=list(n.output_files) if n.output_files else [],
                dataset_kind=dataset_kind,
                producing_tool=producing_tool,
                position_x=n.position_x,
                position_y=n.position_y,
            ))
            for ts in (n.finished_at, n.started_at, n.submitted_at):
                if ts and ts > latest_ts:
                    latest_ts = ts
        return TreeDTO(
            root_id=root_id,
            root_input_path=root_input_path,
            display_name=display_name,
            nodes=tree_nodes,
            updated_at=latest_ts,
        )

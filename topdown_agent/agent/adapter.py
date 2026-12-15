"""Agent adapter: bridges LangGraph tool layer and the runtime (JobManager + ToolService).

Responsibilities:
- Path resolution
- InputSpec construction for JobManager.submit_step
- Preflight validation via ToolService.validate
- Lineage context injection (YAML → prompt fragment)
"""
from __future__ import annotations

from topdown_agent.runtime.task_lifecycle import shutting_down, track

import asyncio
import functools
import inspect
import logging
import math
import re
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from topdown_agent.workspace import Workspace, WorkspaceResolver
    from topdown_agent.workspace.paths import PathContext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection

from topdown_agent.runtime.job_manager import JobManager, PipelineTables
from topdown_agent.runtime.verify_step import step_yaml_extras
from topdown_agent.runtime.run_naming import RUN_OID_LEN, run_dirname
from topdown_agent.runtime.models import (
    AgentContextBundle,
    LineageTree,
    NodeFact,
)
from topdown_agent.service.models import ToolInfo, ValidationResult
from topdown_agent.service.service import ToolService
from topdown_agent.templates.policy import (
    TEMPLATE_DATA_REQUIREMENTS,
    unsupported_reason,
)
from topdown_agent.workspace import layout

logger = logging.getLogger(__name__)


def _summary_of(ref: Any) -> str:
    """The summary word of a run whose runner returned (``tab_summary``): an interrupted step
    makes it INTERRUPTED, not FAILED."""
    from topdown_agent.runtime.tab_summary import aggregate_tab_status, step_word
    return aggregate_tab_status(
        (step_word(s.status, s.error_code) for s in ref.steps), failed_at=ref.failed_at)


def _interruption_code(summary: str) -> str | None:
    """Why a live run ends INTERRUPTED: the backend's stop, or a step whose executor was lost
    while the backend runs (L3 §2.3)."""
    from topdown_agent.runtime import run_table
    if summary != run_table.INTERRUPTED:
        return None
    return run_table.BACKEND_SHUTDOWN if shutting_down() else run_table.EXECUTOR_LOST


def _safe_seg(s: str, fallback: str) -> str:
    """Filesystem-safe path segment: non [A-Za-z0-9._-] → '_', trim edge ./_."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", s).strip("._")
    return cleaned or fallback


def _domain_for(tool: str | None = None, panel: str | None = None) -> str:
    """Resolve bottom-up vs top-down. ``panel`` ('bottom-up'/'top-down') wins
    when given; else classify by ``tool`` having ``'bottom-up'`` in its spec family. Default 'td'."""
    if panel is not None:
        return "bu" if panel == "bottom-up" else "td"
    if tool is not None:
        from topdown_agent.service.specs import TOOL_SPECS

        spec = TOOL_SPECS.get(tool)
        if spec is not None and "bottom-up" in spec.family:
            return "bu"
    return "td"


async def alloc_output_dir_under(
    root: Path, thread_id: str = "", label: str = "", domain: str = "",
) -> str:
    """Create & return a readable job output dir leaf under *root*:
    ``<root>/.msryzen/runs/<yymmdd-HHMMSS>[-<label>]-<oid6>/``
    (names: ``runtime/run_naming.py``, kept short for Windows paths).

    Shared by ``AgentAdapter._alloc_output_dir`` and the POST /drafts endpoint
    so both produce the same layout and the same collision-safe allocation
    (``exist_ok=False`` + retry, never silently reusing a colliding dir)."""
    del thread_id, domain
    label_seg = _safe_seg(label, "")[:10].replace(".", "_")
    base = root / layout.PRODUCT_RUNS_DIR
    for _ in range(3):
        oid = uuid.uuid4().hex[:RUN_OID_LEN]
        out = base / run_dirname(label_seg, oid)
        try:
            await asyncio.to_thread(out.mkdir, parents=True, exist_ok=False)
            return str(out)
        except FileExistsError:
            continue
    raise RuntimeError(
        "could not allocate a unique job output dir after 3 attempts"
    )


def _edge_ends(e: dict) -> tuple[str | None, str | None]:
    """Return ``(from/src, to/dst)`` regardless of which edge key form is used."""
    return (e.get("from") or e.get("src"), e.get("to") or e.get("dst"))


def _map_over_changes(label: str, step: dict, node: Any) -> list[str]:
    """A run is reused only if it was made the way the graph now fans the step out: over the
    same ``map_over`` axis. Runs record the axis (None when they had none); a run from before
    that was kept says only by its label whether it was sharded (``step[shard]``), so one that
    ran unsharded still disagrees with a graph that maps, while a sharded one is not judged
    (a root step is also sharded by its input files, without any axis)."""
    meta = node.metadata or {}
    now = step.get("map_over") or None
    if "map_over" in meta:
        before = meta["map_over"] or None
    elif now and "[" not in str(meta.get("workflow_step_id") or ""):
        before = None
    else:
        return []
    if before == now:
        return []
    if now is None:
        return [f"{label} ran once per file of {before}, the graph now has no map_over"]
    if before is None:
        return [f"{label} ran once over all its input files, the graph now sets map_over to {now} "
                "(one run per file)"]
    return [f"{label} ran once per file of {before}, the graph now sets map_over to {now}"]


class ReuseMismatchError(ValueError):
    """A scoped run would reuse a latest run that no longer matches the graph
    (parameters or input files changed since it ran). A ValueError so the
    agent's run path keeps mapping it to INVALID_ARGUMENT; REST gives it its
    own code."""

    code = "REUSE_MISMATCH"


def _system_set(node: Any) -> set[str]:
    """The parameters the run's record says the system injected (a binding, the sample manifest)."""
    overrides = ((getattr(node, "metadata", None) or {}).get("param_record") or {}).get("overrides") or []
    return {o["k"] for o in overrides
            if isinstance(o, dict) and o.get("reason") == "BOUND_INPUT" and o.get("by") == "system"}


def _param_changes(
    on_canvas: dict[str, Any] | None, ran_with: dict[str, Any] | None, spec: Any,
    system_set: Collection[str] = (), *, ctx: PathContext | None = None,
) -> list[tuple[str, Any, Any]]:
    """``(param, ran_with, on_canvas)`` for each parameter that differs.

    Both sides are filled with the spec's defaults first. A param the canvas
    leaves blank that the run's record carries a value for is the runtime
    filling it in (msfragger's ``database_path``, bound from the database
    step), not an edit: the same rule as ``workbench/lib/staleness.ts``
    (``injectedKeys``); the spec's ``param:X`` bindings count as blank too. ``system_set`` are the
    keys the run's own record says the system injected (a value the sample manifest derived,
    P3-A3): one the canvas does not set is not an edit either, whatever it is."""
    from topdown_agent.workspace.paths import classify_file_params, file_param_paths

    canvas = dict(on_canvas or {})
    defaults = {
        name: pd.default for name, pd in (getattr(spec, "param_defs", None) or {}).items()
        if pd.default is not None
    }
    injected = {
        slot.as_[6:] for slot in (getattr(spec, "inputs", None) or ())
        if (getattr(slot, "as_", None) or "").startswith("param:")
    }
    # What a JSON record holds: a spec default is a tuple, the canvas's copy a list.
    def plain(v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return v

    now = {k: plain(v) for k, v in {**defaults, **canvas}.items()}
    ran = {k: plain(v) for k, v in {**defaults, **(ran_with or {})}.items()}
    now_paths = classify_file_params(file_param_paths(spec, now), ctx) if ctx is not None else {}
    ran_paths = classify_file_params(file_param_paths(spec, ran), ctx) if ctx is not None else {}

    def blank(v: Any) -> bool:
        return v is None or v == ""

    changes = []
    for key in sorted({*now, *ran}):
        a, b = now.get(key), ran.get(key)
        if now_paths.get(key, a) == ran_paths.get(key, b):
            continue
        if key in system_set and key not in canvas:
            continue
        if blank(a) and not blank(b) and (key in canvas or key in injected):
            continue
        changes.append((key, b, a))
    return changes


@dataclass(frozen=True)
class OneshotGraph:
    """Graph and inputs fixed by ``plan_run.prepare`` or ``_graph_from_snapshot`` for a one-shot run."""
    steps: list[dict]
    edges: list[dict]
    raw_paths: list[str]
    fasta_path: str | None
    reused: dict[str, dict]
    view: Any
    ws_root: Path | None
    template: Any
    oneshot_id: str
    abs_raws: list[str]
    abs_fasta: str | None
    # Reused upstream results made with other settings than the graph now has
    # (DEC-074); an approval freezes the graph, so they travel with it to the run's plan.
    reuse_warnings: list[str] = field(default_factory=list)
    reuse_drift: list[dict] = field(default_factory=list)
    #: the switched-on rows of the tab's sample manifest, None for a run without one (P3-A2)
    samples: Any = None


@dataclass
class PreflightResult:
    valid: bool
    normalized_params: dict[str, Any]
    param_catalog: dict[str, Any]
    warnings_structured: list[dict]
    command_preview: list[str]
    errors: list[dict]
    tool_info: ToolInfo | None = None


def source_template(official: Any, template_id: str | None, scope: str | None,
                    workspace_root: Any, specs: Any) -> Any:
    """The template a tab was taken from: the active user template of ``scope``, else the official one.

    ``scope`` is the tab's ``source_template_scope``; anything but ``workspace`` or ``global`` (``official``,
    None) means the shipped template, so a user template sharing an official id is never mistaken for it.
    """
    if not template_id:
        return None
    if scope in ("workspace", "global"):
        from topdown_agent.runtime.presets import store as presets_store
        from topdown_agent.templates.loader import template_from_preset
        from topdown_agent.templates.models import TemplateValidationError

        try:
            rec = presets_store.read_active_template(template_id, scope, workspace_root, specs)
            return template_from_preset(rec.to_yaml_dict(), specs=specs) if rec is not None else None
        except (TemplateValidationError, OSError) as exc:
            logger.warning("user template %s/%s is unusable, no attribution: %s", scope, template_id, exc)
            return None
    return official.get(template_id)


def template_to_yaml_dict(tpl) -> dict:
    """Serialise a Template back to the YAML shape, losing nothing.

    The canvas round-trips whatever it loaded, so a writer that only knows
    step_id/tool/params silently strips a template's execution semantics:
    a DIA workflow saved from the canvas would come back with its DIA engine
    reading its predecessor's pseudo spectra again — green, and wrong.
    """
    return {
        "id": tpl.id,
        "label": tpl.label,
        "description": tpl.description,
        "schema_version": tpl.schema_version,
        "metadata": {
            k: v for k, v in {
                "author": tpl.metadata.author,
                "source": tpl.metadata.source,
                "created_at": tpl.metadata.created_at,
                "raw_types": list(tpl.metadata.raw_types or ()) or None,
            }.items() if v is not None
        },
        "steps": [
            {
                "step_id": s.step_id,
                "tool": s.tool,
                **({"params": dict(s.params)} if s.params else {}),
                **({"inputs": {b.name: b.as_dict() for b in s.inputs}}
                   if s.inputs else {}),
                **({"map_over": s.map_over} if s.map_over else {}),
                **step_yaml_extras(s),
            }
            for s in tpl.steps
        ],
        "edges": [{"from": e.src, "to": e.dst} for e in tpl.edges],
    }


def _all_specs(view: Any) -> dict[str, Any]:
    """Every tool the graph may name, switched-off ones included.

    The loader would call a switched-off tool "unknown"; it is known, and it is
    preflight's `TOOL_UNAVAILABLE` that says why it cannot run (DEC-028 §3).
    """
    return {**view.disabled, **view.tools}


def _step_tools(steps: list[dict]) -> list[str]:
    return [str(s.get("tool")) for s in steps if isinstance(s, dict)]


def _refuse_evidence_that_moved_on(steps: list[dict], view: Any) -> None:
    """Refuse a run whose pack is no longer the one a run once proved out.

    Beside the refusal above, on the same argument: the check belongs where the
    plan is known, not where a caller says what it wants.

    Taken here rather than reused from the detail page. A `passed` obtained when
    someone opened the tool describes the bytes that were there *then*; nothing
    stops the directory changing in between, and re-registering is not the only
    way in — `registry._scan` turns any directory dropped into the packs folder
    into a tool.

    What is refused is narrow on purpose:

    * **not** `failed` — an example run that fails registers nothing
      (`smoke_failed` comes before `install()`). The one stored `failed` is a
      pack with no example whose start-up check failed in the tool sandbox
      (`user_packs.startup_probe`): it is registered by design and its runs say
      for themselves why they fail, so refusing it here would add nothing.
    * **not** a bare `skipped` — "no matching evidence" is the honest state of a
      pack that never ran an example, and registering such a pack is allowed by
      design (registering and verifying are separate accounts). Refusing here
      would quietly reinstate the "an example is mandatory" gate that was
      deliberately not built.
    * only "there *was* a verdict and it is not about these bytes": a recorded
      digest exists and no longer matches. That is evidence gone stale, which is
      a different fact from never having any.
    """
    from topdown_agent.service import tool_catalog
    from topdown_agent.templates.loader import TemplateValidationError
    for step in steps:
        tool = str(step.get("tool")) if isinstance(step, dict) else ""
        spec = view.tools.get(tool)
        if spec is None:
            continue
        verdict = tool_catalog.verify_installed(spec)
        if verdict.get("kind") != "assessed" or verdict.get("state") != "skipped":
            continue
        basis = verdict.get("basis") or {}
        if basis.get("recorded_digest") is None:
            continue
        raise TemplateValidationError(
            f"工具「{tool}」的内容在上次验证之后发生了变化，本次运行已停止。"
            f"请在设置的工具管理里重新注册该工具包，或确认它未被替换。"
        )


def _idempotent(kind: str):
    """Make a submission method idempotent per ``(thread_id, idempotency_key)``.

    The first call runs; a repeat after it returns what it returned, and a
    repeat *while it is still preparing* (the HTTP client retrying a request that
    timed out, or two requests racing) waits for it instead of starting a second
    run (PF-25, DAG-3). The key is prefixed with the thread: a bare key made two
    threads that happened to share one collide. ``kind`` picks the cache:
    ``"single"`` keeps the JobRef, ``"pipeline"`` the ``(pre_ref, task)`` pair.
    """
    def decorate(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            key = bound.arguments.get("idempotency_key")
            if not key:
                return await fn(self, *args, **kwargs)
            full = f"{bound.arguments.get('thread_id') or ''}:{key}"
            return await self._tables.once(
                kind, full, lambda: fn(self, *args, **kwargs))
        return wrapper
    return decorate


FAILURE_LINES_MAX = 12          # failed nodes listed in the digest
FAILURE_LINE_CHARS = 1800       # one node's entry (its tool words are already bounded)
FAILURE_BLOCK_CHARS = 9000      # the whole block


def cap_failure_lines(lines: list[str], max_lines: int = FAILURE_LINES_MAX,
                      max_chars: int = FAILURE_BLOCK_CHARS) -> list[str]:
    """The digest of unresolved node failures, bounded: a thread with dozens of
    failed nodes must not put all of their tool words into the prompt. The NEWEST
    entries are kept (`lines` run oldest first): the failure the agent is working
    on is the last one, and must not be the one squeezed out."""
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        if len(line) > FAILURE_LINE_CHARS:
            head, _, rest = line.partition("\n")
            line = (head[: FAILURE_LINE_CHARS - len(rest) - 4] + "…\n" + rest)[:FAILURE_LINE_CHARS]
        if len(kept) >= max_lines or used + len(line) > max_chars:
            break
        kept.append(line)
        used += len(line)
    kept.reverse()
    if len(kept) < len(lines):
        kept.insert(0, f"- … 另有 {len(lines) - len(kept)} 个较早的失败节点未列出（读各节点目录的 .run/status.json）")
    return kept


_STOP_WORDS = frozenset({"and", "or", "of", "the", "for", "with", "to", "in", "on", "an"})


class AgentAdapter:
    """Adapter between LangGraph agent tools and the async runtime.

    Constructed with a JobManager, ToolService, and a workspace_root Path.
    """

    def __init__(
        self,
        job_manager: JobManager,
        tool_service: ToolService,
        workspace_root: Path | Workspace,
        resolver: "WorkspaceResolver | None" = None,
    ) -> None:
        from topdown_agent.workspace import Workspace  # avoid circular import at module level

        self._jm = job_manager
        self._svc = tool_service
        if isinstance(workspace_root, Workspace):
            # Legacy call-sites that pass a Workspace object directly
            self._workspace_root = workspace_root.root
        else:
            self._workspace_root = workspace_root
        # V2: per-thread workspace resolver. When set, methods that
        # receive thread_id SHOULD prefer resolver.for_thread(thread_id)
        # over the legacy singleton. Gradual migration — not all call
        # sites wired yet.
        self._resolver = resolver
        # In-flight runs and the idempotency caches live on the JobManager
        # (``PipelineTables``), shared by every adapter built over it: REST and
        # the agent each make their own, and a run started by one has to be
        # visible to — and cancellable from — the other. A jm that is not a real
        # JobManager (tests with a Mock) gets this adapter's own set.
        self._own_tables = PipelineTables()
        self._tool_info_cache: dict[str, ToolInfo] = {}
        # Failure-digest caches: node-failure lines keyed by node generations
        # (shares the tree's change cadence → no redundant node re-scan on
        # unchanged turns); sweep stop_reason keyed by run_id (immutable once
        # terminal → read its results.json at most once).
        self._failure_node_cache: dict[tuple, list[str]] = {}
        self._interruption_cache: dict[tuple, list[tuple[str, list[str]]]] = {}
        self._listed_interruptions: dict[str, list[str]] = {}
        self._sweep_stop_reason_cache: dict[str, str] = {}

    @property
    def _tables(self) -> PipelineTables:
        tables = getattr(self._jm, "pipeline_tables", None)
        return tables if isinstance(tables, PipelineTables) else self._own_tables

    @property
    def _pipeline_tasks(self) -> dict[str, asyncio.Task[Any]]:
        return self._tables.tasks

    @_pipeline_tasks.setter
    def _pipeline_tasks(self, value: dict[str, asyncio.Task[Any]]) -> None:
        self._tables.tasks = value

    @property
    def _pipeline_idem_cache(self) -> dict[str, Any]:
        return self._tables.pipeline_idem

    @_pipeline_idem_cache.setter
    def _pipeline_idem_cache(self, value: dict[str, Any]) -> None:
        self._tables.pipeline_idem = value

    # ── Tool info cache ────────────────────────────────────────────────────────

    def _get_tool_info(self, tool_name: str) -> ToolInfo:
        """Return cached ToolInfo; fetch from ToolService on first call per tool."""
        cached = self._tool_info_cache.get(tool_name)
        if cached is not None:
            return cached
        info = self._svc.introspect(tool_name)  # type: ignore[arg-type]
        self._tool_info_cache[tool_name] = info
        return info

    # ── Path helpers ──────────────────────────────────────────────────────────

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()) -> PathContext:
        """Load the selected workspace and its registered roots for a file tool."""
        from topdown_agent.runtime.store import JobStore
        from topdown_agent.workspace import WorkspaceNotSelectedError
        from topdown_agent.workspace.paths import path_context

        if not thread_id:
            raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
        if self._resolver is not None:
            return await self._resolver.path_context(thread_id, elevated_paths=elevated_paths)
        store = getattr(self._jm, "_store", None)
        if not isinstance(store, JobStore):
            raise WorkspaceNotSelectedError("No workspace is selected for this conversation")
        await store.initialize()
        return await path_context(thread_id, store.database, elevated_paths=elevated_paths)

    async def get_workspace_for_thread(self, thread_id: str) -> "Workspace | None":
        """V2: resolve per-thread Workspace via the resolver, if wired.

        Returns None when no resolver is configured OR when the caller has no
        thread_id. Callers fall back to legacy validation in either case.
        Raises :class:`WorkspaceNotSelectedError` if the thread exists but
        hasn't chosen a workspace — deliberate propagation, the UI prompts
        the user to select one.
        """
        if self._resolver is None or not thread_id:
            return None
        return await self._resolver.for_thread(thread_id)

    async def _workspace_root_for(self, thread_id: str) -> Path | None:
        """The thread's workspace root, or None when it has none (yet)."""
        from topdown_agent.workspace import WorkspaceError
        try:
            ws = await self.get_workspace_for_thread(thread_id)
        except WorkspaceError:
            return None
        return ws.root if ws is not None else None

    async def _alloc_output_dir(
        self, thread_id: str = "", label: str = "", domain: str = "",
    ) -> str:
        """Allocate a fresh job output dir under the per-thread workspace
        (or ``self._workspace_root`` fallback). See ``alloc_output_dir_under``
        for the layout + collision handling.

        A thread with a resolver wired but no workspace selected raises
        :class:`WorkspaceNotSelectedError` rather than falling back to the
        global default — otherwise pipeline artifacts leak into the shared
        default workspace. Other resolver errors keep the legacy fallback.
        """
        from topdown_agent.workspace import WorkspaceNotSelectedError
        root = self._workspace_root
        if thread_id:
            try:
                ws = await self.get_workspace_for_thread(thread_id)
            except WorkspaceNotSelectedError:
                raise
            except Exception:
                ws = None
            if ws is not None:
                root = ws.root
        return await alloc_output_dir_under(root, thread_id, label, domain)

    # ── Preflight (task 3.5) ──────────────────────────────────────────────────

    async def _preflight_inputs(self, tool_name, input_files, params, thread_id):
        from topdown_agent.service import registry
        from topdown_agent.workspace.paths import classify_user_path, file_param_paths

        specs = _all_specs(await asyncio.to_thread(registry.view, None)) if params else {}
        paths = file_param_paths(specs.get(tool_name), params)
        if not (input_files or paths):
            return [], params, await self._workspace_root_for(thread_id)
        ctx = await self.path_context(thread_id)
        inputs = [str(await classify_user_path(raw, ctx, purpose="read")) for raw in input_files]
        resolved = {name: str(await classify_user_path(raw, ctx, purpose="read")) for name, raw in paths.items()}
        return inputs, {**params, **resolved}, ctx.root

    async def preflight(
        self,
        tool_name: str,
        input_files: list[str],
        params: dict[str, Any],
        thread_id: str = "",
    ) -> PreflightResult:
        """Run ToolService.introspect + validate; return structured PreflightResult.

        Pipeline is special-cased: ToolService only knows the three step tools, not
        the aggregate "pipeline" name. We skip introspect/validate for pipeline and
        only enforce path accessibility.
        """
        if tool_name == "pipeline":
            return PreflightResult(
                valid=True,
                normalized_params=params,
                param_catalog={},
                warnings_structured=[],
                command_preview=[],
                errors=[],
            )

        try:
            tool_info = self._get_tool_info(tool_name)
        except Exception as exc:
            return PreflightResult(
                valid=False,
                normalized_params={},
                param_catalog={},
                warnings_structured=[],
                command_preview=[],
                errors=[{"field": "tool_name", "code": "INVALID_TOOL", "message": str(exc)}],
            )

        from topdown_agent.workspace import WorkspaceError

        try:
            abs_inputs, params, ws_root = await self._preflight_inputs(tool_name, input_files, params, thread_id)
        except (WorkspaceError, PermissionError) as exc:
            return PreflightResult(
                valid=False,
                normalized_params={},
                param_catalog=_build_param_catalog(tool_info),
                warnings_structured=[],
                command_preview=[],
                errors=[{"field": "input_files", "code": "PATH_OUT_OF_SCOPE", "message": str(exc)}],
            )

        result: ValidationResult = await self._svc.validate(
            tool_name, abs_inputs, params, workspace=ws_root,
        )  # type: ignore[arg-type]: tool_name is validated dynamically by ToolService
        return PreflightResult(
            valid=result.valid,
            normalized_params=result.normalized_params,
            param_catalog=_build_param_catalog(tool_info),
            warnings_structured=self.warnings_to_structured(result.warnings),
            command_preview=list(result.command_preview),
            errors=[
                {"field": e.field, "code": e.code, "message": e.message}
                for e in result.errors
            ],
            tool_info=tool_info,
        )

    def warnings_to_structured(self, raw_warnings: tuple[str, ...] | list[str]) -> list[dict]:
        """Map raw warning strings to structured {field, severity, message, suggestion} dicts."""
        out = []
        for w in raw_warnings:
            severity = "error" if w.upper().startswith("ERROR") else "warning"
            out.append({
                "field": None,
                "severity": severity,
                "message": w,
                "suggestion": None,
            })
        return out

    def catalog_for(self, tool_name: str) -> dict[str, Any]:
        """Return param_catalog for a tool without running input validation."""
        try:
            tool_info = self._get_tool_info(tool_name)
            return _build_param_catalog(tool_info)
        except Exception:
            return {}

    # ── Submission (tasks 3.7, 3.8) ───────────────────────────────────────────

    @staticmethod
    def _run_dependencies(
        steps: list[dict], edges: list[dict], specs: Any, samples: Any = None,
    ) -> list[tuple[str, str]]:
        """Every (upstream, downstream) pair a run depends on: the drawn edges,
        each explicit ``<step>`` binding, and the runner's synthetic edges (a
        decoy library taken across branches)."""
        deps = [(src, dst) for e in edges for src, dst in [_edge_ends(e)] if src and dst]
        for step in steps:
            for binding in (step.get("inputs") or {}).values():
                source = str(binding.get("from") if isinstance(binding, dict) else binding or "")
                if source and not source.startswith("workflow."):
                    deps.append((source.split(".", 1)[0], step.get("step_id")))
        try:
            from topdown_agent.runtime.dag_plan import compile_execution_plan
            from topdown_agent.templates.loader import validate as _validate_dag

            template = _validate_dag({
                "id": "scope", "label": "scope", "description": "run scope",
                "steps": steps, "edges": edges, "schema_version": 1,
            }, origin="user", specs=specs)
            deps += list(compile_execution_plan(template, specs=specs, samples=samples).synthetic_edges)
        except Exception:  # noqa: BLE001
            # An invalid graph is refused by the validation the caller runs
            # next; its drawn edges and bindings are enough to scope it.
            pass
        return deps

    async def _plan_scoped_run(
        self, steps: list[dict], edges: list[dict], *, thread_id: str, panel: str,
        tab_id: str | None, target_step_id: str | None, scope: str,
        seed_overrides: dict[str, list[str]] | None, specs: Any,
        warnings: list[str] | None = None, drift: list[dict] | None = None,
        samples: Any = None,
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> tuple[list[dict], list[dict], dict[str, dict], Any]:
        """The graph a run submits and what it reuses (dag_plan.plan_scope).

        Returns the steps and edges to validate and submit — the steps that run
        plus the reused ones — ``{step_id: {node_id, output_files, source}}``
        for the reused ones, and the plan itself. A pinned step's products are
        its pinned run's; outside a scoped run a step's latest run is reused
        when it completed.

        ``seed_overrides`` is the canvas's older way to say the same thing: the
        files a pinned upstream feeds ``target``. The canvas also sends the pins
        themselves in ``steps``, so it only counts when no upstream of that
        step is pinned there.

        A reused latest run (and its whole chain of upstream runs) must still
        be what the graph says: same parameters, inputs unchanged since it
        started. Otherwise ``ReuseMismatchError``. A pinned run is reused as
        asked; a mismatch is appended to ``warnings`` when given.
        """
        from topdown_agent.runtime.dag_plan import ScopePlan, plan_scope

        ids = [s.get("step_id") for s in steps]
        draft_set = frozenset(str(n) for n in draft_tools if isinstance(n, str) and n)
        tool_by_sid = {s.get("step_id"): s.get("tool") for s in steps}
        pins = {s.get("step_id"): (s.get("pinned_run") or {}).get("node_id")
                for s in steps if (s.get("pinned_run") or {}).get("node_id")}
        if not target_step_id and not pins:
            return steps, edges, {}, ScopePlan(tuple(ids))

        store = self._jm._store
        products: dict[str, dict] = {}
        broken: set[str] = set()
        for step_id, node_id in pins.items():
            node = await store.get_node(node_id)
            if node is None or node.status != "COMPLETED":
                broken.add(step_id)
                continue
            products[step_id] = {"node_id": node_id, "source": "pinned",
                                 "output_files": list(node.output_files)}
        for dst, files in (seed_overrides or {}).items():
            ups = [src for e in edges for src, to in [_edge_ends(e)] if to == dst and src]
            if ups and files and not any(u in pins for u in ups):
                products[ups[0]] = {"node_id": None, "source": "pinned",
                                    "output_files": list(files)}
        pinned = set(products)
        completed: set[str] = set()
        if target_step_id and scope != "to_target" and thread_id and tab_id:
            shard_nodes: dict[str, dict[str, Any]] = {}
            for node in await store.list_latest_nodes_by_tab(
                thread_id=thread_id, tab_id=tab_id, panel=panel,
            ):
                step_id = (node.metadata or {}).get("workflow_step_id")
                if (step_id in ids and step_id not in products and node.status == "COMPLETED"
                        and tool_by_sid.get(step_id) not in draft_set):
                    products[step_id] = {"node_id": node.node_id, "source": "latest",
                                         "output_files": list(node.output_files)}
                    completed.add(step_id)
                elif isinstance(step_id, str) and "[" in step_id:
                    # A fanned-out step's runs are recorded as `step[shard]`.
                    base, _, rest = step_id.partition("[")
                    if base in ids and base not in products and tool_by_sid.get(base) not in draft_set:
                        shard_nodes.setdefault(base, {})[rest.rstrip("]")] = node
            for base, by_key in shard_nodes.items():
                # One batch only. The latest node per `step[shard]` label can
                # come from different runs ({a,b} then {a,c}, or two runs whose
                # shards interleaved), so take the newest run and read ALL of
                # its shards of this step from its own job group.
                newest = max(by_key.values(), key=lambda n: n.submitted_at or "")
                if not newest.job_group_id:
                    continue
                batch: dict[str, Any] = {}
                for n in await store.list_nodes_by_job_group(newest.job_group_id):
                    label = (n.metadata or {}).get("workflow_step_id")
                    if isinstance(label, str) and label.startswith(base + "["):
                        batch[label[len(base) + 1:].rstrip("]")] = n
                # Shards that run reused from an earlier one: it submitted no
                # node for them, only its run.json names them.
                if newest.output_dir:
                    from topdown_agent.runtime import run_records

                    reused_ids = await asyncio.to_thread(
                        run_records.reused_steps, Path(newest.output_dir).parent)
                    for label, node_id in reused_ids.items():
                        if label.startswith(base + "[") and (
                                n := await store.get_node(node_id)) is not None:
                            batch[label[len(base) + 1:].rstrip("]")] = n
                if not batch:
                    continue
                # Reusable only when every shard of that batch completed and none
                # ran on a partial upstream batch; otherwise the upstream reruns
                # rather than being handed on partial.
                # (a partial batch the user's exclusion completed says so: ``partial_resolved``)
                if all(n.status == "COMPLETED"
                       and (not (n.metadata or {}).get("partial_batch")
                            or (n.metadata or {}).get("partial_resolved"))
                       for n in batch.values()):
                    ordered = sorted(batch.items())
                    products[base] = {
                        "node_id": ordered[0][1].node_id, "source": "latest",
                        "output_files": [f for _, n in ordered for f in n.output_files],
                        "shards": {k: {"node_id": n.node_id,
                                       "output_files": list(n.output_files)}
                                   for k, n in ordered},
                    }
                    completed.add(base)

        plan = plan_scope(
            ids, self._run_dependencies(steps, edges, specs, samples),
            scope=scope if target_step_id else None, target=target_step_id,
            pinned=pinned, completed=completed, broken_pins=broken,
        )
        await self._refuse_stale_reuse(
            steps, edges, products, plan.reused, specs, warnings, drift, samples,
        )
        keep = {*plan.run, *plan.reused}
        return (
            [s for s in steps if s.get("step_id") in keep],
            [e for e in edges for src, dst in [_edge_ends(e)] if src in keep and dst in keep],
            {step_id: products[step_id] for step_id in plan.reused},
            plan,
        )

    async def _refuse_stale_reuse(
        self, steps: list[dict], edges: list[dict], products: dict[str, dict],
        reused: Any, specs: Any, warnings: list[str] | None,
        drift: list[dict] | None = None, samples: Any = None,
    ) -> None:
        """Check each reused step's run, and the runs behind it, against the
        graph (see ``_plan_scoped_run``). Only steps that are actually reused:
        a step that runs again may have changed freely."""
        by_id = {s.get("step_id"): s for s in steps}
        deps = set(self._run_dependencies(steps, edges, specs, samples))
        store = self._jm._store
        seen: dict[str, list[str]] = {}
        stale: list[str] = []
        drifted: list[dict] = []
        for step_id in reused:
            product = products.get(step_id) or {}
            node_ids = [v["node_id"] for v in (product.get("shards") or {}).values()]
            node_ids = node_ids or [product.get("node_id")]
            problems: list[str] = []
            for node_id in node_ids:
                if node_id:
                    problems += await self._run_mismatches(
                        node_id, step_id, by_id, deps, specs, store, seen, samples)
                    drifted += await self._identity_drift(
                        node_id, step_id, by_id, specs, store)
            if not problems:
                continue
            if product.get("source") == "latest":
                stale += problems
            elif warnings is not None:
                warnings += [
                    f"{p} (pinned run reused as asked; the graph differs from it)"
                    for p in dict.fromkeys(problems)]
        if stale:
            raise ReuseMismatchError(
                "REUSE_MISMATCH: " + "; ".join(dict.fromkeys(stale))
                + ". Rerun the upstream steps with this one, or use scope=to_target.")
        unique = list({(d["step_id"], d["code"], d["message"]): d for d in drifted}.values())
        if unique and warnings is not None:
            warnings += [d["text"] for d in unique if d["text"]]
        if unique and drift is not None:
            drift += [{k: v for k, v in d.items() if k != "text"} for d in unique]

    async def _identity_drift(
        self, node_id: str, step_id: str, by_id: dict, specs: Any, store: Any,
    ) -> list[dict]:
        """Warnings for a reused run whose stored step identity differs from what
        the step would have now: the upstream result rests on older parameters
        (a changed default, a configured parameter) or another build of the tool.
        A run with no stored identity (made before it existed) says nothing here."""
        from topdown_agent.runtime import identity as identity_mod

        step = by_id.get(step_id)
        spec = specs.get(step.get("tool")) if step is not None and hasattr(specs, "get") else None
        if spec is None:
            return []
        node = await store.get_node(node_id)
        node_params = node.params if node else {}
        ctx = None
        if node and getattr(spec, "file_params", ()) and (thread_id := await store.get_root_thread(node.root_id)):
            ctx = await self.path_context(thread_id)
        # What the user edited is reported (and refused) by _run_mismatches; the
        # injected ones are the runtime filling a blank, not drift.
        changes = await asyncio.to_thread(
            _param_changes, step.get("params"), node_params, spec, _system_set(node), ctx=ctx)
        edited = {k for k, _, _ in changes}
        injected = {k for k in node_params if k not in (step.get("params") or {})}
        # A pinned run reused although the graph's explicit value was edited since:
        # the words are in the mismatch warning, the structured reason is here
        # (also for a run that has no stored identity).
        out = [{"step_id": step_id, "code": "params_changed", "param": k,
                "message": f"parameter {k} was {old!r}, now {new!r}", "text": None}
               for k, old, new in changes]
        stored = await store.get_node_identity(node_id)
        if not stored:
            return out
        runtime = await asyncio.to_thread(identity_mod.resolve_runtime, self._svc, spec)
        current = await asyncio.to_thread(
            identity_mod.build_identity, spec, dict(step.get("params") or {}), [], runtime, ctx=ctx)
        explicit = frozenset(step.get("params") or {})
        return [{"step_id": step_id, "code": d["code"], "message": d["message"],
                 **({"param": d["param"]} if "param" in d else {}),
                 "text": f"step {step_id}: the reused result was made with other settings: "
                         f"{d['message']} (reused as chosen; rerun the step to refresh it)"}
                for d in identity_mod.drift(stored, current, explicit)
                if d.get("param") not in edited | injected] + out

    async def _run_mismatches(
        self, node_id: str, step_id: str, by_id: dict, deps: set, specs: Any,
        store: Any, seen: dict[str, list[str]], samples: Any = None,
    ) -> list[str]:
        """What differs between ``node_id``'s run and ``step_id`` in the graph
        now: its parameters, its input files (changed since it started), and
        the same for every run it was fed by."""
        from topdown_agent.runtime.dag_runner import input_changed_since, recorded_digests

        if node_id in seen:
            return seen[node_id]
        seen[node_id] = []
        node = await store.get_node(node_id)
        step = by_id.get(step_id)
        if node is None or step is None:
            return []
        out: list[str] = []
        label = f"step {step_id}"
        spec = specs.get(step.get("tool")) if hasattr(specs, "get") else None
        if node.tool and step.get("tool") != node.tool:
            out.append(f"{label} ran {node.tool}, the graph now has {step.get('tool')}")
        thread_id = await store.get_root_thread(node.root_id) if getattr(spec, "file_params", ()) else None
        ctx = await self.path_context(thread_id) if thread_id else None
        for key, old, new in await asyncio.to_thread(
                _param_changes, step.get("params"), node.params, spec, _system_set(node), ctx=ctx):
            out.append(f"{label}: parameter {key} was {old!r} when it ran, "
                       f"the graph now has {new!r}")
        if samples is not None and node.tool and step.get("tool") == node.tool:
            # Manifest regrouping can stale a run without any canvas edit.
            from topdown_agent.runtime import sample_derive
            custom = sample_derive.custom_report_groups(
                (s.get("tool"), s.get("params") or {}) for s in by_id.values())
            lfq_reports = sample_derive.lfq_report_steps(
                ((sid, s.get("tool"), s.get("params") or {}) for sid, s in by_id.items()), deps)
            out += [f"{label}: parameter {key} was derived from the sample manifest when it ran, "
                    "the manifest now gives another value"
                    for key in sample_derive.stale_keys(
                        node.tool, step.get("params") or {}, node.params or {}, samples,
                        custom_groups=custom, per_run=step_id in lfq_reports)]
        out += _map_over_changes(label, step, node)
        from topdown_agent.service.binding import selection_record
        from topdown_agent.templates.models import InputBinding

        try:
            selection = selection_record([
                InputBinding(role, b.get("from", ""), b["sample_keys"])
                for role, b in (step.get("inputs") or {}).items()
                if isinstance(b, dict) and "sample_keys" in b], samples)
            if selection != (node.metadata or {}).get("input_sample_selection", {}):
                out.append(f"{label}: sample selection or its manifest files changed since this run")
        except ValueError as exc:
            out.append(f"{label}: invalid sample selection: {exc}")
        started = None
        if node.started_at:
            try:
                started = datetime.fromisoformat(node.started_at).timestamp()
            except ValueError:
                started = None
        upstream = {i.source_node_id for i in node.inputs if i.source_node_id}
        upstream |= set(node.parent_node_ids)
        derived = set()
        for up_id in upstream:
            up = await store.get_node(up_id)
            if up is None or not up.tool or up.status != "COMPLETED":
                continue
            derived |= set(up.output_files)
            up_step = (up.metadata or {}).get("workflow_step_id")
            if not isinstance(up_step, str):
                continue
            up_step = up_step.partition("[")[0]
            if up_step not in by_id or (up_step, step_id) not in deps:
                out.append(f"{label} was fed by step {up_step}, which is no longer "
                           "one of its upstream steps in the graph")
                continue
            out += await self._run_mismatches(
                up_id, up_step, by_id, deps, specs, store, seen, samples)
        if started is not None:
            digests = None
            for inp in node.inputs:
                if inp.source_node_id or inp.path in derived:
                    continue
                if digests is None:
                    digests = recorded_digests(await store.get_node_identity(node_id))
                try:
                    changed = await asyncio.to_thread(
                        input_changed_since, Path(inp.path), started, digests)
                except OSError:
                    out.append(f"{label}: input {inp.path} is gone")
                    continue
                if changed:
                    out.append(f"{label}: input {inp.path} changed after the run started")
        seen[node_id] = out
        return out

    async def preview_scoped_run(
        self, steps: list[dict], edges: list[dict], *,
        thread_id: str = "", panel: str = "bottom-up", tab_id: str | None = None,
        target_step_id: str | None = None, scope: str = "forward",
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> dict:
        """Read-only: what a run would do, planned exactly as
        ``submit_dag_oneshot`` plans it — ``run`` (the step dicts that execute,
        in order), ``reused`` (``{step_id: pinned | latest}``) and ``skipped``.
        Raises ValueError when the run could not start (an upstream with
        nothing to reuse, a pinned run that did not complete)."""
        from topdown_agent.runtime.plan_run import RunRequest, plan_run

        plan = await plan_run(self, RunRequest(
            steps=steps, edges=edges, thread_id=thread_id, panel=panel, tab_id=tab_id,
            target_step_id=target_step_id, scope=scope, draft_tools=tuple(draft_tools)),
            submitting=False, scope_only=True)
        plan.raise_for_errors()
        return plan.scope_preview

    async def preview_dag_steps(
        self, steps: list[dict], edges: list[dict], *,
        thread_id: str = "", panel: str = "bottom-up", tab_id: str | None = None,
        target_step_id: str | None = None, scope: str = "forward",
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> list[dict]:
        """Read-only: the step dicts ``run_dag`` would execute, after tab
        resolution and scope / pin planning — so the approval form shows
        exactly what will run. Each item is the raw step dict
        (``{step_id, tool, params, ...}``); the caller shapes/validates it."""
        kw = {"draft_tools": draft_tools} if draft_tools else {}
        preview = await self.preview_scoped_run(
            steps, edges, thread_id=thread_id, panel=panel, tab_id=tab_id,
            target_step_id=target_step_id, scope=scope, **kw,
        )
        return preview["run"]

    async def preview_dag_execution(
        self,
        steps: list[dict],
        edges: list[dict],
        *,
        thread_id: str = "",
        panel: str = "bottom-up",
        tab_id: str | None = None,
        raw_paths: list[str] | None = None,
        fasta_path: str | None = None,
        annotation_path: str | None = None,
        dataset_context: dict[str, Any] | None = None,
        submitting: bool = False,
        target_step_id: str | None = None,
        scope: str = "forward",
        source_template_id: str | None = None,
        tab_version: int | None = None,
        overrides: dict[str, dict[str, Any]] | None = None,
        tab_samples: Any = None,
        by_user: bool = False,
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> dict:
        """Validate a canvas DAG and return its semantic execution plan.

        A step on a tool that cannot run here (missing, switched off) is a
        `TOOL_UNAVAILABLE` warning while drafting and an error when `submitting`.
        `source_template_id` is the template the graph came from, when it did.
        `tab_samples` is the sample-list reference of the tab the steps belong to
        when they are not saved yet (an edit's own preflight).
        """
        from topdown_agent.runtime.plan_run import RunRequest, plan_run

        plan = await plan_run(self, RunRequest(
            thread_id=thread_id, panel=panel, tab_id=tab_id, tab_version=tab_version,
            steps=steps, edges=edges, raw_paths=list(raw_paths or ()), fasta_path=fasta_path,
            annotation_path=annotation_path, dataset_context=dataset_context,
            target_step_id=target_step_id, scope=scope, overrides=overrides,
            source_template_id=source_template_id, tab_samples=tab_samples, by_user=by_user,
            draft_tools=tuple(draft_tools), read_only=True),
            submitting=submitting)
        return plan.report()

    async def _blocked_tools(self, view: Any, steps: list[dict]) -> dict[str, Any]:
        """The tools these steps name that cannot run here, by `ToolService.locate`."""
        from topdown_agent.service import tool_status

        found = await asyncio.to_thread(
            tool_status.status_for_view, view, self._svc, _step_tools(steps))
        return {name: st for name, st in found.items() if st.blocks_submit}

    async def _mark_reuse_drift(
        self, reused: dict[str, dict], drift: list[dict], run_id: str | None,
        tab_id: str | None = None,
    ) -> None:
        """DEC-083: this run reuses these nodes; each now carries the reasons this run found
        for it, or none (the last run to reuse a node decides).

        A node of ANOTHER tab (a variant's pinned upstream) is left alone: the mark would be
        shown on, and cleared from, the source tab's step; the variant's reasons stay in its own
        run's plan (``reuse_drift``, P4-B3 DEC-112)."""
        from topdown_agent.runtime.dag_runner import _node_tab

        marks: dict[str, list[dict] | None] = {}
        for step_id, r in reused.items():
            node_id = (r or {}).get("node_id")
            if not node_id:
                continue
            if tab_id:
                fact = await self._jm._store.get_node(str(node_id))
                owner = await _node_tab(self._jm._store, fact) if fact else None
                if owner and owner != tab_id:
                    continue
            mine = [{"code": d.get("code"), "message": d.get("message"),
                     "param": d.get("param"), "run_id": run_id}
                    for d in drift if d.get("node_id") == node_id]
            marks[str(node_id)] = mine or None
        try:
            await self._jm._store.set_reuse_drift_marks(marks)
        except Exception:
            logger.exception("could not mark the reuse drift of run %s", run_id)

    #: seconds between two attempts of a background booking; the last one repeats for ever
    _COMPENSATE_BACKOFF: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)

    def _compensate(
        self, run_id: str, aggregate_status: str, *, reason: str | None = None,
        error_code: str | None = None, step_errors: dict[str, dict[str, Any]] | None = None,
        release_key: bool = False,
    ) -> None:
        """A booking that failed (locked database): retry it in the background, with a
        growing pause, until it is written. A process that ends first leaves the run to the
        start-up reconciliation."""
        compensating = self._tables.compensating     # process level: every adapter sees it
        if run_id in compensating:
            return

        async def _retry() -> None:
            attempt = 0
            while True:
                delay = self._COMPENSATE_BACKOFF[min(attempt, len(self._COMPENSATE_BACKOFF) - 1)]
                attempt += 1
                await asyncio.sleep(delay)
                try:
                    await self._jm._store.finish_run(
                        run_id, aggregate_status=aggregate_status, reason=reason,
                        error_code=error_code, step_errors=step_errors, release_key=release_key)
                    return
                except Exception:
                    logger.exception("background booking of run %s as %s failed (attempt %d)",
                                     run_id, aggregate_status, attempt)

        task = track(asyncio.create_task(_retry(), name=f"compensate-run-{run_id}"))
        compensating[run_id] = task
        task.add_done_callback(lambda _t: compensating.pop(run_id, None))

    def _compare_variant_after(self, thread_id: str | None, tab_id: str | None, status: str) -> None:
        """A variant tab's run ended: write its comparison with the tab it was cloned from
        (P4-B1) in the background. An addition to the run, never a condition of it."""
        if not thread_id or not tab_id or status in ("SUBMIT_FAILED", "CANCELLED"):
            return
        try:
            from topdown_agent.runtime import compare

            async def _write() -> None:
                await compare.write_for_variant(self._jm._store, thread_id, tab_id)

            held = self.__dict__.setdefault("_compare_tasks", set())
            task = track(asyncio.create_task(_write(), name=f"compare-variant-{tab_id}"))
            held.add(task)
            task.add_done_callback(held.discard)
        except Exception:
            logger.exception("could not start the variant comparison of tab %s", tab_id)

    async def _close_if_orphaned(self, row: dict[str, Any]) -> None:
        """DEC-072 for a same-key replay: a run nothing executes (R3) is closed by the terminal
        verdict before anyone is told it runs. Another live backend's (R1) and this process's
        own registered ones (R2: preparing, running, compensating) are answered as they are."""
        try:
            # one snapshot, one judgment, a write against its rev (DEC-102); a waiting run (N1/N2),
            # another live backend's (R1) and this process's own (R2) are answered as they are
            await self._jm.reconcile_orphan(run_id=row["run_id"])
        except Exception:
            logger.exception("could not close the orphaned run %s", row.get("run_id"))

    async def _replayed_run(self, row: dict[str, Any]) -> tuple[dict[str, str], asyncio.Task]:
        """The answer to a submission whose key a run already holds: that run's reference.
        A run nothing runs is closed first and answered by its final state."""
        job_group_id = row["job_group_id"]
        await self._close_if_orphaned(row)
        meta = (await self._jm._store.get_run_metadata(row["run_id"])) or {}
        pre_ref: dict[str, str] = {
            "job_group_id": job_group_id, "node_id": job_group_id, "root_id": "",
            "template_id": str(meta.get("oneshot_id") or ""), "kind": "oneshot",
            "output_dir": str(meta.get("output_dir") or ""), "replayed": "true",
        }
        task = self._tables.tasks.get(job_group_id)
        if task is None:
            async def _done() -> None:
                return None
            task = track(asyncio.create_task(_done()))
        return pre_ref, task

    async def _unwind_submission(
        self, run_id: str, exc: BaseException, *, recorded_ok: bool,
    ) -> None:
        """A submission ends before its runner exists: book the run it recorded as failed
        (``recorded_ok``: the row is known to exist; otherwise it is looked up, a write that
        did not commit leaves none) and drop its registration. Never raises."""
        try:
            if not recorded_ok:
                try:
                    row = await self._jm._store.get_run(run_id=run_id)
                except Exception:
                    logger.exception("could not look up run %s after a failed submission", run_id)
                    row = None
                if row is None or row["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    return
            await self._abandon_unstarted_run(run_id, exc)
        finally:
            self._tables.preparing.discard(run_id)

    async def _abandon_unstarted_run(self, run_id: str, exc: BaseException) -> None:
        """A submission failed after its run was recorded and before its runner existed:
        the run is FAILED (nothing ran) and its key is free for the client's retry."""
        reason = f"{type(exc).__name__}: {exc}"[:500]
        try:
            await self._jm._store.finish_run(
                run_id, aggregate_status="SUBMIT_FAILED", reason=reason, release_key=True)
        except Exception:
            logger.exception("could not book the unstarted run %s as failed", run_id)
            self._compensate(run_id, "SUBMIT_FAILED", reason=reason, release_key=True)

    @_idempotent("pipeline")
    async def submit_dag_oneshot(
        self,
        steps: list[dict],
        edges: list[dict],
        raw_paths: list[str],
        fasta_path: str | None,
        overrides: dict[str, dict[str, Any]] | None,
        idempotency_key: str | None,
        thread_id: str = "",
        panel: str = "bottom-up",
        tab_id: str | None = None,
        annotation_path: str | None = None,
        target_step_id: str | None = None,
        scope: str = "forward",
        seed_overrides: dict[str, list[str]] | None = None,
        dataset_context: dict[str, Any] | None = None,
        source_template_id: str | None = None,
        force_rerun: bool = False,
        tab_version: int | None = None,
        expected_fp: str | None = None,
        batch_id: str | None = None,
        frozen_plan: Any = None,
        by_user: bool = False,
        draft_tools: tuple[str, ...] | list[str] = (),
        request_id: str | None = None,
    ) -> tuple[dict[str, str], asyncio.Task]:
        """One-shot ephemeral DAG submission: builds an anonymous template inline
        (nothing written to templates/).

        Used by the dual-panel canvas "Run one-shot" entrypoint when the user
        wants to execute the current draft DAG without saving as a reusable
        template (see dual_panel_design §6).

        OQ-4 recovery: if the run fails (caught exception OR failed_at set),
        the original DAG is stashed as a draft_dag_snapshot for ``panel`` so
        the canvas can offer "Recover failed DAG" inspector UI.

        ``by_user``: the user started this run in the workbench (the REST route); everything
        else is held to the pending-sample-list rule (``plan_run``, DEC-176).
        """
        from topdown_agent.runtime import auto_resume, run_table
        from topdown_agent.runtime.plan_run import RunRequest, plan_run

        # The key was used before (this process or an earlier one): that run is the answer.
        if idempotency_key and thread_id:
            prior = await self._jm._store.get_run(
                thread_id=thread_id, idempotency_key=idempotency_key)
            if prior is not None:
                return await self._replayed_run(prior)

        if frozen_plan is not None:
            # planned and checked by the caller (a multi-tab start plans every tab before it
            # submits any): the tab is not read again, so what runs is what was checked
            plan = frozen_plan
            plan.raise_for_errors()
            graph = plan.graph
        else:
            plan = await plan_run(self, RunRequest(
                thread_id=thread_id, panel=panel, tab_id=tab_id, tab_version=tab_version,
                steps=steps, edges=edges, raw_paths=list(raw_paths), fasta_path=fasta_path,
                annotation_path=annotation_path, dataset_context=dataset_context,
                target_step_id=target_step_id, scope=scope, seed_overrides=seed_overrides,
                source_template_id=source_template_id, overrides=overrides,
                expected_fp=expected_fp, by_user=by_user, draft_tools=tuple(draft_tools)), submitting=True)
            plan.raise_for_errors()
            graph = plan.graph
        effective_draft = tuple(getattr(plan, "draft_tools", ()) or draft_tools or ())
        steps, edges, raw_paths, fasta_path = (
            graph.steps, graph.edges, graph.raw_paths, graph.fasta_path)
        reused, view, ws_root, template = graph.reused, graph.view, graph.ws_root, graph.template
        oneshot_id, abs_raws, abs_fasta = graph.oneshot_id, graph.abs_raws, graph.abs_fasta

        job_group_id = uuid.uuid4().hex[:12]
        output_dir = await self._alloc_output_dir(
            thread_id, label="", domain=_domain_for(panel=panel),
        )

        # Auto-resolve the tab when the agent omitted tab_id. The agent
        # routinely drops it (it juggles paths/edges across retries), and a
        # run without a tab_id is in no tab's run history — so it never surfaced
        # on the bottom-up canvas and only showed in the top-down pipeline
        # tree. Link to the tab of the window that sent the message (its
        # hint), else the active tab of this panel's draft snapshot.
        if thread_id and tab_id is None:
            try:
                tab_id = await self.default_run_tab_id(thread_id, panel)
            except Exception:
                logger.exception("failed to resolve the active %s tab of the run", panel)

        # Record ownership and the frozen plan before starting work so even a queued run
        # can be cancelled and an idempotent replay can find the original run.
        tab_run_id: str | None = None
        if thread_id:
            candidate_run_id = uuid.uuid4().hex
            # Registered before the row exists: from the moment another task can read the
            # run it is this process's (DEC-072 R2).
            self._tables.preparing.add(candidate_run_id)
            try:
                plan_snap = plan.snapshot()
                plan_snap["input_digests"] = await asyncio.to_thread(auto_resume.compute_input_digests, plan_snap)
                await self._jm._store.create_run(
                    run_id=candidate_run_id, thread_id=thread_id, panel=panel, request_id=request_id,
                    tab_id=tab_id, job_group_id=job_group_id,
                    plan=plan_snap, plan_hash=plan.plan_hash(),
                    dag_snapshot={"steps": steps, "edges": edges},
                    tab_version=plan.tab_version if plan.source == "tab" else None,
                    idempotency_key=idempotency_key, source=plan.source,
                    metadata={
                        "raw_paths": list(raw_paths),
                        "fasta_path": fasta_path,
                        "oneshot_id": oneshot_id,
                        "output_dir": str(output_dir),
                        # what the second pass of a decision needs besides the plan (P3-A4)
                        "force_rerun": bool(force_rerun),
                        **({"draft_tools": list(effective_draft)} if effective_draft else {}),
                        # the runs one multi-tab start made (P4-B3); a metadata key, not a column
                        **({"batch_id": batch_id} if batch_id else {}),
                    },
                )
            except run_table.IdempotentReplay as replay:
                self._tables.preparing.discard(candidate_run_id)
                return await self._replayed_run(replay.run)
            except (run_table.RunActive, run_table.BackendStopping):
                self._tables.preparing.discard(candidate_run_id)      # nothing was written
                raise
            except BaseException as exc:
                # Every other way out, a cancellation included: the shielded commit may have
                # gone through before it arrived, so the run is looked up, closed or handed to
                # the compensation, and unregistered (all inside the shield: a second cancel
                # cannot leave a registration behind).
                if isinstance(exc, Exception):
                    logger.exception("failed to insert the runs row: the run is not started")
                await asyncio.shield(self._unwind_submission(candidate_run_id, exc, recorded_ok=False))
                if isinstance(exc, Exception):
                    raise run_table.RunRecordFailed(exc) from exc
                raise
            tab_run_id = candidate_run_id

        # From here the run is on record and active, and nothing runs it yet: whatever goes
        # wrong before its runner is registered books it failed (and frees its key), or the
        # tab would stay busy for ever.
        try:
            if thread_id and tab_id:
                # Keep the tab the single source of truth for inputs: persist the
                # datasets this run used into the tab so the canvas node badge
                # reflects them instead of staying "需要数据". The database is one of
                # them — recorded only on the run, it left the header reporting a
                # dataset missing while that very run was going. No-op when they
                # were themselves read from the tab above. Non-fatal bookkeeping.
                if raw_paths or abs_fasta:
                    try:
                        await self.set_tab_raw_paths(
                            thread_id=thread_id, panel=panel, tab_id=tab_id,
                            raw_paths=list(raw_paths) if raw_paths else None,
                            fasta_path=abs_fasta,
                        )
                    except Exception:
                        logger.exception("failed to sync tab datasets")

            from topdown_agent.runtime.dag_runner import submit_workflow

            # Run the one-shot DAG on a background task. The wrapper only logs
            # start/end and surfaces exceptions; failures leave the canvas
            # untouched.
            original_steps = list(steps)
            adapter_self = self

            async def _finish_tab_run(
                status: str, step_runs: Any = (), reason: str | None = None,
            ) -> None:
                if tab_run_id is None:
                    return
                error_code = _interruption_code(status)
                # A step that never got a node (SUBMIT_FAILED, SKIPPED) has no row for
                # /job-group or /dag-tab-status to read its reason from: keep it here.
                step_errors = {
                    s.step_id: {"tool": s.tool, "status": s.status, "error": s.error}
                    for s in step_runs
                    if not s.node_id and s.error and s.status in ("SUBMIT_FAILED", "SKIPPED")
                }
                # The booking that frees the tab: a locked database for a moment must not
                # leave the run active (a cancel and the next start also close it).
                for attempt in range(3):
                    try:
                        await adapter_self._jm._store.finish_run(
                            tab_run_id, aggregate_status=status, reason=reason,
                            error_code=error_code, step_errors=step_errors or None,
                        )
                        adapter_self._compare_variant_after(thread_id, tab_id, status)
                        return
                    except Exception:
                        logger.exception(
                            "failed to book the end of run %s as %s (attempt %d)",
                            tab_run_id, status, attempt + 1,
                        )
                        if attempt < 2:
                            await asyncio.sleep(0.2 * (attempt + 1))
                # Three failures: the booking goes on in the background until it lands.
                adapter_self._compensate(
                    tab_run_id, status, reason=reason, error_code=error_code,
                    step_errors=step_errors or None)

            async def _cancelled_status() -> str:
                """A cancelled run is summed up by the shared rule, not written
                CANCELLED outright: a step that failed first keeps it FAILED."""
                from topdown_agent.runtime.tab_summary import cancelled_tab_status
                try:
                    nodes = await adapter_self._jm._store.list_nodes_by_job_group(job_group_id)
                except Exception:
                    logger.exception("could not read the nodes of cancelled run %s", job_group_id)
                    nodes = []
                return cancelled_tab_status(n.status for n in nodes)

            async def _run_oneshot():
                try:
                    if tab_run_id is not None:
                        try:   # no longer QUEUED (cancelled, closed, or the stop): it starts nothing
                            if not await adapter_self._jm._store.transition_run(
                                    run_id=tab_run_id, to=run_table.RUNNING, expect=run_table.QUEUED):
                                raise run_table.IllegalRunTransition(tab_run_id, None, run_table.RUNNING)
                        except run_table.IllegalRunTransition:
                            raise asyncio.CancelledError(
                                f"run {job_group_id} was cancelled before it began") from None
                        except Exception:
                            logger.exception("could not mark run %s RUNNING", tab_run_id)
                    logger.info(
                        "oneshot RUN START group=%s tpl=%s raws=%s fasta=%s steps=%s",
                        job_group_id, oneshot_id, abs_raws, abs_fasta,
                        [s.get("step_id") for s in original_steps],
                    )
                    await adapter_self._mark_reuse_drift(
                        reused, plan.reuse_drift, tab_run_id, tab_id=tab_id)
                    ref = await submit_workflow(
                        adapter_self._jm,
                        template=template,
                        raw_files=abs_raws,
                        fasta_path=abs_fasta,
                        output_root=Path(output_dir),
                        overrides=plan.overrides,
                        thread_id=thread_id,
                        idempotency_key=idempotency_key,
                        job_group_id=job_group_id,
                        tab_id=tab_id,
                        annotation_path=plan.abs_annotation,
                        reused=reused,
                        specs=view.tools,
                        workspace=str(ws_root) if ws_root else None,
                        reuse=not force_rerun,
                        **({"samples": graph.samples} if graph.samples is not None else {}),
                        **({"draft_tools": effective_draft} if effective_draft else {}),
                    )
                    if await adapter_self._stop_for_decision(
                            tab_run_id, ref, graph.samples is not None):
                        return ref
                    aggregate_status = _summary_of(ref)
                    await _finish_tab_run(aggregate_status, ref.steps)
                    logger.info(
                        "oneshot RUN END group=%s failed_at=%s steps=%s",
                        job_group_id, ref.failed_at,
                        [(s.step_id, s.status, s.error) for s in ref.steps],
                    )
                    return ref
                except asyncio.CancelledError:
                    # the backend's stop interrupted the run (already booked INTERRUPTED):
                    # nothing here may call it cancelled (L3 §2.4)
                    if not shutting_down():
                        await _finish_tab_run(await _cancelled_status())
                    raise
                except Exception as exc:
                    # Any way out of the runner books the run: it must not stay active
                    # with nothing running it.
                    await _finish_tab_run("SUBMIT_FAILED", reason=f"{type(exc).__name__}: {exc}"[:500])
                    raise

            task = track(asyncio.create_task(
                _run_oneshot(),
                name=f"oneshot-{oneshot_id}-{job_group_id}",
            ))
            self._tables.add_task(job_group_id, task)
            # The run stays registered (``preparing``) until its end is booked: the task
            # ending is not that moment, so it is dropped in ``_surface``, after the closing
            # write (or its hand-over to the compensation) and not before.

            # Without this, exceptions raised inside _run_oneshot are
            # silently swallowed (the task is held by _pipeline_tasks so the
            # GC never runs and Python never emits "Task exception was never
            # retrieved"). Surface the traceback so the user can see what
            # actually broke instead of staring at "排队中 0/N" forever.
            def _surface(t: asyncio.Task) -> None:
                registered = adapter_self._tables.preparing
                if t.cancelled():
                    if shutting_down():
                        if tab_run_id is not None:
                            registered.discard(tab_run_id)     # interrupted, not cancelled
                        return

                    async def _finish_cancelled() -> None:
                        # Still registered (R2) while the closing write of the cancelled
                        # runner is in flight: the task is done, the booking is not.
                        try:
                            await _finish_tab_run(await _cancelled_status())
                        finally:
                            if tab_run_id is not None:
                                registered.discard(tab_run_id)
                    track(asyncio.create_task(_finish_cancelled()))
                    return
                if tab_run_id is not None:
                    registered.discard(tab_run_id)      # booked inside the task, or compensating
                exc = t.exception()
                if exc is not None:
                    logger.exception(
                        "oneshot task crashed group=%s: %s",
                        job_group_id, exc, exc_info=exc,
                    )
            task.add_done_callback(_surface)
        except BaseException as exc:
            if tab_run_id is not None:
                await asyncio.shield(self._unwind_submission(tab_run_id, exc, recorded_ok=True))
            raise

        pre_ref: dict[str, str] = {
            "job_group_id": job_group_id,
            "node_id": job_group_id,
            "root_id": "",
            "template_id": oneshot_id,
            "kind": "oneshot",
            # Where the run records itself. A caller holding only a job_id has
            # no way to reach the run's own outcome (D89); this is that way.
            "output_dir": str(output_dir),
        }
        from topdown_agent.service.resource_check import HINT_CODES
        if hints := [w["message"] for w in plan.warnings if w.get("code") in HINT_CODES]:
            pre_ref["resource_notes"] = "\n".join(hints)   # advice about the files, shown to the agent
        return pre_ref, task

    # ── P3-A4: a run that stopped on sample failures waits for a decision ─────────────────────

    async def _stop_for_decision(self, run_id: str | None, ref: Any, has_samples: bool) -> bool:
        """The runner returned: when only samples or verify failed, the run enters
        NEEDS_DECISION with its offer in one transaction. True when stopped for a decision."""
        from topdown_agent.runtime import decision
        if run_id is None:
            return False
        offer = decision.offer_for_ref(ref, has_samples=has_samples)
        if offer is None:
            return False
        try:
            if await self._jm._store.enter_decision(run_id, offer):
                logger.info("run %s waits for a decision (%s)",
                            ref.job_group_id, offer.get("kind") or len(offer["failed"]))
                return True
        except Exception:
            logger.exception("could not book run %s as waiting for a decision", run_id)
        return False

    async def _book_run_end(
        self, tab_run_id: str, status: str, step_runs: Any = (), reason: str | None = None,
    ) -> None:
        """The booking that ends a run (see ``submit_dag_oneshot``): retried, then compensated."""
        step_errors = {
            s.step_id: {"tool": s.tool, "status": s.status, "error": s.error}
            for s in step_runs
            if not s.node_id and s.error and s.status in ("SUBMIT_FAILED", "SKIPPED")
        }
        error_code = _interruption_code(status)
        for attempt in range(3):
            try:
                await self._jm._store.finish_run(
                    tab_run_id, aggregate_status=status, reason=reason, error_code=error_code,
                    step_errors=step_errors or None)
                return
            except Exception:
                logger.exception("failed to book the end of run %s as %s (attempt %d)",
                                 tab_run_id, status, attempt + 1)
                if attempt < 2:
                    await asyncio.sleep(0.2 * (attempt + 1))
        self._compensate(tab_run_id, status, reason=reason, error_code=error_code,
                         step_errors=step_errors or None)

    async def decide_run(
        self, job_group_id: str, action: str, *, exclude: list[str] | None = None,
        expect_pass: int, actor: str = "user", entry: str = "rest", reason: str | None = None,
    ) -> dict[str, Any]:
        """Take the decision of a run in NEEDS_DECISION and start its second pass (design 5.4/5.5).

        Same run, same job group, same run directory; the pass starts from this run's own
        finished nodes and the frozen plan. Raises ``run_table.DecisionError`` (400/404/409).
        The run is registered as this process's before the state changes, so nothing that looks
        for runs without an executor (R3) can take it in the gap."""
        from topdown_agent.runtime import decision, decision_seed, run_io, run_table

        store = self._jm._store
        run = await store.get_run(job_group_id=job_group_id)
        if run is None:
            raise run_table.DecisionError("RUN_NOT_FOUND", "没有这个运行", 404)
        run_id = run["run_id"]
        self._tables.preparing.add(run_id)
        launched = False
        try:
            rows = await store.get_decisions(run_id)
            offer_row = run_table.pending_offer(rows)
            plan = await store.get_run_plan(run_id)
            snap_samples = plan.get("samples") or {}
            valid_keys = set(snap_samples.get("enabled") or ()) or None
            seed = graph = None
            meta: dict = {}
            # every rule of the decision on what was just read: a refusal costs nothing
            decision.check_decision(run["state"], rows, action, exclude=exclude,
                                    expect_pass=expect_pass, valid_keys=valid_keys)
            if run["state"] == run_table.NEEDS_DECISION and offer_row is not None:
                # everything that can fail is read before the state changes
                meta = (await store.get_run_metadata(run_id)) or {}
                tid = str(run.get("thread_id") or "")
                ws_root = await run_io.pick_thread_anchor(
                    store, tid, await self._workspace_root_for(tid), self._workspace_root)
                manifest = await asyncio.to_thread(
                    self._read_run_manifest, meta.get("output_dir"),
                    str(meta.get("oneshot_id") or ""), job_group_id, workspace_root=ws_root)
                seed = await decision_seed.load_seed(
                    store, job_group_id, offer_row["payload"], action=action,
                    excluded=sorted(set(exclude or ()) | run_table.excluded_so_far(rows)),
                    pass_no=run_table.current_pass(rows) + 1, manifest=manifest)
                graph = await self._graph_from_snapshot(run, plan, meta)
            out = await store.decide_run(
                run_id, action, exclude=exclude, expect_pass=expect_pass, valid_keys=valid_keys,
                actor=actor, entry=entry, reason=reason)
            if out["repeat"]:
                return {"state": "RUNNING", "pass": out["pass"], "repeat": True}
            if seed is None or graph is None:       # the state moved between the read and the write
                await store.enter_decision(run_id, {}, revert=True)
                raise run_table.DecisionError("DECISION_ALREADY_TAKEN", "该决策已被处理，请刷新", 409)
            launched = True
            self._launch_second_pass(run, plan, meta, graph, seed, out)
            await self._record_decision_op(run, action, exclude, out["pass"] - 1, actor, entry, reason=reason)
            return {"state": "RUNNING", "pass": out["pass"], "repeat": False}
        finally:
            if not launched:
                self._tables.preparing.discard(run_id)

    async def _record_decision_op(self, run: dict, action: str, exclude: list[str] | None,
                                  pass_no: int, actor: str, entry: str, *,
                                  reason: str | None = None) -> None:
        """Who decided, through which door, into ``recent_user_ops`` (best effort: the pass runs)."""
        from topdown_agent.runtime.user_ops_log import UserOpsLog
        try:
            await UserOpsLog(self._jm._store).record(
                run.get("thread_id"), "run_decision", None,
                {"job_group_id": run["job_group_id"], "action": action,
                 "exclude": sorted(set(exclude or ())), "pass": pass_no,
                 "actor": actor, "entry": entry,
                 **({"reason": reason} if reason is not None else {})})
        except Exception:
            logger.exception("could not record the decision of run %s", run.get("job_group_id"))

    @staticmethod
    def _resume_graph(prep: Any, job_group_id: str) -> "OneshotGraph":
        return OneshotGraph(
            steps=prep.plan["steps"], edges=prep.plan["edges"],
            raw_paths=list(prep.plan.get("raw_paths") or ()),
            fasta_path=prep.plan.get("fasta_path"), reused=dict(prep.plan.get("reused") or {}),
            view=prep.view, ws_root=prep.ws_root, template=prep.template,
            oneshot_id=str(prep.meta.get("oneshot_id") or f"oneshot-{job_group_id}"),
            abs_raws=list(prep.plan["abs_raws"]), abs_fasta=prep.plan.get("abs_fasta"),
            reuse_warnings=[], reuse_drift=[], samples=prep.samples,
        )

    async def resume_run(
        self, ident: str, *, actor: str = "user", entry: str = "rest",
        auto: bool = False, expect_rev: int | None = None, foreground_waiter: bool = True,
    ) -> dict[str, Any]:
        """Resume an INTERRUPTED workflow run from its frozen plan and completed nodes."""
        from topdown_agent.runtime import auto_resume, deletion_gate, run_table

        store = self._jm._store
        run = await store.get_run(run_id=ident) or await store.get_run(job_group_id=ident)
        if run is None:
            raise run_table.DecisionError("RUN_NOT_FOUND", "run not found", 404)
        if (run.get("kind") or "workflow") != "workflow":
            raise run_table.DecisionError("RUN_NOT_RESUMABLE", "only workflow runs support resume", 409)
        if run["state"] != run_table.INTERRUPTED:
            raise run_table.DecisionError(
                "RUN_NOT_INTERRUPTED", f"run is {run['state']}, cannot resume", 409,
            )
        if run.get("thread_id"):
            deletion_gate.ensure_not_deleting(run["thread_id"])
        run_id = str(run["run_id"])
        self._tables.preparing.add(run_id)
        launched = False
        try:
            ws_root = await self._workspace_root_for(run["thread_id"])
            try:
                prep = await auto_resume.build_resume_context(store, run, ws_root=ws_root)
            except auto_resume.PlanUnreadableError as exc:
                await auto_resume.mark_resume_impossible(store, run, str(exc))
                raise run_table.DecisionError("RESUME_IMPOSSIBLE", str(exc), 409) from exc
            rev = expect_rev if expect_rev is not None else run.get("rev")
            updated = await store.resume_run(
                run_id, expect_rev=rev, auto=auto, foreground_waiter=foreground_waiter,
            )
            if updated is None:
                raise run_table.DecisionError("RESUME_ALREADY_HANDLED", "run already resumed or changed", 409)
            try:
                await auto_resume.cleanup_resumed_step_dirs(
                    store, str(updated["job_group_id"]), excluded=prep.excluded,
                )
            except Exception as exc:
                await store.finish_run(run_id, aggregate_status="SUBMIT_FAILED", reason=str(exc)[:500])
                raise run_table.DecisionError("RESUME_CLEANUP_FAILED", str(exc), 500) from exc
            launched = True
            graph = self._resume_graph(prep, str(run["job_group_id"]))
            self._launch_second_pass(updated, prep.plan, prep.meta, graph, prep.seed, {"pass": updated["attempt"]})
            await self._record_decision_op(updated, "resume", None, updated["attempt"], actor, entry)
            return {
                "run_id": run_id, "job_group_id": updated["job_group_id"],
                "state": run_table.RUNNING, "attempt": int(updated["attempt"]),
            }
        finally:
            if not launched:
                self._tables.preparing.discard(run_id)

    @staticmethod
    def _read_run_manifest(output_dir: str | None, oneshot_id: str, job_group_id: str,
                           *, workspace_root: str | Path | None = None) -> dict | None:
        """The run's ``run.json`` as the first pass left it, or None."""
        from topdown_agent.runtime import auto_resume
        return auto_resume.read_run_manifest(output_dir, oneshot_id, job_group_id, workspace_root=workspace_root)

    async def _graph_from_snapshot(self, run: dict, plan: dict, meta: dict) -> "OneshotGraph":
        """The graph of a run as its frozen plan says (never the tab's present state, I6)."""
        from topdown_agent.runtime.samples import SampleSet
        from topdown_agent.service import registry
        from topdown_agent.templates.loader import validate as _validate_dag

        ws_root = await self._workspace_root_for(run["thread_id"])
        draft_tools = tuple(meta.get("draft_tools") or plan.get("draft_tools") or ())
        draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
        view = await asyncio.to_thread(
            registry.draft_view if draft_tools else registry.view, ws_root, **draft_kw)
        oneshot_id = str(meta.get("oneshot_id") or f"oneshot-{run['job_group_id']}")
        template = _validate_dag({
            "id": oneshot_id, "label": f"One-shot DAG {oneshot_id}",
            "description": "Ephemeral DAG submitted from canvas; not persisted",
            "steps": plan["steps"], "edges": plan["edges"], "schema_version": 1,
            "metadata": {"source": "oneshot"},
        }, origin="user", specs=_all_specs(view))
        sm = plan.get("samples") or {}
        samples = (
            await asyncio.to_thread(
                lambda: SampleSet.build(
                    sm["enabled"], plan["abs_raws"][:len(sm["enabled"])], manifest_id=sm["manifest_id"],
                    version=sm["version"], content_hash=sm["content_hash"]))
            if sm else None
        )
        return OneshotGraph(
            steps=plan["steps"], edges=plan["edges"], raw_paths=list(plan.get("raw_paths") or ()),
            fasta_path=plan.get("fasta_path"), reused=dict(plan.get("reused") or {}), view=view,
            ws_root=ws_root, template=template, oneshot_id=oneshot_id,
            abs_raws=list(plan["abs_raws"]), abs_fasta=plan.get("abs_fasta"),
            reuse_warnings=[], reuse_drift=[], samples=samples)

    def _launch_second_pass(self, run: dict, plan: dict, meta: dict, graph: "OneshotGraph",
                            seed: Any, out: dict) -> None:
        """Start the runner of the next pass as this process's task (no await between the state
        change and the registration of the task)."""
        from topdown_agent.runtime.dag_runner import submit_workflow

        store, run_id, group = self._jm._store, run["run_id"], run["job_group_id"]
        adapter_self = self

        async def _pass() -> Any:
            try:
                await store.mark_pass_started(run_id)
                draft_tools = tuple(meta.get("draft_tools") or plan.get("draft_tools") or ())
                draft_kw = {"draft_tools": draft_tools} if draft_tools else {}
                ref = await submit_workflow(
                    adapter_self._jm, template=graph.template, raw_files=graph.abs_raws,
                    fasta_path=graph.abs_fasta, output_root=Path(meta["output_dir"]),
                    overrides=plan.get("overrides") or {}, thread_id=run["thread_id"],
                    job_group_id=group, tab_id=run.get("tab_id"),
                    annotation_path=plan.get("annotation_path"), reused=graph.reused,
                    specs=graph.view.tools,
                    workspace=str(graph.ws_root) if graph.ws_root else None,
                    **draft_kw,
                    reuse=not meta.get("force_rerun"), samples=graph.samples, resume=seed)
                if await adapter_self._stop_for_decision(
                    run_id, ref, bool(graph.samples is not None or plan.get("samples")),
                ):
                    return ref
                status = _summary_of(ref)
                if status == "COMPLETED":
                    await adapter_self._settle_decided_nodes(group, seed)
                await adapter_self._book_run_end(run_id, status, ref.steps)
                return ref
            except asyncio.CancelledError:
                if shutting_down():
                    raise           # interrupted by the stop, not cancelled (L3 §2.4)
                from topdown_agent.runtime.tab_summary import cancelled_tab_status
                try:
                    nodes = await store.list_nodes_by_job_group(group)
                except Exception:  # noqa: BLE001
                    nodes = []
                await adapter_self._book_run_end(
                    run_id, cancelled_tab_status(n.status for n in nodes))
                raise
            except Exception as exc:
                await adapter_self._book_run_end(
                    run_id, "SUBMIT_FAILED", reason=f"{type(exc).__name__}: {exc}"[:500])
                raise

        task = track(asyncio.create_task(_pass(), name=f"pass{out['pass']}-{group}"))
        self._tables.add_task(group, task)

        def _done(t: asyncio.Task) -> None:
            self._tables.preparing.discard(run_id)
            if not t.cancelled() and t.exception() is not None:
                logger.error("second pass of %s crashed", group, exc_info=t.exception())
        task.add_done_callback(_done)

    async def _settle_decided_nodes(self, job_group_id: str, seed: Any) -> None:
        """The second pass finished the run: the first pass's failed nodes say who replaced them
        (``superseded_by``), and nodes that ran on a partial batch say it is complete now
        (``partial_resolved``) when the exclusion made it so. Best effort."""
        try:
            nodes = await self._jm._store.list_nodes_by_job_group(job_group_id)
            newest: dict[str, Any] = {}
            for n in nodes:
                label = (n.metadata or {}).get("workflow_step_id")
                if isinstance(label, str):
                    newest[label] = n
            marks: dict[str, dict] = {}
            for n in nodes:
                label = (n.metadata or {}).get("workflow_step_id")
                if not isinstance(label, str):
                    continue
                base = label.split("[", 1)[0]
                accepted = bool((seed.seeds.get(base) or {}).get("accepted")) if seed is not None else False
                if n.status != "COMPLETED" and accepted:
                    marks[n.node_id] = {"verify_accepted": True}
                elif n.status != "COMPLETED" and newest[label].node_id != n.node_id:
                    marks[n.node_id] = {"superseded_by": newest[label].node_id}
                if (n.metadata or {}).get("partial_batch") and not (n.metadata or {}).get("partial_resolved"):
                    marks.setdefault(n.node_id, {})["partial_resolved"] = True
            await self._jm._store.merge_node_metadata(marks)
        except Exception:
            logger.exception("could not settle the nodes of decided run %s", job_group_id)

    async def set_tab_raw_paths(
        self, *, thread_id: str, panel: str, tab_id: str,
        raw_paths: list[str] | None = None, fasta_path: str | None = None,
    ) -> bool:
        """Patch just a tab's datasets into the draft snapshot — without
        touching steps/edges. Keeps the canvas tab the single source of truth
        for inputs: run_dag calls this so the data it ran with surfaces on the
        node badge instead of leaving it stuck at "需要数据". Mirrors the user's
        frontend pushTab({raw_paths}). Either argument left None is left alone,
        so a run that only carried a database does not clear the spectra.
        Returns True if a tab was patched.
        """
        fields: dict[str, Any] = {}
        if raw_paths is not None:
            fields["raw_paths"] = list(raw_paths)
        if fasta_path is not None:
            fields["fasta_path"] = fasta_path
        # One transaction on the graph doc (read, patch, write): the old
        # read-the-panel / write-the-panel pair undid a close or a reopen that
        # landed in between (DEC-043 s4).
        return await self._jm._store.update_graph_tab(thread_id, panel, tab_id, fields)

    async def get_draft_dag(self, thread_id: str, panel: str) -> dict | None:
        store = self._jm._store
        return await store.get_draft_dag_snapshot(thread_id, panel)

    def _get_workflow_templates(self) -> dict[str, Any]:
        """Load + cache the official YAML templates.

        User templates are presets: ``runtime.presets`` serves the active ones.

        Searches a small, ordered list of candidate roots. First hit wins.
        Cache stays for the adapter's lifetime — templates rarely change
        within a process.
        """
        if getattr(self, "_workflow_templates", None) is not None:
            return self._workflow_templates  # type: ignore[return-value]

        from topdown_agent.templates import load_all

        candidates: list[Path] = []
        # Project-root templates/ (worktree, dev).
        proj_root = Path(__file__).resolve().parent.parent.parent
        candidates.append(proj_root / "templates")
        # Workspace-scoped templates (production deployment).
        candidates.append(self._workspace_root / "templates")

        for root in candidates:
            if root.is_dir():
                idx, warnings = load_all(root)
                for w in warnings:
                    logger.warning("template load warning: %s", w)
                self._workflow_templates = idx
                return idx
        # No templates found → empty index (caller's KeyError will surface).
        self._workflow_templates = {}
        return self._workflow_templates

    def validate_workflow_dag(self, data: dict) -> dict:
        """Validate a workflow dict (same shape as a template YAML).

        Returns a normalised summary on success: ``{id, label, description,
        steps, edges, raw_types, topo_order}``. Raises TemplateValidationError
        on schema violations or cycles.
        """
        from topdown_agent.templates.loader import validate as _t_validate
        from topdown_agent.runtime.dag_runner import _topological_order

        tpl = _t_validate(data, origin="user")
        from topdown_agent.templates.semantic_preflight import preflight_template
        semantic = preflight_template(tpl)
        semantic.raise_for_errors()
        order = _topological_order(list(tpl.steps), list(tpl.edges))
        return {
            "id": tpl.id,
            "label": tpl.label,
            "description": tpl.description,
            "raw_types": list(tpl.metadata.raw_types or ()),
            "steps": [
                {
                    "step_id": s.step_id,
                    "tool": s.tool,
                    "params": dict(s.params),
                    **({"inputs": {
                        b.name: b.as_dict() for b in s.inputs
                    }} if s.inputs else {}),
                    **({"map_over": s.map_over} if s.map_over else {}),
                    **step_yaml_extras(s),
                }
                for s in tpl.steps
            ],
            "edges": [{"src": e.src, "dst": e.dst} for e in tpl.edges],
            "topo_order": [s.step_id for s in order],
            "semantic_preflight": semantic.as_dict(),
        }

    def list_workflow_templates(
        self,
        *,
        raw_type: str | None = None,
        origin: str | None = None,
        name_contains: str | None = None,
        match_any_word: bool = False,
    ) -> list[dict]:
        """Return summaries of registered templates, optionally filtered.

        Filters are AND-combined. ``raw_type`` matches against
        ``metadata.raw_types`` (case-insensitive substring). ``origin`` matches
        the literal "official" / "user" tag. ``name_contains`` is case-
        insensitive substring on id+label+description. With ``match_any_word``
        ``name_contains`` is split on whitespace / comma / underscore / hyphen
        instead: a template with a token starting with at least one word is
        kept. Words are weighted by rarity (log(N/df) over the visible
        templates), so a specific word such as "tmt16" outweighs a common one.
        Order: score high to low; ties go to the template with fewer steps,
        then the shorter id (the plain variant before the decorated one), then
        id. A query equal to a template id returns just that template.
        """
        templates = self._get_workflow_templates()
        rt = (raw_type or "").lower() or None
        nc = (name_contains or "").lower() or None
        words = (
            [w for w in re.findall(r"[0-9a-z]+|[\u4e00-\u9fff]+", nc) if len(w) > 1]
            if nc and match_any_word else []
        )
        words = [w for w in words if w not in _STOP_WORDS] or words
        if match_any_word and nc and not words:
            words = [nc]
        visible = [t for t in templates.values() if not unsupported_reason(t.id)]
        if match_any_word and nc and nc.strip() in {t.id.lower() for t in visible}:
            visible = [t for t in visible if t.id.lower() == nc.strip()]
            words = []
            nc = None
        def _tokens(text: str) -> set[str]:
            # "tmt16" is also indexed as "tmt" and "16", so "TMT 16" finds it.
            base = re.findall(r"[0-9a-z]+|[\u4e00-\u9fff]+", text.lower())
            return set(base).union(*(re.findall(r"[a-z]+|[0-9]+", b) for b in base))

        tokens = {t.id: _tokens(f"{t.id} {t.label} {t.description}") for t in visible}
        weight = {
            w: max(0.01, math.log(len(visible) / max(1, sum(
                1 for tk in tokens.values() if any(x.startswith(w) for x in tk)))))
            for w in words
        }
        scores: dict[str, float] = {}
        steps_of = {t.id: len(t.steps) for t in visible}
        out: list[dict] = []
        for tpl in visible:
            if origin and tpl.origin != origin:
                continue
            if rt:
                raws = tuple(r.lower() for r in (tpl.metadata.raw_types or ()))
                if not any(rt in r for r in raws):
                    continue
            if nc:
                if words:
                    scores[tpl.id] = sum(
                        weight[w] for w in words
                        if any(x.startswith(w) for x in tokens[tpl.id]))
                    if not scores[tpl.id]:
                        continue
                else:
                    hay = f"{tpl.id} {tpl.label} {tpl.description}".lower()
                    if nc not in hay:
                        continue
            out.append({
                "id": tpl.id,
                "label": tpl.label,
                "description": tpl.description,
                "origin": tpl.origin,
                "raw_types": list(tpl.metadata.raw_types or ()),
                **({"data_requirements": TEMPLATE_DATA_REQUIREMENTS[tpl.id]}
                   if tpl.id in TEMPLATE_DATA_REQUIREMENTS else {}),
                "steps": [
                    {
                        "step_id": s.step_id,
                        "tool": s.tool,
                        **({"inputs": {b.name: b.as_dict() for b in s.inputs}} if s.inputs else {}),
                        **({"map_over": s.map_over} if s.map_over else {}),
                        **step_yaml_extras(s),
                    }
                    for s in tpl.steps
                ],
                "edges": [{"src": e.src, "dst": e.dst} for e in tpl.edges],
            })
        out.sort(key=lambda d: (-round(scores.get(d["id"], 0), 9), steps_of[d["id"]],
                                len(d["id"]), d["id"]))
        return out

    def get_workflow_result(self, job_group_id: str) -> dict | None:
        """Return the completed workflow WorkflowRef as a dict, or None."""
        task = self._pipeline_tasks.get(job_group_id)
        if task is None or not task.done():
            return None
        exc = task.exception()
        if exc is not None:
            return None
        ref = task.result()
        if not hasattr(ref, "steps"):  # not a WorkflowRef (legacy pipeline JobRef)
            return None
        return {
            "job_group_id": ref.job_group_id,
            "template_id": ref.template_id,
            "output_dir": ref.output_dir,
            "head_node_id": ref.head_node_id,
            "tail_node_id": ref.tail_node_id,
            "terminal_psm": ref.terminal_psm,
            "failed_at": ref.failed_at,
            "ok": ref.ok,
            "steps": [
                {
                    "step_id": s.step_id,
                    "tool": s.tool,
                    "node_id": s.node_id,
                    "status": s.status,
                    "output_files": s.output_files,
                    "error": s.error,
                    # Not run again: an identical earlier run's products.
                    **({"reused": True} if s.reused else {}),
                } for s in ref.steps
            ],
        }

    # ── Cancel (task 3.10) ────────────────────────────────────────────────────

    async def cancel(self, job_id: str, reason: str | None = None) -> bool:
        """Cancel by node_id or job_group_id.

        Returns True if CANCEL_REQUESTED was written, False if already terminal.
        """
        # Try direct node cancel first
        result = await self._jm.cancel(job_id, reason)
        if result:
            return True

        # job_id might be a job_group_id (pipeline): the whole run, through the
        # same path as REST's /dag/runs/{id}/cancel (nodes first, then the task).
        pipeline_task = self._pipeline_tasks.get(job_id)
        if pipeline_task is not None and not pipeline_task.done():
            cancel_group = getattr(self._jm, "cancel_group", None)
            if isinstance(self._jm, JobManager) and cancel_group is not None:
                await cancel_group(job_id, reason)
            else:
                pipeline_task.cancel()
            return True

        return False

    # ── Query (tasks 3.11–3.13) ───────────────────────────────────────────────

    async def query_job(self, node_id: str) -> NodeFact | None:
        return await self._jm.get_job(node_id)

    async def query_job_group(self, job_group_id: str) -> list[NodeFact]:
        """Resolve a job_group_id to its member nodes (submit order).

        submit_dag / submit_workflow return the job_group_id as a sentinel
        ``node_id``; querying that sentinel via ``query_job`` misses (it's not
        a node). This lets query_job_status fall back to a group-level summary
        instead of a dead-end JOB_NOT_FOUND.
        """
        return await self._jm._store.list_nodes_by_job_group(job_group_id)

    async def get_lineage(
        self, spectrum_path: str, thread_id: str = "",
    ) -> LineageTree | None:
        from topdown_agent.workspace.paths import classify_user_path

        ctx = await self.path_context(thread_id)
        path = await classify_user_path(spectrum_path, ctx, purpose="read")
        tree = await self._jm.get_lineage_tree(str(path))
        if not tree.root_id:
            return None
        return tree

    async def export_context(self, node_id: str) -> AgentContextBundle | None:
        try:
            return await self._jm.export_agent_context(node_id)
        except KeyError:
            return None

    # The ops block sits in the volatile tail (re-encoded per turn, never cached).
    # Keep only recent manual UI actions by the user, bounded by count and chars.
    _OPS_BLOCK_LIMIT: int = 12
    _OPS_BLOCK_MAX_CHARS: int = 1500

    async def build_recent_user_ops_block(
        self, thread_id: str, limit: int | None = None,
    ) -> str:
        """Return a compact ``<recent_user_ops>`` block of recent manual UI actions."""
        if not thread_id:
            return ""
        n = self._OPS_BLOCK_LIMIT if limit is None else limit
        from topdown_agent.repos.user_ops import TRIM_LIMIT
        from topdown_agent.runtime.user_ops_log import UserOpsLog

        try:
            ops = await UserOpsLog(self._jm._store).recent(thread_id, limit=max(n, TRIM_LIMIT))
        except Exception:  # noqa: BLE001 — isolation point: advisory user-ops log must not block reasoning
            logger.exception("recent_user_ops injection skipped")
            return ""
        user_ops = [op for op in ops if not _is_agent_or_system_op(op)]
        if not user_ops:
            return ""
        kept: list[str] = []
        used = 0
        for op in user_ops[:n]:
            line = _format_user_op_line(op)
            if kept and used + len(line) > self._OPS_BLOCK_MAX_CHARS:
                break
            kept.append(line)
            used += len(line)
        remaining = len(user_ops) - len(kept)
        if remaining > 0:
            kept.append(f"- … older operations trimmed ({remaining} more)")
        body = "\n  ".join(kept)
        return f"<recent_user_ops>\n  {body}\n</recent_user_ops>"

    async def _pick_canvas_tab(
        self, thread_id: str, panel: str | None, hint: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        """Resolve the active workflow tab across top-down and bottom-up panels."""
        from topdown_agent.agent.canvas_summary import resolve_active_tab
        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag
        from topdown_agent.runtime.graph_doc import PANELS

        store = self._jm._store
        doc = await store.get_graph_doc(thread_id) if hasattr(store, "get_graph_doc") else None
        if isinstance(doc, dict):
            return _resolve_doc_tab(doc, panel if panel in PANELS else None, hint)
        fallback_panel = (
            panel if panel in PANELS
            else (hint["panel"] if hint and hint["panel"] in PANELS else "bottom-up")
        )
        raw = await store.get_draft_dag_snapshot(thread_id, fallback_panel)
        tab, note = resolve_active_tab(normalise_draft_dag(raw), hint)
        return tab, fallback_panel, note

    async def _step_runs_for_tab(
        self, thread_id: str, tab_id: str, panel: str,
    ) -> dict[str, Any]:
        """Load the latest real execution status and output_files for each step in ``tab_id``."""
        import sqlite3

        store = self._jm._store
        if not tab_id or not hasattr(store, "list_latest_nodes_by_tab"):
            return {}
        try:
            nodes = await store.list_latest_nodes_by_tab(thread_id=thread_id, tab_id=tab_id, panel=panel)
            excluded = await self._excluded_samples_for_tab(thread_id, tab_id, panel)
        except (sqlite3.Error, AttributeError, TypeError, RuntimeError):
            logger.exception("canvas step runs lookup skipped")
            return {}
        return _aggregate_step_runs(nodes if isinstance(nodes, list) else [], excluded=excluded)

    async def _excluded_samples_for_tab(self, thread_id: str, tab_id: str, panel: str) -> set[str]:
        store = self._jm._store
        if not (hasattr(store, "latest_run_for_tab") and hasattr(store, "get_decisions")):
            return set()
        latest_run = await store.latest_run_for_tab(thread_id=thread_id, panel=panel, tab_id=tab_id)
        if not isinstance(latest_run, dict):
            return set()
        run_id = latest_run.get("run_id")
        if not run_id and (jg := latest_run.get("job_group_id")) and hasattr(store, "get_run"):
            row = await store.get_run(job_group_id=jg)
            run_id = row.get("run_id") if isinstance(row, dict) else None
        if not run_id:
            return set()
        decisions = await store.get_decisions(str(run_id))
        if not isinstance(decisions, list):
            return set()
        from topdown_agent.runtime import run_table

        return run_table.excluded_so_far(decisions)

    async def build_canvas_summary(
        self, thread_id: str, panel: str | None = None, hint: dict | None = None,
    ) -> str:
        """Render the active workflow tab (top-down or bottom-up) with real per-step run states."""
        if not thread_id:
            return ""
        from topdown_agent.agent.canvas_summary import clean_window_hint, render_canvas_summary

        clean_hint = clean_window_hint(hint)
        tab, resolved_panel, note = await self._pick_canvas_tab(thread_id, panel, clean_hint)
        if not tab:
            return ""
        own = (
            clean_hint is not None
            and tab.get("tab_id") == clean_hint["tab_id"]
            and (clean_hint["panel"] is None or resolved_panel == clean_hint["panel"])
        )
        step_runs = await self._step_runs_for_tab(thread_id, str(tab.get("tab_id") or ""), resolved_panel)
        return render_canvas_summary(
            tab,
            panel=resolved_panel,
            note=note,
            selection=clean_hint["selection"] if own else None,
            step_runs=step_runs,
        )

    def set_window_hint(self, thread_id: str, hint: dict | None) -> None:
        """Remember the window hint of the user message this turn answers (the reason node sets it
        every turn), for the tools that pick a default tab. None clears it."""
        from topdown_agent.agent.canvas_summary import clean_window_hint

        hints = self.__dict__.setdefault("_window_hints", {})
        clean = clean_window_hint(hint)
        if clean is None:
            hints.pop(thread_id, None)
        else:
            hints[thread_id] = clean

    def window_hint(self, thread_id: str) -> dict | None:
        return self.__dict__.get("_window_hints", {}).get(thread_id)

    async def default_run_tab_id(self, thread_id: str, panel: str) -> str | None:
        """The tab a run takes when the agent names none: the tab of the window that sent the
        message when it is still open, else the document's shared active tab."""
        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag

        snap = normalise_draft_dag(await self._jm._store.get_draft_dag_snapshot(thread_id, panel))
        hint = self.window_hint(thread_id)
        if snap and hint and hint["panel"] in (None, panel):
            if any(t.get("tab_id") == hint["tab_id"] for t in snap.get("tabs") or []):
                return hint["tab_id"]
        return (snap or {}).get("active_tab_id") or None

    async def get_canvas_node_params(
        self, thread_id: str, panel: str, step_id: str, tab_id: str | None = None,
    ) -> dict:
        """C1' pull: full params of one canvas node (on-demand detail)."""
        from topdown_agent.agent.canvas_summary import pick_active_tab
        from topdown_agent.runtime.dag_normaliser import normalise_draft_dag

        store = self._jm._store
        snap = normalise_draft_dag(await store.get_draft_dag_snapshot(thread_id, panel))
        hint = self.window_hint(thread_id)
        if tab_id:
            tab = next(
                (t for t in (snap or {}).get("tabs", []) if t.get("tab_id") == tab_id),
                None,
            )
        else:
            tab = pick_active_tab(snap, hint)
        if not tab:
            raise KeyError(f"no canvas tab (panel={panel}, tab_id={tab_id})")
        step = next(
            (s for s in tab.get("steps", []) if s.get("step_id") == step_id), None
        )
        if step is None:
            raise KeyError(f"step '{step_id}' not found in tab")
        return {
            "step_id": step_id,
            "tool": step.get("tool"),
            "params": dict(step.get("params") or {}),
            "tab_id": tab.get("tab_id"),
        }

    async def build_unresolved_failures_block(
        self, thread_id: str, disclosed: set[str] | None = None, *, restart_only: bool = False,
    ) -> str:
        """Cross-subsystem 'unresolved failures' digest, rebuilt from the DB
        every turn (authoritative; survives restarts; composes with job_monitor).

        Aggregates failures the agent should still act on across ALL subsystems:
        top-down / bottom-up pipeline nodes (FAILED in a tree whose
        failure is not yet superseded by a later COMPLETED) and auto-search
        sweep runs (ABORTED). Shown until resolved — NOT drained — so a failure
        the agent didn't act on this turn is still there next turn. The concise
        reason lives here; full detail stays on demand (the node's `.run/` records
        read with bash / inspect_autosearch(view='report')). Returns "" when
        nothing is unresolved.

        ``disclosed``: ids of interrupted nodes an earlier turn already showed
        and closed with a reply (the ledger, DEC-065). Only the others are
        listed. The ids this call lists are left in
        ``self._listed_interruptions[thread_id]``; the graph adds them to the
        ledger once the turn ends in a reply.
        ``restart_only`` limits an audit's fresh lookup to restart interruptions.
        """
        if not thread_id:
            return ""
        lines = [] if restart_only else await self._unresolved_node_failure_lines(thread_id)
        if not restart_only:
            lines += await self._aborted_sweep_lines(thread_id)
        entries = await self._restart_interruption_lines(thread_id, disclosed or set())
        # An unresolved LOST is already in the interruption section: list it once.
        lines = [ln for ln in lines
                 if not any(ln.startswith(f"- node {i[:8]} ") for _, ids in entries for i in ids)]
        # One budget for both sections; the interruption section (which owes the
        # user a disclosure) is kept first, the failure digest gets what is left.
        # Earliest first, so every interruption is shown (and recorded) sooner or
        # later even when a long chain fills the budget; what is recorded is the
        # ids of the entries actually shown, never a comparison of rendered text.
        interrupted: list[str] = []
        shown_ids: list[str] = []
        used = 0
        for ln, ids in entries:
            if len(ln) > FAILURE_LINE_CHARS:
                ln = ln[:FAILURE_LINE_CHARS - 1] + "…"
            if interrupted and (len(interrupted) >= FAILURE_LINES_MAX
                                or used + len(ln) > FAILURE_BLOCK_CHARS):
                break
            interrupted.append(ln)
            shown_ids.extend(ids)
            used += len(ln)
        if len(interrupted) < len(entries):
            interrupted.append(f"- … 另有 {len(entries) - len(interrupted)} 个被重启中断的步骤"
                               "稍后列出（先交代上面这些）")
        self._listed_interruptions[thread_id] = sorted(set(shown_ids))
        used = sum(len(x) for x in interrupted)
        room_lines = max(FAILURE_LINES_MAX - len(interrupted), 0)
        lines = cap_failure_lines(lines, room_lines, max(FAILURE_BLOCK_CHARS - used, 0)) if room_lines else []
        if not lines and not interrupted:
            return ""
        out = ""
        if lines:
            out = (
                "## 待处理的失败（未解决，按需修复；显示到解决为止）\n\n"
                "下列任务/运行已失败且尚未解决，跨所有子系统聚合。一行原因在此，完整详情"
                "按需拉（用 bash 读节点目录下 `.run/status.json` / inspect_autosearch(view='report')）。解决后本块自动消失。\n\n"
                + "\n".join(lines)
            )
        if interrupted:
            # Unlike the digest above, this does NOT vanish once the step is
            # replaced: the final reply owes the user the interruption (PF-55).
            out += ("\n\n" if out else "") + (
                "## 本任务中被后端重启中断的步骤（不随重跑消失）\n\n"
                "下列步骤因后端重启被收口为 LOST：重启时结果未被确认，其产物不可信，不能当作结果使用。"
                "**最终回复必须如实交代：哪一步被重启中断、后来怎么处理的**（重跑 / 换路线 / 放弃）；"
                "不能只报最后成功的那条路线。\n\n"
                + "\n".join(interrupted)
            )
        return out

    async def _restart_interruption_lines(
        self, thread_id: str, disclosed: set[str],
    ) -> list[tuple[str, list[str]]]:
        """Steps of this thread that a restart closed out as LOST
        and that no earlier turn has disclosed, whether or not the
        step was later redone. Oldest first; each entry is (line, the node ids
        it covers — the lost node and any lost retries on its chain).

        "Handled" follows the step's real retry chain — later nodes of the same
        step (same step id and tool in the same known tab; nodes with no step id
        are never "the same step"; or descending / forked from the lost node), in time order,
        failed attempts kept on the chain — and is decided by the chain's LAST
        node, never by any later success elsewhere."""
        try:
            gens = await self._jm._store.list_root_generations_by_thread(thread_id)
        except Exception:
            gens = None
        key = (thread_id, frozenset(disclosed), tuple((r, g) for r, _, g in gens)) if gens is not None else None
        if key is not None and key in self._interruption_cache:
            return self._interruption_cache[key]
        import logging
        from datetime import datetime
        from topdown_agent.runtime.tree_builder import _ancestor_node_ids, _forks_from

        def ts(n: Any) -> float:
            return datetime.fromisoformat(str(n.submitted_at).replace("Z", "+00:00")).timestamp()

        found: list[tuple[float, str, list[str]]] = []
        try:
            roots = await self._jm._store.list_roots_by_thread(thread_id)
        except Exception:
            logging.getLogger(__name__).exception("restart-interruption digest skipped")
            return []
        for r in roots:
            try:
                root_id = r[0] if isinstance(r, (tuple, list)) else r
                nodes = await self._jm._store.list_nodes_by_root(root_id)
            except Exception:
                logging.getLogger(__name__).exception("restart-interruption: root skipped")
                continue
            by_id = {n.node_id: n for n in nodes}
            covered: set[str] = set()
            for n in sorted(nodes, key=lambda x: str(x.submitted_at)):
                try:
                    if n.error_code != "LOST":
                        continue
                    if n.node_id in covered or n.node_id in disclosed:
                        continue
                    step = (n.metadata or {}).get("workflow_step_id")
                    tab_id = (n.metadata or {}).get("tab_id")
                    chain = []
                    for c in nodes:
                        try:
                            if c.node_id == n.node_id or ts(c) <= ts(n):
                                continue
                            cstep = (c.metadata or {}).get("workflow_step_id")
                            same_step = (c.tool == n.tool and step is not None and cstep == step
                                         and bool(tab_id) and (c.metadata or {}).get("tab_id") == tab_id)
                            if (same_step or n.node_id in _ancestor_node_ids(c, by_id)
                                    or _forks_from(c, n.node_id, by_id)):
                                chain.append((ts(c), c))
                        except Exception:
                            continue        # one unreadable node must not hide the rest
                    chain = [c for _, c in sorted(chain, key=lambda x: x[0])]
                    covered.update(c.node_id for c in chain)
                    if not chain:
                        fate = "尚未接替（仍需重跑或向用户说明）"
                    else:
                        path = " → ".join(f"{c.node_id[:8]} {c.status}" for c in chain)
                        last = chain[-1].status
                        successor = chain[-1].job_group_id or chain[-1].node_id
                        fate = (f"已接替：已被成功运行 {successor} 取代，"
                                f"结果可直接使用，无需重跑或复制输入绕开复用；后续重试链 {path}"
                                if last == "COMPLETED" else
                                f"后续重试链 {path}：重试仍在进行" if last in ("PENDING", "RUNNING") else
                                f"后续重试链 {path}：尚未接替（最后一次未成功）")
                    lost_ids = [n.node_id] + [c.node_id for c in chain if c.error_code == "LOST"]
                    found.append((ts(n), lost_ids,
                                  f"- node {n.node_id[:8]} ({n.tool}) 被重启中断，其产物不可信。{fate}"))
                except Exception:
                    logging.getLogger(__name__).exception("restart-interruption: node skipped")
        found.sort(key=lambda x: x[0])
        out = [(line, ids) for _, ids, line in found]
        if key is not None:
            self._interruption_cache[key] = out
        return out

    async def _unresolved_node_failure_lines(self, thread_id: str) -> list[str]:
        """Pipeline node failures (TD+BU share one node store). Cached by node
        generations — the same key the tree uses — so unchanged turns serve from
        cache and don't re-scan nodes a second time alongside the tree build."""
        try:
            gens = await self._jm._store.list_root_generations_by_thread(thread_id)
        except Exception:
            gens = None
        key = (thread_id, tuple((r, g) for r, _, g in gens)) if gens is not None else None
        if key is not None and key in self._failure_node_cache:
            return list(self._failure_node_cache[key])
        from topdown_agent.runtime.tree_builder import (
            _is_failure_resolved, _UNRESOLVED_FAILURE_STATES, concise_error,
        )
        lines: list[str] = []
        try:
            roots = await self._jm._store.list_roots_by_thread(thread_id)
            for r in roots:
                root_id = r[0] if isinstance(r, (tuple, list)) else r
                nodes = await self._jm._store.list_nodes_by_root(root_id)
                if _is_failure_resolved(nodes):
                    continue
                for n in nodes:
                    if n.status not in _UNRESOLVED_FAILURE_STATES:
                        continue
                    ce = concise_error(n)
                    tail = f" · {ce['error_code']}" if ce.get("error_code") else ""
                    tail += f": {ce['error']}" if ce.get("error") else ""
                    if ce.get("tool_says"):
                        tail += f" · 工具原话: {ce['tool_says']}"
                    where = f"{n.output_dir}/.run/status.json" if n.output_dir else "节点目录的 .run/status.json"
                    lines.append(
                        f"- node {n.node_id[:8]} ({n.tool}) {n.status}{tail}\n"
                        f"    → 用 bash 读 {where} 看详情；"
                        f"从最近 COMPLETED 祖先重跑"
                    )
        except Exception:
            import logging
            logging.getLogger(__name__).exception("node-failure digest skipped")
            return lines  # don't cache a partial/failed scan
        lines = cap_failure_lines(lines)
        if key is not None:
            self._failure_node_cache[key] = list(lines)
        return lines

    async def _aborted_sweep_lines(self, thread_id: str) -> list[str]:
        """ABORTED auto-search runs, with the real stop_reason read from the
        run's results.json (cached by run_id — immutable once terminal)."""
        lines: list[str] = []
        try:
            from topdown_agent.runtime import run_io
            from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
            rows = await ExperimentalistStore(self._jm._store).list_runs(state="ABORTED", thread_id=thread_id)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("sweep-failure digest skipped")
            return lines
        ws_root = await run_io.pick_thread_anchor(
            self._jm._store, thread_id, await self._workspace_root_for(thread_id), self._workspace_root,
        ) if rows else None
        for row in rows:
            rid = row.get("run_id")
            reason = self._sweep_stop_reason(rid, row.get("outputs_dir"), workspace_root=ws_root)
            if reason:
                tail = f" · {reason[:160]}"
            elif row.get("comparability_uncertain"):
                tail = " · comparability_uncertain(FDR 异常)"
            else:
                tail = ""
            lines.append(
                f"- sweep {rid} ABORTED{tail}\n"
                f"    → inspect_autosearch(view='report', run_id='{rid}') 查完整诊断"
            )
        return lines

    def _sweep_stop_reason(self, run_id: str | None, outputs_dir: str | None,
                           *, workspace_root: Any = None) -> str:
        """Read stop_reason from a finished run's results.json (written by the
        controller). Cached by run_id since a terminal run's report is immutable.
        Returns "" when unavailable."""
        if not run_id:
            return ""
        if run_id in self._sweep_stop_reason_cache:
            return self._sweep_stop_reason_cache[run_id]
        reason = ""
        if outputs_dir:
            from topdown_agent.runtime import run_io
            from topdown_agent.service import beneath_io
            fb = getattr(self, "_workspace_root", None)
            try:
                data = run_io.read_anchored_json(workspace_root, Path(outputs_dir), "results.json", fallback=fb)
            except (OSError, TypeError, ValueError, beneath_io.BeneathPathError):
                data = None
            reason = str(data.get("stop_reason") or "") if isinstance(data, dict) else ""
        self._sweep_stop_reason_cache[run_id] = reason
        return reason

    async def build_active_sweeps_block(self, thread_id: str) -> str:
        """Per-turn presence line for in-flight auto-search sweeps (RUNNING /
        PAUSED). Pipeline nodes already show their live status in the tree every
        turn; sweeps had NO per-turn presence (pull-only), so the agent could
        forget one is running. This is DB-derived (no tool call, no poll) and
        disappears when none are active. Progress still pulls via
        inspect_autosearch(view='status'); results via inspect_autosearch(view='report').
        Returns "" when none.
        """
        if not thread_id:
            return ""
        try:
            from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
            # One query for all this thread's runs, then filter in Python — the
            # failure digest queries ABORTED separately; this one wants the two
            # active states (list_runs takes a single state filter).
            rows = await ExperimentalistStore(self._jm._store).list_runs(thread_id=thread_id)
        except Exception:
            import logging
            logging.getLogger(__name__).exception("active-sweeps block skipped")
            return ""
        active = [r for r in rows if r.get("state") in ("RUNNING", "PAUSED")]
        if not active:
            return ""
        lines: list[str] = []
        for row in active:
            rid = row.get("run_id")
            state = row.get("state")
            started = row.get("started_at") or row.get("created_at") or "?"
            flag = " · comparability_uncertain(FDR 异常)" if row.get("comparability_uncertain") else ""
            lines.append(f"- AutoSearch {rid} {state}{flag}（启动于 {started}）")
        return (
            "## 进行中的 AutoSearch（后台运行中，关掉对话也继续）\n\n"
            "下列 AutoSearch 正在后台跑。**不要为查状态而轮询** —— 需要进展时才 "
            "inspect_autosearch(view='status', run_id=...)，要结局用 inspect_autosearch(view='report', run_id=...)。"
            "此块每轮从 DB 刷新，跑完/中止后自动从这里消失。\n\n"
            + "\n".join(lines)
        )

    async def build_background_jobs_block(self, thread_id: str) -> str:
        """Per-turn list of queued, running, decision-waiting, or interrupted runs across all kinds."""
        import sqlite3

        from topdown_agent.agent import turn_block
        from topdown_agent.agent.request_scope import segments
        from topdown_agent.db.connection import Database
        from topdown_agent.runtime import run_table

        store = getattr(self._jm, "_store", None)
        db = getattr(store, "database", None)
        if not thread_id or not isinstance(db, Database):
            turn_block.set_background_jobs_snapshot(None, None)
            return ""
        try:
            async with db.read() as conn:
                jobs = await run_table.background_jobs(conn, thread_id)
                async with conn.execute(
                    "SELECT run_id, state FROM runs WHERE thread_id = ? "
                    "AND state IN ('COMPLETED', 'FAILED', 'CANCELLED')",
                    (thread_id,),
                ) as cur:
                    terminal = {str(r["run_id"]): str(r["state"]) for r in await cur.fetchall()}
        except (sqlite3.Error, OSError, RuntimeError):
            logger.exception("background-jobs block skipped")
            turn_block.set_background_jobs_snapshot(None, None)
            return ""
        seg = segments.for_thread(thread_id)
        turn_block.set_background_jobs_snapshot(
            [job.run_id for job in jobs], terminal,
            seg.run_id if seg is not None else None, bound_segment=seg is not None,
        )
        if not jobs:
            return ""
        lines: list[str] = []
        for job in jobs:
            has_auto_label = job.kind == "autosearch" and "autosearch" not in job.name.lower()
            label = f"AutoSearch {job.name}" if has_auto_label else job.name
            wake_note = "完成后唤醒" if job.will_wake else "完成后不唤醒"
            submitted = job.submitted_at or "?"
            lines.append(f"- [{job.kind}] {label} ({job.run_id}) {job.state} · 提交于 {submitted} · {wake_note}")
        return (
            "## 后台作业（运行中 / 待处理，关掉对话也继续）\n\n"
            "下列后台作业仍在执行或等待处理，请勿重复启动或主动轮询；"
            "需了解 AutoSearch 进度可调用 inspect_autosearch(view='status', run_id=...)，"
            "结果由平台在终态或需决策时唤醒。\n\n"
            + "\n".join(lines)
        )

    async def update_agent_note(self, node_id: str, note: str) -> bool:
        """Write an agent annotation to a node."""
        return await self._jm._store.update_agent_note(node_id, note)


# ── Internal helpers ───────────────────────────────────────────────────────────

_NON_USER_ACTORS: frozenset[str] = frozenset({"agent", "system", "auto_resume", "goal_end"})
_NON_USER_ENTRIES: frozenset[str] = frozenset({"agent", "agent_tool", "auto_resume"})
_OP_SKIP_DETAIL_KEYS: frozenset[str] = frozenset({"actor", "entry"})
_STATUS_PRIORITY: tuple[str, ...] = (
    "RUNNING", "PENDING", "CANCEL_REQUESTED", "FAILED", "CANCELLED", "COMPLETED",
)


def _find_tab(
    tabs: list[dict[str, Any]], tab_id: str | None, panel: str | None = None,
) -> dict[str, Any] | None:
    if not tab_id:
        return None
    if panel is not None:
        return next((t for t in tabs if t.get("tab_id") == tab_id and t.get("panel") == panel), None)
    return next((t for t in tabs if t.get("tab_id") == tab_id), None)


def _pick_non_empty_agent_tab(
    doc: dict[str, Any], scoped: list[dict[str, Any]], all_open: list[dict[str, Any]], explicit_panel: str | None,
) -> dict[str, Any] | None:
    agent_id = doc.get("agent_tab_id")
    if not isinstance(agent_id, str) or not agent_id:
        return None
    pool = scoped if explicit_panel is not None else (scoped + [t for t in all_open if t not in scoped])
    return next((t for t in pool if t.get("tab_id") == agent_id and t.get("steps")), None)


def _shared_active_tab(
    doc: dict[str, Any], scoped: list[dict[str, Any]], target_panel: str | None,
) -> dict[str, Any] | None:
    panel_active = doc.get("panel_active") if isinstance(doc.get("panel_active"), dict) else {}
    if target_panel is not None:
        return (
            _find_tab(scoped, panel_active.get(target_panel), target_panel)
            or _find_tab(scoped, doc.get("active_tab_id"), target_panel)
        )
    active_id = doc.get("active_tab_id")
    for p in ("bottom-up", "top-down"):
        if active_id and panel_active.get(p) == active_id:
            if hit := _find_tab(scoped, active_id, p):
                return hit
    if hit := _find_tab(scoped, active_id):
        return hit
    for p in ("bottom-up", "top-down"):
        if hit := _find_tab(scoped, panel_active.get(p), p):
            return hit
    return None


def _resolve_doc_tab(
    doc: dict[str, Any], explicit_panel: str | None, hint: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str, str | None]:
    from topdown_agent.runtime.graph_doc import PANELS, open_tabs

    all_open = open_tabs(doc)
    if not all_open:
        return None, explicit_panel or "bottom-up", None
    hint_panel = hint["panel"] if hint and hint["panel"] in PANELS else None
    target_panel = explicit_panel or hint_panel
    scoped = [t for t in all_open if t.get("panel") == target_panel] if target_panel is not None else all_open
    note: str | None = None
    if hint is not None:
        hit = _find_tab(all_open, hint["tab_id"], target_panel)
        if hit is not None:
            if hit.get("steps"):
                return hit, str(hit.get("panel") or target_panel or "bottom-up"), None
            if agent_tab := _pick_non_empty_agent_tab(doc, scoped, all_open, explicit_panel):
                msg = (
                    f"the tab your window named ({hint['tab_id']}) is empty; "
                    "showing the assistant's active workflow tab instead"
                )
                return agent_tab, str(agent_tab.get("panel") or target_panel or "bottom-up"), msg
            return hit, str(hit.get("panel") or target_panel or "bottom-up"), None
        note = (
            f"the tab your window named ({hint['tab_id']}) is not open (closed or gone); "
            "showing the workflow's shared active tab instead"
        )
    shared = _shared_active_tab(doc, scoped, target_panel)
    if shared is not None and shared.get("steps"):
        return shared, str(shared.get("panel") or target_panel or "bottom-up"), note
    if agent_tab := _pick_non_empty_agent_tab(doc, scoped, all_open, explicit_panel):
        return agent_tab, str(agent_tab.get("panel") or target_panel or "bottom-up"), note
    fallback = shared or next((t for t in scoped if t.get("steps")), None) or (scoped[0] if scoped else all_open[0])
    return fallback, str(fallback.get("panel") or target_panel or "bottom-up"), note


def _is_agent_or_system_op(op: dict[str, Any]) -> bool:
    detail = op.get("detail")
    if not isinstance(detail, dict):
        return False
    actor = str(detail.get("actor") or "").strip().lower()
    if actor in _NON_USER_ACTORS:
        return True
    entry = str(detail.get("entry") or "").strip().lower()
    if entry in _NON_USER_ENTRIES:
        return True
    return str(detail.get("source") or "").strip().lower() == "agent"


def _compact_op_value(value: Any) -> str:
    if isinstance(value, list):
        raw = "[" + ",".join(str(v) for v in value[:4]) + (f",+{len(value) - 4}" if len(value) > 4 else "") + "]"
    else:
        raw = str(value)
    clean = " ".join(raw.split())
    return clean if len(clean) <= 60 else clean[:57] + "..."


def _format_user_op_line(op: dict[str, Any]) -> str:
    at = str(op.get("at") or "")[:19]
    name = str(op.get("op") or "op")
    parts = [f"- {at} {name}" if at else f"- {name}"]
    if node_id := op.get("node_id"):
        parts.append(f"node={node_id}")
    detail = op.get("detail")
    if isinstance(detail, dict):
        kv = [
            f"{k}={_compact_op_value(v)}"
            for k, v in sorted(detail.items())
            if k not in _OP_SKIP_DETAIL_KEYS and v is not None and v != ""
        ]
        if kv:
            parts.append(", ".join(kv))
    return " ".join(parts)


def _merge_shard_group(group: list[Any]) -> Any:
    from topdown_agent.agent.canvas_summary import StepRunState

    statuses = {str(n.status) for n in group}
    chosen = next((st for st in _STATUS_PRIORITY if st in statuses), str(group[0].status))
    err = "LOST" if any(getattr(n, "error_code", None) == "LOST" for n in group) else None
    seen_files: list[str] = []
    for n in group:
        for p in getattr(n, "output_files", None) or ():
            if p and str(p) not in seen_files:
                seen_files.append(str(p))
    return StepRunState(status=chosen, output_files=tuple(seen_files), error_code=err)


def _is_excluded_node(node: Any, base: str, excluded: set[str] | frozenset[str]) -> bool:
    meta = getattr(node, "metadata", None) or {}
    if meta.get("excluded"):
        return True
    if not excluded:
        return False
    if meta.get("sample_key") in excluded:
        return True
    raw_sid = str(meta.get("workflow_step_id") or "")
    prefix = base + "["
    return raw_sid.startswith(prefix) and raw_sid[len(prefix):].rstrip("]") in excluded


def _latest_step_batch(active: list[Any]) -> list[Any]:
    _, newest = max(
        enumerate(active),
        key=lambda item: (str(getattr(item[1], "submitted_at", None) or ""), item[0]),
    )
    jg = getattr(newest, "job_group_id", None)
    if jg:
        return [n for n in active if getattr(n, "job_group_id", None) == jg]
    newest_sid = str((getattr(newest, "metadata", None) or {}).get("workflow_step_id") or "")
    if "[" not in newest_sid:
        return [newest]
    return [
        n for n in active
        if not getattr(n, "job_group_id", None)
        and "[" in str((getattr(n, "metadata", None) or {}).get("workflow_step_id") or "")
    ]


def _aggregate_step_runs(
    nodes: list[Any], *, excluded: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Map each base step_id to the latest effective run's StepRunState without cross-run mixing."""
    grouped: dict[str, list[Any]] = {}
    for node in nodes:
        if getattr(node, "status", None) == "DATASET":
            continue
        raw_sid = (getattr(node, "metadata", None) or {}).get("workflow_step_id")
        if not isinstance(raw_sid, str) or not raw_sid:
            continue
        base = raw_sid.split("[", 1)[0]
        if not _is_excluded_node(node, base, excluded):
            grouped.setdefault(base, []).append(node)
    return {sid: _merge_shard_group(_latest_step_batch(cands)) for sid, cands in grouped.items()}

# Params that are infrastructure-only; never shown in the review form.
_NON_DISPLAY_PARAM_KEYS: frozenset[str] = frozenset({
    "input_path", "msalign_path", "raw_path", "fasta_path",
    "parent_node_id", "submission_idempotency_key",
})

_JS_TO_CATALOG_TYPE: dict[str, str] = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
}


def _build_param_catalog(tool_info: ToolInfo) -> dict[str, Any]:
    """Build a ParamCatalogEntry dict from the tool's JSON Schema properties.

    Converts ``tool_info.param_schema["properties"]`` to the format expected by
    the frontend's ParamCatalogEntry interface, filtering out infrastructure keys.
    """
    properties: dict[str, Any] = tool_info.param_schema.get("properties", {})
    result: dict[str, Any] = {}
    for key, prop in properties.items():
        if key in _NON_DISPLAY_PARAM_KEYS:
            continue
        if not isinstance(prop, dict):
            continue
        js_type: str = prop.get("type", "string")
        catalog_type: str = _JS_TO_CATALOG_TYPE.get(js_type, "str")
        entry: dict[str, Any] = {
            "default": prop.get("default"),
            "type": catalog_type,
            "description": prop.get("description", ""),
            "cli_flag": "",
        }
        if "enum" in prop:
            entry["enum_values"] = list(prop["enum"])
        if prop.get("primary"):
            entry["primary"] = True
        result[key] = entry
    return result

"""Sediment one successful run into a parameterised user template (M7 7c).

A workflow that ran green once is knowledge: the topology, the parameters
somebody tuned, and the numbers that came out. The canvas already lets it be
saved (``edit_workflow`` op ``save_template``), but it saved the tab
*verbatim* — including the absolute paths of the files that particular run
happened to use. Loading such a template on another
dataset re-ran the old FASTA, or refused because a path no longer existed.

This module is the missing half: it turns a tab into a template whose **data
is a slot and whose parameters are defaults**.

Three transformations, all reversible by reading the YAML:

* **Data inputs → slots.** A parameter whose value names a filesystem path is
  blanked (``""``), never deleted — ``database_path`` is a required parameter
  and dropping it makes the semantic preflight refuse the template. The file
  name it used to hold is kept as a *hint* in ``metadata.slots``, so the next
  user can see what kind of file belongs there without inheriting the path.
  ``binary_path`` is dropped outright: it names this machine's install, and
  the loader treats it as an optional extra key anyway. Bindings that already
  read ``workflow.raw`` / ``workflow.fasta`` are slots by construction and are
  kept exactly as they are — they are how a template says "whatever dataset
  you attach".
* **Tuned parameters → defaults.** Everything that is not a path rides along
  as the template's default, which is the whole point of sedimenting a run
  rather than re-deriving the pipeline from the tool defaults.
* **The run → metadata.** Source thread and tab, who saved it, each step's
  tool version and status, and a compacted result-fact summary. Facts are
  scrubbed of file names and paths first: a template is shared, and
  ``facts.json`` carries the run's absolute output paths.

Nothing here reads the database. The caller passes the tab (from the v3 graph
document) and, when it has them, the run's nodes; :func:`summarise_nodes`
turns ``NodeFact`` rows into the shape used here, and :func:`run_outcome`
answers the one question the reviewer's ``successful_run`` criterion needs
answered before it sediments anything: did every step of this tab finish
COMPLETED, and did any of them produce facts?
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

#: A template id is also a file name and an API path segment. Anything outside
#: this shape is refused rather than sanitised — a silently renamed template is
#: one the caller cannot find again.
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

#: Parameters that name this machine's installation rather than the analysis.
_DROPPED_PARAMS = frozenset({"binary_path"})

#: Fact fields that carry file names or paths. A template is shared; the run's
#: output paths are not part of what it teaches.
_PATH_FACT_KEYS = frozenset({"file", "files", "path", "paths", "dir", "output_dir"})


class UserTemplateError(ValueError):
    """A user template could not be built, saved or addressed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── roots ────────────────────────────────────────────────────────────────────


def resolve_root(workspace_root: str | Path | None = None) -> Path:
    """The templates root to read, in the same order the adapter uses.

    ``TOPDOWN_TEMPLATES_DIR`` first (tests and deployments point it at their
    own directory), then the repository's ``templates/``, then the workspace's.
    Falling back to the repository root — rather than raising — keeps a fresh
    checkout loadable.
    """
    env = os.environ.get("TOPDOWN_TEMPLATES_DIR")
    if env:
        return Path(env)
    project = Path(__file__).resolve().parent.parent.parent / "templates"
    candidates = [project]
    if workspace_root:
        candidates.append(Path(workspace_root) / "templates")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return project


def check_id(template_id: str) -> str:
    """Return ``template_id`` if it may be a file name, else raise."""
    value = str(template_id or "").strip()
    if not _ID_RE.match(value):
        raise UserTemplateError(
            f"template id {template_id!r} is not usable: lowercase letters, digits, "
            "'.', '-' and '_' only, starting with a letter or digit, at most 64 characters"
        )
    return value


# ── parametrisation ──────────────────────────────────────────────────────────


def _looks_like_path(value: Any) -> bool:
    """True for a string that names a place on disk rather than a setting.

    Deliberately shallow: an absolute path, a home path, or anything carrying a
    separator. A bare file name (``rev_``, ``mzML``) is a setting and stays.
    """
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip()
    return text.startswith(("/", "~", "./", "../")) or "/" in text or "\\" in text


def _basename(value: str) -> str:
    return value.strip().replace("\\", "/").rstrip("/").split("/")[-1]


def _parametrise_params(
    step_id: str, params: Mapping[str, Any], slots: list[dict],
) -> dict[str, Any]:
    """Blank the path-valued parameters; keep everything else as the default."""
    out: dict[str, Any] = {}
    for name, value in params.items():
        if name in _DROPPED_PARAMS:
            slots.append({"step_id": step_id, "kind": "param", "name": name,
                          "hint": _basename(value) if isinstance(value, str) else ""})
            continue
        if _looks_like_path(value):
            slots.append({"step_id": step_id, "kind": "param", "name": name,
                          "hint": _basename(value)})
            out[name] = ""
            continue
        out[name] = value
    return out


def _edges_of(tab: Mapping[str, Any]) -> list[dict[str, str]]:
    edges: list[dict[str, str]] = []
    for edge in tab.get("edges") or []:
        src = edge.get("from") or edge.get("src")
        dst = edge.get("to") or edge.get("dst")
        if src and dst:
            edges.append({"from": str(src), "to": str(dst)})
    return edges


def _raw_types(tab: Mapping[str, Any]) -> list[str]:
    """The extensions the source run's datasets had, newest-first order kept.

    ``metadata.raw_types`` is what the template list filters on, so a template
    sedimented from an mzML run advertises mzML rather than nothing.
    """
    seen: dict[str, str] = {}
    for path in tab.get("raw_paths") or []:
        suffix = Path(str(path)).suffix
        if suffix and suffix.lower() not in seen:
            seen[suffix.lower()] = suffix
    return list(seen.values())


def scrub_facts(value: Any) -> Any:
    """A facts blob with its file names and paths removed."""
    if isinstance(value, Mapping):
        return {
            k: scrub_facts(v)
            for k, v in value.items()
            if k not in _PATH_FACT_KEYS and not _looks_like_path(v)
        }
    if isinstance(value, (list, tuple)):
        return [scrub_facts(v) for v in value if not _looks_like_path(v)]
    return value


# ── the run behind the template ──────────────────────────────────────────────


def summarise_nodes(nodes: Iterable[Any]) -> dict[str, dict]:
    """``{step_id: {status, node_id, tool, duration_seconds, facts}}``.

    Accepts ``NodeFact`` rows (the store's shape) or plain mappings, and keeps
    the newest entry per step — ``list_latest_nodes_by_tab`` already ranks, but
    a caller handing over a full history should not get an arbitrary one.
    """
    out: dict[str, dict] = {}
    for node in nodes:
        get = node.get if isinstance(node, Mapping) else (lambda k, d=None: getattr(node, k, d))
        metadata = get("metadata", None) or {}
        step_id = str(metadata.get("workflow_step_id") or get("step_id", "") or "")
        if not step_id:
            continue
        execution = metadata.get("execution")
        facts = execution.get("facts") if isinstance(execution, Mapping) else None
        if facts is None:
            facts = get("facts", None)
        entry = {
            "status": str(get("status", "") or ""),
            "node_id": str(get("node_id", "") or ""),
            "tool": str(get("tool", "") or ""),
            "duration_seconds": get("duration_seconds", None),
            "facts": scrub_facts(facts) if isinstance(facts, Mapping) else {},
        }
        previous = out.get(step_id)
        if previous is None or (
            not previous.get("facts") and entry.get("facts")
        ) or previous.get("status") != "COMPLETED":
            out[step_id] = entry
    return _collapse_shards(out)


def _collapse_shards(by_label: dict[str, dict]) -> dict[str, dict]:
    """Fold the ``step[shard]`` entries of a fanned-out step (as the runner labels them) into one entry per step.

    A step id never holds a bracket (``check_ident``), so the first ``[`` ends the step id. The folded entry
    is COMPLETED only when every shard is; otherwise it is the first shard that is not.
    """
    out = {k: v for k, v in by_label.items() if "[" not in k}
    shards: dict[str, list[dict]] = {}
    for label in sorted(k for k in by_label if "[" in k):
        shards.setdefault(label.partition("[")[0], []).append(by_label[label])
    for base, parts in shards.items():
        bad = next((p for p in parts if p["status"] != "COMPLETED"), None)
        out[base] = bad or next((p for p in parts if p["facts"]), parts[0])
    return out


def _has_facts(summary: Mapping[str, Any]) -> bool:
    facts = summary.get("facts") or {}
    return any(key not in ("facts_status", "schema", "non_default_params") for key in facts)


def run_outcome(
    tab: Mapping[str, Any], summaries: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, str]:
    """Did this tab run green end to end? Returns ``(ok, reason)``.

    The reviewer sediments only a run whose every step reached COMPLETED and
    which produced at least one result fact — a half-run canvas would become a
    template nobody can trust, and a run without facts is one the framework
    could not measure.
    """
    step_ids = [str(s.get("step_id")) for s in (tab.get("steps") or []) if s.get("step_id")]
    if not step_ids:
        return False, "这个 tab 上没有步骤"
    missing = [sid for sid in step_ids if sid not in summaries]
    if missing:
        return False, f"还有步骤没有运行记录：{', '.join(sorted(missing))}"
    unfinished = [
        f"{sid}({summaries[sid].get('status') or '未知'})"
        for sid in step_ids
        if summaries[sid].get("status") != "COMPLETED"
    ]
    if unfinished:
        return False, f"有步骤不是 COMPLETED：{', '.join(unfinished)}"
    if not any(_has_facts(summaries[sid]) for sid in step_ids):
        return False, "这次运行没有产出任何结果事实"
    return True, "全部步骤 COMPLETED 且有结果事实"


# ── building ─────────────────────────────────────────────────────────────────


def build_template(
    *,
    tab: Mapping[str, Any],
    template_id: str,
    label: str | None = None,
    description: str | None = None,
    parametrise: bool = True,
    thread_id: str = "",
    saved_by: str = "agent",
    node_summaries: Mapping[str, Mapping[str, Any]] | None = None,
    author: str = "topdown-agent",
    now: str | None = None,
) -> dict:
    """The YAML-shaped template dict for one canvas tab.

    ``parametrise=False`` keeps the tab's parameters exactly as they are (the
    behaviour ``save_template`` had before this module existed); the metadata
    is recorded either way, because knowing which run a template came from is
    useful even when nothing was blanked.
    """
    template_id = check_id(template_id)
    stamp = now or _utc_now()
    slots: list[dict] = []
    steps: list[dict] = []
    for raw in tab.get("steps") or []:
        step_id = str(raw.get("step_id") or "")
        params = dict(raw.get("params") or {})
        params = _parametrise_params(step_id, params, slots) if parametrise else params
        step: dict[str, Any] = {"step_id": step_id, "tool": raw.get("tool")}
        if params:
            step["params"] = params
        inputs = raw.get("inputs") or {}
        if inputs:
            step["inputs"] = {
                role: {"from": spec.get("from"),
                       **({"sample_keys": spec["sample_keys"]} if "sample_keys" in spec else {})}
                for role, spec in inputs.items()
                if isinstance(spec, Mapping) and spec.get("from")
            }
            for role, spec in step["inputs"].items():
                if str(spec["from"]).startswith("workflow."):
                    slots.append({"step_id": step_id, "kind": "input",
                                  "role": role, "source": spec["from"]})
        if raw.get("map_over"):
            step["map_over"] = raw["map_over"]
        steps.append(step)

    summaries = dict(node_summaries or {})
    provenance: dict[str, Any] = {
        "thread_id": thread_id,
        "tab_id": tab.get("tab_id"),
        "panel": tab.get("panel") or "bottom-up",
        "saved_by": saved_by,
        "saved_at": stamp,
    }
    if summaries:
        provenance["run"] = {
            "steps": [
                {
                    "step_id": sid,
                    "tool": summaries[sid].get("tool"),
                    "status": summaries[sid].get("status"),
                    "node_id": summaries[sid].get("node_id"),
                    "duration_seconds": summaries[sid].get("duration_seconds"),
                }
                for sid in sorted(summaries)
            ],
            "facts": {
                sid: summaries[sid]["facts"]
                for sid in sorted(summaries)
                if summaries[sid].get("facts")
            },
        }

    metadata: dict[str, Any] = {
        "author": author,
        "created_at": stamp[:10],
        "provenance": provenance,
    }
    raw_types = _raw_types(tab)
    if raw_types:
        metadata["raw_types"] = raw_types
    if slots:
        metadata["slots"] = slots

    return {
        "schema_version": 1,
        "id": template_id,
        "label": label or str(tab.get("title") or template_id),
        "description": description or _default_description(steps, summaries),
        "metadata": metadata,
        "steps": steps,
        "edges": _edges_of(tab),
    }


def _default_description(steps: list[dict], summaries: Mapping[str, Any]) -> str:
    chain = " → ".join(str(s.get("tool")) for s in steps) or "空流程"
    if summaries:
        return f"来自一次成功运行的流程：{chain}"
    return f"从画布保存的流程：{chain}"


__all__ = [
    "UserTemplateError",
    "build_template",
    "check_id",
    "resolve_root",
    "run_outcome",
    "scrub_facts",
    "summarise_nodes",
]

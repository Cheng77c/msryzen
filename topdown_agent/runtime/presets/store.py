"""Single-writer dual-root storage and staleness detection for verified presets (L11)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.common.timeutil import utcnow
from topdown_agent.config import settings
from topdown_agent.path_bounds import is_link_or_junction, is_within, is_within_nofollow
from topdown_agent.runtime import safety_scan, secret_scan, templates_user
from topdown_agent.runtime.memory.memory_lock import memory_lock
from topdown_agent.runtime.presets.evidence import PresetError, PresetEvidence, parse_evidence
from topdown_agent.service import registry as tool_registry_mod
from topdown_agent.service.service import ToolService
from topdown_agent.templates.loader import validate as validate_template
from topdown_agent.templates.models import TemplateValidationError
from topdown_agent.templates.semantic_preflight import preflight_template
from topdown_agent.workspace import layout

_log = logging.getLogger(__name__)

PresetKind = Literal["param_preset", "workflow_template"]
PresetScope = Literal["workspace", "global"]

SCHEMA_VERSION = 2
VALID_KINDS = frozenset({"param_preset", "workflow_template"})
VALID_SCOPES = frozenset({"workspace", "global"})
LABEL_MAX_CHARS = 80
DESCRIPTION_MAX_CHARS = 240
PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class PresetStoreError(PresetError):
    """Structured error raised on preset storage, validation, or addressing failures."""


@dataclass(frozen=True)
class PresetIssueInput:
    """Inputs required to issue a verified param_preset or workflow_template."""

    kind: PresetKind
    preset_id: str
    scope: PresetScope
    label: str
    description: str
    evidence: PresetEvidence
    tool_configs: Mapping[str, Mapping[str, Any]] | None = None
    tab: Mapping[str, Any] | None = None
    overwrite: bool = False


@dataclass(frozen=True)
class PresetRecord:
    """Loaded preset or workflow template with dynamically computed staleness."""

    schema_version: int
    kind: PresetKind
    id: str
    scope: PresetScope
    label: str
    description: str
    enabled: bool
    created_at: str
    updated_at: str
    issued_by: Literal["user"]
    evidence: PresetEvidence
    tool_schema_fingerprints: dict[str, str]
    tool_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    steps: tuple[dict[str, Any], ...] = ()
    edges: tuple[dict[str, str], ...] = ()
    raw_types: tuple[str, ...] = ()
    slots: tuple[dict[str, Any], ...] = ()
    stale: bool = False
    stale_reason: str | None = None

    def tools_used(self) -> tuple[str, ...]:
        """Return sorted unique tool names referenced by this preset."""
        if self.kind == "param_preset":
            return tuple(sorted(self.tool_configs))
        tools = {
            str(step["tool"])
            for step in self.steps
            if step.get("kind", "tool") != "verify" and step.get("tool")
        }
        return tuple(sorted(tools))

    def to_yaml_dict(self) -> dict[str, Any]:
        """Serialize persistent fields without dynamic staleness or usage counts."""
        doc: dict[str, Any] = {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "id": self.id,
            "scope": self.scope,
            "label": self.label,
            "description": self.description,
            "enabled": self.enabled,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "issued_by": self.issued_by,
            "evidence": self.evidence.to_dict(),
            "tool_schema_fingerprints": dict(self.tool_schema_fingerprints),
        }
        if self.kind == "param_preset":
            doc["tool_configs"] = {tool: dict(params) for tool, params in self.tool_configs.items()}
        else:
            doc["steps"] = [dict(s) for s in self.steps]
            doc["edges"] = [dict(e) for e in self.edges]
            doc["raw_types"] = list(self.raw_types)
            doc["slots"] = [dict(slot) for slot in self.slots]
        return doc

    def to_dict(self) -> dict[str, Any]:
        """Serialize including dynamically evaluated staleness for API and tool callers."""
        return {**self.to_yaml_dict(), "stale": self.stale, "stale_reason": self.stale_reason}


def presets_dir(scope: str, workspace_root: str | Path | None = None) -> Path:
    """Return the root directory for *scope* without creating it."""
    if scope not in VALID_SCOPES:
        raise PresetStoreError("PRESET_BAD_SCOPE", f"Invalid preset scope {scope!r}.", "Use 'workspace' or 'global'.")
    if scope == "global":
        return settings.studio_presets_dir()
    if not workspace_root:
        raise PresetStoreError(
            "NO_WORKSPACE",
            "No workspace is selected for workspace presets.",
            "Select a workspace or use scope='global'.",
        )
    return Path(workspace_root) / layout.PRESETS_DIR


def _global_presets_base(root: Path) -> tuple[Path | None, tuple[str, ...]]:
    state_base = settings.studio_state_dir()
    if root == state_base / "presets":
        return state_base, ("presets",)
    if root.parent == root:
        return None, ()
    return root.parent, (root.name,)


def _checked_presets_root(scope: str, workspace_root: str | Path | None = None) -> Path:
    root = presets_dir(scope, workspace_root)
    if scope == "workspace":
        base: Path | None = Path(str(workspace_root))
        parts: tuple[str, ...] = Path(layout.PRESETS_DIR).parts
    else:
        base, parts = _global_presets_base(root)
    escaped = base is not None and not is_within_nofollow(base, root)
    symlink_seg = is_link_or_junction(root)
    if base is not None and not symlink_seg:
        cur = base
        for part in parts:
            cur = cur / part
            if is_link_or_junction(cur):
                symlink_seg = True
                break
    if symlink_seg or escaped:
        raise PresetStoreError(
            "PRESET_BAD_ID",
            f"{scope.capitalize()} presets path traverses a symlink or escapes its root.",
            "Remove symlinks along the presets directory path.",
        )
    return root


def check_id(preset_id: str) -> str:
    """Validate that *preset_id* is a safe file-stem identifier."""
    if not isinstance(preset_id, str) or not PRESET_ID_RE.fullmatch(preset_id):
        raise PresetStoreError(
            "PRESET_BAD_ID",
            f"Invalid preset id {preset_id!r}; expected lowercase identifier matching {PRESET_ID_RE.pattern}.",
            "Use lowercase letters, digits, '.', '-', or '_' starting with a letter or digit (<= 64 chars).",
        )
    return preset_id


def resolve_preset_path(scope: str, preset_id: str, workspace_root: str | Path | None = None) -> Path:
    """Resolve and containment-check ``<root>/<id>.yaml`` without following symlinks."""
    root = _checked_presets_root(scope, workspace_root)
    clean_id = check_id(preset_id)
    candidate = root / f"{clean_id}.yaml"
    if os.path.lexists(candidate) and candidate.is_symlink():
        raise PresetStoreError(
            "PRESET_BAD_ID",
            f"Preset target '{clean_id}' is a symlink, which is not allowed.",
            "Remove the symlink and use a regular preset file.",
        )
    if not is_within(root, candidate) or (root.exists() and not is_within_nofollow(root, candidate)):
        raise PresetStoreError(
            "PRESET_BAD_ID",
            f"Resolved path for preset '{clean_id}' escapes the {scope} presets root.",
            "Use a simple identifier without path separators or symlinks.",
        )
    return candidate


def tool_schema_fingerprint(spec: Any) -> str:
    """Compute a deterministic sha256[:16] fingerprint of a tool's param_defs names, types, and enums."""
    param_defs = getattr(spec, "param_defs", None) or {}
    entries = sorted(
        (name, str(pdef.type), list(pdef.enum_values) if pdef.enum_values else None)
        for name, pdef in param_defs.items()
    )
    canonical = json.dumps(entries, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _active_specs(workspace_root: str | Path | None, specs: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if specs is not None:
        return specs
    return tool_registry_mod.view(workspace_root).tools


def _check_tool_params(
    tool: str,
    params: Mapping[str, Any],
    spec: Any,
    slot_params: frozenset[str],
) -> str | None:
    param_defs = getattr(spec, "param_defs", None) or {}
    for pname, pval in params.items():
        if pname not in param_defs:
            return f"tool '{tool}' no longer defines parameter '{pname}'"
        if pname in slot_params and pval == "":
            continue
        try:
            ToolService._coerce_param(pname, param_defs[pname], pval)
        except (ValueError, TypeError) as exc:
            return f"parameter '{tool}.{pname}' failed validation: {exc}"
    return None


def _tool_param_sets(record: PresetRecord) -> list[tuple[str, Mapping[str, Any], frozenset[str]]]:
    if record.kind == "param_preset":
        return [(tool, params, frozenset()) for tool, params in record.tool_configs.items()]
    slot_map: dict[str, set[str]] = {}
    for slot in record.slots:
        if slot.get("kind") == "param" and slot.get("step_id") and slot.get("name"):
            slot_map.setdefault(str(slot["step_id"]), set()).add(str(slot["name"]))
    out: list[tuple[str, Mapping[str, Any], frozenset[str]]] = []
    for step in record.steps:
        if step.get("kind", "tool") == "verify":
            continue
        sid = str(step.get("step_id") or "")
        out.append((str(step.get("tool") or ""), step.get("params") or {}, frozenset(slot_map.get(sid, ()))))
    return out


_STRIPPED = object()


def _strip_path_values(value: Any) -> Any:
    if templates_user._looks_like_path(value):
        return _STRIPPED
    if isinstance(value, (list, tuple)):
        kept = [item for entry in value if (item := _strip_path_values(entry)) is not _STRIPPED]
        return _STRIPPED if value and not kept else kept
    if isinstance(value, Mapping):
        kept_map = {k: item for k, v in value.items() if (item := _strip_path_values(v)) is not _STRIPPED}
        return _STRIPPED if value and not kept_map else kept_map
    return value


def evaluate_staleness(
    record: PresetRecord,
    *,
    workspace_root: str | Path | None = None,
    specs: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Check whether tool availability, param_defs, types, or schema fingerprints drifted."""
    tool_sets = _tool_param_sets(record)
    if not tool_sets:
        return True, "preset defines no tool configuration"
    active = _active_specs(workspace_root, specs)
    checked_tools: set[str] = set()
    for tool, params, slot_params in tool_sets:
        spec = active.get(tool)
        if spec is None:
            return True, f"tool '{tool}' is missing or disabled"
        if err := _check_tool_params(tool, params, spec, slot_params):
            return True, err
        checked_tools.add(tool)
    for tool in sorted(checked_tools | set(record.tool_schema_fingerprints)):
        spec = active.get(tool)
        if spec is None:
            return True, f"tool '{tool}' is missing or disabled"
        stored_fp = record.tool_schema_fingerprints.get(tool)
        if not stored_fp or stored_fp != tool_schema_fingerprint(spec):
            return True, f"tool '{tool}' schema fingerprint mismatch"
    return False, None


def _validate_text_fields(label: Any, description: Any) -> tuple[str, str]:
    bad_label = (
        not isinstance(label, str) or not label.strip() or "\n" in label or "\r" in label
        or len(label.strip()) > LABEL_MAX_CHARS
    )
    if bad_label:
        raise PresetStoreError(
            "PRESET_INVALID", f"Label must be one non-empty line (<= {LABEL_MAX_CHARS} chars).", "Shorten label.",
        )
    if not isinstance(description, str) or not description.strip() or len(description.strip()) > DESCRIPTION_MAX_CHARS:
        raise PresetStoreError(
            "PRESET_INVALID", f"Description must be non-empty (<= {DESCRIPTION_MAX_CHARS} chars).", "Fix description.",
        )
    return label.strip(), description.strip()


def _sanitize_param_configs(
    raw_configs: Mapping[str, Mapping[str, Any]] | None,
    active_specs: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    if not isinstance(raw_configs, Mapping) or not raw_configs:
        raise PresetStoreError(
            "PRESET_INVALID", "param_preset requires non-empty tool_configs.", "Provide tool parameters.",
        )
    cleaned: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, str] = {}
    for tool, raw_params in raw_configs.items():
        spec = active_specs.get(tool)
        if spec is None or not isinstance(raw_params, Mapping):
            raise PresetStoreError(
                "PRESET_INVALID", f"Unknown or invalid tool config for '{tool}'.", "Use an active tool.",
            )
        params = _clean_single_tool_params(tool, raw_params, spec)
        if params:
            cleaned[str(tool)] = params
            fingerprints[str(tool)] = tool_schema_fingerprint(spec)
    if not cleaned:
        raise PresetStoreError(
            "PRESET_INVALID", "No non-default, non-path parameters remained.", "Provide analysis parameters.",
        )
    return cleaned, fingerprints


def _clean_single_tool_params(tool: str, raw_params: Mapping[str, Any], spec: Any) -> dict[str, Any]:
    param_defs = getattr(spec, "param_defs", None) or {}
    out: dict[str, Any] = {}
    for name, value in raw_params.items():
        if name in templates_user._DROPPED_PARAMS:
            continue
        cleaned_val = _strip_path_values(value)
        if cleaned_val is _STRIPPED:
            continue
        if name not in param_defs:
            raise PresetStoreError(
                "PRESET_INVALID", f"Unknown parameter '{name}' for tool '{tool}'.", "Remove unknown params.",
            )
        try:
            coerced = ToolService._coerce_param(name, param_defs[name], cleaned_val)
        except (ValueError, TypeError) as exc:
            raise PresetStoreError(
                "PRESET_INVALID", f"Invalid value for '{tool}.{name}': {exc}", "Fix parameter value.",
            ) from exc
        if coerced != param_defs[name].default:
            out[str(name)] = coerced
    return out


def _scrub_step_sequence_paths(step: dict[str, Any], slots: list[dict[str, Any]]) -> dict[str, Any]:
    params = step.get("params")
    if not isinstance(params, dict):
        return step
    step_id = str(step.get("step_id") or "")
    scrubbed = dict(params)
    for name, val in params.items():
        if isinstance(val, (list, tuple)) and any(templates_user._looks_like_path(item) for item in val):
            cleaned = _strip_path_values(val)
            scrubbed[name] = [] if cleaned is _STRIPPED else cleaned
            slots.append({"step_id": step_id, "kind": "param", "name": name, "hint": ""})
    return {**step, "params": scrubbed}


def _sanitize_workflow_payload(
    tab: Mapping[str, Any] | None,
    preset_id: str,
    label: str,
    description: str,
    active_specs: Mapping[str, Any],
) -> tuple[
    tuple[dict[str, Any], ...],
    tuple[dict[str, str], ...],
    tuple[str, ...],
    tuple[dict[str, Any], ...],
    dict[str, str],
]:
    if not isinstance(tab, Mapping):
        raise PresetStoreError("PRESET_INVALID", "workflow_template requires a source tab.", "Pass the workflow tab.")
    built = templates_user.build_template(
        tab=tab, template_id=preset_id, label=label, description=description, parametrise=True,
    )
    meta = built.get("metadata") or {}
    slot_list = [dict(slot) for slot in (meta.get("slots") or ())]
    built = {**built, "steps": [_scrub_step_sequence_paths(st, slot_list) if isinstance(st, dict) else st
                                for st in built.get("steps") or ()]}
    try:
        tpl = validate_template(built, origin="user", specs=active_specs)
        preflight_template(tpl, specs=active_specs).raise_for_errors()
    except TemplateValidationError as exc:
        raise PresetStoreError(
            "PRESET_INVALID", str(exc), "Fix workflow schema or semantic preflight errors.",
        ) from exc
    steps = tuple(dict(s) for s in (built.get("steps") or ()))
    edges = tuple(dict(e) for e in (built.get("edges") or ()))
    raw_types = tuple(str(x) for x in (meta.get("raw_types") or ()))
    tools = sorted({str(s["tool"]) for s in steps if s.get("kind", "tool") != "verify" and s.get("tool")})
    fingerprints = {tool: tool_schema_fingerprint(active_specs[tool]) for tool in tools if tool in active_specs}
    return steps, edges, raw_types, tuple(slot_list), fingerprints


def _scan_serialized_payload(yaml_text: str) -> None:
    if secret_scan.contains_secret(yaml_text) is not None:
        raise PresetStoreError(
            "PRESET_SENSITIVE", "Refused preset containing secret, key, or token content.", "Remove secrets.",
        )
    if safety_scan.scan(yaml_text) is not None:
        raise PresetStoreError(
            "PRESET_UNSAFE", "Refused preset matching prompt-injection patterns.", "Remove override phrases.",
        )


def _dump_yaml(doc: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(doc), sort_keys=False, allow_unicode=True, default_flow_style=False)


def _parse_yaml_record(path: Path, *, scope: PresetScope) -> PresetRecord | None:
    if os.path.lexists(path) and path.is_symlink():
        _log.warning("Skipping symlink preset file %s", path.name)
        return None
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        _log.warning("Skipping unreadable preset file %s: %s", path.name, exc)
        return None
    if not isinstance(raw, dict):
        _log.warning("Skipping non-mapping preset file %s", path.name)
        return None
    return _record_from_mapping(raw, expected_id=path.stem, scope=scope, filename=path.name)


def _record_from_mapping(
    raw: Mapping[str, Any],
    *,
    expected_id: str,
    scope: PresetScope,
    filename: str,
) -> PresetRecord | None:
    kind = raw.get("kind")
    preset_id = raw.get("id")
    evidence = parse_evidence(raw.get("evidence"))
    fps = raw.get("tool_schema_fingerprints")
    if (
        raw.get("schema_version") != SCHEMA_VERSION
        or kind not in VALID_KINDS
        or preset_id != expected_id
        or not isinstance(preset_id, str)
        or not PRESET_ID_RE.fullmatch(preset_id)
        or evidence is None
        or not isinstance(fps, Mapping)
    ):
        _log.warning("Skipping malformed preset file %s", filename)
        return None
    return _build_parsed_record(raw, kind=kind, preset_id=preset_id, scope=scope, evidence=evidence, fps=fps)


def _build_parsed_record(
    raw: Mapping[str, Any],
    *,
    kind: PresetKind,
    preset_id: str,
    scope: PresetScope,
    evidence: PresetEvidence,
    fps: Mapping[str, Any],
) -> PresetRecord | None:
    label, desc = raw.get("label"), raw.get("description")
    created_at, updated_at = raw.get("created_at"), raw.get("updated_at")
    enabled = raw.get("enabled")
    text_ok = all(isinstance(v, str) and v.strip() for v in (label, desc, created_at, updated_at))
    if not text_ok or not isinstance(enabled, bool):
        return None
    tool_configs: dict[str, dict[str, Any]] = {}
    if kind == "param_preset":
        raw_tc = raw.get("tool_configs")
        valid_tc = isinstance(raw_tc, Mapping) and bool(raw_tc) and all(
            isinstance(v, Mapping) and bool(v) for v in raw_tc.values()
        )
        if not valid_tc:
            return None
        tool_configs = {str(k): dict(v) for k, v in raw_tc.items()}
    is_wf = kind == "workflow_template"
    steps = tuple(dict(s) for s in (raw.get("steps") or ()) if isinstance(s, Mapping)) if is_wf else ()
    if is_wf and not steps:
        return None
    edges = tuple(dict(e) for e in (raw.get("edges") or ()) if isinstance(e, Mapping)) if is_wf else ()
    raw_types = tuple(str(x) for x in (raw.get("raw_types") or ())) if is_wf else ()
    slots = tuple(dict(s) for s in (raw.get("slots") or ()) if isinstance(s, Mapping)) if is_wf else ()
    return PresetRecord(
        schema_version=SCHEMA_VERSION, kind=kind, id=preset_id, scope=scope,
        label=str(label).strip(), description=str(desc).strip(), enabled=enabled,
        created_at=str(created_at).strip(), updated_at=str(updated_at).strip(), issued_by="user",
        evidence=evidence, tool_schema_fingerprints={str(k): str(v) for k, v in fps.items()},
        tool_configs=tool_configs, steps=steps, edges=edges, raw_types=raw_types, slots=slots,
    )


def _with_staleness(
    record: PresetRecord,
    *,
    workspace_root: str | Path | None,
    specs: Mapping[str, Any] | None,
) -> PresetRecord:
    stale, reason = evaluate_staleness(record, workspace_root=workspace_root, specs=specs)
    return replace(record, stale=stale, stale_reason=reason)


def _validate_issue_evidence(evidence: Any) -> PresetEvidence:
    if not isinstance(evidence, PresetEvidence) or parse_evidence(evidence.to_dict()) is None:
        raise PresetStoreError(
            "EVIDENCE_NOT_ELIGIBLE",
            "Preset requires structurally valid run-backed evidence.",
            "Extract evidence via extract_autosearch_evidence or extract_workflow_evidence.",
        )
    return evidence


def issue_preset(
    spec: PresetIssueInput,
    *,
    workspace_root: str | Path | None = None,
    specs: Mapping[str, Any] | None = None,
) -> PresetRecord:
    """Validate evidence, sanitize payload, guard against secrets/injection, and persist atomically."""
    if spec.kind not in VALID_KINDS:
        raise PresetStoreError(
            "PRESET_INVALID", f"Unknown preset kind {spec.kind!r}.", "Use 'param_preset' or 'workflow_template'.",
        )
    clean_id = check_id(spec.preset_id)
    label, description = _validate_text_fields(spec.label, spec.description)
    evidence = _validate_issue_evidence(spec.evidence)
    target = resolve_preset_path(spec.scope, clean_id, workspace_root)
    active = _active_specs(workspace_root, specs)
    if spec.kind == "param_preset":
        tool_configs, fingerprints = _sanitize_param_configs(spec.tool_configs, active)
        steps, edges, raw_types, slots = (), (), (), ()
    else:
        tool_configs = {}
        steps, edges, raw_types, slots, fingerprints = _sanitize_workflow_payload(
            spec.tab, clean_id, label, description, active,
        )
    now_iso = utcnow()
    record = PresetRecord(
        schema_version=SCHEMA_VERSION, kind=spec.kind, id=clean_id, scope=spec.scope,
        label=label, description=description, enabled=True, created_at=now_iso, updated_at=now_iso,
        issued_by="user", evidence=evidence, tool_schema_fingerprints=fingerprints,
        tool_configs=tool_configs, steps=steps, edges=edges, raw_types=raw_types, slots=slots,
    )
    payload_text = _dump_yaml(record.to_yaml_dict())
    _scan_serialized_payload(payload_text)
    return _persist_issued_record(target, record, overwrite=spec.overwrite, workspace_root=workspace_root, specs=active)


def _persist_issued_record(
    target: Path,
    record: PresetRecord,
    *,
    overwrite: bool,
    workspace_root: str | Path | None,
    specs: Mapping[str, Any],
) -> PresetRecord:
    target.parent.mkdir(parents=True, exist_ok=True)
    with memory_lock(target):
        existed = os.path.lexists(target)
        if existed and not overwrite:
            raise PresetStoreError(
                "PRESET_EXISTS",
                f"Preset '{record.id}' already exists in {record.scope} scope.",
                "Choose a new id or pass overwrite=True.",
            )
        if existed:
            prev = _parse_yaml_record(target, scope=record.scope)
            if prev is not None:
                record = replace(record, created_at=prev.created_at)
        write_text_atomic(target, _dump_yaml(record.to_yaml_dict()))
    return read_preset(record.id, scope=record.scope, workspace_root=workspace_root, specs=specs)


def _scan_scope(
    scope: PresetScope,
    *,
    workspace_root: str | Path | None,
    active_specs: Mapping[str, Any],
) -> list[PresetRecord]:
    root = _checked_presets_root(scope, workspace_root)
    if not root.is_dir():
        return []
    out: list[PresetRecord] = []
    for child in sorted(root.iterdir()):
        if not child.is_file() or child.suffix != ".yaml":
            continue
        if not PRESET_ID_RE.fullmatch(child.stem):
            _log.warning("Skipping preset file with invalid filename %s", child.name)
            continue
        if not is_within(root, child) or not is_within_nofollow(root, child):
            _log.warning("Skipping path-escaping preset file %s", child.name)
            continue
        rec = _parse_yaml_record(child, scope=scope)
        if rec is not None:
            out.append(_with_staleness(rec, workspace_root=workspace_root, specs=active_specs))
    return out


def _scopes_to_list(scope: str | None, workspace_root: str | Path | None) -> tuple[PresetScope, ...]:
    if scope == "workspace":
        return ("workspace",)
    if scope == "global":
        return ("global",)
    if scope is not None:
        raise PresetStoreError("PRESET_BAD_SCOPE", f"Invalid preset scope {scope!r}.", "Use 'workspace' or 'global'.")
    return ("workspace", "global") if workspace_root else ("global",)


def list_presets(
    *,
    scope: str | None = None,
    kind: str | None = None,
    tool: str | None = None,
    workspace_root: str | Path | None = None,
    specs: Mapping[str, Any] | None = None,
    active_only: bool = False,
) -> list[PresetRecord]:
    """List presets sorted strictly by workspace > global, updated_at desc, id asc."""
    if kind is not None and kind not in VALID_KINDS:
        raise PresetStoreError(
            "PRESET_INVALID", f"Invalid preset kind {kind!r}.", "Use 'param_preset' or 'workflow_template'.",
        )
    active = _active_specs(workspace_root, specs)
    records: list[PresetRecord] = []
    for sc in _scopes_to_list(scope, workspace_root):
        records.extend(_scan_scope(sc, workspace_root=workspace_root, active_specs=active))
    if kind is not None:
        records = [r for r in records if r.kind == kind]
    if tool is not None:
        records = [r for r in records if tool in r.tools_used()]
    if active_only:
        records = [r for r in records if r.enabled and not r.stale]
    records.sort(key=lambda r: r.id)
    records.sort(key=lambda r: r.updated_at, reverse=True)
    records.sort(key=lambda r: 0 if r.scope == "workspace" else 1)
    return records


def _read_from_scope(
    scope: PresetScope,
    preset_id: str,
    *,
    workspace_root: str | Path | None,
    specs: Mapping[str, Any] | None,
) -> PresetRecord | None:
    target = resolve_preset_path(scope, preset_id, workspace_root)
    if not target.exists():
        return None
    rec = _parse_yaml_record(target, scope=scope)
    if rec is None:
        raise PresetStoreError(
            "PRESET_INVALID",
            f"Preset '{preset_id}' in {scope} scope is corrupted.",
            "Remove or re-issue the preset from settings.",
        )
    return _with_staleness(rec, workspace_root=workspace_root, specs=specs)


def read_preset(
    preset_id: str,
    *,
    scope: str | None = None,
    workspace_root: str | Path | None = None,
    specs: Mapping[str, Any] | None = None,
) -> PresetRecord:
    """Read one preset by id; resolves workspace > global when scope is omitted."""
    clean_id = check_id(preset_id)
    for sc in _scopes_to_list(scope, workspace_root):
        rec = _read_from_scope(sc, clean_id, workspace_root=workspace_root, specs=specs)
        if rec is not None:
            return rec
    raise PresetStoreError(
        "PRESET_NOT_FOUND",
        f"Preset '{clean_id}' was not found.",
        "List available presets or verify the scope and id.",
    )


def _require_explicit_scope(scope: str | None) -> PresetScope:
    if not isinstance(scope, str) or not scope.strip():
        raise PresetStoreError(
            "SCOPE_REQUIRED",
            "An explicit scope ('workspace' or 'global') is required for this operation.",
            "Pass scope='workspace' or scope='global'.",
        )
    if scope == "workspace":
        return "workspace"
    if scope == "global":
        return "global"
    raise PresetStoreError("PRESET_BAD_SCOPE", f"Invalid preset scope {scope!r}.", "Use 'workspace' or 'global'.")


def set_enabled(
    scope: str | None,
    preset_id: str,
    enabled: bool,
    *,
    workspace_root: str | Path | None = None,
    specs: Mapping[str, Any] | None = None,
) -> PresetRecord:
    """Enable or disable a preset in an explicit scope."""
    explicit_scope = _require_explicit_scope(scope)
    if not isinstance(enabled, bool):
        raise PresetStoreError("PRESET_INVALID", "enabled must be a boolean.", "Pass True or False.")
    clean_id = check_id(preset_id)
    target = resolve_preset_path(explicit_scope, clean_id, workspace_root)
    if not target.parent.exists():
        raise PresetStoreError(
            "PRESET_NOT_FOUND", f"Preset '{clean_id}' not found in {explicit_scope} scope.", "Check id.",
        )
    with memory_lock(target):
        if not target.exists():
            raise PresetStoreError(
                "PRESET_NOT_FOUND", f"Preset '{clean_id}' not found in {explicit_scope} scope.", "Check id.",
            )
        existing = _parse_yaml_record(target, scope=explicit_scope)
        if existing is None:
            raise PresetStoreError("PRESET_INVALID", f"Preset '{clean_id}' is corrupted.", "Delete and re-issue it.")
        updated = replace(existing, enabled=enabled, updated_at=utcnow())
        write_text_atomic(target, _dump_yaml(updated.to_yaml_dict()))
    return read_preset(clean_id, scope=explicit_scope, workspace_root=workspace_root, specs=specs)


def delete_preset(
    scope: str | None,
    preset_id: str,
    *,
    workspace_root: str | Path | None = None,
) -> None:
    """Permanently delete a preset from an explicit scope."""
    explicit_scope = _require_explicit_scope(scope)
    clean_id = check_id(preset_id)
    target = resolve_preset_path(explicit_scope, clean_id, workspace_root)
    if not target.parent.exists():
        raise PresetStoreError(
            "PRESET_NOT_FOUND", f"Preset '{clean_id}' not found in {explicit_scope} scope.", "Nothing to delete.",
        )
    with memory_lock(target):
        if not target.exists():
            raise PresetStoreError(
                "PRESET_NOT_FOUND", f"Preset '{clean_id}' not found in {explicit_scope} scope.", "Nothing to delete.",
            )
        target.unlink()


def read_active_template(preset_id: str, scope: str, workspace_root: Any, specs: Any) -> PresetRecord | None:
    """The enabled, non-stale workflow template under ``preset_id`` in ``scope``, else None."""
    try:
        rec = read_preset(preset_id, scope=scope, workspace_root=workspace_root, specs=specs)
    except PresetStoreError:
        return None
    return rec if rec.kind == "workflow_template" and rec.enabled and not rec.stale else None


__all__ = [
    "DESCRIPTION_MAX_CHARS",
    "LABEL_MAX_CHARS",
    "PRESET_ID_RE",
    "PresetIssueInput",
    "PresetKind",
    "PresetRecord",
    "PresetScope",
    "PresetStoreError",
    "SCHEMA_VERSION",
    "VALID_KINDS",
    "VALID_SCOPES",
    "check_id",
    "delete_preset",
    "evaluate_staleness",
    "issue_preset",
    "list_presets",
    "presets_dir",
    "read_preset",
    "resolve_preset_path",
    "set_enabled",
    "tool_schema_fingerprint",
]

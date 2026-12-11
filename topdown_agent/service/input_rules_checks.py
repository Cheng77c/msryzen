"""Content precheckers, slot/group introspection and refusal helpers for declarative input rules.

Split from ``service/input_rules.py`` so runtime validation, the indirect-file rules
and load-time semantic validation share one rule context without import cycles.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import beneath_read, hookkit, message_templates
from .models import InputError, ParamError
from .packs.schema_common import is_validate_only_slot

#: Runtime content precheckers referenced by ``inputs[].checks``.
CONTENT_CHECKS: dict[str, str] = {
    "fasta.header": "FASTA file header contains a '>' sequence marker",
    "fasta.has_decoys": "FASTA file contains at least one decoy header matching prefix",
    "fasta.no_decoys": "FASTA file contains no decoy headers",
    "pepxml.closed": "pepXML file ends with a closing </msms_pipeline_analysis> tag",
    "msalign.ion_blocks": "msalign file contains BEGIN IONS / END IONS blocks",
    "xml.header": "XML file header contains '<?xml'",
    "ptm.table": "modification table file conforms to 5-column PTM format (respects named_values)",
    "mzml.ion_mobility": "mzML spectra carry ion mobility (non-mzML or spectrum-less heads pass)",
    "head.contains_any": "file head contains at least one declared marker string",
}

SLOT_RULE_KEYS = frozenset({
    "count",
    "exists",
    "allow_empty",
    "distinct_parents",
    "sibling_dir",
    "unique_basenames",
    "required_when",
    "name_contains",
    "names",
    "exclude_names",
    "match_all",
    "case_sensitive",
    "match_extensions",
    "label",
    "requires_param",
})

MSALIGN_PREFLIGHT_MAX_BYTES: int = 8 << 20
_MSALIGN_MAX_LINE_BYTES: int = 65536
HEAD_CONTAINS_DEFAULT_BYTES: int = beneath_read.DEFAULT_HEAD_BYTES
HEAD_CONTAINS_MAX_BYTES: int = beneath_read.MAX_HEAD_BYTES
_FILES_SHOWN: int = 5
_UNSAFE_HEAD_PATH_MSG = beneath_read.UNSAFE_PATH_MSG


@dataclass(frozen=True, slots=True)
class RuleCtx:
    """Everything one validation pass needs to evaluate and word a refusal."""
    tool: str
    step: str
    meta: Mapping[str, Any]
    all_inputs: tuple[Path, ...]
    bound: Mapping[str, tuple[Path, ...]]
    params: Mapping[str, Any]
    param_decls: Mapping[str, Mapping[str, Any]]


def format_rule_message(step_id: str, rule_id: str, body: str) -> str:
    """Wrap a declarative rule refusal with the standard step and rule prefix."""
    return f"step '{step_id}' [{rule_id}]: {body}"


def render(template: str | None, default_body: str, values: Mapping[str, Any]) -> str:
    """Render a declared message template, or fall back to the built-in wording."""
    if not template:
        return default_body
    return message_templates.render_template(template, values)


def _rule_label(cfg: Mapping[str, Any] | None, fallback: str) -> str:
    if isinstance(cfg, Mapping):
        custom = cfg.get("rule_id") or cfg.get("id") or cfg.get("code")
        if isinstance(custom, str) and custom.strip():
            return custom.strip()
    return fallback


def raise_rule(
    ctx: RuleCtx,
    cfg: Mapping[str, Any] | None,
    default_rule: str,
    body: str,
    *,
    default_error: str = "input",
) -> None:
    """Raise the declared error class with the standard prefix around ``body``."""
    err_kind = str((cfg.get("error_type") if isinstance(cfg, Mapping) else None) or default_error)
    exc_cls = ParamError if err_kind == "param" else InputError
    raise exc_cls(format_rule_message(ctx.step, _rule_label(cfg, default_rule), body))


def few_names(names: list[str]) -> str:
    """Comma-join the first names and count the rest, so long batches stay readable."""
    shown = ", ".join(names[:_FILES_SHOWN])
    extra = len(names) - _FILES_SHOWN
    return shown + (f" and {extra} more" if extra > 0 else "")


def check_id(entry: Any) -> str:
    """Extract the check id from either a bare string or mapping entry."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        return str(entry.get("id") or "")
    return ""


def slot_has_runtime_rules(slot: Mapping[str, Any]) -> bool:
    """True when ``slot`` declares pack-native runtime matching or validation rules."""
    if is_validate_only_slot(slot) or any(k in slot for k in SLOT_RULE_KEYS):
        return True
    return any(check_id(c) in CONTENT_CHECKS for c in (slot.get("checks") or ()))


def meta_has_input_rules(meta: Mapping[str, Any]) -> bool:
    """True when a pack ``meta.yml`` mapping declares pack-native input rules."""
    if isinstance(meta.get("input_rules"), Mapping) and meta["input_rules"]:
        return True
    return any(isinstance(s, Mapping) and slot_has_runtime_rules(s) for s in (meta.get("inputs") or ()))


def slot_param_name(slot: Mapping[str, Any]) -> str | None:
    """Return the bound parameter name when ``slot`` uses ``as_param: param:*``."""
    raw = slot.get("as_param") or slot.get("as")
    if isinstance(raw, str) and raw.startswith("param:"):
        return raw.split(":", 1)[1].strip() or None
    return None


def non_param_slots(meta: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Return all positional (non-param-backed) input slot mappings declared in ``meta``."""
    return tuple(
        s for s in (meta.get("inputs") or ())
        if isinstance(s, Mapping) and isinstance(s.get("role"), str) and slot_param_name(s) is None
    )


def _slot_group_of(slots: tuple[Mapping[str, Any], ...]) -> dict[str, str]:
    roles = {str(s["role"]) for s in slots}
    group: dict[str, str] = {}
    for slot in slots:
        role = str(slot["role"])
        stype = str(slot.get("type") or "")
        suffix = f"_{stype}" if stype else ""
        base = role[: -len(suffix)] if suffix and role.endswith(suffix) else None
        group[role] = base if base in roles else role
    return group


def slot_group_members(slots: tuple[Mapping[str, Any], ...], group_name: str) -> tuple[str, ...]:
    """Resolve a group name to all matching non-param slot roles."""
    group_of = _slot_group_of(slots)
    return tuple(
        str(s["role"])
        for s in slots
        if group_of.get(str(s["role"])) == group_name
        or str(s["role"]) == group_name
        or str(s["role"]).startswith(f"{group_name}_")
    )


def count_requires_nonzero(count_cfg: Any) -> bool:
    """True when a ``count`` block demands at least one match (``exact`` or ``min`` >= 1)."""
    if not isinstance(count_cfg, Mapping):
        return False
    exact, min_n = count_cfg.get("exact"), count_cfg.get("min")
    return (exact is not None and int(exact) >= 1) or (min_n is not None and int(min_n) >= 1)


def group_entry_bases(slots: tuple[Mapping[str, Any], ...], entry: Mapping[str, Any]) -> tuple[str, ...]:
    """Input-group bases an ``input_rules.groups`` entry spans, in slot order."""
    if isinstance(entry.get("group"), str):
        return (str(entry["group"]),)
    group_of = _slot_group_of(slots)
    roles = entry.get("roles") if isinstance(entry.get("roles"), list) else ()
    return tuple(dict.fromkeys(group_of.get(str(r), str(r)) for r in roles))


def input_rules_required_bases(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """Bases made unconditionally required by single-group ``input_rules.groups`` entries."""
    top = meta.get("input_rules")
    groups = top.get("groups") if isinstance(top, Mapping) else None
    slots = non_param_slots(meta)
    projected_slots = tuple(s for s in slots if not is_validate_only_slot(s))
    names: list[str] = []
    for entry in groups if isinstance(groups, list) else ():
        if not isinstance(entry, Mapping) or entry.get("when") or not count_requires_nonzero(entry.get("count")):
            continue
        bases = group_entry_bases(slots, entry)
        if len(bases) == 1 and slot_group_members(projected_slots, bases[0]):
            names.append(bases[0])
    return tuple(dict.fromkeys(names))


def declared_required_groups(spec: Any) -> tuple[str, ...]:
    """Input groups a tool cannot run without, for binding and graph rules.

    Packs with input rules state this only in ``input_rules.groups``; other tools
    keep their ``required_groups`` list.
    """
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None)
    if isinstance(meta, Mapping) and meta_has_input_rules(meta):
        return input_rules_required_bases(meta)
    return tuple(getattr(spec, "required_groups", ()) or ())


def _ctx_workspace_root(ctx: Any) -> str | os.PathLike[str] | None:
    params = getattr(ctx, "params", None)
    return params.get("_workspace_root") if isinstance(params, Mapping) else None


def _unreadable_failure(
    path: Path,
    err: str | None,
    ctx: Any,
    extra: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    vals: dict[str, Any] = {"path": str(path), "name": path.name, "tool": ctx.tool, "step": ctx.step}
    if extra:
        vals.update(extra)
    vals["_force_body"] = True
    return f"cannot inspect '{path.name}': {err or 'unreadable file'}", vals


def head_has_marker(
    path: Path,
    marker: str,
    head_bytes: int = 4096,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Bounded no-follow head read checking whether ``marker`` appears in the first ``head_bytes``."""
    ws = hookkit.active_workspace_root() if workspace_root is None else workspace_root
    head, err = beneath_read.read_regular_head_bytes(
        path, head_bytes, workspace_root=ws, max_limit=HEAD_CONTAINS_MAX_BYTES,
    )
    return head is not None and err is None and marker in head.decode("utf-8", errors="replace")


def head_contains_any_bytes(
    path: Path,
    markers: tuple[str, ...],
    max_bytes: int = HEAD_CONTAINS_DEFAULT_BYTES,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Bounded, binary-safe head read checking whether any UTF-8 marker appears in the leading bytes."""
    needles = tuple(m.encode("utf-8") for m in markers if m)
    if not needles:
        return False
    head, err = beneath_read.read_regular_head_bytes(
        path, max_bytes, workspace_root=workspace_root, max_limit=HEAD_CONTAINS_MAX_BYTES,
    )
    return head is not None and err is None and any(needle in head for needle in needles)


def _count_ion_blocks(fh: Any, target: int, max_bytes: int, max_line_bytes: int) -> bool:
    count, in_block, read_bytes, skip_rest = 0, False, 0, False
    while read_bytes < max_bytes:
        chunk_limit = min(max_line_bytes, max_bytes - read_bytes)
        raw = fh.readline(chunk_limit)
        if not raw:
            break
        read_bytes += len(raw)
        ended = raw.endswith(b"\n")
        if skip_rest:
            skip_rest = not ended
            continue
        if not ended and len(raw) == chunk_limit:
            skip_rest = True
            continue
        line = raw.rstrip(b"\r\n")
        if line == b"BEGIN IONS":
            in_block = True
        elif in_block and line == b"END IONS":
            in_block = False
            count += 1
            if count >= target:
                return True
    return count > 0


def msalign_has_ion_blocks(
    path: Path,
    sample_size: int = 10,
    *,
    max_bytes: int = MSALIGN_PREFLIGHT_MAX_BYTES,
    max_line_bytes: int = _MSALIGN_MAX_LINE_BYTES,
    workspace_root: str | os.PathLike[str] | None = None,
) -> bool:
    """True when the leading ``max_bytes`` of ``path`` contain paired ion blocks."""
    ws = hookkit.active_workspace_root() if workspace_root is None else workspace_root
    fd, _err = beneath_read.open_regular_fd(path, workspace_root=ws)
    if fd is None:
        return False
    try:
        with os.fdopen(fd, "rb") as fh:
            return _count_ion_blocks(fh, max(sample_size, 1), max(max_bytes, 1), max(max_line_bytes, 1))
    except OSError:
        return False


def _precheck_fasta_header(path: Path, cfg: Mapping[str, Any], ctx: Any) -> tuple[str, dict[str, Any]] | None:
    head, err = beneath_read.read_regular_head_bytes(
        path,
        int(cfg.get("head_bytes") or 4096),
        workspace_root=_ctx_workspace_root(ctx),
        max_limit=HEAD_CONTAINS_MAX_BYTES,
    )
    if err is not None or head is None:
        return _unreadable_failure(path, err, ctx)
    if ">" in head.decode("utf-8", errors="replace"):
        return None
    return (
        f"FASTA input does not look like FASTA: {path.name}",
        {"path": str(path), "name": path.name, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_fasta_has_decoys(
    path: Path, cfg: Mapping[str, Any], ctx: Any,
) -> tuple[str, dict[str, Any]] | None:
    prefix_param = cfg.get("prefix_param")
    default_prefix = str(cfg.get("prefix") or "rev_")
    prefix = str(ctx.params.get(str(prefix_param)) or default_prefix) if prefix_param else default_prefix
    fd, err = beneath_read.open_regular_fd(path, workspace_root=_ctx_workspace_root(ctx))
    if fd is None:
        return _unreadable_failure(path, err, ctx, {"prefix": prefix})
    try:
        with os.fdopen(fd, "rb") as fh:
            has_decoys = hookkit.fasta_has_decoys_stream(fh, prefix)
    except OSError:
        return _unreadable_failure(path, beneath_read.READ_ERROR_MSG, ctx, {"prefix": prefix})
    if has_decoys:
        return None
    return (
        f"FASTA '{path.name}' has no decoy sequences matching prefix {prefix!r}",
        {"path": str(path), "name": path.name, "prefix": prefix, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_fasta_no_decoys(path: Path, cfg: Mapping[str, Any], ctx: Any) -> tuple[str, dict[str, Any]] | None:
    del cfg
    fd, err, kind, _eno = beneath_read.open_regular_fd_ex(path, workspace_root=_ctx_workspace_root(ctx))
    if kind in ("unsafe", "non_regular"):
        return _unreadable_failure(path, err, ctx)
    if fd is None:
        return None
    try:
        with os.fdopen(fd, "rb") as fh:
            summary = hookkit.inspect_fasta_decoys_stream(fh, os.fstat(fh.fileno()).st_size)
    except OSError:
        return None
    if summary is None or summary.decoys == 0:
        return None
    prefixes = "、".join(summary.prefixes)
    ratio = f"{summary.decoys:,}/{summary.total:,}, {summary.ratio * 100:.1f}%"
    return (
        f"FASTA '{path.name}' already contains decoy sequences (prefix {prefixes}, {ratio})",
        {
            "path": str(path),
            "name": path.name,
            "prefixes": prefixes,
            "decoys": summary.decoys,
            "total": summary.total,
            "ratio": ratio,
            "tool": ctx.tool,
            "step": ctx.step,
        },
    )


def _precheck_pepxml_closed(path: Path, cfg: Mapping[str, Any], ctx: Any) -> tuple[str, dict[str, Any]] | None:
    del cfg
    fd, err = beneath_read.open_regular_fd(path, workspace_root=_ctx_workspace_root(ctx))
    if fd is None:
        return _unreadable_failure(path, err, ctx)
    from .specs import _pepxml_closed_stream

    try:
        with os.fdopen(fd, "rb") as fh:
            closed = _pepxml_closed_stream(fh)
    except OSError:
        return _unreadable_failure(path, beneath_read.READ_ERROR_MSG, ctx)
    if closed:
        return None
    return (
        f"pepXML missing closing tag </msms_pipeline_analysis> (empty or truncated input): {path}",
        {"path": str(path), "name": path.name, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_msalign_ion_blocks(
    path: Path, cfg: Mapping[str, Any], ctx: Any,
) -> tuple[str, dict[str, Any]] | None:
    sample_param = cfg.get("sample_param")
    sample_size = int(cfg.get("sample_size") or 10)
    if sample_param and ctx.params.get(str(sample_param)) is not None:
        sample_size = int(ctx.params[str(sample_param)])
    fd, err = beneath_read.open_regular_fd(path, workspace_root=_ctx_workspace_root(ctx))
    if fd is None:
        return _unreadable_failure(path, err, ctx, {"sample_size": sample_size})
    try:
        with os.fdopen(fd, "rb") as fh:
            has_blocks = _count_ion_blocks(
                fh, max(sample_size, 1), MSALIGN_PREFLIGHT_MAX_BYTES, _MSALIGN_MAX_LINE_BYTES,
            )
    except OSError:
        return _unreadable_failure(path, beneath_read.READ_ERROR_MSG, ctx, {"sample_size": sample_size})
    if has_blocks:
        return None
    return (
        "msalign file does not contain any BEGIN IONS / END IONS blocks",
        {"path": str(path), "name": path.name, "sample_size": sample_size, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_xml_header(path: Path, cfg: Mapping[str, Any], ctx: Any) -> tuple[str, dict[str, Any]] | None:
    marker = str(cfg.get("prefix") or "<?xml")
    head, err = beneath_read.read_regular_head_bytes(
        path,
        int(cfg.get("head_bytes") or 4096),
        workspace_root=_ctx_workspace_root(ctx),
        max_limit=HEAD_CONTAINS_MAX_BYTES,
    )
    if err is not None or head is None:
        return _unreadable_failure(path, err, ctx, {"prefix": marker})
    if marker in head.decode("utf-8", errors="replace"):
        return None
    return (
        f"XML header missing in {path.name}",
        {"path": str(path), "name": path.name, "prefix": marker, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_ptm_table(path: Path, cfg: Mapping[str, Any], ctx: Any) -> tuple[str, dict[str, Any]] | None:
    named = set(cfg.get("named_values") or ())
    if str(path) in named or path.name in named:
        return None
    fd, err = beneath_read.open_regular_fd(path, workspace_root=_ctx_workspace_root(ctx))
    if fd is None:
        return _unreadable_failure(path, err, ctx)
    from . import resource_check

    try:
        with os.fdopen(fd, "rb") as fh:
            blocking = [f for f in resource_check.check_ptm_stream(path, fh) if f.blocking]
    except OSError:
        return _unreadable_failure(path, beneath_read.READ_ERROR_MSG, ctx)
    if not blocking:
        return None
    return (
        blocking[0].message,
        {"path": str(path), "name": path.name, "detail": blocking[0].message, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_mzml_ion_mobility(
    path: Path, cfg: Mapping[str, Any], ctx: Any,
) -> tuple[str, dict[str, Any]] | None:
    del cfg
    if path.suffix.lower() != ".mzml":
        return None
    fd, err = beneath_read.open_regular_fd(path, workspace_root=_ctx_workspace_root(ctx))
    if fd is None:
        return _unreadable_failure(path, err, ctx)
    try:
        with os.fdopen(fd, "rb") as fh:
            verdict = hookkit.mzml_ion_mobility_stream(fh)
    except OSError:
        return _unreadable_failure(path, beneath_read.READ_ERROR_MSG, ctx)
    if verdict is not False:
        return None
    return (
        f"mzML carries no ion mobility in its first spectra: {path.name}",
        {"path": str(path), "name": path.name, "tool": ctx.tool, "step": ctx.step},
    )


def _precheck_head_contains_any(
    path: Path, cfg: Mapping[str, Any], ctx: Any,
) -> tuple[str, dict[str, Any]] | None:
    markers = tuple(str(m) for m in (cfg.get("markers") or ()) if isinstance(m, str) and m)
    max_bytes = int(cfg.get("max_bytes") or HEAD_CONTAINS_DEFAULT_BYTES)
    head, err = beneath_read.read_regular_head_bytes(
        path, max_bytes, workspace_root=_ctx_workspace_root(ctx), max_limit=HEAD_CONTAINS_MAX_BYTES,
    )
    joined = ", ".join(markers)
    base_vals: dict[str, Any] = {
        "path": str(path), "name": path.name, "markers": joined, "tool": ctx.tool, "step": ctx.step,
    }
    if err is not None or head is None:
        return _unreadable_failure(path, err, ctx, {"markers": joined})
    if any(m.encode("utf-8") in head for m in markers):
        return None
    return f"{path.name} does not contain any expected header marker ({joined})", base_vals


PrecheckFn = Callable[[Path, Mapping[str, Any], Any], tuple[str, dict[str, Any]] | None]
PRECHECK_REGISTRY: dict[str, PrecheckFn] = {
    "fasta.header": _precheck_fasta_header,
    "fasta.has_decoys": _precheck_fasta_has_decoys,
    "fasta.no_decoys": _precheck_fasta_no_decoys,
    "pepxml.closed": _precheck_pepxml_closed,
    "msalign.ion_blocks": _precheck_msalign_ion_blocks,
    "xml.header": _precheck_xml_header,
    "ptm.table": _precheck_ptm_table,
    "mzml.ion_mobility": _precheck_mzml_ion_mobility,
    "head.contains_any": _precheck_head_contains_any,
}

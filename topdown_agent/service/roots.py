"""[roots] configuration, reference resolution, and environment tool-availability summary."""
from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.config import settings

UNCONFIGURED = "未配置"


def _anchor_path(raw: str) -> str:
    text = raw.strip()
    if not text or Path(text).is_absolute():
        return text
    repo_root = Path(__file__).resolve().parents[2]
    return str(repo_root / text)


def parse_roots_table(data: Mapping[str, Any]) -> dict[str, str]:
    """Extract normalized ``[roots]`` string entries from parsed TOML data."""
    raw = data.get("roots")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, str] = {}
    for key, val in raw.items():
        if isinstance(key, str) and isinstance(val, str) and key.strip() and val.strip():
            out[key.strip()] = _anchor_path(val)
    return out


def configured_roots(roots: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return active ``{root_name: base_dir}`` mapping from explicit dict or effective TOML."""
    if roots is not None:
        return {
            str(k).strip(): str(v).strip()
            for k, v in roots.items()
            if str(k).strip() and str(v).strip()
        }
    from . import limits

    cfg_path = limits.discover_config_path()
    if cfg_path is None or not cfg_path.is_file():
        return {}
    try:
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return parse_roots_table(data)


def resolve_ref(root_name: str, rel_path: str, roots: Mapping[str, str] | None = None) -> str | None:
    """Resolve ``{root, path}`` against configured roots, returning None if unconfigured."""
    mapping = configured_roots(roots)
    base = mapping.get(root_name, "").strip()
    if not base:
        return None
    rel = rel_path.lstrip("/\\")
    return str(Path(base) / rel) if rel else base


def resolve_ref_or_placeholder(
    root_name: str, rel_path: str, roots: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``{root, path}`` or return ``UNCONFIGURED`` when its root is missing."""
    return resolve_ref(root_name, rel_path, roots) or UNCONFIGURED


def check_tool_roots(spec: Any, roots: Mapping[str, str] | None = None) -> str | None:
    """Return an unavailability reason when a spec's required root or resource is missing."""
    mapping = configured_roots(roots)
    binary_under = getattr(spec, "binary_under", None)
    if binary_under is not None:
        root_name, _ = binary_under
        if not mapping.get(root_name, "").strip():
            return f"root {root_name} not configured"
    for root_name, rel_path in getattr(spec, "requires_resources", ()) or ():
        base = mapping.get(root_name, "").strip()
        if not base:
            return f"root {root_name} not configured"
        full = Path(base) / rel_path.lstrip("/\\")
        if not full.exists():
            return f"missing resource {full}"
    return None


def resolve_resource_params(spec: Any, roots: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return resolved ``{param_name: value_or_UNCONFIGURED}`` defaults for resource params."""
    mapping = configured_roots(roots)
    res_params = getattr(spec, "resource_params", None) or {}
    return {
        name: resolve_ref_or_placeholder(root_name, rel_path, mapping)
        for name, (root_name, rel_path) in res_params.items()
    }


def apply_roots_to_schema(
    spec: Any, param_schema: dict[str, Any], roots: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return ``param_schema`` with resource parameter defaults evaluated against ``roots``."""
    resolved = resolve_resource_params(spec, roots)
    if not resolved:
        return param_schema
    props = param_schema.get("properties") or {}
    updated_props = {
        k: ({**v, "default": resolved[k]} if k in resolved and isinstance(v, dict) else v)
        for k, v in props.items()
    }
    return {**param_schema, "properties": updated_props}


def known_roots(specs: Mapping[str, Any] | None = None, extra: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Deterministic tuple of root names declared by builtin specs plus any configured roots."""
    if specs is None:
        from .specs import TOOL_SPECS
        specs = TOOL_SPECS
    seen: dict[str, None] = {}
    for sp in specs.values():
        under = getattr(sp, "binary_under", None)
        if under:
            seen.setdefault(under[0], None)
        for root_name, _ in getattr(sp, "requires_resources", ()) or ():
            seen.setdefault(root_name, None)
        for root_name, _ in (getattr(sp, "resource_params", None) or {}).values():
            seen.setdefault(root_name, None)
    for k in extra or ():
        seen.setdefault(str(k), None)
    return tuple(seen)


def resolve_root_supply(
    spec: Any,
    roots: Mapping[str, str],
    *,
    cfg_launcher: str | None,
    detected: Any,
    handlers: tuple[Any, Any, Any],
    cut_bundle: bool,
) -> tuple[bool, Any]:
    """Handle root-bound binary/resource checks cleanly for ``tool_supply._resolve``.

    Returns ``(handled, Supply_or_None)``.
    """
    from .tool_supply import MISSING, Supply

    find_fn, shipped_fn, customer_fn = handlers

    name = spec.name
    under = getattr(spec, "binary_under", None)
    if under is not None:
        if resolved_root := resolve_ref(under[0], under[1], roots):
            res_prob = check_tool_roots(spec, roots)
            if (shipped := find_fn(resolved_root)) is not None and res_prob is None:
                return True, shipped_fn("configured", resolved_root, shipped)
            if detected is not None and res_prob is None:
                return True, customer_fn("installed", detected["path"], detected)
            return True, Supply(
                name, MISSING, resolved_root, cfg_launcher,
                res_prob or f"程序不存在：{resolved_root}",
            )
        if not cut_bundle:
            if detected is not None:
                return True, customer_fn("installed", detected["path"], detected)
            return True, Supply(name, MISSING, UNCONFIGURED, cfg_launcher, f"root {under[0]} not configured")
    elif getattr(spec, "requires_resources", ()) and not cut_bundle:
        if res_prob := check_tool_roots(spec, roots):
            return True, Supply(name, MISSING, UNCONFIGURED, cfg_launcher, res_prob)
    return False, None


def summarize_environment(service: Any | None = None) -> dict[str, Any]:
    """Shared environment summary for ``preflight`` and ``/system/startup-warnings``."""
    from . import limits, tool_status
    from .service import ToolService
    from .specs import TOOL_SPECS

    cfg_path = limits.discover_config_path()
    if service is not None:
        svc = service
    elif cfg_path is not None:
        try:
            svc = ToolService.from_config_file(cfg_path)
        except (OSError, ValueError):
            svc = ToolService()
    else:
        svc = ToolService()
    sha12 = None
    if cfg_path is not None and cfg_path.is_file():
        try:
            sha12 = hashlib.sha256(cfg_path.read_bytes()).hexdigest()[:12]
        except OSError:
            sha12 = None
    source = "env" if settings.is_env_tool_service_config(cfg_path) else "default"
    roots_map = configured_roots(svc.config.roots)
    root_entries = {
        name: {
            "value": roots_map.get(name),
            "source": "toml" if roots_map.get(name) else "default",
        }
        for name in known_roots(TOOL_SPECS, roots_map)
    }
    available = 0
    unavailable: list[dict[str, str]] = []
    for name in sorted(TOOL_SPECS):
        st = tool_status.status(TOOL_SPECS[name], svc)
        if st.available:
            available += 1
        else:
            unavailable.append({"tool": name, "reason": st.reason or "unavailable"})
    return {
        "config_path": str(cfg_path) if cfg_path is not None else None,
        "config_sha12": sha12,
        "config_source": source,
        "roots": root_entries,
        "available": available,
        "total": len(TOOL_SPECS),
        "unavailable": unavailable,
    }

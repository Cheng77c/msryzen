"""Loader for versioned suite packs under packs/<suite>/<version>/."""
from __future__ import annotations

import copy
import dataclasses
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from topdown_agent import platform_layer, yaml_fast

from .. import graph_rules
from .. import toolpacks as _tp
from ..toolpacks import ToolpackError
from . import builder, schema, schema_checks, schema_tuning
from .builder import ORIGINS, VALUE_TYPES, Origin
from .schema import (
    FAMILIES_FILENAME,
    META_FILENAME,
    SUITE_FILENAME,
    TUNING_FILENAME,
    FamilyEntry,
    PackMeta,
)

PACKS_DIR = Path(__file__).resolve().parents[3] / "packs"
FAMILIES_PATH = PACKS_DIR / "_formats" / FAMILIES_FILENAME


@lru_cache(maxsize=16)
def _load_families_cached(resolved: Path, mtime_ns: int, size: int) -> tuple[tuple[str, FamilyEntry], ...]:
    del mtime_ns, size
    data = _read_yaml_mapping(resolved, FAMILIES_FILENAME)
    errors = [f"{resolved}: {msg}" for msg in schema.families_problems(data)]
    if errors:
        _tp._raise_collected_toolpack_errors(errors)
    entries = tuple(
        (str(row["key"]), FamilyEntry(key=str(row["key"]), label_zh=str(row["label_zh"]), order=int(row["order"])))
        for row in data["families"]
    )
    return entries


def load_families(path: Path | None = None) -> dict[str, FamilyEntry]:
    """Load and validate the controlled family vocabulary from ``packs/_formats/families.yml``."""
    target = Path(path) if path is not None else FAMILIES_PATH
    if not target.is_file():
        raise ToolpackError(f"{target}: missing {FAMILIES_FILENAME}")
    resolved = target.resolve()
    st = resolved.stat()
    return dict(_load_families_cached(resolved, st.st_mtime_ns, st.st_size))


def host_platform() -> str:
    """Conda-style platform identifier for the current host OS."""
    return "win-64" if platform_layer.IS_WINDOWS else "linux-64"


def _read_yaml_mapping(path: Path, filename: str) -> dict[str, Any]:
    if not path.is_file():
        raise ToolpackError(f"{path.parent}: no {filename}")
    try:
        data = yaml_fast.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ToolpackError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolpackError(f"{path}: {filename} must be a mapping, got {type(data).__name__}")
    return data


def _reject_tool_hooks_file(tool_dir: Path, origin: str) -> None:
    hooks_path = tool_dir / "hooks.py"
    if hooks_path.exists() or hooks_path.is_symlink():
        raise ToolpackError(
            f"{tool_dir}: a {origin} pack must not contain hooks.py: "
            "Python hooks have been removed; migrate execution to run: (command/config/steps/wrapper), "
            "input_rules, param_rules, and checks",
        )


def _reject_hooks_files(suite_dir: Path, origin: str) -> None:
    tools_root = suite_dir / "tools"
    if not tools_root.is_dir():
        return
    for name in sorted(os.listdir(tools_root)):
        tdir = tools_root / name
        if tdir.is_dir():
            _reject_tool_hooks_file(tdir, origin)


def iter_suite_dirs(packs_dir: Path | None = None) -> list[Path]:
    """Return sorted ``packs/<suite>/<version>`` directories containing a ``suite.yml``."""
    root = Path(packs_dir) if packs_dir is not None else PACKS_DIR
    if not root.is_dir():
        return []
    out: list[Path] = []
    for suite_root in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        for ver_dir in sorted(p for p in suite_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            if (ver_dir / SUITE_FILENAME).is_file():
                out.append(ver_dir)
    return out


_OVERRIDE_SECTIONS: frozenset[str] = frozenset({"binary", "run", "resources", "exit"})
_PLATFORM_HINT_KEYS: frozenset[str] = frozenset({"quoting", "path_style"})
_FORBIDDEN_OVERRIDE_KEYS: frozenset[str] = frozenset({"id", "version", "inputs", "outputs"})


def _families_path_for(packs_root: Path | None, suite_dir: Path | None = None) -> Path:
    if packs_root is not None:
        root = Path(packs_root)
        if (root / "_formats").is_dir():
            return root / "_formats" / FAMILIES_FILENAME
    elif suite_dir is not None and len(suite_dir.parents) >= 2:
        parent_root = suite_dir.parents[1]
        if (parent_root / "_formats").is_dir():
            return parent_root / "_formats" / FAMILIES_FILENAME
    return FAMILIES_PATH


@dataclass(frozen=True, slots=True)
class _SuiteLoadContext:
    suite_dir: Path
    suite_data: Mapping[str, Any]
    origin: Origin
    strict: bool
    platform: str
    packs_root: Path | None
    known_families: frozenset[str] | None
    known_tools: frozenset[str] | None = None


def _merge_one_level(
    base_map: Mapping[str, Any],
    ovr_map: Mapping[str, Any],
    path: str,
) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base_map))
    for sub_k, sub_v in ovr_map.items():
        if sub_k not in base_map:
            raise ToolpackError(f"{path}.{sub_k}: key not present in base declaration")
        base_sub = base_map[sub_k]
        if isinstance(base_sub, Mapping) != isinstance(sub_v, Mapping) or (
            isinstance(base_sub, list) != isinstance(sub_v, list)
        ):
            raise ToolpackError(
                f"{path}.{sub_k}: cannot override {type(base_sub).__name__} with {type(sub_v).__name__}",
            )
        merged[sub_k] = copy.deepcopy(sub_v)
    return merged


def _merge_section(
    base_sec: Mapping[str, Any],
    ovr_sec: Mapping[str, Any],
    path: str,
) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base_sec))
    for key, val in ovr_sec.items():
        if key not in base_sec:
            raise ToolpackError(f"{path}.{key}: key not present in base declaration")
        if val is None:
            merged.pop(key, None)
            continue
        base_val = base_sec[key]
        if isinstance(base_val, Mapping) and isinstance(val, Mapping):
            merged[key] = _merge_one_level(base_val, val, f"{path}.{key}")
        elif (isinstance(base_val, list) and isinstance(val, list)) or (
            not isinstance(base_val, (Mapping, list)) and not isinstance(val, (Mapping, list))
        ):
            merged[key] = copy.deepcopy(val)
        else:
            raise ToolpackError(
                f"{path}.{key}: cannot override {type(base_val).__name__} with {type(val).__name__}",
            )
    return merged


def _validate_param_default(param_def: Mapping[str, Any], value: Any, path: str) -> None:
    if value is None:
        return
    ptype = str(param_def.get("type") or "")
    allowed = VALUE_TYPES.get(ptype, ())
    if (isinstance(value, bool) and bool not in allowed) or not isinstance(value, allowed):
        raise ToolpackError(f"{path}: default {value!r} does not match param type {ptype!r}")
    if ptype == "str_list" and any(not isinstance(item, str) for item in value):
        raise ToolpackError(f"{path}: every item of str_list default must be a string")
    enum_vals = param_def.get("enum_values") or param_def.get("values")
    if enum_vals and value not in enum_vals:
        raise ToolpackError(f"{path}: default {value!r} not in allowed values {list(enum_vals)}")
    if ptype in ("int", "float"):
        _validate_numeric_bounds(param_def, value, path)


def _validate_numeric_bounds(param_def: Mapping[str, Any], value: int | float, path: str) -> None:
    min_v = param_def.get("min")
    if min_v is not None:
        too_low = value <= min_v if param_def.get("exclusive_min") else value < min_v
        if too_low:
            raise ToolpackError(f"{path}: default {value!r} violates min {min_v!r}")
    max_v = param_def.get("max")
    if max_v is not None and value > max_v:
        raise ToolpackError(f"{path}: default {value!r} violates max {max_v!r}")


def _merge_params(
    base_params: list[dict[str, Any]],
    ovr_params: Mapping[str, Any],
    path: str,
) -> list[dict[str, Any]]:
    merged = copy.deepcopy(base_params)
    by_name = {str(p["name"]): p for p in merged if isinstance(p, dict) and "name" in p}
    for pname, new_default in ovr_params.items():
        if pname not in by_name:
            raise ToolpackError(f"{path}.{pname}: param not present in base declaration")
        _validate_param_default(by_name[pname], new_default, f"{path}.{pname}")
        by_name[pname]["default"] = copy.deepcopy(new_default)
    return merged


def _apply_single_override(
    meta_data: Mapping[str, Any],
    ovr: Mapping[str, Any],
    path: str,
) -> dict[str, Any]:
    merged = copy.deepcopy(dict(meta_data))
    for sec, val in ovr.items():
        if sec in _PLATFORM_HINT_KEYS:
            continue
        if sec in _FORBIDDEN_OVERRIDE_KEYS:
            raise ToolpackError(f"{path}.{sec}: overriding {sec!r} is forbidden")
        if sec == "params":
            merged["params"] = _merge_params(merged["params"], val, f"{path}.params")
            continue
        if sec not in _OVERRIDE_SECTIONS:
            raise ToolpackError(f"{path}.{sec}: unsupported override section")
        if sec not in meta_data or not isinstance(meta_data[sec], Mapping):
            raise ToolpackError(f"{path}.{sec}: section not present in base declaration")
        merged[sec] = _merge_section(meta_data[sec], val, f"{path}.{sec}")
    return merged


def apply_platform_overrides(
    meta_data: Mapping[str, Any],
    meta_path: Path,
    ctx: _SuiteLoadContext,
) -> dict[str, Any]:
    """Validate all declared platform_overrides and merge the entry matching ``ctx.platform``."""
    overrides = meta_data.get("platform_overrides")
    if not isinstance(overrides, Mapping) or not overrides:
        return dict(meta_data)
    active: dict[str, Any] | None = None
    for plat in sorted(overrides):
        merged = _apply_single_override(
            meta_data, overrides[plat], f"{meta_path}: platform_overrides.{plat}",
        )
        merged_errors = [
            f"{meta_path}: platform_overrides.{plat}: {msg}"
            for msg in schema.meta_problems(
                merged, origin=ctx.origin, known_families=ctx.known_families,
                suite_dir=ctx.suite_dir, suite_data=ctx.suite_data, known_tools=ctx.known_tools,
            )
        ]
        if merged_errors:
            _tp._raise_collected_toolpack_errors(merged_errors)
        if plat == ctx.platform:
            active = merged
    return active if active is not None else dict(meta_data)


def _load_tool(tool_dir: Path, ctx: _SuiteLoadContext) -> Any:
    _reject_tool_hooks_file(tool_dir, ctx.origin)
    meta_path = tool_dir / META_FILENAME
    meta_data = _read_yaml_mapping(meta_path, META_FILENAME)
    errors = [
        f"{meta_path}: {msg}"
        for msg in schema.meta_problems(
            meta_data, origin=ctx.origin, known_families=ctx.known_families,
            suite_dir=ctx.suite_dir, suite_data=ctx.suite_data, known_tools=ctx.known_tools,
        )
    ]
    if errors:
        _tp._raise_collected_toolpack_errors(errors)
    if meta_data["id"] != tool_dir.name:
        raise ToolpackError(
            f"{meta_path}: id {meta_data['id']!r} does not match directory name {tool_dir.name!r}",
        )
    effective_meta = apply_platform_overrides(meta_data, meta_path, ctx)
    pack_meta = PackMeta(
        suite_id=str(ctx.suite_data["id"]),
        suite_version=str(ctx.suite_data["version"]),
        pack_rev=int(ctx.suite_data["pack_rev"]),
        pack_schema=int(ctx.suite_data["pack_schema"]),
        pack_key=f"{ctx.suite_data['id']}@{ctx.suite_data['version']}+r{ctx.suite_data['pack_rev']}",
        suite_dir=ctx.suite_dir,
        tool_dir=tool_dir,
        suite=MappingProxyType(copy.deepcopy(dict(ctx.suite_data))),
        meta=MappingProxyType(copy.deepcopy(dict(effective_meta))),
        l4_key_parameters=schema_checks.resolve_key_parameter_bindings(effective_meta, suite_dir=ctx.suite_dir),
        l4_effective_params=schema_checks.resolve_effective_parameter_bindings(
            effective_meta, suite_dir=ctx.suite_dir,
        ),
    )
    return builder.build_tool_spec(meta_path, pack_meta, origin=ctx.origin, strict=ctx.strict)


def _check_num_bounds(
    val: int | float,
    lo: int | float | None,
    hi: int | float | None,
    excl_min: bool,
    path: str,
) -> list[str]:
    if lo is not None and (val <= lo if excl_min else val < lo):
        op = ">" if excl_min else ">="
        return [f"{path}: value {val!r} must be {op} {lo!r}"]
    if hi is not None and val > hi:
        return [f"{path}: value {val!r} must be <= {hi!r}"]
    return []


def _check_tuning_type(ptype: str, val: Any, path: str) -> str | None:
    if ptype == "bool":
        return None if isinstance(val, bool) else f"{path}: expected bool, got {type(val).__name__}"
    if ptype == "int":
        ok = not isinstance(val, bool) and isinstance(val, int)
        return None if ok else f"{path}: expected int, got {type(val).__name__}"
    if ptype == "float":
        ok = not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))
        return None if ok else f"{path}: expected finite float, got {val!r}"
    if ptype == "str":
        return None if isinstance(val, str) else f"{path}: expected str, got {type(val).__name__}"
    if ptype == "str_list":
        ok = isinstance(val, list) and all(isinstance(item, str) for item in val)
        return None if ok else f"{path}: expected list of str"
    return None


def _check_tuning_value(pdef: Mapping[str, Any], val: Any, path: str) -> list[str]:
    ptype = str(pdef.get("type") or "")
    if err := _check_tuning_type(ptype, val, path):
        return [err]
    enums = schema.pdef_enum_values(pdef)
    if (ptype == "enum" or enums) and (not enums or not schema.enum_contains(enums, val)):
        return [f"{path}: value {val!r} not in allowed enum values {list(enums)}"]
    if ptype in ("int", "float"):
        return _check_num_bounds(val, pdef.get("min"), pdef.get("max"), bool(pdef.get("exclusive_min")), path)
    return []


def _check_bound_scalar(ptype: str, val: Any, path: str) -> str | None:
    if ptype == "int" and (isinstance(val, bool) or not isinstance(val, int)):
        return f"{path}: expected int bound, got {val!r}"
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return f"{path}: expected finite numeric bound, got {val!r}"
    return None


def _check_min_bound(pdef: Mapping[str, Any], lo: Any, ax_excl: bool, path: str) -> str | None:
    if msg := _check_bound_scalar(str(pdef.get("type") or ""), lo, path):
        return msg
    p_min, p_max, p_excl = pdef.get("min"), pdef.get("max"), bool(pdef.get("exclusive_min"))
    below = p_min is not None and (lo < p_min or (lo == p_min and p_excl and not ax_excl))
    if below or (p_max is not None and lo > p_max):
        return f"{path}: bound {lo!r} exceeds declared parameter range"
    return None


def _check_max_bound(pdef: Mapping[str, Any], hi: Any, path: str) -> str | None:
    if msg := _check_bound_scalar(str(pdef.get("type") or ""), hi, path):
        return msg
    p_min, p_max, p_excl = pdef.get("min"), pdef.get("max"), bool(pdef.get("exclusive_min"))
    below = p_min is not None and (hi <= p_min if p_excl else hi < p_min)
    if below or (p_max is not None and hi > p_max):
        return f"{path}: bound {hi!r} exceeds declared parameter range"
    return None


def _check_axis_bounds(pdef: Mapping[str, Any], axis: Mapping[str, Any], path: str) -> list[str]:
    if not any(k in axis for k in ("min", "max", "exclusive_min")):
        return []
    ptype = str(pdef.get("type") or "")
    if ptype not in ("int", "float"):
        return [f"{path}: numeric bounds are only valid for int/float params, got {ptype!r}"]
    ax_excl = bool(axis.get("exclusive_min", pdef.get("exclusive_min", False)))
    lo, hi = axis.get("min"), axis.get("max")
    errs: list[str] = []
    if lo is not None and (msg := _check_min_bound(pdef, lo, ax_excl, f"{path}.min")):
        errs.append(msg)
    if hi is not None and (msg := _check_max_bound(pdef, hi, f"{path}.max")):
        errs.append(msg)
    if not errs and lo is not None and hi is not None and (hi <= lo if ax_excl else hi < lo):
        errs.append(f"{path}: axis min {lo!r} exceeds max {hi!r}")
    return errs


def _check_axis_entry(pdef: Mapping[str, Any], axis: Mapping[str, Any], path: str) -> list[str]:
    errs = _check_axis_bounds(pdef, axis, path)
    ax_lo, ax_hi = axis.get("min"), axis.get("max")
    ax_excl = bool(axis.get("exclusive_min", pdef.get("exclusive_min", False)))
    ptype = str(pdef.get("type") or "")
    for idx, val in enumerate(axis.get("values") or ()):
        vpath = f"{path}.values.{idx}"
        val_errs = _check_tuning_value(pdef, val, vpath)
        if not val_errs and ptype in ("int", "float"):
            val_errs = _check_num_bounds(val, ax_lo, ax_hi, ax_excl, vpath)
        errs.extend(val_errs)
    if axis.get("default") is not None:
        dpath, dval = f"{path}.default", axis["default"]
        d_errs = _check_tuning_value(pdef, dval, dpath)
        if not d_errs and ptype in ("int", "float"):
            d_errs = _check_num_bounds(dval, ax_lo, ax_hi, ax_excl, dpath)
        if not d_errs and "values" in axis and not schema.enum_contains(tuple(axis["values"]), dval):
            d_errs = [f"{dpath}: default {dval!r} not in axis values"]
        errs.extend(d_errs)
    return errs


def _comparability_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    return bool(actual == expected)


def _check_required_comparability(
    base: str,
    defaults: Mapping[str, Any],
    locked_set: set[str],
    params: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    req_defaults, req_locked = schema.infer_required_comparability_locks(params)
    errs = [
        f"{base}.locked: missing required FDR/comparability lock {req_name!r}"
        for req_name in req_locked
        if req_name not in locked_set
    ]
    for req_name, req_val in req_defaults.items():
        if req_name not in defaults:
            errs.append(f"{base}.defaults: missing required comparability default for {req_name!r}")
        elif not _comparability_value_matches(defaults[req_name], req_val):
            errs.append(f"{base}.defaults.{req_name}: must equal {req_val!r}, got {defaults[req_name]!r}")
    return errs


def _check_tool_comparability(
    tool_id: str,
    comp: Mapping[str, Any],
    params: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], set[str]]:
    base = f"tools.{tool_id}.comparability_locks"
    locked = list(comp.get("locked") or ())
    defaults = dict(comp.get("defaults") or {})
    locked_set = set(locked)
    errs = [f"{base}.locked.{p}: unknown parameter not declared in meta.yml" for p in locked if p not in params]
    for pname, val in defaults.items():
        if pname not in params:
            errs.append(f"{base}.defaults.{pname}: unknown parameter not declared in meta.yml")
            continue
        if pname not in locked_set:
            errs.append(f"{base}.defaults.{pname}: comparability default must also be listed in locked")
        errs.extend(_check_tuning_value(params[pname], val, f"{base}.defaults.{pname}"))
    errs.extend(_check_required_comparability(base, defaults, locked_set, params))
    return errs, locked_set


def _check_tool_tuning(
    tool_id: str,
    entry: Mapping[str, Any],
    params: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    errs, comp_locked = _check_tool_comparability(tool_id, entry["comparability_locks"], params)
    extra_locked: set[str] = set()
    for field in ("path_params", "non_tunable"):
        for pname in entry.get(field) or ():
            if pname not in params:
                errs.append(f"tools.{tool_id}.{field}.{pname}: unknown parameter not declared in meta.yml")
            else:
                extra_locked.add(pname)
    for pname, axis in (entry.get("axes") or {}).items():
        apath = f"tools.{tool_id}.axes.{pname}"
        if pname not in params:
            errs.append(f"{apath}: unknown parameter not declared in meta.yml")
            continue
        if pname in comp_locked and axis.get("locked") is not True:
            errs.append(f"{apath}: cannot expose comparability-locked parameter as a tunable axis")
        if pname in extra_locked and axis.get("locked") is False:
            errs.append(f"{apath}: cannot unlock non-tunable parameter")
        errs.extend(_check_axis_entry(params[pname], axis, apath))
    errs.extend(schema_tuning.check_tool_knobs(tool_id, entry, params, comp_locked))
    return errs


def _tuning_semantic_problems(
    data: Mapping[str, Any],
    tool_params: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[str]:
    errs: list[str] = []
    for tool_id, entry in data["tools"].items():
        if tool_id not in tool_params:
            errs.append(f"tools.{tool_id}: unknown tool not present in suite")
            continue
        errs.extend(_check_tool_tuning(tool_id, entry, tool_params[tool_id]))
    return errs


def load_tuning(
    suite_dir: Path,
    tool_params: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Mapping[str, Any]]:
    """Load and validate optional ``tuning.yml`` for a suite, returning ``{tool_id: tuning_mapping}``."""
    tuning_path = suite_dir / TUNING_FILENAME
    if not tuning_path.is_file():
        return {}
    data = _read_yaml_mapping(tuning_path, TUNING_FILENAME)
    problems = schema.tuning_problems(data) or _tuning_semantic_problems(data, tool_params)
    if problems:
        _tp._raise_collected_toolpack_errors([f"{tuning_path}: {msg}" for msg in problems])
    return {
        str(tid): MappingProxyType(copy.deepcopy(dict(entry)))
        for tid, entry in data["tools"].items()
    }


def _attach_suite_tuning(suite_dir: Path, specs: dict[str, Any]) -> dict[str, Any]:
    tool_params = {
        tid: {
            str(p["name"]): p
            for p in spec.pack.meta.get("params") or ()
            if isinstance(p, Mapping) and "name" in p
        }
        for tid, spec in specs.items()
        if getattr(spec, "pack", None) is not None
    }
    tuning_by_tool = load_tuning(suite_dir, tool_params)
    if not tuning_by_tool:
        return specs
    out = dict(specs)
    for tid, tuning_entry in tuning_by_tool.items():
        spec = out[tid]
        out[tid] = dataclasses.replace(spec, pack=dataclasses.replace(spec.pack, tuning=tuning_entry))
    return out


def load_suite(
    suite_dir: Path,
    *,
    origin: Origin,
    strict: bool,
    platform: str | None = None,
    packs_root: Path | None = None,
) -> dict[str, Any]:
    """Load one ``<suite>/<version>`` directory for ``platform``, returning ``{tool_id: ToolSpec}``."""
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}, got {origin!r}")
    suite_dir = Path(suite_dir)
    _reject_hooks_files(suite_dir, origin)
    suite_path = suite_dir / SUITE_FILENAME
    suite_data = _read_yaml_mapping(suite_path, SUITE_FILENAME)
    errors = [f"{suite_path}: {msg}" for msg in schema.suite_problems(suite_data)]
    if errors:
        _tp._raise_collected_toolpack_errors(errors)
    if suite_data["id"] != suite_dir.parent.name:
        raise ToolpackError(
            f"{suite_path}: id {suite_data['id']!r} does not match suite directory {suite_dir.parent.name!r}",
        )
    if suite_data["version"] != suite_dir.name:
        raise ToolpackError(
            f"{suite_path}: version {suite_data['version']!r} does not match version directory {suite_dir.name!r}",
        )
    target_platform = platform or host_platform()
    if target_platform not in suite_data["platforms"]:
        return {}
    tools_root = suite_dir / "tools"
    if not tools_root.is_dir():
        load_tuning(suite_dir, {})
        return {}
    known_families = (
        frozenset(load_families(_families_path_for(packs_root, suite_dir)))
        if origin == "builtin"
        else None
    )
    tool_dirs = [
        tools_root / name
        for name in sorted(os.listdir(tools_root))
        if (tools_root / name).is_dir() and (tools_root / name / META_FILENAME).is_file()
    ]
    known_root = packs_root if origin == "builtin" else None
    known_tools = frozenset(builtin_tool_dirs(known_root, platform=target_platform)) | {d.name for d in tool_dirs}
    ctx = _SuiteLoadContext(
        suite_dir=suite_dir,
        suite_data=suite_data,
        origin=origin,
        strict=strict,
        platform=target_platform,
        packs_root=packs_root,
        known_families=known_families,
        known_tools=known_tools,
    )
    out: dict[str, Any] = {}
    for tdir in tool_dirs:
        spec = _load_tool(tdir, ctx)
        out[spec.name] = spec
    return _attach_suite_tuning(suite_dir, out)


def load_builtin(packs_dir: Path | None = None, *, platform: str | None = None) -> dict[str, Any]:
    """Load every builtin suite pack under ``packs_dir`` matching ``platform``."""
    root = Path(packs_dir) if packs_dir is not None else PACKS_DIR
    out: dict[str, Any] = {}
    for suite_dir in iter_suite_dirs(root):
        loaded = load_suite(suite_dir, origin="builtin", strict=True, platform=platform, packs_root=root)
        dupes = sorted(set(out) & set(loaded))
        if dupes:
            raise ToolpackError(f"{suite_dir}: duplicate builtin tool id(s) in packs: {dupes}")
        out.update(loaded)
    return {name: out[name] for name in sorted(out)}


def validate_builtin_specs(pack_specs: Mapping[str, Any]) -> dict[str, Any]:
    """Sort builtin ToolSpecs and validate cross-tool capability graph rules."""
    ordered = {name: pack_specs[name] for name in sorted(pack_specs)}
    rule_errors = graph_rules.validate_registry_rules(ordered)
    if rule_errors:
        _tp._raise_collected_toolpack_errors(rule_errors)
    return ordered


def builtin_tool_dirs(packs_dir: Path | None = None, *, platform: str | None = None) -> dict[str, Path]:
    """Return ``{tool_id: tool_dir}`` for builtin pack tools matching ``platform``."""
    root = Path(packs_dir) if packs_dir is not None else PACKS_DIR
    target_platform = platform or host_platform()
    out: dict[str, Path] = {}
    for suite_dir in iter_suite_dirs(root):
        suite_data = _read_yaml_mapping(suite_dir / SUITE_FILENAME, SUITE_FILENAME)
        platforms = suite_data.get("platforms")
        if not isinstance(platforms, dict) or target_platform not in platforms:
            continue
        tools_root = suite_dir / "tools"
        if not tools_root.is_dir():
            continue
        for tdir in sorted(p for p in tools_root.iterdir() if p.is_dir() and (p / META_FILENAME).is_file()):
            out[tdir.name] = tdir
    return out


def tool_dir(name: str, *, packs_dir: Path | None = None, platform: str | None = None) -> Path | None:
    """Return the pack directory for builtin tool ``name``, or None if not in ``packs/``."""
    return builtin_tool_dirs(packs_dir, platform=platform).get(name)

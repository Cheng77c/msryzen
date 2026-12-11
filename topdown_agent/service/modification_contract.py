"""Advisory modification consistency and evidence from the executed search.

Configuration, an engine's confirmed table load, and observed search stages
are separate facts. A count alone never stands for a modification set.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from topdown_agent.path_bounds import contains_resolved
from topdown_agent.service.packs.fields import effective_values
from topdown_agent.runtime.ptm_format import (
    AMINO_ACIDS,
    PTMFormatError,
    PTMVerificationIncomplete,
    read_modifications,
)


def _decl(spec):
    """The tool's ``modifications`` section, or None when it has no modification settings."""
    return getattr(spec, "modifications", None)


def _has_l4_evidence(spec) -> bool:
    pack = getattr(spec, "pack", None)
    if pack is None:
        return False
    mods = pack.meta.get("modifications")
    ev = mods.get("evidence") if isinstance(mods, Mapping) else None
    return isinstance(ev, str) and ev.replace("\\", "/").startswith("checks/")


def _integer(value, default=None):
    try:
        return int(value) if value not in (None, "") else default
    except (ValueError, TypeError):
        return None


def _entries(value) -> list[str]:
    return [item.strip() for item in str(value or "").split(";") if item.strip()]


def _definitions(decl, p: dict) -> list[str]:
    """The variable modification definitions the settings give, in declaration order."""
    out: list[str] = []
    for d in decl.definitions:
        if d.kind == "entries":
            out += _entries(p.get(d.param))
        elif d.kind == "flag" and p.get(d.param):
            out.append(d.inline or d.param)
        elif d.kind == "value" and p.get(d.param):
            out.append(p[d.param])
    return out


def modification_hints(spec, params: dict) -> list[dict]:
    """No consistency hint refuses a draft or a submission."""
    decl = _decl(spec)
    hints: list[dict] = []
    if decl is None or not decl.limit_param:
        return hints
    p = effective_values(spec, params)
    tool, cap_key = spec.name, decl.limit_param

    def hint(code, field, message):
        hints.append(dict(code=code, field=field, message=message))

    definitions = _definitions(decl, p)
    unset = p.get(cap_key) in (None, "")
    if decl.engine_default_limit is not None and definitions and unset:
        hint("MODIFICATION_LIMIT_DEFAULT", cap_key,
             f"{tool}: {cap_key} is not set, so {spec.label} {spec.version} uses its engine default "
             f"of {decl.engine_default_limit}; check it or set {cap_key} explicitly.")
    if decl.localization is not None:
        when, file_param = decl.localization
        if p.get(when) is not None and not p.get(file_param):
            hint("MODIFICATION_LOCALIZATION_INACTIVE", file_param,
                 f"{tool}: {when} is set but {file_param} is not, so the modification localization "
                 f"will not run; give {file_param} a modification table.")
    cap = _integer(p.get(cap_key), decl.engine_default_limit)
    count_requested = decl.engine_default_limit is None or not unset
    if (count_requested and cap is not None and cap > 0 and not definitions) or (definitions and cap == 0):
        sources = " or ".join(d.param for d in decl.definitions)
        hint("MODIFICATION_SEARCH_INACTIVE", cap_key,
             f"{tool}: the variable modification search will not run; give the modifications in "
             f"{sources} and set {cap_key} >= 1. The unknown mass-shift search and the variable "
             "modification enumeration are configured separately.")
    if decl.engine_default_limit is None and definitions and cap is None:
        hint("MODIFICATION_LIMIT_DEFAULT", cap_key,
             f"{tool}: {cap_key} is not set, so the engine configuration decides the limit; check "
             f"it or set it: a modification set alone does not show it was searched.")
    return hints


_RECORD_FIELDS = {"variable": "configured_variable_modifications",
                  "fixed": "configured_fixed_modifications", "local": "configured_local_modifications"}


def modification_configuration(spec, params: dict, *, workspace: Path | None = None) -> dict | None:
    decl = _decl(spec)
    if decl is None:
        return None
    p = effective_values(spec, params)
    record = {"engine": spec.name, "engine_version": spec.version,
              "configured_params": {k: p.get(k) for k in decl.params},
              "hints": modification_hints(spec, params),
              "configured_variable_modifications": [], "loaded_variable_modifications": [],
              "observed_search_stages": [], "variable_search_executed": False,
              "load_verification": "not_observed"}
    if not _has_l4_evidence(spec):
        # These adapters expose inline definitions, static masses or annotation resources.
        # Their configuration is recorded without claiming the engine loaded or searched it.
        record["load_verification"] = "engine_evidence_unavailable"
        record["variable_search_executed"] = None
        listed = _definitions(decl, p)[:decl.record_limit] if decl.definitions else []
        record["configured_variable_modifications"] = [{decl.record_key: item} for item in listed]
        return record
    record["requested_variable_limit"] = params.get(decl.limit_param)
    record["effective_variable_limit"] = _integer(p.get(decl.limit_param), decl.engine_default_limit)
    record["configured_fixed_modifications"] = []
    record["configured_local_modifications"] = []
    record["file_validation"] = {}
    for key, role in decl.tables:
        value = p.get(key)
        if not value:
            continue
        builtin = decl.builtin(value)
        if builtin is not None:
            record[_RECORD_FIELDS[role]] = [builtin]
            continue
        path = Path(str(value))
        if not path.is_absolute() and workspace:
            path = workspace / path
        definitions, record["file_validation"][key] = _read_table(spec, key, path)
        if definitions is not None:
            record[_RECORD_FIELDS[role]] = definitions
    return record


def _read_table(spec, key: str, path: Path) -> tuple[list | None, dict]:
    """(the table's definitions or None, its file_validation entry)."""
    try:
        return read_modifications(path, version=spec.version), {"valid": True, "path": str(path)}
    except PTMVerificationIncomplete as exc:
        return None, {"valid": None, "path": str(path), "message": str(exc)}
    except OSError as exc:
        return None, {"valid": None, "path": str(path),
                      "message": f"修饰表未完整核实：{exc}；请核对文件路径。"}
    except PTMFormatError as exc:
        message = f"{spec.label} {key} 未能读入：{exc}；请核对路径并重新生成五字段修饰表。"
        return None, {"valid": False, "path": str(path), "message": message}


def modification_file_hints(spec, params: dict, workspace) -> list[dict]:
    """Inspect workspace tables; external paths are checked by the run planner."""
    decl = _decl(spec)
    if not workspace or decl is None:
        return []
    root = Path(workspace).resolve()
    p = effective_values(spec, params)
    tables = {key for key, _ in decl.tables}
    hints = []
    for key in decl.files:
        value = p.get(key)
        if not value or decl.builtin(value) is not None:
            continue
        path = Path(str(value))
        path = (path if path.is_absolute() else root / path).resolve()
        if not contains_resolved(root, path):
            continue
        why = ""
        try:
            if not path.is_file():
                why = "修饰资源不存在；请补齐工作区内的文件并更新路径"
            elif key in tables:
                read_modifications(path, version=spec.version)
        except PTMVerificationIncomplete as exc:
            why = str(exc)
        except (OSError, PTMFormatError) as exc:
            why = f"修饰表无法按版本读取：{exc}；请重新生成五字段修饰表"
        if why:
            hints.append(dict(code="MODIFICATION_FILE_HINT", field=key,
                              message=f"{spec.name} {key}：{why}"))
    return hints


def _read_observed_modifications(spec, log_file: Path) -> tuple[list[str], dict[str, list]] | None:
    from .result_checks.l4 import extract_modifications_from_log

    return extract_modifications_from_log(spec, log_file)


def observe_modifications(record: dict | None, log_file: Path, spec=None) -> dict | None:
    """Use engine output, never a successful wrapper status, to confirm execution. ``spec`` is
    the tool that ran (default: the registered tool the record names as its engine)."""
    if record is None:
        return record
    if spec is None:
        from .specs import TOOL_SPECS
        spec = TOOL_SPECS.get(record["engine"])
    try:
        observed = _read_observed_modifications(spec, log_file)
    except OSError:
        record["load_verification"] = "log_unavailable"
        return record
    if observed is None:
        return record
    stages, sections = observed
    record["observed_search_stages"] += [s for s in stages if s not in record["observed_search_stages"]]
    unverified = []
    builtin_names = {name for name, _ in _decl(spec).builtin_definitions}
    for label, configured, loaded in (
        ("Variable", "configured_variable_modifications", "loaded_variable_modifications"),
        ("Fixed", "configured_fixed_modifications", "loaded_fixed_modifications"),
        ("Localization", "configured_local_modifications", "loaded_local_modifications"),
    ):
        # The engine prints built-in fixed masses as doubles (six significant digits),
        # while table masses retain their original text precision.
        builtin_fixed = label == "Fixed" and any(
            record["configured_params"].get(key) in builtin_names for key, role in _decl(spec).tables
            if role == "fixed")
        confirmed = set()
        for name, mass, residues in sections[label]:
            candidates = [i for i, item in enumerate(record[configured]) if
                " ".join(name.split()) == " ".join(item["name"].split())
                and abs(mass - (float(format(item["mass"], ".6g")) if builtin_fixed else item["mass"])) < 1e-6
                and residues == (AMINO_ACIDS if item["residues"] == "*" else item["residues"])]
            if len(candidates) == 1:
                confirmed.add(candidates[0])
            else:
                unverified.append(dict(section=label, name=name, mass=mass, residues=residues,
                    candidate_names=[record[configured][i]["name"] for i in candidates]))
        record[loaded] = [item for i, item in enumerate(record[configured]) if i in confirmed]
    record["variable_search_executed"] = "variable_ptm" in record["observed_search_stages"]
    record["load_verification"] = ("engine_parameter_log" if any(record[field] for field in (
        "loaded_variable_modifications", "loaded_fixed_modifications", "loaded_local_modifications"))
        else "not_observed")
    if unverified:
        record["load_verification"] = "unverified"
        record["unverified_loaded_modifications"] = unverified
        record["load_verification_message"] = "部分日志行无法唯一对应原始修饰名称，已加载集合未完整核实；保留已确认行。"
    return record

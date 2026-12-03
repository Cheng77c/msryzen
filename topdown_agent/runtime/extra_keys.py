"""``extra_params``: which declared parameter an entry of the escape hatch really sets (P2-Q4).

A tool that writes a parameter file lets ``extra_params`` set any key of that file, and the file
spells some keys differently from the parameter that renders them (``precursor_true_tolerance``
in the file, ``precursor_true_tolerance_ppm`` the parameter). An entry therefore falls in one of
three kinds:

  * the key is a declared parameter's name, or an alias of one (``escape_hatch.aliases``): the entry
    sets that parameter, and the record says so;
  * the key is one several declared parameters render together (``escape_hatch.splits``, e.g.
    ``digest_mass_range = 500 5000``): the entry is taken back to those parameters;
  * the key is one a declared parameter renders together with other keys, or in a different form
    (``escape_hatch.conflicts``), and cannot be taken back: the record keeps it under the file's own key
    (source ``extra_params``). A run is refused (``extra_conflicts``) only when the entry cannot
    be rendered: it is not the shape its parameters take, or it disagrees with one of them;
  * a declared parameter's own name that is not a key of the file (``not_a_key``): writing it in
    ``extra_params`` would put a key the tool does not know in the file while the record says the
    parameter changed, so the run is refused (``extra_conflicts``);
  * any other key is not a declared parameter and is the tool's own business.

The tables are written by hand; ``tests/runtime/test_p2q4_fix2.py`` derives them again by rendering
each tool's parameter file with each declared parameter changed in turn, and fails when they differ.
"""
from __future__ import annotations

import difflib
import re
import shlex
from typing import Any

from topdown_agent.service.hookkit import parse_extra_params

#: The tables live in each tool's tool.yaml (`escape_hatch`, style key_value): aliases,
#: not_keys, splits, conflicts, conflict_patterns, file_keys and program_keys.


def _hatch(spec: Any) -> Any:
    """The tool's key_value escape hatch (the ``extra_params`` block), or None."""
    return next((h for h in getattr(spec, "escape_hatches", ()) if h.style == "key_value"), None)


def aliases(spec: Any) -> dict[str, str]:
    """File key -> the one declared parameter that renders it (and renders nothing else)."""
    hatch = _hatch(spec)
    return dict(hatch.aliases) if hatch is not None else {}


def _splits(spec: Any) -> dict[str, tuple[str, ...]]:
    hatch = _hatch(spec)
    return dict(hatch.splits) if hatch is not None else {}


def file_keys(spec: Any) -> frozenset[str] | None:
    """Every key of the tool's own parameter-file template (and the keys the program reads that
    it lacks), or None when no template is in the repo."""
    hatch = _hatch(spec)
    if hatch is None or not hatch.file_keys:
        return None
    return frozenset(hatch.file_keys) | frozenset(hatch.program_keys)


def entries(text: Any) -> dict[str, str]:
    """The entries of an ``extra_params`` block (``{}`` when it is not well formed: the tool
    refuses that itself)."""
    try:
        return parse_extra_params(text)
    except Exception:  # noqa: BLE001
        return {}


def target(spec: Any, key: str) -> str | None:
    """The declared parameter the file key ``key`` stands for, or ``None``."""
    defs = getattr(spec, "param_defs", None) or {}
    if key in defs and key != "extra_params":
        return key
    return aliases(spec).get(key)


def is_conflict(spec: Any, key: str) -> bool:
    hatch = _hatch(spec)
    if hatch is None:
        return False
    return (key in hatch.conflicts or key in _splits(spec)
            or any(re.match(p, key) for p in hatch.conflict_patterns))


def not_a_key(spec: Any, key: str) -> bool:
    """``key`` is the name of a declared parameter that the tool's file has no key of that name for."""
    hatch = _hatch(spec)
    if hatch is None or key not in (getattr(spec, "param_defs", None) or {}):
        return False
    return (key in aliases(spec).values() or key in hatch.not_keys
            or any(key in parts for parts in _splits(spec).values()))


def split(spec: Any, key: str, raw: str) -> dict[str, str] | None:
    """The declared parameters an entry for ``key`` sets, each with its text (``None`` when the
    key is not a split one, or the text does not have one number per parameter)."""
    names = _splits(spec).get(key)
    words = str(raw).split()
    if not names or len(words) != len(names):
        return None
    try:
        for w in words:
            float(w)
    except ValueError:
        return None
    return dict(zip(names, words))


def _num(v: Any) -> float | None:
    try:
        return None if isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return None


def _argv_flags(text: Any) -> list[str]:
    """Option tokens (e.g. ``--testFDR``) extracted from an argv escape-hatch string."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        tokens = shlex.split(text)
    except ValueError:
        return []
    out: list[str] = []
    for tok in tokens:
        if not tok.startswith("-") or tok == "-" or re.match(r"^-\d", tok):
            continue
        out.append(tok.split("=", 1)[0])
    return out


def _kv_conflicts(spec: Any, params: dict[str, Any], hatch_param: str = "extra_params") -> list[str]:
    defs = getattr(spec, "param_defs", None) or {}
    if hatch_param not in defs:
        return []
    bad: list[str] = []
    for key, raw in entries(params.get(hatch_param)).items():
        if not_a_key(spec, key):
            bad.append(key)
            continue
        if key in defs or key not in _splits(spec):
            continue
        parts = split(spec, key, raw)
        if parts is None:
            bad.append(key)
            continue
        if any(n in params and _num(params[n]) != float(text) for n, text in parts.items()):
            bad.append(key)
    return bad


def _argv_hatch_issues(
    spec: Any, hatch_param: str, raw: Any, *, step_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from topdown_agent.service import tool_catalog

    flags = _argv_flags(raw)
    if not flags:
        return [], []
    native = set(tool_catalog.native_options(spec))
    if not native:
        return [], []
    mapped = tool_catalog.mapped_native_options(spec)
    name = getattr(spec, "name", "") or "该工具"
    field_name = f"{step_id}.{hatch_param}" if step_id else hatch_param
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for flag in flags:
        if flag in mapped:
            errors.append({
                "severity": "error", "code": "PARAM_EXTRA_CONFLICT", "field": field_name,
                "message": (
                    f"{hatch_param} 里的 {flag!r} 对应 {name} 已声明的参数，"
                    f"请直接设置该参数而不要写入 {hatch_param}。"
                ),
            })
        elif flag not in native:
            warnings.append({
                "severity": "warning", "code": "EXTRA_PARAM_UNKNOWN", "field": field_name,
                "step_id": step_id, "key": flag, "similar": [], "checked": True,
                "message": (
                    f"{hatch_param} 里的 {flag!r} 不在 {name} 的原生选项清单中，"
                    "可能不会生效（若工具版本较新可忽略）。"
                ),
            })
    return errors, warnings


def extra_conflicts(spec: Any, params: Any) -> list[str]:
    """Conflicting keys/flags in any escape hatch that cannot be rendered or duplicate declared params."""
    if not isinstance(params, dict):
        return []
    bad = _kv_conflicts(spec, params)
    for h in getattr(spec, "escape_hatches", ()):
        if h.style == "argv" and h.param in params:
            errs, _ = _argv_hatch_issues(spec, h.param, params.get(h.param))
            if errs:
                from topdown_agent.service import tool_catalog
                mapped = tool_catalog.mapped_native_options(spec)
                bad.extend(f for f in _argv_flags(params.get(h.param)) if f in mapped)
    return bad


def preflight_hatches(
    spec: Any, params: Any, *, step_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Unified escape-hatch preflight returning ``(errors, warnings)`` across key_value and argv hatches."""
    if spec is None or not isinstance(params, dict):
        return [], []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    hatches = list(getattr(spec, "escape_hatches", ()))
    defs = getattr(spec, "param_defs", None) or {}
    if not any(h.param == "extra_params" for h in hatches) and "extra_params" in defs:
        hatches.append(type("_H", (), {"param": "extra_params", "style": "key_value"})())
    for h in hatches:
        if h.param not in params:
            continue
        field_name = f"{step_id}.{h.param}" if step_id else h.param
        if h.style == "key_value":
            bad = _kv_conflicts(spec, params, h.param)
            if bad:
                prefix = f"步骤 {step_id} 的 " if step_id else ""
                errors.append({
                    "severity": "error", "code": "PARAM_EXTRA_CONFLICT", "field": field_name,
                    "message": (
                        f"{prefix}{h.param} 写了 {', '.join(bad)}：写法无法渲染（取值个数或格式不对），"
                        "或与同一步骤里已设置的对应参数取值冲突，或写的是参数名而不是参数文件的键。"
                        "请直接在步骤参数里改该参数，或使用参数文件的键（例如 digest_mass_range）。"
                    ),
                })
            for w in undeclared_keys(spec, params.get(h.param)):
                warnings.append({
                    "severity": "warning", "code": "EXTRA_PARAM_UNKNOWN",
                    "field": field_name, "step_id": step_id, **w,
                })
        elif h.style == "argv":
            e, w = _argv_hatch_issues(spec, h.param, params.get(h.param), step_id=step_id)
            errors.extend(e)
            warnings.extend(w)
    return errors, warnings


def attach_hatch_warnings(entry: dict[str, Any], spec: Any, params: Any) -> None:
    """Attach non-blocking escape-hatch preflight warnings to an edit_workflow op entry."""
    _, warns = preflight_hatches(spec, params, step_id=entry.get("step_id"))
    if warns:
        entry.setdefault("warnings", []).extend(warns)


def undeclared_keys(spec: Any, text: Any) -> list[dict]:
    """The entries of an ``extra_params`` block that stand for no declared parameter of the tool
    (R1-AGENT9): not a parameter's name, an alias, a split or conflicting key, nor a declared
    parameter's own name. Where the tool's parameter-file template is in the repo (``escape_hatch.file_keys``) a
    key the template has is the tool's own and is left alone, and one it lacks may be ignored by the
    tool: told as such. Elsewhere the key cannot be checked, and the message says that."""
    defs = getattr(spec, "param_defs", None) or {}
    name = getattr(spec, "name", "") or "该工具"
    if "extra_params" not in defs:
        return []
    template = file_keys(spec)
    known = [k for k in defs if k != "extra_params"]
    alias_keys = list(aliases(spec))
    out = []
    for key in entries(text):
        if key in defs or target(spec, key) or is_conflict(spec, key):
            continue
        if template is not None and key in template:
            continue
        # a close spelling only: a substring or a loose match sends the model to a parameter that
        # is not what it meant (NCE is not a tolerance)
        by_low = {k.lower(): k for k in known + alias_keys}
        similar = [by_low[m] for m in difflib.get_close_matches(key.lower(), list(by_low), n=3, cutoff=0.75)]
        if template is not None:
            head = (f"extra_params 里的 {key!r} 既不是 {name} 声明的参数，随包的参数文件模板里也没有这个键，"
                    "可能不会生效。")
        else:
            head = (f"extra_params 里的 {key!r} 不是 {name} 声明的参数，也无法核对它是不是该工具参数文件自己的键；"
                    "若不是，工具会忽略它。")
        out.append({
            "key": key, "similar": similar, "checked": template is not None,
            "message": head + (f"相近的已声明参数：{', '.join(similar)}。" if similar else ""),
        })
    return out

"""What the catalogue says about a tool — one shape for /api/tools and find_tools.

Sync: availability probes the filesystem (pack_check.check_environment), so
call these through asyncio.to_thread from async code.
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from topdown_agent import yaml_fast

from . import pack_verification, registry, tool_settings, tool_status
from .declarative import DeclarationError
from .executors.script import validate_wrapper
from .packs import tool_dir as _builtin_tool_dir
from .specs import build_json_schema


def _install_dir(spec: Any) -> Path | None:
    """Where this tool's pack sits, read strictly from ``spec.pack``.

    Only a registered user pack has a directory whose bytes a verdict can be
    about. An in-tree tool is part of the product, so there is nothing to
    fingerprint and nothing that could have been swapped under its name.
    """
    if getattr(spec, "origin", None) != "user":
        return None
    from .toolpacks import pack_suite_dir

    return pack_suite_dir(spec)


def _verification_root(spec: Any) -> Path | None:
    root = getattr(spec, "registry_root", None)
    return Path(root) if root else None


def _declared(items: Any) -> list[dict[str, Any]]:
    """Manifest-v2 `inputs` / `outputs` declarations as JSON; `from_` / `as_`
    read back under their manifest keys `from` / `as`."""
    out: list[dict[str, Any]] = []
    for item in items:
        fields = asdict(item) if is_dataclass(item) else dict(item)
        out.append({k.rstrip("_"): list(v) if isinstance(v, tuple) else v
                    for k, v in fields.items()})
    return out


def describe(spec: Any, locate: registry.Locator) -> dict[str, Any]:
    a = registry.availability(spec, locate)
    inputs = [
        {"role": r.role, "extensions": list(r.extensions),
         "required": r.required, "multiple": r.multiple}
        for r in spec.input_roles
    ] or [{"role": "input", "extensions": list(spec.supported_input_extensions),
           "required": True, "multiple": True}]
    out: dict[str, Any] = {
        "name": spec.name,
        "label": spec.label or spec.name,
        "summary": spec.summary,
        "family": list(spec.family),
        "version": spec.version,
        "origin": spec.origin,
        "available": a.available,
        # Whether the check could see the program that actually runs. Without
        # it every consumer downstream has to guess, and guessing defaults to
        # "checked" — which collapses two distinct answers: "not
        # installed" and "cannot tell" are different, and only this
        # field tells them apart. Callers that show one state read `available`
        # alone and get the conservative answer.
        "verified": a.verified,
        "unavailable_reason": "；".join(a.reasons) or None,
        # BLOCKED_BY_SMART_APP_CONTROL and the like; None for an ordinary reason.
        "reason_code": a.reason_code,
        "note": a.note,
        # Where the program comes from (bundled / installed / configured /
        # missing / broken), and the gate-level state (ok / missing / broken / unverified).
        "source": a.source,
        "state": tool_status._state(a),
        # The program in use, its version and where that came from, and license state.
        "supply": tool_status.supply_info(spec, getattr(locate, "__self__", None)),
        # The path the user pointed this tool at, whether or not it works now (None: never
        # pointed). A deleted program reads as missing with no path in use; this is what
        # lets the page offer to clear the setting. Sync file read: callers run in a thread.
        "configured_path": tool_settings.read_paths(_verification_root(spec)).get(spec.name),
        "multi_parent": spec.multi_parent.value,
        "inputs": inputs,
        "outputs": [{"pattern": p} for p in spec.expected_output_patterns],
    }
    from .input_formats import input_compatibility
    out["input_compatibility"] = input_compatibility(
        spec, (out.get("supply") or {}).get("version"))
    # Typed slots / output declarations, once a spec carries them. Separate
    # keys: `inputs` / `outputs` above keep their current shape for callers.
    declared_inputs = getattr(spec, "inputs", ())
    declared_outputs = getattr(spec, "outputs", ())
    if declared_inputs:
        out["declared_inputs"] = _declared(declared_inputs)
    if declared_outputs:
        out["declared_outputs"] = _declared(declared_outputs)
    return out


def mark_disabled(row: dict[str, Any], spec: Any) -> dict[str, Any]:
    """A switched-off tool as every entry says it: `disabled`, not available, and why.

    The program is still there, so `describe` alone says available; the other
    five entries (template list, preflight, submit, find_tools, the per-turn block) all read
    tool_status, which answers "disabled" with this same message.
    """
    row["source"], row["state"] = "disabled", "disabled"
    row["available"], row["verified"] = False, True
    row["unavailable_reason"] = tool_settings.disabled_message(spec)
    row["reason_code"] = None
    row["note"] = None
    return row


def describe_view(view: registry.RegistryView, locate: registry.Locator) -> list[dict[str, Any]]:
    """Every tool in the view by name — switched-off ones too, marked `enabled: false`.

    `verification` is the cheap branch here, on purpose: this runs once per tool
    in the view, and the authoritative answer re-reads every byte of a pack
    (measured at roughly 300 MB/s — one 38 MB pack is 120 ms). A list that
    verified each entry would spend seconds before showing anything. The cheap
    branch cannot report a verdict, so the cost is not bought with a claim.
    """
    specs = {**view.disabled, **view.tools}
    rows = []
    for n in sorted(specs):
        row = {**describe(specs[n], locate), "enabled": n in view.tools,
               "verification": pack_verification.unassessed(n, _verification_root(specs[n]))}
        if n not in view.tools:
            mark_disabled(row, specs[n])
        rows.append(row)
    return rows


def runtime_of(spec: Any) -> dict[str, Any]:
    """Which runtime starts this tool and how its command line starts, as declared.

    `program`: java / python / wine when the launcher (or, without one, the
    program itself) is that runtime, else native. `declared`: the manifest's
    `runtime:` (a runtime needed beyond the program, e.g. a script that calls
    wine), None when absent. `invocation`: the declared start of the command
    line, pieces other than `binary` and `const:` left as written.
    """
    from .toolpacks import runtime_kind
    launcher = getattr(spec, "launcher", None)
    pieces = tuple(getattr(spec, "invocation", ()) or ())
    first = launcher or (pieces[0] if pieces else getattr(spec, "default_binary", ""))
    return {"program": runtime_kind(first) or "native",
            "declared": getattr(spec, "runtime", "") or None,
            "invocation": " ".join(pieces) or None}


_META_NATIVE_OPTIONS = frozenset({
    "--help", "-h", "--version", "-V", "--doc", "--help-filter", "--show-examples",
})


@lru_cache(maxsize=64)
def _read_flag_synonyms(path_str: str) -> tuple[tuple[str, ...], ...]:
    path = Path(path_str)
    if not path.is_file():
        return ()
    groups = [
        tuple(line.split())
        for raw in path.read_text(encoding="utf-8").splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    ]
    return tuple(g for g in groups if len(g) >= 2)


@lru_cache(maxsize=64)
def _read_native_options(path_str: str) -> tuple[str, ...]:
    path = Path(path_str)
    if not path.is_file():
        return ()
    opts = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return tuple(sorted(opts))


def _docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if not node.body or not isinstance(node.body[0], ast.Expr):
            continue
        val = node.body[0].value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            docs.add(val)
    return docs


def _ast_code_strings(py_path: Path) -> list[str]:
    if not py_path.is_file():
        return []
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    docs = _docstring_nodes(tree)
    return [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs
    ]


def _yaml_strings(node: Any, out: list[str]) -> None:
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, list):
        for item in node:
            _yaml_strings(item, out)
    elif isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str):
                out.append(k)
            _yaml_strings(v, out)


@lru_cache(maxsize=64)
def _tool_run_source(tool_name: str) -> str:
    d = _builtin_tool_dir(tool_name)
    if d is None:
        return ""
    parts: list[str] = []
    yaml_path = d / "meta.yml"
    if yaml_path.is_file():
        raw = yaml_fast.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and raw.get("run") is not None:
            _yaml_strings(raw["run"], parts)
            parts.extend(_wrapper_script_strings(d, tool_name, raw["run"]))
    return "\n".join(parts)


def _wrapper_script_strings(tool_dir: Path, tool_name: str, run: Any) -> list[str]:
    """A wrapper spells its native options in its script, not in the run declaration."""
    if not isinstance(run, dict) or run.get("form") != "wrapper":
        return []
    try:
        decl = validate_wrapper(tool_dir.parents[1], tool_dir, tool_name, run)
    except DeclarationError:
        return []   # the pack loader reports the declaration; nothing safe to read here
    if decl.script_path.suffix == ".py":
        return _ast_code_strings(decl.script_path)
    return [decl.script_path.read_text(encoding="utf-8")]


def native_options(spec: Any) -> tuple[str, ...]:
    """Native CLI flags or config keys captured from the tool's own help/template."""
    if getattr(spec, "origin", None) != "builtin":
        return ()
    d = _builtin_tool_dir(spec.name)
    if d is None:
        return ()
    return _read_native_options(str(d / "native-options.txt"))


def _hatch_mapped(spec: Any, opts: tuple[str, ...]) -> set[str]:
    mapped = set(getattr(spec, "param_defs", None) or ())
    patterns: list[str] = []
    for h in getattr(spec, "escape_hatches", ()):
        mapped.update(getattr(h, "aliases", ()) or ())
        mapped.update(getattr(h, "splits", ()) or ())
        mapped.update(getattr(h, "conflicts", ()) or ())
        patterns.extend(getattr(h, "conflict_patterns", ()) or ())
    if patterns:
        compiled = [re.compile(p) for p in patterns]
        mapped.update(o for o in opts if any(rx.match(o) for rx in compiled))
    return mapped


def _expand_synonyms(tool_name: str, mapped: set[str]) -> None:
    d = _builtin_tool_dir(tool_name)
    if d is None:
        return
    path = d / "native-option-synonyms.txt"
    for group in _read_flag_synonyms(str(path)):
        if any(flag in mapped for flag in group):
            mapped.update(group)


def mapped_native_options(spec: Any) -> frozenset[str]:
    """Subset of ``native_options(spec)`` already mapped by declared params or execution hooks."""
    opts = native_options(spec)
    if not opts:
        return frozenset()
    mapped = _hatch_mapped(spec, opts)
    if any(o.startswith("-") for o in opts):
        pdefs = (getattr(spec, "param_defs", None) or {}).values()
        mapped.update(
            f"--{ev}"
            for pd in pdefs
            for ev in (getattr(pd, "enum_values", None) or ())
            if isinstance(ev, str)
        )
    src = _tool_run_source(spec.name)
    if src:
        mapped.update(
            o for o in opts
            if o not in mapped and re.search(rf"(?<![A-Za-z0-9_-]){re.escape(o)}(?![A-Za-z0-9_-])", src)
        )
    _expand_synonyms(spec.name, mapped)
    return frozenset(o for o in opts if o in mapped)


def unmapped_native_options(spec: Any) -> list[str]:
    """Sorted unmapped native options for tools with an escape hatch (excluding meta options)."""
    if not getattr(spec, "escape_hatches", ()):
        return []
    opts = native_options(spec)
    if not opts:
        return []
    mapped = mapped_native_options(spec)
    return [o for o in opts if o not in mapped and o not in _META_NATIVE_OPTIONS]


def detail(spec: Any, locate: registry.Locator, *, enabled: bool = True) -> dict[str, Any]:
    """One tool with its full parameter schema, and a verdict it paid for.

    A single tool is affordable to verify, and this is where someone is
    deciding about this tool in particular — so the record is compared against
    the bytes that are there now. A pack with no directory of its own (anything
    in-tree) can only take the cheap branch: there is nothing to fingerprint.
    """
    out = describe(spec, locate)
    if not enabled:
        mark_disabled(out, spec)
    out["params_schema"] = build_json_schema(spec.param_defs)
    out["core_params"] = [n for n, p in spec.param_defs.items() if p.primary]
    out["runtime"] = runtime_of(spec)
    unmapped = unmapped_native_options(spec)
    out["unmapped_native_options"] = unmapped
    out["unmapped_native_options_count"] = len(unmapped)
    where = _install_dir(spec)
    root = _verification_root(spec)
    out["verification"] = (pack_verification.assess(spec.name, where, root) if where is not None
                           else pack_verification.unassessed(spec.name, root))
    return out


def verify_installed(spec: Any) -> dict[str, Any]:
    """The authoritative verdict for one tool, for a caller outside this module.

    The same two lines `detail` runs, exposed rather than copied: `_install_dir`
    holds the rule that only a registered user pack has bytes a verdict can be
    about, and that rule has to stay written down once. Copying it into the
    execution path is how two entries end up disagreeing later — this track
    just finished repairing one such pair.
    """
    where = _install_dir(spec)
    if where is None:
        return pack_verification.unassessed(spec.name, _verification_root(spec))
    return pack_verification.assess(spec.name, where, _verification_root(spec))

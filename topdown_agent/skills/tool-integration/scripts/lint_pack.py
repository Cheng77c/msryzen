#!/usr/bin/env python3
"""Lint a draft tool pack for agent integration pitfalls not checked by the platform (L5S s2.5, A8).

Most lint findings are advisory warnings; they must stay disjoint from platform
validation errors (packs.load_suite / user_packs.inspect). Two findings are errors
(LINT_ERROR_CODES, non-zero exit) because they put the probe's raw text into the
register_toolpack / find_tools receipts, which the parent thread reads:
PROBE_TEXT_COPIED (a free-text field overlaps help.txt / tool.ini by the
evaluation checker's rule: 40-character window with at least 24 letters or
digits, program and option names removed) and DRAFT_PLACEHOLDER_LEFT (an
unreplaced scaffold_manifest.py placeholder). Also fails when tool.yaml is
missing or unreadable.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _scriptkit.envelope import emit_error, emit_ok

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "schema.json"
DEFAULT_MAX_MB = 200.0
HELP_TIMEOUT_S = 10.0

LINT_WARNING_CODES = frozenset({
    "MODE_SWITCH_EXPOSED",
    "RESULT_SETTING_HARDCODED",
    "WRAPPER_FLAG_UNDEFINED",
    "PACK_TOO_LARGE",
    "PROBE_FILES_NOT_FOUND",
})

#: Errors, not warnings: the exit code is non-zero and the pack must be fixed before `check`.
LINT_ERROR_CODES = frozenset({
    "SCHEMA_INVALID",
    "PROBE_TEXT_COPIED",
    "DRAFT_PLACEHOLDER_LEFT",
})

#: Same marker scaffold_manifest.py writes into summary and parameter descriptions.
PLACEHOLDER = "TODO(subagent)"
#: The evaluation checker's window rule (tool_integration.py: TILE, MIN_ALNUM).
TILE = 40
MIN_ALNUM = 24
PROBE_FILES = ("help.txt", "tool.ini")
#: Fields named in the top-level next_step of a lint error.
MAX_LISTED_FIELDS = 5

_MODE_NAME_RE = re.compile(
    r"(?:^|_)(?:dry_run|check_only|validate_only|only_check|only_validate|"
    r"version|version_check|print_version|show_version|help|show_help|print_help|"
    r"write_ini|no_run|just_check)$",
    re.I,
)
_MODE_DESC_RE = re.compile(
    r"\b(?:dry[- ]?run|check[- ]?only|validate[- ]?only|only (?:validate|check)|"
    r"show version|print version|show help|print help|write[_ ]ini|exit after)\b"
    r"|仅校验|仅检查|只检查|试运行|显示版本|打印帮助",
    re.I,
)
_FLAG_EXTRACT_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9_-]*")


def _warning(code: str, field: str, message: str, next_step: str) -> dict[str, str]:
    return {"code": code, "field": field, "message": message, "next_step": next_step}


def _error(code: str, field: str, message: str, next_step: str) -> dict[str, str]:
    if code not in LINT_ERROR_CODES:
        raise ValueError(f"unknown lint error code {code!r}")
    return {"code": code, "field": field, "message": message, "next_step": next_step}


def _check_mode_switches(doc: dict[str, Any]) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    for item in doc.get("params") or ():
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        ptype = str(item.get("type") or "")
        desc = str(item.get("description") or "")
        if _MODE_NAME_RE.search(name) or (ptype == "bool" and _MODE_DESC_RE.search(desc)):
            warnings.append(_warning(
                "MODE_SWITCH_EXPOSED",
                f"params.{name}",
                f"parameter {name!r} looks like a help/version/dry-run mode switch rather than a scientific setting",
                f"remove {name!r} from params so callers cannot toggle off real execution",
            ))
    return warnings


def _extract_run_tokens(doc: dict[str, Any]) -> list[str]:
    run = doc.get("run")
    if not isinstance(run, dict):
        return []
    tokens: list[str] = []
    argv_blk = run.get("argv")
    if isinstance(argv_blk, dict):
        tokens.extend(str(t) for t in (argv_blk.get("args") or ()))
    steps_blk = run.get("steps")
    step_list = steps_blk.get("steps") if isinstance(steps_blk, dict) else steps_blk
    if isinstance(step_list, list):
        for step in step_list:
            if isinstance(step, dict):
                tokens.extend(str(t) for t in (step.get("args") or ()))
    return tokens


def _collect_overridden_refs(doc: dict[str, Any], arg_tokens: list[str]) -> set[str]:
    param_defaults = {
        str(p.get("name")): str(p.get("default") or "")
        for p in (doc.get("params") or ())
        if isinstance(p, dict) and p.get("name")
    }
    used_params: set[str] = set()
    for tok in arg_tokens:
        if any(tok.startswith(prefix) for prefix in ("flag:", "opt:", "switch:")):
            used_params.add(tok.rsplit(":", 1)[-1])
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    argv_blk = run.get("argv") if isinstance(run.get("argv"), dict) else {}
    if argv_blk.get("param_style") or argv_blk.get("param_flags"):
        used_params.update(param_defaults)
    cfg = _extract_run_config(doc)
    for fld in cfg.get("fields") or ():
        if isinstance(fld, dict):
            src = str(fld.get("from") or "")
            if src.startswith(("param:", "params:")):
                used_params.update(part.strip() for part in src.split(":", 1)[1].split(",") if part.strip())
    return {param_defaults[p] for p in used_params if p in param_defaults and param_defaults[p]}


def _extract_run_config(doc: dict[str, Any]) -> dict[str, Any]:
    run = doc.get("run")
    if not isinstance(run, dict):
        return {}
    if isinstance(run.get("config"), dict):
        return run["config"]
    if isinstance(run.get("argv"), dict) and isinstance(run["argv"].get("config"), dict):
        return run["argv"]["config"]
    return {}


def _is_script_resource(rel: str) -> bool:
    return rel.startswith("scripts/")


def _check_hardcoded_settings(doc: dict[str, Any]) -> list[dict[str, str]]:
    tokens = _extract_run_tokens(doc)
    overridden = _collect_overridden_refs(doc, tokens)
    warnings: list[dict[str, str]] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok.startswith("const:-"):
            flag = tok[len("const:"):]
            if flag not in seen:
                seen.add(flag)
                warnings.append(_warning(
                    "RESULT_SETTING_HARDCODED",
                    "run",
                    f"hardcoded option {flag!r} cannot be changed by any tool parameter",
                    f"expose a parameter in params and replace {tok!r} with opt:/flag:/switch:",
                ))
        elif tok.startswith("pack:"):
            rel = tok[len("pack:"):]
            if not _is_script_resource(rel) and tok not in overridden and tok not in seen:
                seen.add(tok)
                warnings.append(_warning(
                    "RESULT_SETTING_HARDCODED",
                    "run",
                    f"bundled resource {rel!r} is referenced directly without a parameter override",
                    f"add a parameter or config field mapping so callers can override {rel!r}",
                ))
    cfg = _extract_run_config(doc)
    tmpl = cfg.get("template")
    if isinstance(tmpl, str) and tmpl.startswith("pack:") and tmpl not in overridden and tmpl not in seen:
        warnings.append(_warning(
            "RESULT_SETTING_HARDCODED",
            "run.config.template",
            f"bundled template {tmpl!r} has no parameter overriding its path",
            "add a config override or verify all scientifically relevant keys are mapped from params",
        ))
    return warnings


def _find_wrapper_script(pack_dir: Path, doc: dict[str, Any]) -> tuple[str | None, Path | None]:
    binary = doc.get("binary") if isinstance(doc.get("binary"), dict) else {}
    prog = str(binary.get("program") or "")
    interp = str(binary.get("launcher") or binary.get("runtime") or prog or "")
    if prog.startswith("pack:scripts/") or prog.startswith("scripts/"):
        rel = prog[len("pack:"):] if prog.startswith("pack:") else prog
        candidate = (pack_dir / rel).resolve()
        if candidate.is_file() and candidate.is_relative_to(pack_dir.resolve()):
            return interp, candidate
    script_rel = binary.get("script")
    if isinstance(script_rel, str) and script_rel:
        candidate = (pack_dir / script_rel).resolve()
        if candidate.is_file() and candidate.is_relative_to(pack_dir.resolve()):
            return interp, candidate
    for tok in _extract_run_tokens(doc):
        rel = tok[len("pack:"):] if tok.startswith("pack:scripts/") else tok if tok.startswith("scripts/") else ""
        if rel:
            candidate = (pack_dir / rel).resolve()
            if candidate.is_file() and candidate.is_relative_to(pack_dir.resolve()):
                return interp, candidate
    return None, None


def _run_wrapper_help(prog: str | None, script: Path, cwd: Path) -> str:
    if script.suffix == ".py":
        interp = sys.executable
    elif prog and os.path.isabs(prog):
        interp = prog
    elif prog:
        interp = shutil.which(prog) or prog
    else:
        interp = str(script)
    cmd = [interp, str(script), "--help"] if interp != str(script) else [str(script), "--help"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=HELP_TIMEOUT_S,
        )
        return proc.stdout + "\n" + proc.stderr
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _configured_long_flags(doc: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    seen: set[str] = set()

    def _add(flag: str) -> None:
        if flag.startswith("--") and flag not in ("--help", "--version") and flag not in seen:
            seen.add(flag)
            flags.append(flag)

    for tok in _extract_run_tokens(doc):
        for match in _FLAG_EXTRACT_RE.findall(tok):
            _add(match)
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    argv_blk = run.get("argv") if isinstance(run.get("argv"), dict) else {}
    pflags = argv_blk.get("param_flags") if isinstance(argv_blk.get("param_flags"), dict) else {}
    for val in pflags.values():
        for match in _FLAG_EXTRACT_RE.findall(str(val)):
            _add(match)
    if argv_blk.get("param_style") == "gnu":
        for p in doc.get("params") or ():
            if isinstance(p, dict) and p.get("name"):
                pname = str(p["name"])
                raw = pflags.get(pname)
                _add(str(raw) if raw else f"--{pname}")
    return flags


def _check_wrapper_flags(pack_dir: Path, doc: dict[str, Any]) -> list[dict[str, str]]:
    prog, script = _find_wrapper_script(pack_dir, doc)
    if script is None:
        return []
    configured = _configured_long_flags(doc)
    if not configured:
        return []
    help_text = _run_wrapper_help(prog, script, pack_dir)
    declared = set(_FLAG_EXTRACT_RE.findall(help_text))
    if not declared:
        return []
    missing = [f for f in configured if f not in declared and f.replace("_", "-") not in declared]
    if not missing:
        return []
    return [_warning(
        "WRAPPER_FLAG_UNDEFINED",
        "run",
        f"wrapper script {script.name} --help does not advertise flag(s): {', '.join(missing)}",
        "align meta.yml flags with the wrapper script's argparse options so arguments are not ignored",
    )]


def _safe_file_size(fpath: Path) -> int:
    if fpath.is_symlink():
        return 0
    try:
        return fpath.stat().st_size
    except OSError:
        return 0


def _check_pack_size(pack_dir: Path, max_bytes: int) -> list[dict[str, str]]:
    total = 0
    for root, _, files in os.walk(pack_dir, followlinks=False):
        total += sum(_safe_file_size(Path(root) / fname) for fname in files)
    if total <= max_bytes:
        return []
    mb = total / (1024 * 1024)
    limit_mb = max_bytes / (1024 * 1024)
    return [_warning(
        "PACK_TOO_LARGE",
        "pack_dir",
        f"tool pack size is {mb:.2f} MB (limit {limit_mb:.1f} MB)",
        "keep source trees and intermediate build artifacts in /tmp/build-<name>/ instead of inside the pack",
    )]


def _iter_strings(node: Any, path: str):
    """(field path, text) for every string in the manifest; list items are keyed by their name or role."""
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for key, val in node.items():
            yield from _iter_strings(val, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, val in enumerate(node):
            label = str(val.get("name") or val.get("role") or i) if isinstance(val, dict) else str(i)
            yield from _iter_strings(val, f"{path}.{label}" if path else label)


def _check_placeholders(doc: dict[str, Any]) -> list[dict[str, str]]:
    return [
        _error(
            "DRAFT_PLACEHOLDER_LEFT",
            field,
            f"{field} still holds the {PLACEHOLDER} placeholder from scaffold_manifest.py",
            f"replace {field} with a description written in your own words, then rerun lint_pack.py",
        )
        for field, text in _iter_strings(doc, "")
        if PLACEHOLDER in text
    ]


def _norm(text: str) -> str:
    text = re.sub(r"\\[nrt]", " ", text or "")
    return re.sub(r"\s+", " ", text.replace('\\"', '"')).strip()


def _fold(text: str, drop: set[str]) -> str:
    """Whitespace folded; program names, option names (-in, --help) and INI item names removed (the checker's fold)."""
    text = _norm(text)
    for d in sorted({x for x in drop if x}, key=len, reverse=True):
        text = re.sub(re.escape(d), " ", text, flags=re.I)
    text = re.sub(r"(?<![\w.])--?[A-Za-z][A-Za-z0-9_:.-]*", " ", text)
    text = re.sub(r'\bname="[^"]*"', " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _windows(text: str) -> set[str]:
    return {
        text[i:i + TILE]
        for i in range(max(0, len(text) - TILE + 1))
        if sum(ch.isalnum() for ch in text[i:i + TILE]) >= MIN_ALNUM
    }


def _lexical(path: Path) -> bool:
    """True when no component of the path is a symlink (realpath equals the lexical absolute path)."""
    return os.path.realpath(path) == os.path.abspath(path)


def _plain_file(path: Path) -> bool:
    """A regular file reached without any symlink (the probe folder is workspace data, not trusted)."""
    return path.is_file() and _lexical(path)


def _plain_dir(path: Path) -> bool:
    return path.is_dir() and _lexical(path)


def _has_probe_files(directory: Path) -> bool:
    return _plain_dir(directory) and any(_plain_file(directory / n) for n in PROBE_FILES)


def _program_name(doc: dict[str, Any]) -> str:
    binary = doc.get("binary") if isinstance(doc.get("binary"), dict) else {}
    return Path(str(binary.get("program") or "")).name


def _probe_json_program(directory: Path) -> str:
    if not _plain_file(directory / "probe.json"):
        return ""
    try:
        data = json.loads((directory / "probe.json").read_text(encoding="utf-8", errors="replace"))
        return Path(str(data.get("program") or "")).name
    except (OSError, ValueError, AttributeError):
        return ""


def _probe_root_for(suite_dir: Path) -> Path:
    resolved = suite_dir.resolve()
    if resolved.parent.parent.name == "toolpacks":
        return resolved.parent.parent.parent / "integrations"
    return resolved.parent.parent / "integrations"


def _probe_dir_for(suite_dir: Path, doc: dict[str, Any], override: Path | None) -> Path:
    """Where probe_tool.py left help.txt / tool.ini for this pack."""
    if override is not None:
        return override
    suite_name = suite_dir.resolve().parent.name
    tool_id = str(doc.get("id") or doc.get("name") or "")
    root = _probe_root_for(suite_dir)
    prog = _program_name(doc)
    names = [n for n in (tool_id, suite_name, prog) if n]
    for n in names:
        if n == Path(n).name and _has_probe_files(root / n):
            return root / n
    if _plain_dir(root):
        lowered = {n.lower() for n in names}
        for sub in sorted(root.iterdir()):
            if _has_probe_files(sub) and (
                sub.name.lower() in lowered or (prog and _probe_json_program(sub) == prog)
            ):
                return sub
    return root / (tool_id or suite_name)


def _check_probe_text(
    suite_dir: Path, doc: dict[str, Any], probe_dir: Path, *, prefix: str = "",
) -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    """(errors, warnings, status line) comparing the manifest's free text with the probe's help.txt and tool.ini."""
    found = [probe_dir / n for n in PROBE_FILES if _plain_dir(probe_dir) and _plain_file(probe_dir / n)]
    if not found:
        status = f"skipped: no {' or '.join(PROBE_FILES)} under {probe_dir}"
        warning = _warning(
            "PROBE_FILES_NOT_FOUND",
            "probe_dir",
            f"{status}; the manifest text was not compared with the probe text",
            "rerun lint_pack.py with --probe-dir <.msryzen/integrations/NAME> naming the folder that holds help.txt",
        )
        return [], [warning], status
    prog = str(doc["binary"].get("program") or "") if isinstance(doc.get("binary"), dict) else ""
    drop = {
        suite_dir.resolve().parent.name,
        str(doc.get("id") or doc.get("name") or ""),
        prog,
        Path(prog).name,
        _probe_json_program(probe_dir),
    }
    tiles: dict[str, str] = {}
    for f in found:
        for t in _windows(_fold(f.read_text(encoding="utf-8", errors="replace"), drop)):
            tiles.setdefault(t, f.name)
    errors: list[dict[str, str]] = []
    for field, text in _iter_strings(doc, prefix):
        hit = _windows(_fold(text, drop)) & tiles.keys()
        if hit:
            sample = sorted(hit)[0]
            errors.append(_error(
                "PROBE_TEXT_COPIED",
                field,
                f"{field} repeats {tiles[sample]} wording ({len(hit)} overlapping {TILE}-character windows, "
                f"e.g. {sample!r})",
                f"rewrite {field} in your own words; do not keep text taken from help.txt or tool.ini",
            ))
    names = ", ".join(f.name for f in found)
    return errors, [], f"checked against {names}: {len(errors)} field(s) overlap"


def _resolve_suite_dir(pack_dir: Path) -> tuple[Path | None, str | None]:
    """Return ``(suite_dir, error_code)`` where error_code is None, LEGACY_PACK_FORMAT, or MANIFEST_NOT_FOUND."""
    if not pack_dir.is_dir():
        return None, "MANIFEST_NOT_FOUND"
    if (pack_dir / "tool.yaml").is_file():
        return None, "LEGACY_PACK_FORMAT"
    if (pack_dir / "suite.yml").is_file():
        return pack_dir, None
    children = [p for p in sorted(pack_dir.iterdir()) if p.is_dir() and not p.name.startswith((".", "_"))]
    if any((c / "tool.yaml").is_file() for c in children):
        return None, "LEGACY_PACK_FORMAT"
    suites = [c for c in children if (c / "suite.yml").is_file()]
    if len(suites) == 1:
        return suites[0], None
    return None, "MANIFEST_NOT_FOUND"


def _load_pack_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    return raw["suite"], raw["meta"]


def _format_schema_errors(validator: Draft202012Validator, data: Any, file_label: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.absolute_path))):
        where = ".".join(str(p) for p in err.absolute_path) or "<top level>"
        field = f"{file_label}:{where}"
        out.append(_error(
            "SCHEMA_INVALID",
            field,
            f"{file_label}: {where}: {err.message}",
            f"fix {where} in {file_label} to match packs/schema.py (`scaffold_manifest.py --schema`)",
        ))
    return out


def _validate_suite_and_metas(
    suite_dir: Path, suite_doc: dict[str, Any], metas: list[tuple[Path, dict[str, Any]]],
) -> list[dict[str, str]]:
    suite_schema, meta_schema = _load_pack_schemas()
    suite_val = Draft202012Validator(suite_schema)
    meta_val = Draft202012Validator(meta_schema)
    errors = _format_schema_errors(suite_val, suite_doc, "suite.yml")
    resolved = suite_dir.resolve()
    if isinstance(suite_doc.get("id"), str) and suite_doc["id"] != resolved.parent.name:
        errors.append(_error(
            "SCHEMA_INVALID", "suite.yml:id",
            f"suite.yml: id {suite_doc['id']!r} does not match suite directory {resolved.parent.name!r}",
            "set suite.yml id to match the <suite> directory name",
        ))
    if isinstance(suite_doc.get("version"), str) and suite_doc["version"] != resolved.name:
        errors.append(_error(
            "SCHEMA_INVALID", "suite.yml:version",
            f"suite.yml: version {suite_doc['version']!r} does not match version directory {resolved.name!r}",
            "set suite.yml version to match the <version> directory name",
        ))
    for tool_dir, meta_doc in metas:
        rel = f"tools/{tool_dir.name}/meta.yml"
        errors.extend(_format_schema_errors(meta_val, meta_doc, rel))
        if isinstance(meta_doc.get("id"), str) and meta_doc["id"] != tool_dir.name:
            errors.append(_error(
                "SCHEMA_INVALID", f"{rel}:id",
                f"{rel}: id {meta_doc['id']!r} does not match directory name {tool_dir.name!r}",
                "set meta.yml id to match tools/<tool>/",
            ))
        if "hooks" in meta_doc:
            errors.append(_error(
                "SCHEMA_INVALID", f"{rel}:hooks",
                f"{rel}: hooks: Python hooks have been removed",
                "remove hooks from meta.yml and declare execution under run: "
                "(command/config/steps/wrapper), input_rules, and checks",
            ))
        run_doc = meta_doc.get("run")
        if isinstance(run_doc, dict) and (run_doc.get("form") == "hooks" or run_doc.get("kind") == "hooks"):
            errors.append(_error(
                "SCHEMA_INVALID", f"{rel}:run",
                f"{rel}: run: 'hooks' form/kind has been removed",
                "migrate run: to form: command, config, steps, or wrapper",
            ))
        mods_doc = meta_doc.get("modifications")
        if isinstance(mods_doc, dict) and mods_doc.get("evidence") == "hook":
            errors.append(_error(
                "SCHEMA_INVALID", f"{rel}:modifications.evidence",
                f"{rel}: modifications.evidence: 'hook' has been removed",
                "migrate modifications.evidence to 'none' or a declarative checks/<file>.yml check",
            ))
        hooks_py = tool_dir / "hooks.py"
        if hooks_py.exists() or hooks_py.is_symlink():
            errors.append(_error(
                "SCHEMA_INVALID", f"tools/{tool_dir.name}/hooks.py",
                f"tools/{tool_dir.name}/hooks.py: Python hooks have been removed",
                "remove hooks.py and declare execution under run: "
                "(command/config/steps/wrapper), input_rules, and checks",
            ))
    return errors


def _read_yaml_dict(path: Path, label: str) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{label} top level must be a mapping")
    return doc


def _read_suite_manifests(suite_dir: Path) -> tuple[dict[str, Any], list[tuple[Path, dict[str, Any]]]]:
    suite_doc = _read_yaml_dict(suite_dir / "suite.yml", "suite.yml")
    tools_root = suite_dir / "tools"
    metas: list[tuple[Path, dict[str, Any]]] = []
    if tools_root.is_dir():
        for tdir in sorted(p for p in tools_root.iterdir() if p.is_dir() and (p / "meta.yml").is_file()):
            metas.append((tdir, _read_yaml_dict(tdir / "meta.yml", f"tools/{tdir.name}/meta.yml")))
    return suite_doc, metas


def lint_pack(
    suite_dir: Path, *, max_bytes: int, probe_dir: Path | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    """(errors, warnings, probe text status) for a pack_schema 1 suite directory."""
    suite_doc, metas = _read_suite_manifests(suite_dir)
    if not metas:
        raise FileNotFoundError(f"no tools/<tool>/meta.yml under {suite_dir}")
    errors = _validate_suite_and_metas(suite_dir, suite_doc, metas)
    errors.extend(_check_placeholders(suite_doc))
    warnings: list[dict[str, str]] = []
    probe_statuses: list[str] = []
    multi = len(metas) > 1
    for tool_dir, meta_doc in metas:
        prefix = f"tools.{tool_dir.name}" if multi else ""
        errors.extend(_check_placeholders(meta_doc))
        p_err, p_warn, p_status = _check_probe_text(
            suite_dir, meta_doc, _probe_dir_for(suite_dir, meta_doc, probe_dir), prefix=prefix,
        )
        errors.extend(p_err)
        warnings.extend(p_warn)
        probe_statuses.append(p_status)
        warnings.extend(_check_mode_switches(meta_doc))
        warnings.extend(_check_hardcoded_settings(meta_doc))
        warnings.extend(_check_wrapper_flags(tool_dir, meta_doc))
    warnings.extend(_check_pack_size(suite_dir, max_bytes))
    return errors, warnings, "; ".join(probe_statuses)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Check a draft tool pack for schema and integration pitfalls.")
    ap.add_argument("pack_dir", type=Path, help="Path to draft pack folder (<suite>/<version> or <suite>)")
    ap.add_argument("--probe-dir", type=Path, default=None,
                    help="Folder with probe_tool.py's help.txt / tool.ini (default: .msryzen/integrations/<pack name>)")
    ap.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB, help="Pack size warning threshold in MB")
    return ap


def _emit_lint_errors(
    pack_dir: Path, errors: list[dict[str, str]], warnings: list[dict[str, str]], probe_status: str,
) -> int:
    first = errors[0]
    listed = ", ".join(e["field"] for e in errors[:MAX_LISTED_FIELDS])
    more = f" (+{len(errors) - MAX_LISTED_FIELDS} more)" if len(errors) > MAX_LISTED_FIELDS else ""
    next_step = (
        f"{len(errors)} error(s), fields: {listed}{more}; fix each reported field "
        "(schema errors, placeholders, or copied probe wording), then rerun lint_pack.py"
    )
    message = f"{len(errors)} lint error(s); first: {first['message']}"
    detail = {"pack_dir": str(pack_dir), "errors": errors, "warnings": warnings, "probe_text_check": probe_status}
    if first["code"] == "SCHEMA_INVALID":
        return emit_error("SCHEMA_INVALID", message, next_step, field=first["field"], data=detail)
    if first["code"] == "DRAFT_PLACEHOLDER_LEFT":
        return emit_error("DRAFT_PLACEHOLDER_LEFT", message, next_step, field=first["field"], data=detail)
    return emit_error("PROBE_TEXT_COPIED", message, next_step, field=first["field"], data=detail)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    pack_dir = args.pack_dir
    suite_dir, err_code = _resolve_suite_dir(pack_dir)
    if err_code == "LEGACY_PACK_FORMAT":
        return emit_error(
            "LEGACY_PACK_FORMAT",
            f"legacy tool.yaml detected under {pack_dir}; "
            "rebuild in <suite>/<version>/{suite.yml, tools/<tool>/meta.yml}",
            "rebuild the draft in the new suite.yml + tools/<tool>/meta.yml format and rerun lint_pack.py",
            field="pack_dir",
        )
    if suite_dir is None:
        return emit_error(
            "MANIFEST_NOT_FOUND",
            f"missing suite.yml under {pack_dir}",
            "pass a draft directory containing <suite>/<version>/suite.yml and tools/<tool>/meta.yml",
            field="pack_dir",
        )
    try:
        errors, warnings, probe_status = lint_pack(
            suite_dir, max_bytes=max(1, int(args.max_mb * 1024 * 1024)), probe_dir=args.probe_dir)
    except FileNotFoundError as exc:
        return emit_error(
            "MANIFEST_NOT_FOUND",
            str(exc),
            "write tools/<tool>/meta.yml inside the suite directory and rerun lint_pack.py",
            field="pack_dir",
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return emit_error(
            "MANIFEST_UNREADABLE",
            f"cannot parse manifests under {suite_dir}: {exc}",
            "fix the YAML syntax in suite.yml / meta.yml and rerun lint_pack.py",
            field="pack_dir",
        )
    if errors:
        return _emit_lint_errors(suite_dir, errors, warnings, probe_status)
    if warnings:
        nxt = (
            f"review {len(warnings)} warning(s), edit meta.yml if needed, "
            f"then register_toolpack(action='check', path='{suite_dir}')"
        )
    else:
        nxt = f"no lint warnings; run register_toolpack(action='check', path='{suite_dir}')"
    if any(w["code"] == "PROBE_FILES_NOT_FOUND" for w in warnings):
        nxt += "; probe text not compared: rerun with --probe-dir <.msryzen/integrations/NAME> holding help.txt"
    data = {"pack_dir": str(suite_dir), "errors": [], "warnings": warnings, "probe_text_check": probe_status}
    return emit_ok(data, next=nxt)


if __name__ == "__main__":
    raise SystemExit(main())

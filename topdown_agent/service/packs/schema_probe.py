"""Probe and detect-only schema validation shared by suite.yml and packs/_detect/*.yml."""
from __future__ import annotations

import fnmatch
import re
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from .schema_common import format_schema_error

PACK_SCHEMA = 1

_BOOL = {"type": "boolean"}
_NAME = {"type": "string", "pattern": "^[a-z0-9]+(-[a-z0-9]+)*$"}


def _obj(props: dict[str, Any], *, required: tuple[str, ...] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        out["required"] = list(required)
    return out


_PROBE_FILE_PATTERN: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^[^/\\\x00]+$",
    "not": {"pattern": r"\.\."},
}
_PROBE_VERSION_SCHEMA: dict[str, Any] = _obj({
    "cmd": {
        "type": "array",
        "minItems": 1,
        "maxItems": 16,
        "items": {"type": "string", "minLength": 1},
    },
    "regex": {"type": "string", "minLength": 1, "maxLength": 1024},
    "file_version": _BOOL,
    "timeout_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 30},
})
_PROBE_SMOKE_SCHEMA: dict[str, Any] = _obj(
    {
        "args": {"type": "array", "items": {"type": "string"}},
        "expect_regex": {"type": "string", "minLength": 1, "maxLength": 1024},
    },
    required=("args", "expect_regex"),
)
PROBE_SCHEMA: dict[str, Any] = _obj({
    "files": {"type": "array", "items": _PROBE_FILE_PATTERN},
    "uninstall_names": {
        "type": "array",
        "items": {"type": "string", "minLength": 1, "maxLength": 256},
    },
    "version": _PROBE_VERSION_SCHEMA,
    "smoke": _PROBE_SMOKE_SCHEMA,
    "reported_as": {"type": "object", "additionalProperties": {"type": "string", "minLength": 1}},
    "companions": {"type": "array", "items": _NAME, "uniqueItems": True},
})


def detect_json_schema() -> dict[str, Any]:
    """JSON Schema for packs/_detect/<name>.yml detect-only probe entries."""
    detect_probe = {
        **PROBE_SCHEMA,
        "properties": {
            **PROBE_SCHEMA["properties"],
            "files": {"type": "array", "minItems": 1, "items": _PROBE_FILE_PATTERN},
        },
        "required": ["files"],
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"detect.yml (pack_schema {PACK_SCHEMA})",
        **_obj(
            {
                "pack_schema": {"const": PACK_SCHEMA},
                "id": _NAME,
                "label": {"type": "string", "minLength": 1},
                "probe": detect_probe,
            },
            required=("pack_schema", "id", "label", "probe"),
        ),
    }


_DETECT_VALIDATOR = Draft202012Validator(detect_json_schema())
_PROBE_VALIDATOR = Draft202012Validator(PROBE_SCHEMA)

_SCENARIO_ITEM_SCHEMA: dict[str, Any] = _obj(
    {
        "id": _NAME,
        "required_tools": {"type": "array", "minItems": 1, "items": _NAME, "uniqueItems": True},
        "candidate_modules": {"type": "array", "items": _NAME, "uniqueItems": True},
        "restricted": {"type": "array", "items": _NAME, "uniqueItems": True},
    },
    required=("id", "required_tools", "candidate_modules"),
)
_SCENARIOS_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": f"_scenarios.yml (pack_schema {PACK_SCHEMA})",
    **_obj(
        {
            "pack_schema": {"const": PACK_SCHEMA},
            "scenarios": {"type": "array", "minItems": 1, "items": _SCENARIO_ITEM_SCHEMA},
        },
        required=("pack_schema", "scenarios"),
    ),
}
_SCENARIOS_VALIDATOR = Draft202012Validator(_SCENARIOS_SCHEMA)


def format_errors(validator: Draft202012Validator, data: Any) -> list[str]:
    """Format Draft202012Validator errors as path-prefixed strings."""
    out: list[str] = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.absolute_path))):
        path = list(err.absolute_path)
        where = ".".join(str(p) for p in path) or "<top level>"
        out.append(f"{where}: {format_schema_error(err)}")
    return out


def _bad_filename_pattern(pattern: str) -> str | None:
    if not pattern or not pattern.strip():
        return "filename pattern must not be empty"
    if pattern in (".", "..") or ".." in pattern:
        return f"filename pattern must not contain '..' or '.' (got {pattern!r})"
    if "/" in pattern or "\\" in pattern or "\x00" in pattern:
        return f"filename pattern must not contain path separators or NUL (got {pattern!r})"
    return None


_QUANT = r"(?:[+*]|\{\d+,\d*\})"
_NESTED_QUANT_RE = re.compile(rf"\((?:\?:)?(?:\\.|\[[^\]]+\]|[^()\\|*+?{{}}]){_QUANT}\){_QUANT}")


def _safe_regex_error(pattern: str, *, ignore_case: bool = False) -> str | None:
    from ..result_checks import l4

    if _NESTED_QUANT_RE.search(pattern):
        return "nested quantifiers are not permitted in probe regexes"
    try:
        l4._compile_safe_regex(pattern, ignore_case=ignore_case)
    except l4._UnsafePatternError as exc:
        return str(exc)
    return None


def _probe_version_problems(version: Mapping[str, Any], files: list[str], prefix: str) -> list[str]:
    out: list[str] = []
    regex_pat = version.get("regex")
    if isinstance(regex_pat, str) and (err := _safe_regex_error(regex_pat)) is not None:
        out.append(f"{prefix}.version.regex: {err}")
    cmd = version.get("cmd")
    if not isinstance(cmd, list) or not cmd:
        return out
    if not isinstance(regex_pat, str) or not regex_pat:
        out.append(f"{prefix}.version.regex: required when cmd is declared")
    prog = str(cmd[0])
    if (err := _bad_filename_pattern(prog)) is not None:
        out.append(f"{prefix}.version.cmd[0]: {err}")
    elif files:
        low_files = [f.lower() for f in files]
        cands = (prog.lower(), f"{prog.lower()}.exe")
        if not any(fnmatch.fnmatchcase(c, pat) for c in cands for pat in low_files):
            out.append(f"{prefix}.version.cmd[0]: executable {prog!r} must match probe.files")
    for idx, tok in enumerate(cmd[1:], start=1):
        if "\x00" in str(tok):
            out.append(f"{prefix}.version.cmd[{idx}]: argument must not contain NUL")
    return out


def probe_problems(data: Any, *, prefix: str = "probe") -> list[str]:
    """Validate a probe section shared by suite.yml and packs/_detect/*.yml."""
    if not isinstance(data, Mapping):
        return [f"{prefix}: must be a mapping, got {type(data).__name__}"]
    out = [f"{prefix}.{msg}" for msg in format_errors(_PROBE_VALIDATOR, dict(data))]
    files = [str(f) for f in data.get("files") or () if isinstance(f, str)]
    for idx, pat in enumerate(files):
        if (err := _bad_filename_pattern(pat)) is not None:
            out.append(f"{prefix}.files[{idx}]: {err}")
    for idx, pat in enumerate(data.get("uninstall_names") or ()):
        if isinstance(pat, str) and (err := _safe_regex_error(pat, ignore_case=True)) is not None:
            out.append(f"{prefix}.uninstall_names[{idx}]: {err}")
    version = data.get("version")
    if isinstance(version, Mapping):
        out.extend(_probe_version_problems(version, files, prefix))
    smoke = data.get("smoke")
    if isinstance(smoke, Mapping):
        pat = smoke.get("expect_regex")
        if isinstance(pat, str) and (err := _safe_regex_error(pat)) is not None:
            out.append(f"{prefix}.smoke.expect_regex: {err}")
    return out


def detect_problems(data: Any) -> list[str]:
    """Validate packs/_detect/<name>.yml using the shared probe schema and rules."""
    if not isinstance(data, dict):
        return [f"<top level>: detect file must be a mapping, got {type(data).__name__}"]
    gen = data.get("pack_schema")
    if isinstance(gen, bool) or gen != PACK_SCHEMA:
        return [f"pack_schema: unsupported pack_schema {gen!r} (expected {PACK_SCHEMA})"]
    out = format_errors(_DETECT_VALIDATOR, data)
    if "probe" in data and not out:
        out.extend(probe_problems(data["probe"]))
    return out


def scenarios_problems(data: Any) -> list[str]:
    """Validate packs/_detect/_scenarios.yml fail-closed."""
    if not isinstance(data, dict):
        return [f"<top level>: scenarios file must be a mapping, got {type(data).__name__}"]
    gen = data.get("pack_schema")
    if isinstance(gen, bool) or gen != PACK_SCHEMA:
        return [f"pack_schema: unsupported pack_schema {gen!r} (expected {PACK_SCHEMA})"]
    out = format_errors(_SCENARIOS_VALIDATOR, data)
    if out:
        return out
    seen: set[str] = set()
    for idx, item in enumerate(data.get("scenarios") or ()):
        sid = str(item["id"])
        if sid in seen:
            out.append(f"scenarios[{idx}].id: duplicate scenario id {sid!r}")
        seen.add(sid)
    return out

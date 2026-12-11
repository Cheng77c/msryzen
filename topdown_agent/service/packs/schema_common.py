"""Shared pack schema constants, slot helpers, and JSON Schema building blocks."""
from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping
from typing import Any

#: Controlled capability vocabulary read by preflight and input derivation (grants no trust).
CAPABILITIES: dict[str, str] = {
    "spectra_producer": "writes the spectra a graph fans out over, one file per LC-MS run",
    "format_converter": "only changes the spectra container; same data in, same data out",
    "deconvolution": "turns spectra into deconvoluted mass lists and features",
    "psm_search": "searches spectra against a protein database and writes PSMs",
    "psm_validation": "rescores or validates a search's PSMs (and may combine runs)",
    "decoy_database_producer": "writes the target+decoy FASTA the searches downstream read",
    "sample_grouped_report": "filters and reports PSMs, peptides and proteins per experiment group",
    "spectral_library_builder": "builds a spectral library from identified spectra",
    "isobaric_quant_psm": "quantifies isobaric reporter ions per PSM, naming columns by sample",
    "ptm_localization": "localizes modification sites on identified peptides",
    "isobaric_integration": "integrates isobaric reporter quantities across plexes into reports",
    "decoy_string_writer": "writes target+decoy sequences tagged by its decoy_string and position",
    "decoy_prefix_reader": "recognises decoy sequences by a name prefix only",
}

#: Reasons an input slot or tool declares special staging behavior.
COPY_REASONS: tuple[str, ...] = (
    "writes_beside_inputs",
    "modifies_inputs",
    "resolves_links",
)

#: Planner-level checks an input slot may request on a bound file.
INPUT_CHECKS: dict[str, str] = {
    "mzml.integrity": "an mzML file is complete and its spectra index is readable",
}

#: Pack param key -> ParamDef field where the two differ.
PARAM_KEYS: dict[str, str] = {"core": "primary", "min": "min_value", "max": "max_value"}

#: Param keys consumed directly by the pack builder rather than ParamDef.
FILE_PARAM_KEYS: frozenset[str] = frozenset({"file_format", "named_values", "check_params", "report"})

#: Author-facing schema description for ``inputs[].validate_only``.
VALIDATE_ONLY_DESCRIPTION = (
    "Validation-only positional input slot (default false): participates only in input_rules matching, "
    "reject_unmatched, and param_rules.requires.satisfied_by_input; omitted from ToolSpec.inputs, "
    "specs.json, wrapper context/mounts, and model-visible descriptions. Allowed keys: role, "
    "validate_only, extensions, match_extensions, names, name_contains, exclude_names, match_all, "
    "case_sensitive, label, required, optional, count, exists, allow_empty. Forbidden: build/staging/"
    "wiring keys (stage_as, place, copy_reason, as/as_param, from, derive, where, required_when, type, "
    "multiple, checks, etc.). Unlike normal or config_only slots, validate_only slots never feed "
    "commands, configs, staging, or DAG edges."
)

#: Keys permitted on an ``inputs[]`` slot that sets ``validate_only: true`` (D11 fail-closed).
VALIDATE_ONLY_SLOT_KEYS: frozenset[str] = frozenset({
    "role",
    "validate_only",
    "extensions",
    "match_extensions",
    "names",
    "name_contains",
    "exclude_names",
    "match_all",
    "case_sensitive",
    "label",
    "required",
    "optional",
    "count",
    "exists",
    "allow_empty",
})
_VALIDATE_ONLY_MATCH_KEYS: tuple[str, ...] = ("extensions", "match_extensions", "names", "name_contains")


def is_validate_only_slot(slot: Any) -> bool:
    """True when an ``inputs[]`` slot mapping explicitly sets ``validate_only: true``."""
    return isinstance(slot, Mapping) and slot.get("validate_only") is True


def projected_input_slots(meta_or_inputs: Any) -> tuple[Mapping[str, Any], ...]:
    """Return ``inputs[]`` slot mappings projected outside ``input_rules`` (excluding ``validate_only``)."""
    raw = meta_or_inputs.get("inputs") if isinstance(meta_or_inputs, Mapping) else meta_or_inputs
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(s for s in raw if isinstance(s, Mapping) and not is_validate_only_slot(s))


def validate_only_inputs_problems(inputs: Any) -> list[str]:
    """Validate ``inputs[].validate_only`` slots fail-closed against build/staging/wiring keys."""
    if not isinstance(inputs, list):
        return []
    out: list[str] = []
    role_counts: dict[str, int] = {}
    for slot in inputs:
        if isinstance(slot, Mapping) and isinstance(slot.get("role"), str):
            role_counts[slot["role"]] = role_counts.get(slot["role"], 0) + 1
    for idx, slot in enumerate(inputs):
        if not isinstance(slot, Mapping) or slot.get("validate_only") is not True:
            continue
        role = slot.get("role")
        if isinstance(role, str) and role_counts.get(role, 0) > 1:
            out.append(f"inputs[{idx}].role: duplicate role {role!r} collides with another input slot")
        forbidden = sorted(k for k in slot if k not in VALIDATE_ONLY_SLOT_KEYS)
        if forbidden:
            allowed = sorted(VALIDATE_ONLY_SLOT_KEYS)
            out.append(
                f"inputs[{idx}]: validate_only slot cannot declare build/staging/wiring key(s) "
                f"{forbidden} (allowed: {allowed})",
            )
        if not any(slot.get(k) for k in _VALIDATE_ONLY_MATCH_KEYS):
            out.append(
                f"inputs[{idx}]: validate_only slot must declare at least one matcher "
                "(extensions, match_extensions, names, or name_contains)",
            )
    return out


_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def is_absolute_program(program: str) -> bool:
    """True if ``program`` is an absolute POSIX or Windows path."""
    return os.path.isabs(program) or program.startswith(("/", "\\")) or bool(_WIN_DRIVE_RE.match(program))


def suggests_next_problems(data: Any, *, known_tools: Collection[str]) -> list[str]:
    """Verify every tool id in ``suggests_next`` references a registered tool."""
    if not isinstance(data, Mapping):
        return []
    raw = data.get("suggests_next")
    if not isinstance(raw, list):
        return []
    known = set(known_tools)
    unknown = [item for item in raw if isinstance(item, str) and item not in known]
    return [f"suggests_next: unknown tool id(s) {unknown}"] if unknown else []


def format_schema_error(err: Any) -> str:
    """Format a jsonschema error, listing every allowed key on additionalProperties failures."""
    if err.validator == "additionalProperties" and isinstance(err.instance, dict):
        allowed = sorted(err.schema.get("properties", {}))
        unknown = sorted(k for k in err.instance if k not in allowed)
        return f"unknown keys {unknown} (allowed: {allowed})"
    return str(err.message)


def param_fields(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a pack param mapping to ParamDef field names."""
    return {PARAM_KEYS.get(k, k): v for k, v in raw.items() if k not in FILE_PARAM_KEYS}


_FORBIDDEN_RUN_KEYS: dict[str, tuple[str, ...]] = {
    "argv": ("steps", "script", "interpreter", "args"),
    "steps": ("argv", "config", "script", "interpreter", "args"),
    "wrapper": ("kind", "argv", "steps", "config"),
}
_FORM_TO_KIND: dict[str, str] = {
    "command": "argv",
    "config": "argv",
    "steps": "steps",
    "wrapper": "wrapper",
}


def run_kind(run: Mapping[str, Any]) -> str | None:
    """Resolve effective execution kind (``argv`` | ``steps`` | ``wrapper``) from ``meta.run``."""
    form = run.get("form")
    if form == "wrapper":
        return "wrapper"
    kind = run.get("kind")
    if isinstance(kind, str):
        return kind
    return _FORM_TO_KIND.get(str(form)) if isinstance(form, str) else None


def _run_shape_problems(data: Mapping[str, Any]) -> list[str]:
    run = data.get("run")
    if not isinstance(run, Mapping):
        return []
    eff = run_kind(run)
    if eff is None:
        return ["run: must declare 'kind' (argv/steps) or 'form' (command/config/steps/wrapper)"]
    out: list[str] = []
    form, kind = run.get("form"), run.get("kind")
    if isinstance(form, str) and isinstance(kind, str) and form != "wrapper":
        expected = _FORM_TO_KIND.get(form)
        if expected is not None and expected != kind:
            out.append(f"run: form {form!r} conflicts with kind {kind!r}")
    if eff == "argv" and "argv" not in run:
        out.append("run: 'argv' is required when run kind is 'argv'")
    elif eff == "argv" and not isinstance(run.get("argv"), Mapping):
        out.append("run.argv: must be a mapping")
    elif eff == "steps" and "steps" not in run:
        out.append("run: 'steps' is required when run kind is 'steps'")
    label = f"run form is '{eff}'" if eff == "wrapper" else f"run kind is '{eff}'"
    for forbidden in _FORBIDDEN_RUN_KEYS.get(eff, ()):
        if forbidden in run:
            out.append(f"run: {forbidden!r} is not allowed when {label}")
    return out


def meta_core_semantic_problems(data: Mapping[str, Any]) -> list[str]:
    """Validate capabilities, run shape, single-hatch style, and non-empty projected inputs."""
    out = _run_shape_problems(data)
    caps = data.get("capabilities")
    if isinstance(caps, list):
        unknown = [c for c in caps if isinstance(c, str) and c not in CAPABILITIES]
        if unknown:
            out.append(f"capabilities: unknown capability value(s) {unknown}")
    inputs = data.get("inputs")
    if isinstance(inputs, list) and inputs and not projected_input_slots(data):
        out.append("inputs: at least one non-validate_only input slot is required")
    extra = data.get("extra")
    if isinstance(extra, Mapping) and "param" in extra and "hatches" not in extra and not extra.get("style"):
        out.append("extra: 'style' is required when declaring a single escape hatch")
    return out


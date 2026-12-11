"""Tool-pack schema validation (pack_schema 1): suite.yml and tools/<tool>/meta.yml."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .. import checks, graph_rules, input_rules, toolsandbox
from ..executors.steps_conditions import meta_steps_problems
from ..result_checks.models import L4EffectiveParamBinding, L4KeyParamBinding
from . import param_rules, schema_checks, schema_common, schema_rules, schema_steps
from .schema_checks import ARTIFACT_MESSAGE_PLACEHOLDERS, check_decl_problems
from .schema_common import (
    CAPABILITIES,
    COPY_REASONS,
    INPUT_CHECKS,
    VALIDATE_ONLY_DESCRIPTION,
    VALIDATE_ONLY_SLOT_KEYS,
    is_absolute_program,
    is_validate_only_slot,
    projected_input_slots,
    suggests_next_problems,
    validate_only_inputs_problems,
)
from .schema_probe import (
    detect_json_schema,
    detect_problems,
    probe_problems,
)
from .schema_probe import format_errors as _format_errors
from .schema_suite import (
    _BOOL,
    _NAME,
    _PLATFORM_ENUM,
    _STR,
    _STRS,
    KNOWN_PLATFORMS,
    PACK_SCHEMA,
    FamilyEntry,
    _obj,
    families_json_schema,
    families_problems,
    suite_json_schema,
    suite_problems,
)
from .schema_tuning import (
    enum_contains,
    infer_required_comparability_locks,
    pdef_enum_values,
    tuning_json_schema,
    tuning_problems,
)

__all__ = [
    "ARTIFACT_MESSAGE_PLACEHOLDERS", "CAPABILITIES", "COPY_REASONS", "FAMILIES_FILENAME",
    "FamilyEntry", "HATCH_KEYS", "INPUT_CHECKS", "INPUT_ROLE_KEYS", "KNOWN_PLATFORMS",
    "META_FILENAME", "PACK_SCHEMA", "PackMeta", "SUITE_FILENAME", "TUNING_FILENAME",
    "VALIDATE_ONLY_SLOT_KEYS", "check_decl_problems", "detect_json_schema", "detect_problems",
    "enum_contains", "families_json_schema", "families_problems",
    "infer_required_comparability_locks", "is_absolute_program", "is_validate_only_slot",
    "meta_json_schema", "meta_problems", "pdef_enum_values", "probe_problems",
    "projected_input_slots", "published_meta_json_schema", "suggests_next_problems",
    "suite_json_schema", "suite_problems", "tuning_json_schema", "tuning_problems",
    "validate_only_inputs_problems",
]

SUITE_FILENAME = "suite.yml"
META_FILENAME = "meta.yml"
TUNING_FILENAME = "tuning.yml"
FAMILIES_FILENAME = "families.yml"


@dataclass(frozen=True, slots=True)
class PackMeta:
    """Pack-native metadata attached verbatim to a ToolSpec loaded from packs/."""

    suite_id: str
    suite_version: str
    pack_rev: int
    pack_schema: int
    pack_key: str
    suite_dir: Path
    tool_dir: Path
    suite: Mapping[str, Any]
    meta: Mapping[str, Any]
    tuning: Mapping[str, Any] | None = None
    l4_key_parameters: tuple[L4KeyParamBinding, ...] | None = None
    l4_effective_params: tuple[L4EffectiveParamBinding, ...] | None = None


def _doc(schema: dict[str, Any], text: str) -> dict[str, Any]:
    return {**schema, "description": text}


_ROOT_REF_SCHEMA: dict[str, Any] = _obj(
    {
        "root": _doc(_STR, "Deployment root name under tool_service.toml [roots]"),
        "path": _doc(_STR, "Path relative to that deployment root"),
    },
    required=("root", "path"),
)

_PARAM_BASE_PROPS: dict[str, Any] = {
    "name": _doc(_STR, "Parameter name, as the agent and the templates write it"),
    "type": {"enum": ["str", "int", "float", "bool", "enum", "str_list", "file"]},
    "default": _doc({}, "Must have the declared type (or {root, path} for type=file); quote strings such as \"off\""),
    "required": _BOOL,
    "core": _doc(_BOOL, "Shown by default in describe and the form; 1..25 per tool, every "
                        "required param, never the escape hatch"),
    "effect": {"enum": ["result", "resource", "output_format", ""]},
    "enum_values": {"type": "array", "minItems": 1, "items": {"type": ["string", "integer"]}},
    "min": {"type": "number"}, "max": {"type": "number"}, "exclusive_min": _BOOL, "description": _STR,
    "report": _doc(_BOOL, "Listed among a completed run's key settings"),
    "deprecated": _doc(_BOOL, "Deprecated no-op kept so existing graphs still validate; emits no CLI/config output"),
    "file_format": _doc({"enum": ["diann_library", "ptm_table", "annotation"]},
                        "The value is a file of this format; the planner and preflight check it"),
    "named_values": _doc(_STRS, "Values that name a built-in definition rather than a file"),
    "check_params": _doc({"type": "object", "additionalProperties": _STR},
                         "Format check argument -> the param of this tool it is read from"),
}

_INPUT_BASE_PROPS: dict[str, Any] = {
    "role": _STR, "type": _doc(_STR, "Artifact type id"), "extensions": _STRS,
    "required": _BOOL, "multiple": _BOOL, "from": _STR,
    "as": {"type": ["string", "null"]}, "stage_as": {"type": ["string", "null"]},
    "checks": _doc({"type": "array", "items": {"enum": sorted(INPUT_CHECKS)}, "uniqueItems": True},
                   "Checks the planner runs on a file bound to this slot"),
    "derive": _obj({
        "name": _doc(_STR, "The input's name on a canvas node"),
        "match": _doc({"type": "array", "items": _STRS},
                      "Groups of product name endings, tried in turn (case-insensitive); an "
                      "ending starting with a letter is a whole file name"),
        "from": {"enum": ["parent", "ancestors", "external"]},
        "external": _doc(_BOOL, "An EXTERNAL input rather than PRIMARY"),
        "every": _doc(_BOOL, "Every matching product rather than the first"),
        "missing": _doc(_STR, "Key reported when nothing fills this input"),
        "stage_as": _doc(_STR, "{stem_of:<input name>}<suffix>: staged under that name"),
    }, required=("name",), doc="Which upstream product fills this slot on a canvas node"),
    "refined_only": _doc(_STR, "The slot takes only a refinement of its type, never the bare type; "
                               "the value is the reason a bare candidate is refused"),
    "reject_types": _doc(_STRS, "Artifact type ids refused by this slot even if they refine its type"),
    "place": _doc({"enum": ["link", "copy", "path", "real"]},
                  "link (default): symlink into step dir; copy: copy into step dir; "
                  "real: independent real file (clone -> copy, never hardlink/symlink) into step dir; "
                  "path: leave at original path"),
    "copy_reason": _doc({"enum": list(COPY_REASONS)},
                        "Why this input slot requires copy or special staging handling"),
    "validate_only": _doc(_BOOL, VALIDATE_ONLY_DESCRIPTION),
}

_OUTPUT_BASE_PROPS: dict[str, Any] = {
    "pattern": _STR, "type": _doc(_STR, "Artifact type id"),
    "required": _doc(_BOOL, "The run failed if nothing matches"),
    "allow_empty": _BOOL, "reuse_ok": _BOOL, "builder_written": _BOOL,
}

_HATCH_SCHEMA: dict[str, Any] = _obj({
    "param": _doc(_STR, "The param that carries native options; never core"),
    "style": _doc({"enum": ["argv", "key_value", "config"]},
                  "argv: appended to the command line; key_value: key = value lines of a "
                  "parameter file; config: fragments of a configuration document"),
    "program": _doc(_STR, "The program it reaches; required when the tool declares several"),
    "value_options": _doc(_STRS, "Native flags that take a value"),
    "aliases": _doc({"type": "object", "additionalProperties": _STR},
                    "Native key or flag -> the declared param it sets"),
    "not_keys": _doc(_STRS, "Declared params no native key is named after"),
    "splits": _doc({"type": "object", "additionalProperties": _STRS},
                   "Native key -> the declared params it spells as one line"),
    "conflicts": _doc(_STRS, "Native keys declared params render, none of them alone"),
    "conflict_patterns": _doc(_STRS, "Regular expressions of such key families"),
    "file_keys": _doc(_STRS, "Every key of the shipped parameter-file template"),
    "program_keys": _doc(_STRS, "Keys the program reads that the template does not list"),
    "multi_value_options": _doc(_STRS, "Value options followed by several values"),
}, required=("param", "style"))

HATCH_KEYS: frozenset[str] = frozenset(_HATCH_SCHEMA["properties"])
INPUT_ROLE_KEYS: frozenset[str] = frozenset(k for k in _INPUT_BASE_PROPS if k != "validate_only")

_META_SHARED_PROPS: dict[str, Any] = {
    "label": _STR, "summary": _STR,
    "family": _doc(_STRS, "Catalogue tags; 'bottom-up' routes the agent to the canvas verbs"),
    "suggests_next": _doc(
        {"type": "array", "items": _NAME, "uniqueItems": True},
        "Recommended downstream tool ids for workflow summaries; every entry must be registered and type-compatible",
    ),
    "binary": {
        **_obj({
            "program": _doc(
                _STR,
                "Program name (PATH), absolute deployment path (non-builtin only), or a path inside the pack",
            ),
            "under": _ROOT_REF_SCHEMA,
            "launcher": _doc(_STR, "What starts the program (wine, mono, dotnet, java); "
                                   "tool_service.toml wins when both say"),
            "runtime": _doc({"enum": ["", "wine"]}, "A runtime the program needs beyond itself"),
            "java_launched": _doc(_BOOL, "Started by the JVM: exit 128+n means signal n"),
            "shares_program_with": _doc(_STR, "Id of the known program (tool_discovery) this tool runs, "
                                              "when it is not the tool's own name"),
            "runtime_version": _obj({"dotnet": _doc(
                {"type": "array", "prefixItems": [{"type": "integer"}, {"type": ["integer", "null"]}],
                 "minItems": 2, "maxItems": 2},
                "[lowest, highest or null] .NET major, used when the dll has no runtimeconfig.json")}),
        }),
        "anyOf": [{"required": ["program"]}, {"required": ["under"]}],
    },
    "wine": _obj({
        "path_limit": _doc({"type": "integer", "minimum": 1}, "Wine Z: path character cap (default 259)"),
        "display": _doc(_BOOL, "Requires a display server under Wine"),
    }),
    "requires": _obj({
        "network": _doc(_BOOL, "May reach the network through the proxy"),
        "license": _doc(_BOOL, "An installed or configured program needs the "
                               "customer's license (a bundled one does not)"),
        "resources": _doc({"type": "array", "items": _ROOT_REF_SCHEMA},
                          "Additional files/directories resolved under [roots]"),
    }),
    "supported_input_extensions": _doc({"type": "array", "items": {"type": "string", "pattern": r"^\."}},
                                       "What the workflow layer may hand this tool (each starts with '.')"),
    "positional_roles": _doc({"type": "array", "items": _STR, "minItems": 1, "uniqueItems": True},
                             "Distinct input roles in the order a builder reads them by index"),
    "required_groups": _doc({"type": "array", "items": _STR, "uniqueItems": True},
                            "Input groups (base roles) the tool cannot run without"),
    "required_any": _doc({"type": "array", "items": _STRS},
                         "Pattern groups of which at least one must match a product"),
    "identity_policy": _doc(_STR, "What the platform adds to the call that no param shows"),
    "staging": _obj({
        "keeps_input_directories": _BOOL, "modifies_inputs": _BOOL,
        "copy_reason": _doc({"enum": list(COPY_REASONS)},
                            "Why this tool's inputs use special staging handling"),
        "staged_input_indexes": {"type": "array", "items": {"type": "integer"}},
    }),
    "fanout": _obj({"auto_inputs": _BOOL, "blocked_by_params": _STRS, "with_upstream": _BOOL}),
    "reuse": _obj({"completed_runs": _BOOL, "blocked_by_params": _STRS}),
    "multi_parent": {"enum": ["single", "optional", "required"]},
    "exit": _obj({
        "accept_nonzero_if_outputs": _BOOL, "exit_code_is_hash": _BOOL, "failure_sources": _STRS,
        "checks": _doc({"type": "array", "items": {"type": "object"}}, "Product checks by id"),
        "known_failures": _doc({"type": "array", "items": _obj(
            {"pattern": _doc(_STR, "Regular expression searched in the failed run's log"),
             "note": _doc(_STR, "What the failure is and what to do instead")},
            required=("pattern", "note"))}, "Failures the tool's runtime causes, not its inputs"),
        "log_noise": _doc(_STRS, "Regular expressions of log lines that look like failure words "
                                 "and are not; matched from the line start, left out of the quote"),
    }),
    "validate": _doc({"type": "array", "minItems": 1, "items": _obj({
        "rule": _doc({"enum": ["file_exists", "requires", "conflicts"]},
                     "file_exists: each param, stripped, is empty or an existing path (checked "
                     "before the run); requires: one of the params is set; conflicts: none is "
                     "set (both checked by the graph preflight, per step)"),
        "params": {"type": "array", "minItems": 1, "items": _STR},
        "message": _doc(_STR, "English; {param} is the param's value; a preflight rule may also "
                              "name {step} and {context.labeling}"),
        "code": _doc(_STR, "Upper-case issue code; required for requires and conflicts"),
        "when": _obj({"param": _STR, "equals": _doc({}, "Compared as text, case-insensitively"),
                      "truthy": _BOOL}, required=("param",),
                     doc="The rule applies only when this holds"),
        "at": _doc({"enum": ["always", "submit"]}, "submit: only when the graph is submitted "
                                                   "(not 'on': YAML 1.1 reads that key as true)"),
        "run_input": _doc({"enum": ["annotation", "fasta"]},
                          "A run-level input that satisfies a requires rule"),
        "unset": _doc(_STRS, "Values (stripped) that count as not set; default ['']"),
    }, required=("rule", "params", "message"))},
        "Rules on parameter values"),
    "facts": _doc({"type": "object"}, "Result facts service/facts.py computes after a run"),
    "modifications": _obj({
        "params": _doc(_STRS, "The params with modification semantics, recorded for every run"),
        "limit_param": _doc(_STR, "The param capping variable modifications per peptide"),
        "engine_default_limit": _doc({"type": "integer"}, "The cap the engine uses when it is unset"),
        "definitions": {"type": "array", "items": _obj({
            "param": _STR, "as": {"enum": ["entries", "flag", "value"]},
            "inline": _doc(_STR, "The definition a flag stands for")}, required=("param", "as"))},
        "record": _obj({"key": {"enum": ["definition", "name"]}, "limit": {"type": "integer"}}),
        "localization": _obj({"when": _STR, "file": _STR}, required=("when", "file"),
                             doc="A localization param that needs the table param file"),
        "tables": {"type": "array", "items": _obj(
            {"param": _STR, "role": {"enum": ["variable", "fixed", "local"]}}, required=("param", "role"))},
        "builtin_definitions": _doc({"type": "object", "additionalProperties": {"type": "object"}},
                                    "Values naming a built-in definition instead of a table"),
        "files": _doc(_STRS, "Params naming workspace files checked before the run"),
        "evidence": _doc({"enum": ["none"]}, "Declarative L4 checks read log evidence in packs"),
    }, required=("params",)),
    "samples": _obj({
        "derives": _doc({"enum": ["experiments", "by_group", "plex_file"]},
                        "experiments: report groups from the manifest's experiments; by_group: one "
                        "channel annotation per group; plex_file: one plex annotation file"),
        "param": _doc(_STR, "The parameter the manifest fills (a value the user set wins)"),
        "check_plex": _doc(_BOOL, "The manifest's plexes must share one specification"),
        "when": _doc(_STR, "Derived only when this parameter is set; a quantification step "
                           "without it is label-free"),
    }, required=("derives", "param")),
    "viewer": _obj({
        "imports": _doc({"type": "array", "items": _obj(
            {"root": {"enum": ["self", "parent"]}, "type": _doc(_STR, "The viewer's import type")},
            required=("root", "type"))}, "Import candidates, tried in order; parent is the run's group"),
        "staged_chain": _doc(_BOOL, "The viewer reads a staged tree of the chain's products"),
        "no_view_hint": _doc(_STR, "What to tell the user when the products have no interactive view"),
        "adaptable": _doc(_BOOL, "Whether an import may be adapted from a viewer recipe (default true)"),
        "recipe_aliases": _doc(_STRS, "Names the viewer's import recipes use for this tool"),
    }),
    "compare": _obj({
        "overlap": _obj({k: _STR for k in ("role", "pattern", "metric", "key_rule", "method")},
                        required=("role", "pattern", "metric", "key_rule", "method"),
                        doc="How two runs' products of this tool are matched row by row"),
        "unsupported": _doc(_STR, "The product role that has no key rule (reported as such)"),
        "metrics": _doc({"type": "array", "items": _obj({
            "metric": _STR, "level": _STR, "fact": _doc(_STR, "Key in the node's facts"),
            "value": _doc(_STR, "Key in that fact holding the number"), "definition": _STR,
            "scopes": _doc(_STRS, "The fact scopes this row is the metric of")},
            required=("metric", "level", "fact", "value", "definition"))},
            "Result counts compared across runs, each normalised to one definition"),
    }),
    "analysis": _obj({
        "analyzers": _doc({"type": "array", "items": _obj({
            "analyzer": _doc(_STR, "Id in topdown_agent/analysis/registry.py"),
            "file": _doc({"oneOf": [_STR, {"type": "array", "minItems": 1, "items": _STR}]},
                         "Product name suffix, or suffixes in order of preference"),
            "ignore_case": _BOOL,
            "pass": _doc({"type": "object", "additionalProperties": _STR},
                         "Analyzer keyword -> dotted source, e.g. facts.spectra.count"),
        }, required=("analyzer", "file"))}, "Run in order after a completed run; several are merged"),
    }),
    "dotnet": _obj({"invariant_globalization": _BOOL}),
}


def _meta_param_schema() -> dict[str, Any]:
    props = dict(_PARAM_BASE_PROPS)
    props.update({
        "flag": _STR,
        "values": {"type": "array", "minItems": 1, "items": {"type": ["string", "integer"]}},
        "default_when": schema_rules.DEFAULT_WHEN,
    })
    return _obj(props, required=("name", "type"))


def _meta_input_schema() -> dict[str, Any]:
    props = dict(_INPUT_BASE_PROPS)
    props.update({
        "optional": _BOOL,
        "as_param": {"type": ["string", "null"]},
        "place": schema_rules.META_INPUT_PLACE,
        "where": schema_rules.meta_where_schema(),
        **schema_rules.meta_input_extra_props(),
    })
    return _obj(props, required=("role",))


def _meta_output_schema() -> dict[str, Any]:
    props = dict(_OUTPUT_BASE_PROPS)
    props["glob"] = _STR
    return {
        **_obj(props),
        "anyOf": [{"required": ["pattern"]}, {"required": ["glob"]}],
    }


_SCRIPT_PATH: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$",
    "not": {"pattern": r"(^|/)\.\.(/|$)"},
}

_JVM_HEAP_TERM: dict[str, Any] = {
    **_obj(
        {
            "source": {"enum": ["input_mb", "threads", "param"]},
            "role": _STR,
            "param": _STR,
            "per_unit_mb": {"type": "number", "minimum": 0},
            "per_unit_bytes": {"type": "number", "minimum": 0},
        },
        required=("source",),
    ),
    "oneOf": [{"required": ["per_unit_mb"]}, {"required": ["per_unit_bytes"]}],
    "allOf": [
        {
            "if": {"properties": {"source": {"const": "param"}}, "required": ["source"]},
            "then": {"required": ["param"]},
        },
    ],
}

_JVM_HEAP_GB_BOUND: dict[str, Any] = {
    "oneOf": [
        {"type": "number", "exclusiveMinimum": 0},
        _obj({"param": _STR}, required=("param",)),
    ],
}

_JVM_HEAP_SCHEMA: dict[str, Any] = _obj(
    {
        "base_mb": {"type": "number", "minimum": 0},
        "min_mb": {"type": "number", "minimum": 1},
        "floor_mb": {"type": "number", "minimum": 0},
        "max_mb": {"type": "number", "minimum": 1},
        "min_gb": _JVM_HEAP_GB_BOUND,
        "max_gb": _JVM_HEAP_GB_BOUND,
        "safety_factor": {"type": "number", "exclusiveMinimum": 0},
        "scale_with_host": _BOOL,
        "round_to_gb": _BOOL,
        "param": _STR,
        "param_unit": {"enum": ["mb", "gb"]},
        "env": {"type": "string", "pattern": r"^MSRYZEN_[A-Z0-9_]+$"},
        "terms": {"type": "array", "items": _JVM_HEAP_TERM},
    },
    required=("base_mb",),
)

_SIBLING_NAME: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "pattern": r"^[^/\\\x00]+$",
    "not": {"enum": [".", ".."]},
}
_MOUNT_SIBLINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "minProperties": 1,
    "propertyNames": {"type": "string", "minLength": 1},
    "additionalProperties": {
        "type": "array",
        "minItems": 1,
        "items": _SIBLING_NAME,
        "uniqueItems": True,
    },
}


def _meta_run_schema(*, for_override: bool = False) -> dict[str, Any]:
    out = _obj({
        "form": {"enum": ["command", "config", "steps", "wrapper"]},
        "kind": {"enum": ["argv", "steps"]},
        "argv": {"oneOf": [{"type": "object"}, _STRS]},
        "config": {"type": "object"},
        "steps": {
            "description": "inputs (groups), prepare, build_guards, steps [{args}], chain",
            **schema_steps.meta_run_steps_schema(for_override=for_override),
        },
        "script": _SCRIPT_PATH,
        "interpreter": {"enum": list(toolsandbox.SCRIPT_INTERPRETERS)},
        "args": _STRS,
        "validate": _BOOL,
        "mount_siblings": _MOUNT_SIBLINGS_SCHEMA,
        "mount_roots": schema_rules.META_MOUNT_ROOTS,
        "programs": schema_rules.META_WRAPPER_PROGRAMS,
    })
    out["allOf"] = [
        {
            "if": {"properties": {"form": {"const": "wrapper"}}, "required": ["form"]},
            "then": {"required": ["script"]},
        },
    ]
    if not for_override:
        out["allOf"].append({
            "if": {
                "anyOf": [
                    {"required": ["validate"]},
                    {"required": ["mount_siblings"]},
                    {"required": ["mount_roots"]},
                    {"required": ["programs"]},
                ],
            },
            "then": {"properties": {"form": {"const": "wrapper"}}, "required": ["form"]},
        })
    return out


def _meta_extra_schema() -> dict[str, Any]:
    props = dict(_HATCH_SCHEMA["properties"])
    props.update({
        "allowed": _BOOL,
        "check": {"enum": ["help", "keys", "none"]},
        "protected": _STRS,
        "hatches": {"type": "array", "minItems": 1, "items": _HATCH_SCHEMA},
    })
    return _obj(props)


def _meta_resources_schema() -> dict[str, Any]:
    staging_props = dict(_META_SHARED_PROPS["staging"]["properties"])
    staging_props["writes_beside_inputs"] = _BOOL
    dotnet_props = dict(_META_SHARED_PROPS["dotnet"]["properties"])
    dotnet_props["version"] = {
        "type": "array",
        "prefixItems": [{"type": "integer"}, {"type": ["integer", "null"]}],
        "minItems": 2,
        "maxItems": 2,
    }
    return _obj({
        "threads": {"oneOf": [{"type": "integer", "minimum": 1}, {"type": "object"}]},
        "memory": {"oneOf": [{"type": "integer", "minimum": 1}, _STR, {"type": "object"}]},
        "jvm_heap": _JVM_HEAP_SCHEMA,
        "progress": schema_rules.META_PROGRESS,
        "staging": _obj(staging_props),
        "wine": _META_SHARED_PROPS["wine"],
        "dotnet": _obj(dotnet_props),
    })


def _meta_modifications_schema() -> dict[str, Any]:
    props = dict(_META_SHARED_PROPS["modifications"]["properties"])
    props["evidence"] = {
        "oneOf": [{"const": "none"}, schema_checks._CHECK_YAML_PATH],
        "description": "Modification log evidence: 'none' or a pack checks/*.yml path",
    }
    return _obj(props, required=("params",))


def _meta_samples_schema() -> dict[str, Any]:
    props = dict(_META_SHARED_PROPS["samples"]["properties"])
    props["identity_policy"] = _STR
    return _obj(props, required=("derives", "param"))


_PARAM_DEFAULT_VALUE: dict[str, Any] = {
    "oneOf": [
        {"type": ["string", "number", "boolean", "null"]},
        _STRS,
        _ROOT_REF_SCHEMA,
    ],
}


def _meta_platform_overrides_schema() -> dict[str, Any]:
    binary_props = dict(_META_SHARED_PROPS["binary"]["properties"])
    binary_props["launcher"] = {"type": ["string", "null"]}
    binary_props["under"] = _obj({"root": _STR, "path": _STR})
    res_props = {
        k: {"oneOf": [v, {"type": "null"}]}
        for k, v in _meta_resources_schema()["properties"].items()
    }
    override_entry = _obj({
        "binary": _obj(binary_props),
        "run": _meta_run_schema(for_override=True),
        "resources": _obj(res_props),
        "exit": _META_SHARED_PROPS["exit"],
        "params": {"type": "object", "additionalProperties": _PARAM_DEFAULT_VALUE},
        "quoting": {"enum": ["posix", "cmd", "msvcrt"]},
        "path_style": {"enum": ["posix", "windows"]},
    })
    return {
        "type": "object",
        "propertyNames": _PLATFORM_ENUM,
        "additionalProperties": override_entry,
    }


def _meta_properties() -> dict[str, Any]:
    sp = _META_SHARED_PROPS
    return {
        "id": _NAME, "label": sp["label"], "summary": sp["summary"], "family": sp["family"],
        "suggests_next": sp["suggests_next"],
        "capabilities": {"type": "array", "items": _STR, "uniqueItems": True},
        "binary": sp["binary"], "requires": sp["requires"],
        "supported_input_extensions": sp["supported_input_extensions"],
        "inputs": {"type": "array", "minItems": 1, "items": _meta_input_schema()},
        "input_rules": schema_rules.meta_input_rules_schema(),
        "positional_roles": sp["positional_roles"], "required_groups": sp["required_groups"],
        "graph_requires": {"type": "array", "items": schema_rules.meta_graph_requires_item_schema()},
        "outputs": {"type": "array", "minItems": 1, "items": _meta_output_schema()},
        "required_any": sp["required_any"],
        "params": {"type": "array", "minItems": 1, "items": _meta_param_schema()},
        "param_rules": schema_rules.meta_param_rules_schema(), "validate": sp["validate"],
        "extra": _meta_extra_schema(), "run": _meta_run_schema(), "resources": _meta_resources_schema(),
        "exit": sp["exit"],
        "dag": _obj({"fanout": sp["fanout"], "reuse": sp["reuse"], "multi_parent": sp["multi_parent"]}),
        "checks": schema_checks.meta_checks_schema(), "platform_overrides": _meta_platform_overrides_schema(),
        "facts": sp["facts"], "modifications": _meta_modifications_schema(),
        "samples": _meta_samples_schema(), "identity_policy": sp["identity_policy"],
        "viewer": sp["viewer"], "compare": sp["compare"], "analysis": sp["analysis"],
        "golden": schema_rules.META_GOLDEN,
    }


#: Keys only builtin packs and their test harness use; the published authoring schema omits them.
_UNPUBLISHED_META_KEYS = ("golden",)


_META_REQUIRED = (
    "id", "label", "summary", "family", "binary",
    "supported_input_extensions", "inputs", "outputs", "params", "run",
)


def meta_json_schema() -> dict[str, Any]:
    """JSON Schema for packs/<suite>/<version>/tools/<tool>/meta.yml."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"meta.yml (pack_schema {PACK_SCHEMA})",
        "$defs": {"steps_arg_item": schema_steps.STEPS_ARG_ITEM_DEF},
        **_obj(_meta_properties(), required=_META_REQUIRED),
    }


def published_meta_json_schema() -> dict[str, Any]:
    """The meta.yml schema pack authors see (the tool-integration skill's schema.json)."""
    out = meta_json_schema()
    out["properties"] = {k: v for k, v in out["properties"].items() if k not in _UNPUBLISHED_META_KEYS}
    return out


_META_VALIDATOR = Draft202012Validator(meta_json_schema())


def _jvm_heap_elastic_problems(jvm: Mapping[str, Any], declared_params: set[str]) -> list[str]:
    out: list[str] = []
    min_gb = jvm.get("min_gb")
    max_gb = jvm.get("max_gb")
    if jvm.get("param") and isinstance(min_gb, Mapping):
        out.append("resources.jvm_heap: cannot declare both 'param' and a 'min_gb' param binding")
    for key, val in (("min_gb", min_gb), ("max_gb", max_gb)):
        if isinstance(val, Mapping):
            pname = val.get("param")
            if isinstance(pname, str) and pname not in declared_params:
                out.append(f"resources.jvm_heap.{key}: undeclared param {pname!r}")
    if (
        isinstance(min_gb, (int, float)) and not isinstance(min_gb, bool)
        and isinstance(max_gb, (int, float)) and not isinstance(max_gb, bool)
        and min_gb > max_gb
    ):
        out.append(f"resources.jvm_heap: min_gb ({min_gb}) must not exceed max_gb ({max_gb})")
    return out


def _jvm_heap_problems(data: Mapping[str, Any]) -> list[str]:
    resources = data.get("resources")
    if not isinstance(resources, Mapping):
        return []
    jvm = resources.get("jvm_heap")
    if not isinstance(jvm, Mapping):
        return []
    out: list[str] = []
    min_mb = jvm.get("min_mb")
    max_mb = jvm.get("max_mb")
    if (
        isinstance(min_mb, (int, float)) and not isinstance(min_mb, bool)
        and isinstance(max_mb, (int, float)) and not isinstance(max_mb, bool)
        and min_mb > max_mb
    ):
        out.append(f"resources.jvm_heap: min_mb ({min_mb}) must not exceed max_mb ({max_mb})")
    if (
        jvm.get("round_to_gb") is True
        and isinstance(max_mb, (int, float)) and not isinstance(max_mb, bool)
        and max_mb < 1024
    ):
        out.append(f"resources.jvm_heap: round_to_gb requires max_mb >= 1024 (got {max_mb})")
    raw_params = data.get("params")
    declared = {
        entry["name"]
        for entry in (raw_params if isinstance(raw_params, list) else ())
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str)
    }
    out.extend(_jvm_heap_elastic_problems(jvm, declared))
    return out


def _run_mount_siblings_problems(data: Mapping[str, Any]) -> list[str]:
    run = data.get("run")
    siblings = run.get("mount_siblings") if isinstance(run, Mapping) else None
    raw_inputs = data.get("inputs")
    if not isinstance(siblings, Mapping) or not isinstance(raw_inputs, list):
        return []
    declared = {
        slot["role"]
        for slot in projected_input_slots(raw_inputs)
        if isinstance(slot.get("role"), str)
        and not checks.is_param_slot(slot)
        and not slot.get("as_param")
    }
    unknown = sorted(role for role in siblings if isinstance(role, str) and role not in declared)
    if not unknown:
        return []
    return [f"run.mount_siblings: references undeclared input role(s) {unknown}"]


def _family_key_problems(data: Mapping[str, Any], known_families: Collection[str]) -> list[str]:
    family = data.get("family")
    if not isinstance(family, list):
        return []
    return [
        f"family.{idx}: unknown family key {key!r}"
        for idx, key in enumerate(family)
        if isinstance(key, str) and key not in known_families
    ]


def _hooks_removal_problems(data: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    if "hooks" in data:
        out.append(
            "hooks: Python hooks have been removed; migrate to declarative run:/input_rules/param_rules/checks "
            "or a sandboxed wrapper script",
        )
    run = data.get("run")
    if isinstance(run, Mapping):
        if run.get("form") == "hooks":
            out.append("run.form: 'hooks' has been removed; migrate to form: command, config, steps, or wrapper")
        if run.get("kind") == "hooks":
            out.append("run.kind: 'hooks' has been removed; migrate to form: command, config, steps, or wrapper")
    mods = data.get("modifications")
    if isinstance(mods, Mapping) and mods.get("evidence") == "hook":
        out.append(
            "modifications.evidence: 'hook' has been removed; migrate to 'none' or a declarative "
            "checks/<file>.yml modifications_log check",
        )
    return out


def meta_problems(
    data: Any,
    *,
    origin: str,
    known_families: Collection[str] | None = None,
    suite_dir: Path | None = None,
    suite_data: Mapping[str, Any] | None = None,
    known_tools: Collection[str] | None = None,
) -> list[str]:
    """Validate meta.yml shape plus origin-scoped constraints."""
    if not isinstance(data, dict):
        return [f"<top level>: meta.yml must be a mapping, got {type(data).__name__}"]
    out = _hooks_removal_problems(data)
    out.extend(_format_errors(_META_VALIDATOR, data))
    out.extend(schema_common.meta_core_semantic_problems(data))
    if not out:
        out.extend(graph_rules.self_rule_problems(data))
    out.extend(param_rules.meta_param_rule_problems(data))
    out.extend(_jvm_heap_problems(data))
    out.extend(_run_mount_siblings_problems(data))
    out.extend(schema_checks.meta_check_problems(data, suite_dir=suite_dir))
    if known_families is not None:
        out.extend(_family_key_problems(data, known_families))
    out.extend(input_rules.meta_input_rule_problems(data))
    out.extend(meta_steps_problems(data, suite_data=suite_data))
    out.extend(checks.meta_progress_problems(data))
    out.extend(schema_rules.meta_staging_problems(data))
    out.extend(schema_rules.meta_golden_problems(data))
    out.extend(schema_rules.meta_run_programs_problems(data))
    if origin != "builtin" and "golden" in data:
        out.append("golden: only a builtin pack may declare golden pins (test harness only)")
    if origin == "builtin" and isinstance(binary := data.get("binary"), dict):
        prog = binary.get("program")
        if isinstance(prog, str) and is_absolute_program(prog):
            out.append(f"binary.program: must not be an absolute path for builtin tools (got {prog!r})")
    if known_tools is not None:
        out.extend(suggests_next_problems(data, known_tools=known_tools))
    return out

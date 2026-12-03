"""The tool.yaml format (schema_version 2): field definitions, JSON Schema export, shape check.

One declaration per tool, whatever its origin (builtin, user, workspace). The loader in
``__init__.py`` turns it into a frozen ToolSpec in one construction. Hard rules a
declaration meets, beyond the shape below:

* ``name`` is kebab-case and equals the directory name;
* ``params`` is a non-empty ordered list without duplicate names (a mapping would drop
  duplicates silently); every required param is ``core``;
* ``escape_hatch`` declares every ``extra_*`` param, none of them core; a tool has at most one
  per program it runs (an argv tool or a one-step steps tool: one; several need a distinct
  ``program`` each);
* ``origin``, ``registry_root`` and ``invocation`` are never declared: the loader sets them;
* ``hooks.py`` exists only for builtin tools, and ``hooks:`` lists exactly what it
  implements; a user or workspace tool declares ``run.kind: argv`` or ``steps``;
* string values YAML 1.1 would read as booleans (``off``, ``yes``) are quoted;
* every artifact type an input, an output or a fact names exists in
  ``schemas/artifact-types.yaml``.

``python -m topdown_agent.service.tooldefs.schema`` prints the JSON Schema; the copy in
``skills/tool-integration/schema.json`` is that output, kept equal by a test.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from jsonschema import Draft202012Validator

VERSION = 2

#: hook name -> the ToolSpec field it fills; "hooks" is the mapping service/checks.py reads.
HOOKS: dict[str, str] = {
    "build_command": "build_command",
    "parse_progress": "hooks",
    "validate_inputs": "hooks",
    "verify_run": "hooks",
    "verify_params": "hooks",
    "log_facts": "hooks",
    "required_alt_when": "hooks",
    "key_parameters": "key_parameters",
    "observe_modifications": "observe_modifications",
    "preflight": "preflight",
}

#: (section or None for top level, key) -> ToolSpec field, for the fields copied as written.
FIELD_MAP: dict[tuple[str | None, str], str] = {
    (None, "name"): "name",
    (None, "version"): "version",
    (None, "label"): "label",
    (None, "summary"): "summary",
    (None, "family"): "family",
    (None, "supported_input_extensions"): "supported_input_extensions",
    (None, "positional_roles"): "positional_roles",
    (None, "required_any"): "required_any",
    (None, "identity_policy"): "identity_policy",
    (None, "multi_parent"): "multi_parent",
    (None, "capabilities"): "capabilities",
    (None, "required_groups"): "required_groups",
    (None, "compare"): "compare",
    ("binary", "launcher"): "launcher",
    ("binary", "runtime"): "runtime",
    ("binary", "java_launched"): "java_launched",
    ("binary", "shares_program_with"): "shares_program_with",
    ("requires", "network"): "network",
    ("requires", "license"): "license_required",
    ("staging", "keeps_input_directories"): "keeps_input_directories",
    ("staging", "modifies_inputs"): "modifies_inputs",
    ("staging", "copy_reason"): "copy_reason",
    ("staging", "staged_input_indexes"): "staged_input_indexes",
    ("fanout", "auto_inputs"): "auto_fanout_inputs",
    ("fanout", "blocked_by_params"): "fanout_blocked_by_params",
    ("fanout", "with_upstream"): "fanout_with_upstream",
    ("reuse", "completed_runs"): "reuse_completed_runs",
    ("reuse", "blocked_by_params"): "reuse_blocked_by_params",
    ("success", "accept_nonzero_if_outputs"): "accept_nonzero_exit_if_output_valid",
    ("success", "exit_code_is_hash"): "exit_code_is_hash",
    ("success", "failure_sources"): "failure_sources",
    ("success", "log_noise"): "log_noise",
    ("progress", "tty"): "tty_output",
    ("dotnet", "invariant_globalization"): "invariant_globalization",
    (None, "wine"): "wine",
}

#: What a tool can do, each with its one-line definition (L2b §5.2). Preflight and input
#: derivation ask for a capability, never for a tool's name; a capability grants nothing
#: (no permission, sandbox or trust decision reads it). A new value is added here.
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

#: Checks an input slot may ask the planner to run on the file bound to it.
INPUT_CHECKS: dict[str, str] = {
    "mzml.integrity": "an mzML file is complete and its spectra index is readable",
}

#: tool.yaml param key -> ParamDef field, where the two differ.
PARAM_KEYS: dict[str, str] = {"core": "primary", "min": "min_value", "max": "max_value"}

_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_STRS = {"type": "array", "items": _STR}
_NAME = {"type": "string", "pattern": "^[a-z0-9]+(-[a-z0-9]+)*$"}


def _obj(props: dict[str, Any], *, required: tuple[str, ...] = (), doc: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if required:
        out["required"] = list(required)
    if doc:
        out["description"] = doc
    return out


def _doc(schema: dict[str, Any], text: str) -> dict[str, Any]:
    return {**schema, "description": text}


_ROOT_REF = _obj(
    {
        "root": _doc(_STR, "Deployment root name under tool_service.toml [roots]"),
        "path": _doc(_STR, "Path relative to that deployment root"),
    },
    required=("root", "path"),
)


_PARAM = _obj({
    "name": _doc(_STR, "Parameter name, as the agent and the templates write it"),
    "type": {"enum": ["str", "int", "float", "bool", "enum", "str_list", "file"]},
    "default": _doc({}, "Must have the declared type (or {root, path} for type=file); quote strings such as \"off\""),
    "required": _BOOL,
    "core": _doc(_BOOL, "Shown by default in describe and the form; 1..25 per tool, every "
                        "required param, never the escape hatch"),
    "effect": {"enum": ["result", "resource", "output_format", ""]},
    "enum_values": {"type": "array", "minItems": 1, "items": {"type": ["string", "integer"]}},
    "min": {"type": "number"},
    "max": {"type": "number"},
    "exclusive_min": _BOOL,
    "description": _STR,
    "report": _doc(_BOOL, "Listed among a completed run's key settings"),
    "file_format": _doc({"enum": ["diann_library", "ptm_table", "annotation"]},
                        "The value is a file of this format; the planner and preflight check it"),
    "named_values": _doc(_STRS, "Values that name a built-in definition rather than a file"),
    "check_params": _doc({"type": "object", "additionalProperties": _STR},
                         "Format check argument -> the param of this tool it is read from"),
}, required=("name", "type"))

_INPUT = _obj({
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
    "place": _doc({"enum": ["link", "copy", "path"]},
                  "link (default): symlink into step dir; copy: copy into step dir; "
                  "path: leave at original path"),
    "copy_reason": _doc({"enum": list(COPY_REASONS)},
                        "Why this input slot requires copy or special staging handling"),
}, required=("role",))

_OUTPUT = _obj({
    "pattern": _STR, "type": _doc(_STR, "Artifact type id"),
    "required": _doc(_BOOL, "The run failed if nothing matches"),
    "allow_empty": _BOOL, "reuse_ok": _BOOL, "builder_written": _BOOL,
}, required=("pattern",))

_RUN = {
    "type": "object",
    "properties": {
        "kind": _doc({"enum": ["argv", "steps", "hooks"]},
                     "argv: one command line from slots and param flags (run.argv, optional "
                     "run.config); steps: ordered argv steps from typed pieces (run.steps); "
                     "hooks: hooks.py build_command, builtin only"),
        "argv": _doc(
            {"type": "object"},
            "param_style (gnu/openms/equals), inputs ([{role, extensions, flag, required, multiple, "
            "attached, after_config, config_only}]; omit flag for positional args; set config_only: true "
            "for data files passed only via run.config), output ({name, flag, attached, stem_from, "
            "tool_appends_suffix}), param_flags, argv_params",
        ),
        "config": _doc(
            {"type": "object"},
            "filename, flag, attached, format (json/keyvalue/xml/text), template, fields "
            "([{key, from, allow_shared_param}], where from is input:<role>, inputs:<role>, "
            "param:<name>, params:<a,b>, const:<literal>, pack:<rel>, output_dir, or output_file), "
            "resources ([{filename, template, format}]): the rendered config file",
        ),
        "steps": _doc({"type": "object"}, "inputs (groups), prepare, steps [{args}], chain"),
    },
    "required": ["kind"],
    "additionalProperties": False,
    "allOf": [
        {"if": {"properties": {"kind": {"const": "argv"}}},
         "then": {"required": ["argv"], "not": {"required": ["steps"]}}},
        {"if": {"properties": {"kind": {"const": "steps"}}},
         "then": {"required": ["steps"], "not": {"anyOf": [{"required": ["argv"]}, {"required": ["config"]}]}}},
        {"if": {"properties": {"kind": {"const": "hooks"}}},
         "then": {"not": {"anyOf": [{"required": ["argv"]}, {"required": ["steps"]},
                                    {"required": ["config"]}]}}},
    ],
}

_HATCH = _obj({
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

_PROPERTIES: dict[str, Any] = {
    "schema_version": {"const": VERSION},
    "name": _doc(_NAME, "kebab-case, equal to the directory name"),
    "version": _doc(_STR, "The program version this declaration was written against"),
    "label": _STR,
    "summary": _STR,
    "family": _doc(_STRS, "Catalogue tags; 'bottom-up' routes the agent to the canvas verbs"),
    "binary": {
        **_obj({
            "program": _doc(
                _STR,
                "Program name (PATH), absolute deployment path (non-builtin only), or a path inside the pack",
            ),
            "under": _ROOT_REF,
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
    "requires": _obj({"network": _doc(_BOOL, "May reach the network through the proxy"),
                      "license": _doc(_BOOL, "An installed or configured program needs the "
                                             "customer's license (a bundled one does not)"),
                      "resources": _doc({"type": "array", "items": _ROOT_REF},
                                        "Additional files/directories resolved under [roots]")}),
    "capabilities": _doc({"type": "array", "items": {"enum": sorted(CAPABILITIES)}, "uniqueItems": True},
                         "What the tool can do; preflight and input derivation read it. Grants nothing"),
    "supported_input_extensions": _doc({"type": "array", "items": {"type": "string", "pattern": r"^\."}},
                                       "What the workflow layer may hand this tool (each starts with '.')"),
    "inputs": {"type": "array", "minItems": 1, "items": _INPUT},
    "positional_roles": _doc({"type": "array", "items": _STR, "minItems": 1, "uniqueItems": True},
                             "Distinct input roles in the order a builder reads them by index"),
    "required_groups": _doc({"type": "array", "items": _STR, "uniqueItems": True},
                            "Input groups (base roles) the tool cannot run without"),
    "outputs": _doc({"type": "array", "minItems": 1, "items": _OUTPUT},
                    "Every product pattern; expected_output_patterns is this list's patterns"),
    "required_any": _doc({"type": "array", "items": _STRS},
                         "Pattern groups of which at least one must match a product"),
    "params": {"type": "array", "minItems": 1, "items": _PARAM},
    "escape_hatch": _doc({"oneOf": [_HATCH, {"type": "array", "minItems": 1, "items": _HATCH}]},
                         "Native-option passthrough params: at most one per program the tool runs"),
    "run": _RUN,
    "identity_policy": _doc(_STR, "What the platform adds to the call that no param shows"),
    "staging": _obj({
        "keeps_input_directories": _BOOL,
        "modifies_inputs": _BOOL,
        "copy_reason": _doc({"enum": list(COPY_REASONS)},
                            "Why this tool's inputs use special staging handling"),
        "staged_input_indexes": {"type": "array", "items": {"type": "integer"}},
    }),
    "fanout": _obj({"auto_inputs": _BOOL, "blocked_by_params": _STRS, "with_upstream": _BOOL}),
    "reuse": _obj({"completed_runs": _BOOL, "blocked_by_params": _STRS}),
    "multi_parent": {"enum": ["single", "optional", "required"]},
    "success": _obj({
        "accept_nonzero_if_outputs": _BOOL, "exit_code_is_hash": _BOOL,
        "failure_sources": _STRS,
        "checks": _doc({"type": "array", "items": {"type": "object"}}, "Product checks by id"),
        "known_failures": _doc({"type": "array", "items": _obj(
            {"pattern": _doc(_STR, "Regular expression searched in the failed run's log"),
             "note": _doc(_STR, "What the failure is and what to do instead")},
            required=("pattern", "note"))}, "Failures the tool's runtime causes, not its inputs"),
        "log_noise": _doc(_STRS, "Regular expressions of log lines that look like failure words "
                                 "and are not; matched from the line start, left out of the quote"),
    }),
    "progress": _obj({
        "tty": _doc(_BOOL, "Capture stdout through a pseudo-terminal"),
        "patterns": _doc({"type": "array", "minItems": 1,
                          "items": _obj({"regex": _STR}, required=("regex",))},
                         "Tried in order on each log line; the first match is the progress. Named "
                         "groups percent, current, total fill those fields. Replaces a "
                         "parse_progress hook"),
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
        "evidence": _doc({"enum": ["hook", "none"]}, "hook: hooks.py observe_modifications reads the log"),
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
    "hooks": _doc({"type": "array", "items": {"enum": sorted(HOOKS)}, "uniqueItems": True},
                  "The hooks hooks.py implements (builtin only)"),
}

_REQUIRED = ("schema_version", "name", "version", "label", "summary", "family", "binary",
             "supported_input_extensions", "inputs", "outputs", "params", "run")


def json_schema() -> dict[str, Any]:
    """The JSON Schema of tool.yaml."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"tool.yaml (schema_version {VERSION})",
        **_obj(_PROPERTIES, required=_REQUIRED),
    }


_VALIDATOR = Draft202012Validator(json_schema())


def _slot_staging_problems(
    idx: int, slot: dict[str, Any], tool_reason: Any, *, keep_dirs: bool = False,
) -> list[str]:
    where = f"inputs[{idx}]"
    place = slot.get("place")
    reason = slot.get("copy_reason")
    if place == "link" and reason in ("modifies_inputs", "resolves_links"):
        return [f"{where}.place: 'link' cannot combine with copy_reason='{reason}'"]
    errs: list[str] = []
    if keep_dirs and reason == "writes_beside_inputs":
        errs.append(
            f"{where}.copy_reason: 'writes_beside_inputs' cannot combine with "
            "staging.keeps_input_directories (keeps original input paths)"
        )
    if place != "path":
        return errs
    if "writes_beside_inputs" in (tool_reason, reason):
        errs.append(f"{where}.place: 'path' cannot combine with copy_reason='writes_beside_inputs'")
    for label, val in (("staging.copy_reason", tool_reason), ("copy_reason", reason)):
        if val in ("modifies_inputs", "resolves_links"):
            errs.append(f"{where}.place: 'path' cannot combine with {label}='{val}'")
    derive_stage_as = isinstance(slot.get("derive"), dict) and slot["derive"].get("stage_as")
    if slot.get("stage_as") or derive_stage_as:
        errs.append(f"{where}.place: 'path' cannot combine with stage_as")
    return errs


def _staging_problems(data: Any) -> list[str]:
    """Cross-field staging checks across `staging` and `inputs[]`."""
    if not isinstance(data, dict):
        return []
    staging = data.get("staging")
    tool_reason = staging.get("copy_reason") if isinstance(staging, dict) else None
    keep_dirs = isinstance(staging, dict) and staging.get("keeps_input_directories") is True
    out: list[str] = []
    if keep_dirs and tool_reason == "writes_beside_inputs":
        out.append(
            "staging.keeps_input_directories: cannot combine with copy_reason='writes_beside_inputs' "
            "(keeps original input paths)"
        )
    inputs = data.get("inputs")
    if not isinstance(inputs, list):
        return out
    for idx, slot in enumerate(inputs):
        if isinstance(slot, dict):
            out.extend(_slot_staging_problems(idx, slot, tool_reason, keep_dirs=keep_dirs))
    return out


def problems(data: Any) -> list[str]:
    """Shape errors in a parsed tool.yaml, each naming the field it is about."""
    out = []
    for err in sorted(_VALIDATOR.iter_errors(data), key=lambda e: list(map(str, e.absolute_path))):
        path = list(err.absolute_path)
        where = ".".join(str(p) for p in path) or "<top level>"
        if len(path) >= 2 and path[0] == "params" and isinstance(path[1], int):
            where = f"param {_param_name(data, path[1])}: {where}"
        out.append(f"{where}: {_message(err)}")
    out.extend(_staging_problems(data))
    return out


_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def is_absolute_program(program: str) -> bool:
    """True if ``program`` is an absolute POSIX or Windows path."""
    return os.path.isabs(program) or program.startswith(("/", "\\")) or bool(_WIN_DRIVE_RE.match(program))


def problems_for_origin(data: Any, *, origin: str) -> list[str]:
    """Shape errors plus origin-scoped constraints (e.g. builtin non-absolute program)."""
    out = problems(data)
    if origin == "builtin" and isinstance(data, dict):
        binary = data.get("binary")
        if isinstance(binary, dict):
            prog = binary.get("program")
            if isinstance(prog, str) and is_absolute_program(prog):
                out.append(f"binary.program: must not be an absolute path for builtin tools (got {prog!r})")
    return out


def _message(err: Any) -> str:
    """The error, naming every allowed key when the trouble is an unknown one."""
    if err.validator == "additionalProperties" and isinstance(err.instance, dict):
        allowed = sorted(err.schema.get("properties", {}))
        unknown = sorted(k for k in err.instance if k not in allowed)
        return f"unknown keys {unknown} (allowed: {allowed})"
    return err.message


def _param_name(data: Any, index: int) -> str:
    try:
        return str(data["params"][index].get("name"))
    except (AttributeError, IndexError, KeyError, TypeError):
        return "?"


#: tool.yaml param keys the loader reads itself (the file a param names, whether it is reported).
FILE_PARAM_KEYS = frozenset({"file_format", "named_values", "check_params", "report"})


def param_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """A tool.yaml param with ParamDef field names."""
    return {PARAM_KEYS.get(k, k): v for k, v in raw.items() if k not in FILE_PARAM_KEYS}


if __name__ == "__main__":
    print(json.dumps(json_schema(), indent=2, ensure_ascii=False))

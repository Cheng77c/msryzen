"""CI lint for _shared_names.yaml cross-tool param diffs and §8.4 description hygiene."""
from __future__ import annotations

import dataclasses
import re
from collections import defaultdict
from pathlib import Path

import yaml

from topdown_agent.service.models import ParamDef
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

SHARED_NAMES_PATH = (
    Path(__file__).resolve().parents[2]
    / "topdown_agent" / "service" / "tooldefs" / "_shared_names.yaml"
)

# Directive phrases prohibited by design §8.4 unless explicitly allowlisted as
# technical data/flag contracts (not agent-workflow prompts).
DESCRIPTION_DIRECTIVE_RE = re.compile(
    r"(?:ask\s+the\s+user|tell\s+the\s+user|inform\s+the\s+user|unless\s+the\s+user"
    r"|\bmust\b|\balways\b|\bnever\b|先问|告知用户|询问用户|问用户)",
    re.IGNORECASE,
)


def _builtin_specs() -> dict[str, ToolSpec]:
    return {name: spec for name, spec in TOOL_SPECS.items() if spec.origin == "builtin"}


def _load_shared_names_config() -> dict:
    assert SHARED_NAMES_PATH.is_file(), f"missing {SHARED_NAMES_PATH}"
    data = yaml.safe_load(SHARED_NAMES_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _shared_param_conflicts(specs: dict[str, ToolSpec]) -> dict[str, dict[str, tuple[str, object]]]:
    by_name: dict[str, dict[str, tuple[str, object]]] = defaultdict(dict)
    for tool_name, spec in sorted(specs.items()):
        for pname, pdef in spec.param_defs.items():
            by_name[pname][tool_name] = (pdef.type, pdef.default)
    conflicts: dict[str, dict[str, tuple[str, object]]] = {}
    for pname, entries in sorted(by_name.items()):
        if len(entries) < 2:
            continue
        signatures = {(tp, repr(default)) for tp, default in entries.values()}
        if len(signatures) > 1:
            conflicts[pname] = entries
    return conflicts


def _description_hits(specs: dict[str, ToolSpec]) -> dict[str, str]:
    hits: dict[str, str] = {}
    for tool_name, spec in sorted(specs.items()):
        for pname, pdef in sorted(spec.param_defs.items()):
            desc = pdef.description or ""
            if DESCRIPTION_DIRECTIVE_RE.search(desc):
                hits[f"{tool_name}.{pname}"] = desc
    return hits


def test_threads_has_no_cross_tool_type_or_default_conflict() -> None:
    specs = _builtin_specs()
    conflicts = _shared_param_conflicts(specs)
    assert "threads" not in conflicts


def test_shared_name_conflicts_match_shared_names_yaml() -> None:
    cfg = _load_shared_names_config()
    declared = cfg.get("shared_params") or {}
    assert isinstance(declared, dict)
    conflicts = _shared_param_conflicts(_builtin_specs())

    missing = sorted(set(conflicts) - set(declared))
    assert not missing, f"Unjustified shared-name conflicts missing from _shared_names.yaml: {missing}"

    stale = sorted(set(declared) - set(conflicts))
    assert not stale, f"Resolved shared-name conflicts still listed in _shared_names.yaml: {stale}"

    for pname, entry in declared.items():
        assert isinstance(entry, dict), pname
        assert str(entry.get("rationale", "")).strip(), f"{pname}: rationale required"


def test_param_descriptions_have_no_unapproved_workflow_directives() -> None:
    cfg = _load_shared_names_config()
    allowlist = cfg.get("description_allowlist") or {}
    assert isinstance(allowlist, dict)
    hits = _description_hits(_builtin_specs())

    missing = sorted(set(hits) - set(allowlist))
    assert not missing, f"Descriptions contain §8.4 directive phrases outside allowlist: {missing}"

    stale = sorted(set(allowlist) - set(hits))
    assert not stale, f"Allowlist entries no longer match §8.4 directive scan: {stale}"

    for key, reason in allowlist.items():
        assert str(reason).strip(), f"description_allowlist[{key!r}] needs non-empty reason"


def test_lint_catches_new_shared_conflict_and_new_directive_phrase() -> None:
    specs = dict(_builtin_specs())
    pp = specs["peptideprophet"]
    # New undocumented type conflict on a synthetic shared parameter name
    bad_spec = dataclasses.replace(
        pp,
        param_defs={**pp.param_defs, "threads": ParamDef("threads", "str", default="4")},
    )
    assert "threads" in _shared_param_conflicts({**specs, "peptideprophet": bad_spec})

    # New directive phrase in a param description triggers §8.4 check
    bad_desc = dataclasses.replace(
        pp,
        param_defs={
            **pp.param_defs,
            "decoy_prefix": dataclasses.replace(
                pp.param_defs["decoy_prefix"],
                description="Ask the user before changing this value.",
            ),
        },
    )
    assert "peptideprophet.decoy_prefix" in _description_hits({**specs, "peptideprophet": bad_desc})

"""Migration of FragPipe's modification tables into our msfragger params.

FragPipe encodes search modifications in two semicolon-separated tables:

    msfragger.table.var-mods = <mass>,<sites>,<enabled>,<max_occurrences>; ...
    msfragger.table.fix-mods = <mass>,<site label>,<enabled>,<term flag>; ...

`scripts/migrate_fragpipe_workflows.py` used to ignore both, so every migrated
template fell back to the tool spec's built-in defaults (oxidation-M +
acetyl-N-term variable, carbamidomethyl-C fixed) no matter what the source
workflow asked for.  The committed YAMLs had been hand-patched to compensate,
which meant re-running the migrator silently deleted those patches — see
docs/fragpipe/TEMPLATE-MIGRATION-AUDIT.md §4.4.

These tests assert on the *rendered* fragger.params, i.e. what MSFragger
actually sees, rather than on the intermediate param dict.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL_WORKFLOWS = Path("/opt/fragpipe-tools/fragpipe-24.0/workflows")
MIGRATED_DIR = REPO_ROOT / "templates" / "official" / "migrated"


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def _render(cfg: dict[str, str]) -> dict[str, str]:
    """Run cfg through map_msfragger + the real renderer, return key→value."""
    params = {name: pd.default for name, pd in TOOL_SPECS["msfragger-closed"].param_defs.items()}
    params.update(migrator.map_msfragger(cfg))
    out: dict[str, str] = {}
    for raw in hooks_module("msfragger-closed")._render_msfragger_closed_params(params, "db.fas", 4).splitlines():
        line = raw.split("#", 1)[0].strip()
        if "=" in line:
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


def _variable_mods(rendered: dict[str, str]) -> list[str]:
    return [v for k, v in sorted(rendered.items()) if k.startswith("variable_mod_")]


# ── variable mods ────────────────────────────────────────────────────────

def test_only_enabled_variable_mods_are_searched():
    cfg = {"msfragger.table.var-mods":
           "15.9949,M,true,3; 42.0106,[^,false,1; 79.96633,STY,true,3; 0.0,site_08,false,1"}
    assert _variable_mods(_render(cfg)) == ["15.9949 M 3", "79.96633 STY 3"]


def test_variable_mod_occurrence_limit_comes_from_the_table():
    cfg = {"msfragger.table.var-mods": "79.96633,STY,true,2"}
    assert _variable_mods(_render(cfg)) == ["79.96633 STY 2"]


def test_workflow_without_variable_mods_searches_none():
    cfg = {"msfragger.table.var-mods": "0.0,site_01,false,1; 42.0106,[^,false,1"}
    assert _variable_mods(_render(cfg)) == []


# ── fixed mods ───────────────────────────────────────────────────────────

def test_fixed_mod_table_labels_lysine_and_peptide_n_terminus():
    cfg = {"msfragger.table.fix-mods":
           "144.10207,N-Term Peptide,true,-1; 57.02146,C (cysteine),true,-1; "
           "144.10207,K (lysine),true,-1; 0.0,G (glycine),true,-1"}
    rendered = _render(cfg)
    assert rendered["add_K_lysine"] == "144.10207"
    assert rendered["add_Nterm_peptide"] == "144.10207"
    assert rendered["add_C_cysteine"] == "57.02146"


def test_label_on_lysine_only_leaves_the_n_terminus_unmodified():
    cfg = {"msfragger.table.fix-mods":
           "304.20715,K (lysine),true,-1; 57.02146,C (cysteine),true,-1"}
    rendered = _render(cfg)
    assert rendered["add_K_lysine"] == "304.20715"
    assert "add_Nterm_peptide" not in rendered


def test_label_on_n_terminus_only_leaves_lysine_unmodified():
    cfg = {"msfragger.table.fix-mods":
           "229.16293,N-Term Peptide,true,-1; 57.02146,C (cysteine),true,-1"}
    rendered = _render(cfg)
    assert rendered["add_Nterm_peptide"] == "229.16293"
    assert "add_K_lysine" not in rendered


def test_enabled_zero_cysteine_row_explicitly_disables_the_default():
    # MSFragger defaults add_C_cysteine to 57.02146 (carbamidomethyl). A Cys-ABPP
    # workflow that enables the C row at 0.0 must render add_C=0.0 explicitly,
    # otherwise the omitted line silently reinstates the 57 default.
    cfg = {"msfragger.table.fix-mods":
           "0.0,C (cysteine),true,-1; 0.0,K (lysine),true,-1"}
    assert _render(cfg).get("add_C_cysteine") == "0.0"


def test_disabled_cysteine_row_switches_carbamidomethyl_off():
    # A DISABLED C row means FragPipe comments the line out
    # (`# add_C_cysteine = 57.02146`, verbatim in the fragger.params it writes),
    # and an absent add_* line makes MSFragger treat the residue as unmodified —
    # MSFragger echoes only the non-zero add_* entries back in its own log.
    # Cys-reactive workflows (ABPP probes, HLA cysteinylation) rely on this: they
    # re-declare 57.02146 as a *variable* mod. Reinstating the fixed default
    # stacks both masses on the same C, e.g. 280.1899 + 57.02146 = 337.21136,
    # a delta mass DIA-NN refuses to load.
    cfg = {"msfragger.table.fix-mods":
           "57.02146,C (cysteine),false,-1; 0.0,K (lysine),true,-1"}
    assert "add_C_cysteine" not in _render(cfg)


# ── passthrough key list must stay in sync with the tool spec ────────────

def test_direct_fragger_keys_match_the_tool_spec():
    """Every direct-passthrough key must be a ParamDef with the declared type.

    The migrator carries these fragger keys straight from the workflow and coerces
    each to the type recorded in _DIRECT_FRAGGER_KEYS. If the tool spec renames a
    key or changes its type, coercion would produce schema-invalid values — this
    guards the table against that drift.
    """
    py_for = {"int": int, "float": float, "str": str, "enum": str}
    mismatched = []
    for key, kind in migrator._DIRECT_FRAGGER_KEYS.items():
        pd = TOOL_SPECS["msfragger-closed"].param_defs.get(key)
        if pd is None or py_for.get(pd.type) is not kind:
            mismatched.append(f"{key}: table={kind.__name__} spec={pd.type if pd else 'MISSING'}")
    assert mismatched == []


# ── isobaric quant gating (audit §4.5) ───────────────────────────────────

def test_isobaric_quant_is_off_when_tmt_integrator_is_disabled():
    cfg = {"tmtintegrator.channel_num": "TMT-6",
           "tmtintegrator.run-tmtintegrator": "false"}
    assert "perform_isoquant" not in migrator.map_ionquant(cfg)


def test_isobaric_quant_is_on_when_tmt_integrator_is_enabled():
    cfg = {"tmtintegrator.channel_num": "TMT-6",
           "tmtintegrator.run-tmtintegrator": "true"}
    out = migrator.map_ionquant(cfg)
    assert out["perform_isoquant"] is True
    assert out["isotype"] == "TMT-6"


# ── the landmine itself: regeneration must not delete search settings ────

@pytest.mark.skipif(not OFFICIAL_WORKFLOWS.is_dir(),
                    reason="FragPipe official workflows not installed")
def test_every_official_workflow_renders_exactly_its_own_variable_mods():
    """Regeneration must reproduce each workflow's variable modifications.

    This is the guard for docs/fragpipe/TEMPLATE-MIGRATION-AUDIT.md §4.4: before
    the fix the migrator ignored the tables entirely, so re-running it wiped the
    hand-patched `variable_mods` on 15 templates.

    Only the SET of enabled (mass, site, count) triples is asserted — MSFragger
    reads variable_mod_0N as an unordered set. Fixed modifications carry subtle
    MSFragger-default semantics (cysteine defaults to 57), so their fidelity is
    owned by test_migrator_fragger_fidelity.py, which compares against the
    fragger.params FragPipe itself writes.
    """
    mismatches: list[str] = []
    for workflow in sorted(OFFICIAL_WORKFLOWS.glob("*.workflow")):
        cfg = migrator.parse_workflow(workflow)
        if "msfragger.table.var-mods" not in cfg:
            continue
        rendered = _render(cfg)
        expected_var = {f"{mass} {site} {count}"
                        for mass, site, enabled, count in
                        migrator.parse_mod_table(cfg["msfragger.table.var-mods"]) if enabled}
        if set(_variable_mods(rendered)) != expected_var:
            mismatches.append(f"{workflow.stem}: {expected_var} != {set(_variable_mods(rendered))}")
    assert mismatches == []

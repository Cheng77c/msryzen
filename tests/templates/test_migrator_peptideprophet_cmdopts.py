"""`peptide-prophet.cmd-opts` is a free-form CLI string, like phi-report.filter.

The migrator used to read only `combine-pepxml` out of it, so all 19 migrated
peptideprophet templates ran our spec defaults —
`--ppm --accmass --nonparam --decoyprobs` — no matter what the workflow asked
for. That dropped `--expectscore` (all 78 workflows set it), the extended mass
model `--masswidth`/`--clevel`/`--glyc` (20 workflows), and *added*
`--ppm --accmass` to the 20 whose workflow deliberately omits them.

`tests/templates/test_peptideprophet_matches_captured_runs.py` pins the whole
emitted command against FragPipe's own runs for the 19 official templates; this
file pins the parser itself, including the branches the official 78 never take.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OPTS = "--decoyprobs --ppm --accmass --nonparam --expectscore"


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


def _map(cmd_opts: str, **extra):
    cfg = {"peptide-prophet.cmd-opts": cmd_opts}
    cfg.update(extra)
    return migrator.map_peptideprophet(cfg)


def test_the_common_case_keeps_ppm_and_accmass_and_adds_expectscore():
    """58 of the 78 workflows use exactly this string."""
    out = _map(DEFAULT_OPTS)
    assert (out["ppm"], out["accmass"], out["nonparam"], out["decoyprobs"]) == (
        True, True, True, True)
    assert out["expectscore"] is True


def test_extended_mass_model_turns_ppm_and_accmass_off():
    """Open / TMT10-Open / XRNAX / Diagnostic-ion-mining.

    The regression this file exists for: these are alternatives to the ppm mass
    model, and our defaults used to send --ppm --accmass alongside them.
    """
    out = _map("--nonparam --expectscore --decoyprobs --masswidth 1000.0 --clevel -2")
    assert out["ppm"] is False
    assert out["accmass"] is False
    assert out["mass_width"] == 1000.0
    assert out["clevel"] == -2
    assert out["expectscore"] is True


def test_glyc_motif_model_is_carried_through():
    out = _map("--nonparam --expectscore --decoyprobs --masswidth 4000.0 --glyc")
    assert out["glyc"] is True
    assert out["mass_width"] == 4000.0


def test_unset_switches_are_not_emitted():
    """Only flags FragPipe decides about should appear; the rest stay defaulted."""
    out = _map(DEFAULT_OPTS)
    for absent in ("glyc", "phospho", "no_mass_model", "mass_width", "clevel",
                   "min_prob", "min_pep_len", "enzyme", "ignore_charges"):
        assert absent not in out, f"{absent} should not be emitted when unset"


def test_valued_options_beyond_the_official_set_are_parsed():
    out = _map("--nonparam --minprob 0.05 --minpeplen 9 --ignorechg 1,5 --nomass")
    assert out["min_prob"] == 0.05
    assert out["min_pep_len"] == 9
    assert out["ignore_charges"] == "1,5"
    assert out["no_mass_model"] is True


def test_a_trailing_valued_option_without_its_value_is_ignored():
    out = _map("--nonparam --masswidth")
    assert "mass_width" not in out
    assert out["nonparam"] is True


def test_unparseable_numeric_value_falls_back_to_the_spec_default():
    out = _map("--nonparam --clevel notanumber")
    assert "clevel" not in out


# ── CmdPeptideProphet's enzyme rule (decompiled from fragpipe-24.0.jar) ───────
# A nonspecific / custom / nocleavage enzyme, or a second cut site, disables the
# enzymatic-termini and missed-cleavage models. This is *not* in cmd-opts:
# Nonspecific-HLA-glyco's workflow lists only --nontt, yet FragPipe's captured
# run also carries --nonmc.

def test_nonspecific_enzyme_disables_the_ntt_and_nmc_models():
    out = _map("--decoyprobs --nonparam --expectscore --masswidth 4000.0 --nontt",
               **{"msfragger.search_enzyme_name_1": "nonspecific"})
    assert out["no_ntt_model"] is True
    assert out["no_nmc_model"] is True


def test_a_second_cut_site_disables_them_too():
    out = _map(DEFAULT_OPTS, **{
        "msfragger.search_enzyme_name_1": "stricttrypsin",
        "msfragger.search_enzyme_cut_2": "@",
    })
    assert out["no_ntt_model"] is True
    assert out["no_nmc_model"] is True


def test_a_normal_enzyme_leaves_both_models_on():
    out = _map(DEFAULT_OPTS, **{
        "msfragger.search_enzyme_name_1": "stricttrypsin",
        "msfragger.search_enzyme_cut_2": "",
    })
    assert "no_ntt_model" not in out
    assert "no_nmc_model" not in out


def test_custom_enzyme_also_pins_enzyme_nonspecific():
    """No official workflow takes this branch — it is here from FragPipe's own
    code so a user-supplied workflow migrates faithfully."""
    out = _map(DEFAULT_OPTS, **{"msfragger.search_enzyme_name_1": "nocleavage"})
    assert out["no_ntt_model"] is True
    assert out["no_nmc_model"] is True
    assert out["enzyme"] == "nonspecific"


def test_an_explicit_enzyme_in_cmd_opts_wins_over_the_rule():
    out = _map(DEFAULT_OPTS + " --enzyme trypsin",
               **{"msfragger.search_enzyme_name_1": "custom"})
    assert out["enzyme"] == "trypsin"


# ── combine ──────────────────────────────────────────────────────────────────

def test_combine_comes_from_the_checkbox():
    assert _map(DEFAULT_OPTS, **{"peptide-prophet.combine-pepxml": "false"})["combine"] is False
    assert _map(DEFAULT_OPTS, **{"peptide-prophet.combine-pepxml": "true"})["combine"] is True


def test_combine_in_cmd_opts_also_counts():
    """FragPipe says so in a dialog and launches combined either way."""
    out = _map(DEFAULT_OPTS + " --combine",
               **{"peptide-prophet.combine-pepxml": "false"})
    assert out["combine"] is True


def test_decoy_prefix_still_comes_from_the_database_tag():
    assert _map(DEFAULT_OPTS, **{"database.decoy-tag": "DECOY_"})["decoy_prefix"] == "DECOY_"
    assert _map(DEFAULT_OPTS)["decoy_prefix"] == "rev_"


def test_expectscore_defaults_on_for_hand_built_pipelines():
    """A pipeline nobody migrated should still get FragPipe's option set.

    Our four historical defaults (ppm/accmass/nonparam/decoyprobs) are exactly
    FragPipe's default cmd-opts string with `--expectscore` dropped, which
    reads as a transcription slip rather than a decision: all 78 shipped
    workflows set it. Migrated templates now carry it explicitly, so this
    default only governs pipelines built by hand — and those were losing PSMs
    for no stated reason. Measured on fp-labile-phospho, where this flag is
    the only difference: 1918 PSMs without it, 3952 with (FragPipe itself
    reports 3951 on the same mzML and the same decoy FASTA).
    """
    from topdown_agent.service.specs import TOOL_SPECS

    assert TOOL_SPECS["peptideprophet"].param_defs["expectscore"].default is True

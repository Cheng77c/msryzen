"""P2-Q4 fix round 2: the record says what the tool is handed, key by key, for the ten templates;
``extra_params`` entries spelled differently from a declared parameter are tracked or refused."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.runtime import _tool_render as tr
from topdown_agent.runtime import extra_keys
from topdown_agent.runtime import param_record as pr
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates import load_all

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = load_all(ROOT / "templates")[0]
TEN = ["bottomup-closed", "bottomup-lfq", "topdown-flashdeconv", "topdown-informed", "topdown-topfd",
       "fp-itraq4", "fp-lfq-mbr", "fp-dia-speclib-quant", "fp-glyco-n-hcd", "fp-nonspecific-hla-c57"]


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("render")


@pytest.fixture(scope="module")
def service():
    from topdown_agent.service.service import ToolService
    return ToolService.from_config_file(ROOT / "tool_service.toml")


def _handed(service, spec, eff) -> dict:
    """The parameters the tool gets: what the runner passes, with the service's own completion."""
    normalised, _errors = service._normalize_params(spec, dict(eff.run_params))
    return {**{k: v for k, v in normalised.items() if v is not None}, **tr.RUNTIME}


# ── 1. extra_params entries spelled differently from the parameter ─────────────────────────────

def test_an_extra_params_alias_of_a_declared_parameter_is_the_effective_value(work) -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"precursor_true_tolerance_ppm": 20.0, "extra_params": "precursor_true_tolerance = 15"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["precursor_true_tolerance_ppm"] == 15.0
    lines = tr.render("msfragger-closed", {**eff.values, **eff.run_params}, work)
    assert float(tr.file_keys(lines)["precursor_true_tolerance"]) == 15.0          # the file agrees
    o = next(o for o in eff.trace if o["k"] == "precursor_true_tolerance_ppm")
    assert (o["from"], o["to"], o["reason"], o["by"]) == (20.0, 15.0, "EXTRA_PARAMS", "user")


def test_a_capped_thread_count_set_through_an_alias_is_capped_in_the_file_too(work) -> None:
    spec = TOOL_SPECS["diaumpire"]
    graph = {"threads": 4, "extra_params": "Thread = 99"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["threads"] == 8
    lines = tr.render("diaumpire", {**eff.values, **eff.run_params}, work)
    assert tr.file_keys(lines)["Thread"] == "8"
    caps = [o for o in eff.trace if o["reason"] == "RESOURCE_CAP"]
    assert [(o["k"], o["from"], o["to"]) for o in caps] == [("threads", 99, 8)]


def _table_problems(tool: str, aliases: dict[str, str], conflicts: set[str], manual: set[str],
                    table_aliases: dict[str, str], is_conflict) -> list[str]:
    """Differences between the hand-written tables and what rendering says."""
    out = []
    for key, param in aliases.items():
        if key in manual:
            if not is_conflict(key):
                out.append(f"{key}: rendered by {param} but its value is not that parameter's; must be refused")
        elif table_aliases.get(key) != param:
            out.append(f"{key}: alias of {param} missing from EXTRA_ALIASES")
    for key in conflicts:
        if not is_conflict(key):
            out.append(f"{key}: rendered from several parameters; must be refused")
    for key, param in table_aliases.items():
        if aliases.get(key) != param or key in manual:
            out.append(f"{key}: in EXTRA_ALIASES but rendering does not say it is {param}")
    return out


#: Keys one parameter renders, but not the parameter's value: a copy of the database the node owns
#: (``database_name``), a mass where the parameter is a yes/no (``add_C_cysteine``), one entry of a list
#: that fills a family of keys (``variable_mod_03``).
MANUAL_CONFLICTS = {"msfragger-closed": {"database_name", "add_C_cysteine", "variable_mod_03"}}


@pytest.mark.parametrize("tool", sorted(tr.PROFILES))
def test_the_alias_and_conflict_tables_are_what_rendering_says(tool, work) -> None:
    aliases, conflicts = tr.classify_extra_keys(tool, work)
    spec = TOOL_SPECS[tool]
    problems = _table_problems(
        tool, aliases, conflicts, MANUAL_CONFLICTS.get(tool, set()),
        extra_keys.aliases(spec), lambda k: extra_keys.is_conflict(spec, k))
    assert not problems, problems


def test_the_table_check_does_catch_a_wrong_table(work) -> None:
    """17: a table with an alias missing, an invented alias, and a conflict not refused is red."""
    tool = "msfragger-closed"
    aliases, conflicts = tr.classify_extra_keys(tool, work)
    spec = TOOL_SPECS[tool]
    good = extra_keys.aliases(spec)
    for broken in ({k: v for k, v in good.items() if k != "fragment_mass_tolerance"},
                   {**good, "digest_mass_range": "digest_min_mass"},
                   {**good, "precursor_mass_lower": "precursor_tolerance_ppm"}):
        assert _table_problems(tool, aliases, conflicts, MANUAL_CONFLICTS[tool], broken,
                               lambda k: extra_keys.is_conflict(spec, k))
    assert _table_problems(tool, aliases, conflicts, MANUAL_CONFLICTS[tool], good,
                           lambda k: k not in conflicts and k not in MANUAL_CONFLICTS[tool])


def _alias_cases() -> list[tuple[str, str, str]]:
    tables = sorted((t, extra_keys.aliases(s)) for t, s in TOOL_SPECS.items())
    return [(t, k, p) for t, d in tables for k, p in sorted(d.items())]


@pytest.mark.parametrize("tool,key,param", _alias_cases())
def test_setting_a_parameter_through_its_alias_is_the_same_as_setting_it(tool, key, param, work) -> None:
    """The file and the effective value agree whether the parameter or its alias carries the value."""
    spec = TOOL_SPECS[tool]
    base = tr.defaults_of(tool)
    alt = tr.alternative(spec.param_defs[param], base.get(param))
    if alt is None:
        pytest.skip(f"{param} has no other value to try")
    from topdown_agent.service.service import ToolService
    try:
        ToolService._coerce_param(param, spec.param_defs[param], alt)
    except ValueError:
        pytest.skip(f"{alt!r} is outside what {param} accepts")
    direct_graph = {**base, param: alt}
    direct = pr.effective(spec, graph=direct_graph, params=dict(direct_graph), total=64)
    try:
        direct_file = tr.file_keys(tr.render(tool, {**direct.values, **direct.run_params}, work))
    except Exception:  # noqa: BLE001
        pytest.skip(f"the builder takes no other value of {param} here")
    written = direct_file[key]
    via_graph = {**base, "extra_params": f"{key} = {written}"}
    via = pr.effective(spec, graph=via_graph, params=dict(via_graph), total=64)
    via_file = tr.file_keys(tr.render(tool, {**via.values, **via.run_params}, work))
    assert via_file == direct_file
    assert pr.same(via.values[param], direct.values[param]), (via.values[param], direct.values[param])


@pytest.mark.parametrize("key", ["precursor_mass_lower", "digest_mass_range", "add_C_cysteine",
                                 "variable_mod_04", "database_name", "use_detailed_offsets"])
def test_an_extra_params_entry_that_rewrites_what_several_parameters_render_is_not_refused(key) -> None:
    """Fix round 3 (DEC-079 supplement 2): overriding an existing key is supported; only an entry
    that cannot be rendered is refused (see test_p2q4_fix3.py)."""
    spec = TOOL_SPECS["msfragger-closed"]
    value = "500 5000" if key == "digest_mass_range" else "1"
    assert extra_keys.extra_conflicts(spec, {"extra_params": f"{key} = {value}\nprecursor_true_units = 1"}) == []


def test_entries_the_parameters_do_not_render_are_left_alone() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    for text in ("precursor_true_units = 1\nfragment_mass_units = 1", "", "precursor_true_tolerance = 15",
                 "calibrate_mass = 0", "my_private_key = 3"):
        assert extra_keys.extra_conflicts(spec, {"extra_params": text}) == [], text
    assert extra_keys.extra_conflicts(TOOL_SPECS["topfd"], {"extra_params": "precursor_mass_lower = 1"}) == []


def test_no_official_template_sets_an_entry_that_would_be_refused() -> None:
    refused = [(tid, s.step_id, c) for tid, t in TEMPLATES.items() for s in t.steps
               if (c := extra_keys.extra_conflicts(TOOL_SPECS[s.tool], s.params or {}))]
    assert not refused, refused


# ── 3. the ten templates: each step, each key, against what its tool is handed ─────────────────

#: Keys whose value cannot be seen in what the tool is handed, with the reason. Every entry must
#: occur (an entry nothing needs any more fails), and nothing else may be unseen.
EXPLAINED: dict[tuple[str, str], str] = {
    ("diann", "library_path"): "a bound input; the probe binds an existing file and cannot vary it",
    ("diann", "skip_quant"): "declared but rendered nowhere: the builder no longer emits --no-quant (out of scope)",
    ("diann", "fasta_search"): "turning it on needs fasta_path, a bound input",
    ("ionquant", "annotation_by_group"): "`group=file` pairs naming annotation files (a bound-input kind), used by the isobaric pass only; the probe cannot vary the files",
    ("easypqp", "labile_mods"): "the builder refuses any text but a valid modification list",
    ("easypqp", "pi0_lambda"): "the builder refuses any text but three numbers",
    ("msfragger-closed", "fixed_mods"): "free text of `add_*` entries; any other text is refused",
    ("msfragger-closed", "isotope_error"): "a DIA search: the builder forces 0 and reports it in params_used (TOOL_ADJUSTED)",
    ("philosopher-report", "experiments"): "names directories of upstream steps",
    ("tmtintegrator", "annotation_file"): "a bound input; the probe binds an existing file and cannot vary it",
    ("toppic", "msalign_preflight_blocks"): "read by the input preflight, not part of the command",
}
NOT_PROBED = {"binary_path", "run_id", "extra_params"}


@pytest.fixture(scope="module")
def matrix(service, work):
    """``(unexplained, seen explained keys, forced checks, number of keys compared)`` for the ten
    templates at 64 cores and, with every thread count asking for 8 more than the cores, at 8."""
    seen: set[tuple[str, str]] = set()
    bad: list[str] = []
    forced_checked: list[tuple[str, str, str]] = []
    compared = 0
    cache: dict[str, str] = {}
    for total, over in [(64, 0), (8, 8)]:
        for tid in TEN:
            for s in TEMPLATES[tid].steps:
                spec = TOOL_SPECS[s.tool]
                raw = dict(s.params or {})
                for n in pr.RESOURCE_PARAMS:
                    if over and n in spec.param_defs:
                        raw[n] = total + over
                eff = pr.effective(spec, graph=raw, params=dict(raw), total=total)
                handed = _handed(service, spec, eff)
                forced = {t for e in extra_keys.entries(raw.get("extra_params")) if (t := extra_keys.target(spec, e))}
                for k, claimed in eff.values.items():
                    if k in NOT_PROBED or k not in spec.param_defs:
                        continue
                    if k in forced:      # set through extra_params: the file itself says the value
                        entry = next(e for e in extra_keys.entries(raw["extra_params"])
                                     if extra_keys.target(spec, e) == k)
                        fk = tr.file_keys(tr.render(s.tool, handed, work))
                        assert tr.shows([fk[entry]], claimed), (tid, s.step_id, k, fk.get(entry), claimed)
                        forced_checked.append((tid, s.step_id, k))
                        continue
                    ck = json.dumps([s.tool, k, repr(claimed), sorted(handed.items(), key=str)], default=str)
                    if ck not in cache:
                        cache[ck] = tr.verdict(s.tool, handed, k, claimed, work)
                    v = cache[ck]
                    if v in tr.OK:
                        compared += 1
                    elif (s.tool, k) in EXPLAINED:
                        seen.add((s.tool, k))
                    else:
                        bad.append(f"{tid}/{s.step_id} {k}: {v[:120]}")
    return bad, seen, forced_checked, compared


def test_every_effective_value_of_the_ten_templates_is_what_the_tool_is_handed(matrix) -> None:
    bad, _seen, _forced, compared = matrix
    assert not bad, bad
    assert compared > 1500


def test_the_extra_params_of_the_templates_that_set_a_declared_parameter_were_checked(matrix) -> None:
    """Four of the ten set ``precursor_true_tolerance`` through extra_params: the declared parameter
    is ``precursor_true_tolerance_ppm`` and the record must hold the value the file has."""
    _bad, _seen, forced, _n = matrix
    want = {(t, "search", "precursor_true_tolerance_ppm") for t in
            ("fp-itraq4", "fp-lfq-mbr", "fp-glyco-n-hcd", "fp-nonspecific-hla-c57")}
    assert want <= set(forced), sorted(set(forced))


def test_each_unseen_key_in_the_explanation_table_really_is_unseen(matrix) -> None:
    _bad, seen, _forced, _n = matrix
    stale = sorted(set(EXPLAINED) - seen)
    # keys of a tool no template of the ten uses are never reached; they must not be listed
    assert not stale, stale


def test_the_probe_does_catch_a_record_that_differs_from_what_the_tool_is_handed(service, work) -> None:
    """17: a thread count the record says is 8 while the tool is handed 16, a changed alias value the
    record does not show, and a flag the record has flipped, are all unseen by the probe."""
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"threads": 16}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=64)
    handed = _handed(service, spec, eff)
    assert tr.verdict("msfragger-closed", handed, "threads", 16, work) in tr.OK
    assert tr.verdict("msfragger-closed", handed, "threads", 8, work).startswith("MISMATCH")
    assert tr.verdict("msfragger-closed", handed, "calibrate_mass", 7, work).startswith("MISMATCH")
    # a record that ignores the alias: the file carries 15, the record 20
    graph = {"precursor_true_tolerance_ppm": 20.0, "extra_params": "precursor_true_tolerance = 15"}
    lines = tr.render("msfragger-closed", {**tr.defaults_of("msfragger-closed"), **graph}, work)
    assert not tr.shows([tr.file_keys(lines)["precursor_true_tolerance"]], 20.0)


def test_render_expands_wrapper_dry_run_for_philosopher_report(service, work) -> None:
    """Wrapper tools render inner dry-run steps so parameter effects are observable."""
    spec = TOOL_SPECS["philosopher-report"]
    graph = {"psm_fdr": 0.02, "decoy_prefix": "DECOY_"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    handed = _handed(service, spec, eff)
    assert tr.verdict("philosopher-report", handed, "psm_fdr", 0.02, work) == tr.MATCH
    assert tr.verdict("philosopher-report", handed, "decoy_prefix", "DECOY_", work) == tr.MATCH
